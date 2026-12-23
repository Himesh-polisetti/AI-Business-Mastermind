"""Tavily live web research service with HTTP pooling, caching, retries, and telemetry."""

from __future__ import annotations

import asyncio
import logging
import time
import weakref
from urllib.parse import urlsplit

import httpx
import trafilatura
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from backend.app.core.cache import caches, make_cache_key
from backend.app.reliability.budget import reserve
from backend.app.reliability.retrieval import source_hint, credibility_bonus
from backend.app.core.config import get_settings
from backend.app.core.telemetry import get_telemetry


log = logging.getLogger("abm.research")
_clients: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = weakref.WeakKeyDictionary()


def _get_client(timeout_seconds: float) -> httpx.AsyncClient:
    loop = asyncio.get_running_loop()
    client = _clients.get(loop)
    if client is None or client.is_closed:
        limits = httpx.Limits(max_connections=8, max_keepalive_connections=4)
        client = httpx.AsyncClient(timeout=timeout_seconds, limits=limits)
        _clients[loop] = client
    return client


async def close_research_client() -> None:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    client = _clients.pop(loop, None)
    if client is not None and not client.is_closed:
        await client.aclose()


class ResearchService:
    def __init__(self) -> None:
        self.settings = get_settings()

    @retry(
        reraise=True,
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=2.0),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
    )
    async def _post_tavily(self, query: str) -> dict:
        client = _get_client(self.settings.web_request_timeout)
        response = await client.post(
            "https://api.tavily.com/search",
            json={
                "api_key": self.settings.tavily_api_key,
                "query": query,
                "search_depth": "advanced",
                "max_results": self.settings.web_search_max_results,
                "include_answer": False,
            },
        )
        response.raise_for_status()
        return response.json()

    async def search(self, query: str) -> list[dict]:
        s = self.settings
        if not s.tavily_api_key:
            raise RuntimeError(
                "Web search is not configured. Add TAVILY_API_KEY to .env to enable live research."
            )

        normalized = " ".join(query.strip().lower().split())
        telemetry = get_telemetry()
        cache_key = make_cache_key("tavily", normalized, s.web_search_max_results)
        if s.cache_enabled:
            cached = caches.web_search.get(cache_key)
            if cached is not None:
                if telemetry is not None:
                    telemetry.record_cache("web_search", True)
                    telemetry.record_stage("tavily_research", 0.0, query=query[:80], cached=True, count=len(cached))
                return list(cached)
            if telemetry is not None:
                telemetry.record_cache("web_search", False)

        started = time.perf_counter()
        reserve("web")
        data = await self._post_tavily(query)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        seen_urls: set[str] = set()
        items: list[dict] = []
        raw_results = sorted(data.get("results", []), key=lambda r: r.get("score") or 0, reverse=True)
        for r in raw_results:
            url = (r.get("url") or "").strip()
            content = (r.get("content") or "").strip()
            score = float(r.get("score") or 0.0)
            if not content or not url or url in seen_urls:
                continue
            if urlsplit(url).scheme not in ("http", "https"):
                continue
            if score < s.web_min_score:
                continue
            seen_urls.add(url)
            items.append(
                {
                    "title": r.get("title"),
                    "url": url,
                    "content": content,
                    "score": round(score, 4),
                    "published_date": r.get("published_date"),
                    "source_type": "web",
                }
            )

        for item in items:
            item["source_hint"] = source_hint(item)
        items.sort(key=lambda item: item["score"] + credibility_bonus(item), reverse=True)

        if telemetry is not None:
            telemetry.record_stage(
                "tavily_research",
                elapsed_ms,
                query=query[:80],
                cached=False,
                count=len(items),
            )
        log.info("tavily.search results=%d elapsed_ms=%.1f", len(items), elapsed_ms)

        if s.cache_enabled and items:
            caches.web_search.set(cache_key, items)
        return items

    async def extract(self, url: str) -> dict:
        if urlsplit(url).scheme not in ("http", "https"):
            raise ValueError("Only HTTP(S) URLs are supported.")
        client = _get_client(self.settings.web_request_timeout)
        response = await client.get(
            url,
            follow_redirects=True,
            headers={"User-Agent": "AI-Business-Mastermind/1.0 research bot"},
        )
        response.raise_for_status()
        text = trafilatura.extract(response.text, include_comments=False, include_tables=True) or ""
        if not text:
            raise RuntimeError("No readable article text could be extracted from this URL.")
        meta = trafilatura.extract_metadata(response.text)
        return {
            "url": str(response.url),
            "title": meta.title if meta else None,
            "text": text[:30000],
        }
