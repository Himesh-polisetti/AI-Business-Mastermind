"""Pooled Ollama client with timing telemetry, caching, batch embeddings, and streaming."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import weakref
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from backend.app.core.cache import caches, make_cache_key
from backend.app.reliability.budget import reserve
from backend.app.core.config import get_settings
from backend.app.core.telemetry import get_telemetry


log = logging.getLogger("abm.ollama")

# Keep legacy module-level lock export for backwards compatibility.
lock = asyncio.Lock()

# Loop-scoped pools prevent "Event loop is closed" errors in tests while reusing
# persistent HTTP keep-alive connections in production.
_semaphores: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = weakref.WeakKeyDictionary()
_clients: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = weakref.WeakKeyDictionary()

TokenCallback = Callable[[str], Awaitable[None]]


class OllamaError(RuntimeError):
    pass


def _get_semaphore(max_concurrency: int) -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _semaphores.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(max(1, max_concurrency))
        _semaphores[loop] = sem
    return sem


def _get_client(timeout_seconds: float, connect_timeout: float) -> httpx.AsyncClient:
    loop = asyncio.get_running_loop()
    client = _clients.get(loop)
    if client is None or client.is_closed:
        limits = httpx.Limits(max_connections=8, max_keepalive_connections=4)
        timeout = httpx.Timeout(timeout_seconds, connect=connect_timeout)
        client = httpx.AsyncClient(timeout=timeout, limits=limits)
        _clients[loop] = client
    return client


async def close_ollama_client() -> None:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    client = _clients.pop(loop, None)
    if client is not None and not client.is_closed:
        await client.aclose()


def _ns_to_ms(value: Any) -> float:
    try:
        return float(value or 0) / 1_000_000.0
    except (TypeError, ValueError):
        return 0.0


class OllamaService:
    def __init__(self) -> None:
        self.settings = get_settings()

    def _build_payload(
        self,
        messages: list[dict],
        *,
        selected: str,
        num_predict: int | None,
        schema: dict | str | None,
        think: bool,
        stream: bool,
    ) -> dict[str, Any]:
        s = self.settings
        options: dict[str, Any] = {
            "temperature": s.ollama_temperature,
            "num_ctx": s.ollama_num_ctx,
            "num_predict": num_predict or s.ollama_num_predict,
        }
        if s.ollama_num_thread:
            options["num_thread"] = s.ollama_num_thread
        payload: dict[str, Any] = {
            "model": selected,
            "messages": messages,
            "stream": stream,
            "think": think,
            "keep_alive": s.ollama_keep_alive,
            "options": options,
        }
        if schema is not None:
            payload["format"] = schema
        return payload

    def _record_metrics(
        self,
        data: dict[str, Any],
        *,
        model: str,
        purpose: str,
        elapsed_ms: float,
        streamed: bool,
        used_fallback: bool,
    ) -> dict[str, Any]:
        load_ms = _ns_to_ms(data.get("load_duration"))
        prompt_eval_ms = _ns_to_ms(data.get("prompt_eval_duration"))
        eval_ms = _ns_to_ms(data.get("eval_duration"))
        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        eval_tokens = int(data.get("eval_count") or 0)
        telemetry = get_telemetry()
        if telemetry is not None:
            telemetry.record_ollama_call(
                model=model,
                purpose=purpose,
                elapsed_ms=elapsed_ms,
                load_ms=load_ms,
                prompt_eval_ms=prompt_eval_ms,
                eval_ms=eval_ms,
                prompt_tokens=prompt_tokens,
                eval_tokens=eval_tokens,
                streamed=streamed,
                used_fallback=used_fallback,
            )
        log.info(
            "ollama.%s model=%s elapsed_ms=%.1f load_ms=%.1f prompt_tokens=%d eval_tokens=%d fallback=%s stream=%s",
            purpose,
            model,
            elapsed_ms,
            load_ms,
            prompt_tokens,
            eval_tokens,
            used_fallback,
            streamed,
        )
        return {
            "elapsed_ms": round(elapsed_ms, 2),
            "load_ms": round(load_ms, 2),
            "prompt_eval_ms": round(prompt_eval_ms, 2),
            "eval_ms": round(eval_ms, 2),
            "prompt_tokens": prompt_tokens,
            "eval_tokens": eval_tokens,
        }

    async def generate(
        self,
        messages: list[dict],
        *,
        model: str | None = None,
        num_predict: int | None = None,
        schema: dict | str | None = None,
        think: bool = False,
        purpose: str = "generate",
    ) -> dict:
        s = self.settings
        selected = model or s.ollama_primary_model
        payload = self._build_payload(
            messages,
            selected=selected,
            num_predict=num_predict,
            schema=schema,
            think=think,
            stream=False,
        )
        if purpose in ("router", "relevance_check", "planner", "finance_plan", "claim_review"):
            payload["options"]["temperature"] = 0
        base = s.ollama_base_url.rstrip("/")
        sem = _get_semaphore(s.ollama_max_concurrency)
        client = _get_client(s.ollama_timeout_seconds, s.ollama_connect_timeout_seconds)

        try:
            started = time.perf_counter()
            async with sem:
                reserve("llm")
                response = await client.post(f"{base}/api/chat", json=payload)
                response.raise_for_status()
                data = response.json()
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            content = data.get("message", {}).get("content", "").strip()
            if not content:
                raise OllamaError("Ollama returned an empty response.")
            actual_model = data.get("model", selected)
            timing = self._record_metrics(
                data,
                model=actual_model,
                purpose=purpose,
                elapsed_ms=elapsed_ms,
                streamed=False,
                used_fallback=False,
            )
            return {
                "content": content,
                "model": actual_model,
                "used_fallback": False,
                "truncated": data.get("done_reason") == "length",
                "timing": timing,
            }
        except (httpx.HTTPError, ValueError, OllamaError) as primary_error:
            if model or selected == s.ollama_secondary_model or s.ollama_single_model_mode:
                raise OllamaError(f"Ollama model '{selected}' failed: {primary_error}") from primary_error
            fallback = s.ollama_secondary_model
            try:
                started = time.perf_counter()
                async with sem:
                    reserve("llm")
                    response = await client.post(
                        f"{base}/api/chat",
                        json={**payload, "model": fallback},
                    )
                    response.raise_for_status()
                    data = response.json()
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                content = data.get("message", {}).get("content", "").strip()
                if not content:
                    raise OllamaError("Fallback model returned an empty response.")
                actual_model = data.get("model", fallback)
                timing = self._record_metrics(
                    data,
                    model=actual_model,
                    purpose=purpose,
                    elapsed_ms=elapsed_ms,
                    streamed=False,
                    used_fallback=True,
                )
                return {
                    "content": content,
                    "model": actual_model,
                    "used_fallback": True,
                    "truncated": data.get("done_reason") == "length",
                    "timing": timing,
                }
            except (httpx.HTTPError, ValueError, OllamaError) as fallback_error:
                raise OllamaError(
                    f"Primary and fallback Ollama models failed. Primary: {primary_error}; fallback: {fallback_error}"
                ) from fallback_error

    async def generate_stream(
        self,
        messages: list[dict],
        *,
        on_token: TokenCallback | None = None,
        model: str | None = None,
        num_predict: int | None = None,
        think: bool = False,
        purpose: str = "stream",
    ) -> dict:
        """Stream tokens from Ollama's /api/chat endpoint with graceful fallback."""
        s = self.settings
        selected = model or s.ollama_primary_model
        candidates = [selected]
        if not model and not s.ollama_single_model_mode and selected != s.ollama_secondary_model:
            candidates.append(s.ollama_secondary_model)

        base = s.ollama_base_url.rstrip("/")
        sem = _get_semaphore(s.ollama_max_concurrency)
        client = _get_client(s.ollama_timeout_seconds, s.ollama_connect_timeout_seconds)
        last_error: Exception | None = None

        for idx, candidate in enumerate(candidates):
            payload = self._build_payload(
                messages,
                selected=candidate,
                num_predict=num_predict,
                schema=None,
                think=think,
                stream=True,
            )
            parts: list[str] = []
            final_chunk: dict[str, Any] = {}
            started = time.perf_counter()
            try:
                async with sem:
                    reserve("llm")
                    async with client.stream("POST", f"{base}/api/chat", json=payload) as response:
                        response.raise_for_status()
                        async for line in response.aiter_lines():
                            if not line.strip():
                                continue
                            chunk = json.loads(line)
                            if chunk.get("error"):
                                raise OllamaError(str(chunk["error"]))
                            delta = (chunk.get("message") or {}).get("content") or ""
                            if delta:
                                parts.append(delta)
                                if on_token is not None:
                                    await on_token(delta)
                            if chunk.get("done"):
                                final_chunk = chunk
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                content = "".join(parts).strip()
                if not content:
                    raise OllamaError("Ollama returned an empty streamed response.")
                actual_model = final_chunk.get("model", candidate)
                timing = self._record_metrics(
                    final_chunk,
                    model=actual_model,
                    purpose=purpose,
                    elapsed_ms=elapsed_ms,
                    streamed=True,
                    used_fallback=idx > 0,
                )
                return {
                    "content": content,
                    "model": actual_model,
                    "used_fallback": idx > 0,
                    "truncated": final_chunk.get("done_reason") == "length",
                    "timing": timing,
                }
            except (httpx.HTTPError, ValueError, OllamaError) as exc:
                last_error = exc
                # Do not retry fallback model if partial tokens were already streamed to client.
                if parts:
                    raise OllamaError(f"Ollama stream interrupted on '{candidate}': {exc}") from exc
                continue

        raise OllamaError(f"Ollama streaming failed: {last_error}") from last_error

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        s = self.settings
        telemetry = get_telemetry()
        started = time.perf_counter()

        results: list[list[float] | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        for idx, item in enumerate(texts):
            if s.cache_enabled:
                key = make_cache_key("embed", s.ollama_embedding_model, item.strip())
                cached = caches.embeddings.get(key)
                if cached is not None:
                    results[idx] = cached
                    if telemetry is not None:
                        telemetry.record_cache("embeddings", True)
                    continue
                if telemetry is not None:
                    telemetry.record_cache("embeddings", False)
            missing_indices.append(idx)
            missing_texts.append(item)

        if missing_texts:
            base = s.ollama_base_url.rstrip("/")
            sem = _get_semaphore(s.ollama_max_concurrency)
            client = _get_client(s.ollama_timeout_seconds, s.ollama_connect_timeout_seconds)
            fetched: list[list[float]] = []

            async with sem:
                try:
                    # Ollama >=0.3 supports batched input in a single HTTP request.
                    response = await client.post(
                        f"{base}/api/embed",
                        json={
                            "model": s.ollama_embedding_model,
                            "input": missing_texts if len(missing_texts) > 1 else missing_texts[0],
                            "keep_alive": s.ollama_keep_alive,
                        },
                    )
                    response.raise_for_status()
                    data = response.json()
                    embeddings = data.get("embeddings") or []
                    if len(embeddings) != len(missing_texts):
                        raise OllamaError("Embedding count mismatch from /api/embed.")
                    fetched = embeddings
                    if telemetry is not None:
                        telemetry.record_stage(
                            "ollama_load",
                            _ns_to_ms(data.get("load_duration")),
                            model=s.ollama_embedding_model,
                            purpose="embed",
                        )
                except (httpx.HTTPError, ValueError, OllamaError):
                    # Compatibility fallback for older Ollama releases.
                    for item in missing_texts:
                        response = await client.post(
                            f"{base}/api/embeddings",
                            json={"model": s.ollama_embedding_model, "prompt": item},
                        )
                        response.raise_for_status()
                        vector = response.json().get("embedding")
                        if not vector:
                            raise OllamaError(
                                "Embedding model returned no vector. Pull the configured embedding model."
                            )
                        fetched.append(vector)

            for idx, text_item, vector in zip(missing_indices, missing_texts, fetched):
                if not vector:
                    raise OllamaError("Embedding model returned an empty vector.")
                results[idx] = vector
                if s.cache_enabled:
                    key = make_cache_key("embed", s.ollama_embedding_model, text_item.strip())
                    caches.embeddings.set(key, vector)

        if telemetry is not None:
            telemetry.record_stage(
                "embedding",
                (time.perf_counter() - started) * 1000.0,
                count=len(texts),
                fetched=len(missing_texts),
            )
        return [v for v in results if v is not None]

    async def health(self) -> dict[str, Any]:
        s = self.settings
        base = s.ollama_base_url.rstrip("/")
        client = _get_client(10.0, 3.0)
        try:
            tags_resp = await client.get(f"{base}/api/tags")
            tags_resp.raise_for_status()
            models = [m.get("name") for m in tags_resp.json().get("models", []) if m.get("name")]
        except httpx.HTTPError as exc:
            return {"reachable": False, "error": str(exc), "models": [], "loaded_models": []}
        loaded_models: list[dict[str, Any]] = []
        try:
            ps_resp = await client.get(f"{base}/api/ps")
            if ps_resp.is_success:
                for m in ps_resp.json().get("models", []):
                    loaded_models.append(
                        {
                            "name": m.get("name"),
                            "size_vram": m.get("size_vram"),
                            "expires_at": m.get("expires_at"),
                        }
                    )
        except httpx.HTTPError:
            pass
        return {
            "reachable": True,
            "base_url": base,
            "models": models,
            "loaded_models": loaded_models,
            "primary_model": s.ollama_primary_model,
            "secondary_model": s.ollama_secondary_model,
            "embedding_model": s.ollama_embedding_model,
            "keep_alive": s.ollama_keep_alive,
            "single_model_mode": s.ollama_single_model_mode,
        }
