"""Local Ollama, Groq and Cloudflare Workers AI generation, Pinecone embeddings, and timing telemetry."""

from __future__ import annotations
import asyncio
import json
import logging
import re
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


class LLMProviderError(RuntimeError):
    """Provider failure (without exposing request or credential data)."""

class OllamaError(LLMProviderError):
    pass

class CloudflareError(LLMProviderError):
    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


class GroqError(LLMProviderError):
    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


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

    def _cloudflare_base(self) -> str:
        account = self.settings.cloudflare_account_id.strip()
        if not re.fullmatch(r"[A-Za-z0-9]{1,64}", account):
            raise CloudflareError("Cloudflare account ID is missing or invalid.")
        return f"https://api.cloudflare.com/client/v4/accounts/{account}/ai"

    async def _generate_cloud(
        self,
        messages: list[dict],
        *,
        num_predict: int | None = None,
        schema: dict | str | None = None,
        think: bool = False,
        purpose: str = "generate",
        stream: bool = False,
        on_token: TokenCallback | None = None,
    ) -> dict:
        """Use the selected cloud provider; never switch providers on failure."""
        s = self.settings
        cf = s.llm_provider == "cloudflare"
        provider = s.llm_provider
        error_type = CloudflareError if cf else GroqError
        label = "Cloudflare Workers AI" if cf else "Groq"
        api_key = (s.cloudflare_api_token if cf else s.groq_api_key).get_secret_value().strip()
        if not api_key:
            raise error_type(f"{label} API credential is not configured.")
        selected_model = s.cloudflare_model if cf else s.groq_model
        url = (self._cloudflare_base() + "/v1" if cf else s.groq_base_url.rstrip("/")) + "/chat/completions"

        cloud_messages = []
        for message in messages:
            if message.get("images"):
                raise error_type("Cloud vision integration is not configured; use OCR.")
            cloud_messages.append({
                "role": message["role"],
                "content": message.get("content", ""),
            })

        payload: dict[str, Any] = {
            "model": selected_model,
            "messages": cloud_messages,
            "temperature": s.ollama_temperature,
            ("max_tokens" if cf else "max_completion_tokens"): num_predict or s.ollama_num_predict,
            "stream": stream,
        }
        if not cf:
            payload["reasoning_effort"] = "low" if think else "none"
        if purpose in ("router", "relevance_check", "planner", "finance_plan", "claim_review", "unified_review"):
            payload["temperature"] = 0
        if cf and isinstance(schema, dict):
            # JSON object mode is supported by Workers AI. Include the requested
            # schema explicitly; the existing typed parsers validate the output.
            # Do not assume Groq's strict/named schema dialect is interchangeable.
            payload["response_format"] = {"type": "json_object"}
            instruction = ("Return only a JSON object matching this JSON Schema: "
                           + json.dumps(schema, ensure_ascii=False, separators=(",", ":")))
            if cloud_messages and cloud_messages[0]["role"] == "system":
                cloud_messages[0]["content"] += "\n\n" + instruction
            else:
                cloud_messages.insert(0, {"role": "system", "content": instruction})
        elif isinstance(schema, dict):
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "agent_response",
                    "strict": False,
                    "schema": schema,
                },
            }
        elif schema == "json":
            payload["response_format"] = {"type": "json_object"}
            if cf and cloud_messages and cloud_messages[0]["role"] == "system":
                cloud_messages[0]["content"] += "\n\nReturn a valid JSON object."
            else:
                cloud_messages.insert(0, {
                    "role": "system",
                    "content": "Return a valid JSON object.",
                })

        headers = {"Authorization": f"Bearer {api_key}"}
        client = _get_client(s.ollama_timeout_seconds, s.ollama_connect_timeout_seconds)
        sem = _get_semaphore(s.ollama_max_concurrency)
        started = time.perf_counter()
        parts: list[str] = []
        finish_reason = None
        usage = {}
        actual_model = selected_model

        try:
            async with sem:
                reserve("llm")
                if stream:
                    completed = False
                    async with client.stream("POST", url, headers=headers, json=payload) as response:
                        response.raise_for_status()
                        async for line in response.aiter_lines():
                            if not line.startswith("data:"):
                                continue
                            raw = line[5:].strip()
                            if raw == "[DONE]":
                                completed = True
                                break
                            if not raw:
                                continue
                            chunk = json.loads(raw)
                            if chunk.get("error"):
                                raise error_type(f"{label} streaming failed.")
                            usage = chunk.get("usage") or (chunk.get("x_groq") or {}).get("usage") or usage
                            actual_model = chunk.get("model") or actual_model
                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            choice = choices[0]
                            token = (choice.get("delta") or {}).get("content") or ""
                            if token:
                                if not isinstance(token, str):
                                    raise ValueError("Invalid provider token")
                                parts.append(token)
                                if on_token is not None:
                                    await on_token(token)
                            finish_reason = choice.get("finish_reason") or finish_reason
                    if not completed and not finish_reason:
                        raise error_type(f"{label} stream ended unexpectedly.")
                    content = "".join(parts).strip()
                else:
                    for attempt in range(2):
                        try:
                            response = await client.post(url, headers=headers, json=payload)
                            response.raise_for_status()
                            break
                        except httpx.HTTPStatusError as error:
                            if cf or error.response.status_code not in (502,503,504) or attempt:
                                raise
                        except (httpx.ConnectError, httpx.ConnectTimeout):
                            if cf or attempt:
                                raise
                        await asyncio.sleep(0.5)
                        reserve("llm")
                    data = response.json()
                    choice = data["choices"][0]
                    raw_content = choice["message"].get("content") or ""
                    if cf and schema is not None and isinstance(raw_content, dict):
                        raw_content = json.dumps(raw_content, ensure_ascii=False)
                    if not isinstance(raw_content, str):
                        raise ValueError("Invalid provider content")
                    content = raw_content.strip()
                    finish_reason = choice.get("finish_reason")
                    actual_model = data.get("model") or actual_model
                    usage = data.get("usage") or {}

            log.info("%s.completion purpose=%s finish_reason=%s budget=%s completion_tokens=%s", provider, purpose, finish_reason, payload.get("max_tokens" if cf else "max_completion_tokens"), usage.get("completion_tokens"))
            if not content:
                raise error_type(f"{label} returned an empty response.")
            timing = self._record_metrics(
                {
                    "prompt_eval_count": usage.get("prompt_tokens", 0),
                    "eval_count": usage.get("completion_tokens", 0),
                },
                model=actual_model,
                purpose=purpose,
                elapsed_ms=(time.perf_counter() - started) * 1000,
                streamed=stream,
                used_fallback=False,
            )
            return {
                "content": content,
                "model": actual_model,
                "used_fallback": False,
                "truncated": finish_reason == "length",
                "finish_reason": finish_reason,
                "timing": timing,
            }
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            log.warning("%s.request_failed purpose=%s status=%s", provider, purpose, code)
            if code == 429:
                raise error_type(f"{label} rate limit or quota exceeded. Try again later.", code) from exc
            raise error_type(f"{label} request failed (HTTP {code}).", code) from exc
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            log.warning("%s.request_failed purpose=%s error=%s", provider, purpose, type(exc).__name__)
            raise error_type(f"{label} request failed or returned an invalid response.") from exc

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
            "%s.%s model=%s elapsed_ms=%.1f load_ms=%.1f prompt_tokens=%d eval_tokens=%d fallback=%s stream=%s",
            getattr(self.settings,"llm_provider","ollama"), purpose,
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
        if getattr(s, "llm_provider", "ollama") in ("groq", "cloudflare"):
            return await self._generate_cloud(
                messages, num_predict=num_predict, schema=schema,
                think=think, purpose=purpose,
            )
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
        if getattr(s, "llm_provider", "ollama") in ("groq", "cloudflare"):
            return await self._generate_cloud(
                messages, num_predict=num_predict, think=think,
                purpose=purpose, stream=True, on_token=on_token,
            )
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

    async def embed(
        self, texts: list[str], *, input_type: str = "query"
    ) -> list[list[float]]:
        if not texts:
            return []
        s = self.settings
        if getattr(s, "embedding_provider", "ollama") == "pinecone":
            from pinecone import Pinecone

            if not s.pinecone_api_key:
                raise OllamaError("Pinecone API key is missing.")

            if input_type not in ("query", "passage"):
                raise ValueError("Invalid embedding input type.")

            pc = Pinecone(api_key=s.pinecone_api_key)

            vectors = []

            for start in range(0, len(texts), 16):
                batch = texts[start:start + 16]

                response = await asyncio.to_thread(
                    pc.inference.embed,
                    model=s.pinecone_embedding_model,
                    inputs=batch,
                    parameters={
                        "input_type": input_type,
                        "truncate": "END",
                        "dimension": 1024,
                    },
                )

                embeddings = list(response)

                if len(embeddings) != len(batch):
                    raise OllamaError(
                        "Pinecone embedding count mismatch."
                    )

                for item in embeddings:
                    values = list(item["values"])

                    if len(values) != 1024:
                        raise OllamaError(
                            "Pinecone embedding dimension mismatch."
                        )

                    vectors.append(values)

            return vectors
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
        if s.llm_provider == "cloudflare":
            result = {
                "provider": "cloudflare",
                "reachable": False,
                "models": [],
                "loaded_models": [],
                "primary_model": s.cloudflare_model,
                "embedding_provider": s.embedding_provider,
                "model_available": False,
            }
            try:
                api_key = s.cloudflare_api_token.get_secret_value().strip()
                if not api_key:
                    raise CloudflareError("Cloudflare API token is not configured.")
                client = _get_client(10.0, 3.0)
                response = await client.get(
                    self._cloudflare_base() + "/models/search",
                    params={"search": s.cloudflare_model.rsplit("/", 1)[-1]},
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                response.raise_for_status()
                data = response.json()
                if not data.get("success"):
                    raise CloudflareError("Cloudflare model listing failed.")
                models = [m["name"] for m in data.get("result", []) if m.get("name")]
                return {**result, "reachable": True, "models": models,
                        "model_available": s.cloudflare_model in models}
            except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError, CloudflareError):
                return {**result, "error": "Cloudflare model listing failed; check configuration and token permissions."}
        if getattr(s, "llm_provider", "ollama") == "groq":
            api_key = s.groq_api_key.get_secret_value()
            result = {
                "provider": "groq",
                "reachable": False,
                "models": [],
                "loaded_models": [],
                "primary_model": s.groq_model,
                "embedding_provider": getattr(s, "embedding_provider", "ollama"),
            }
            if not api_key:
                return {**result, "error": "Groq API key is not configured."}
            try:
                client = _get_client(10.0, 3.0)
                response = await client.get(
                    s.groq_base_url.rstrip("/") + "/models",
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                response.raise_for_status()
                models = [m["id"] for m in response.json().get("data", []) if m.get("id")]
                return {**result, "reachable": True, "models": models,
                        "model_available": s.groq_model in models}
            except (httpx.HTTPError, ValueError, KeyError):
                return {**result, "error": "Groq model listing failed."}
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
