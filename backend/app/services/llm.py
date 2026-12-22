import asyncio
import logging
import httpx
from backend.app.core.config import get_settings

lock = asyncio.Lock()
log = logging.getLogger("uvicorn.error")

class OllamaError(RuntimeError):
    pass

class OllamaService:
    def __init__(self):
        self.settings = get_settings()

    async def generate(self, messages: list[dict], *, model: str | None = None, num_predict: int | None = None, schema: dict | None = None, think: bool = False) -> dict:
        s = self.settings
        selected = model or s.ollama_primary_model
        payload = {
            "model": selected,
            "messages": messages,
            "stream": False,
            "think": think,
            "keep_alive": s.ollama_keep_alive,
            "options": {"temperature": s.ollama_temperature, "num_ctx": s.ollama_num_ctx, "num_predict": num_predict or s.ollama_num_predict},
        }
        if schema is not None: payload["format"] = schema
        timeout = httpx.Timeout(s.ollama_timeout_seconds, connect=s.ollama_connect_timeout_seconds)
        try:
            async with lock, httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(f"{s.ollama_base_url.rstrip('/')}/api/chat", json=payload)
                response.raise_for_status()
                data = response.json()
            content = data.get("message", {}).get("content", "").strip()
            if not content:
                raise OllamaError("Ollama returned an empty response.")
            return {"content": content, "model": data.get("model", selected), "used_fallback": False, "truncated": data.get("done_reason")=="length"}
        except (httpx.HTTPError, ValueError, OllamaError) as primary_error:
            if model or selected == s.ollama_secondary_model:
                raise OllamaError(f"Ollama model '{selected}' failed: {primary_error}") from primary_error
            fallback = s.ollama_secondary_model
            try:
                async with lock, httpx.AsyncClient(timeout=timeout) as client:
                    response = await client.post(f"{s.ollama_base_url.rstrip('/')}/api/chat", json={**payload, "model": fallback})
                    response.raise_for_status()
                    data = response.json()
                content = data.get("message", {}).get("content", "").strip()
                if not content:
                    raise OllamaError("Fallback model returned an empty response.")
                return {"content": content, "model": data.get("model", fallback), "used_fallback": True, "truncated": data.get("done_reason")=="length"}
            except (httpx.HTTPError, ValueError, OllamaError) as fallback_error:
                raise OllamaError(f"Primary and fallback Ollama models failed. Primary: {primary_error}; fallback: {fallback_error}") from fallback_error

    async def embed(self, texts: list[str]) -> list[list[float]]:
        s = self.settings
        timeout = httpx.Timeout(s.ollama_timeout_seconds, connect=s.ollama_connect_timeout_seconds)
        vectors=[]
        async with lock, httpx.AsyncClient(timeout=timeout) as client:
            for item in texts:
                base=s.ollama_base_url.rstrip('/')
                try:
                    response=await client.post(f"{base}/api/embed",json={"model":s.ollama_embedding_model,"input":item})
                    response.raise_for_status()
                    embeddings=response.json().get("embeddings") or []
                    vector=embeddings[0] if embeddings else None
                except httpx.HTTPError:
                    # Compatibility with older Ollama releases (including 0.40.x).
                    response=await client.post(f"{base}/api/embeddings",json={"model":s.ollama_embedding_model,"prompt":item})
                    response.raise_for_status()
                    vector=response.json().get("embedding")
                if not vector:
                    raise OllamaError("Embedding model returned no vector. Pull the configured embedding model.")
                vectors.append(vector)
        return vectors
