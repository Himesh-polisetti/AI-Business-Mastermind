"""Explicit live smoke test (two billable/quota-counted inference requests).
Run from the repository root: python -m backend.tests.live_cloudflare_smoke
Never prints credentials or raw HTTP responses.
"""
import asyncio
import json
import sys

from backend.app.core.config import get_settings
from backend.app.services.llm import OllamaService, LLMProviderError, close_ollama_client


async def main():
    settings = get_settings()
    if settings.llm_provider != "cloudflare":
        raise SystemExit("Set LLM_PROVIDER=cloudflare before running this test.")
    if not settings.cloudflare_api_token.get_secret_value() or not settings.cloudflare_account_id:
        raise SystemExit("Cloudflare account ID/token are missing.")
    service = OllamaService()
    print("Provider:", settings.llm_provider)
    print("Model:", settings.cloudflare_model)
    try:
        health = await service.health()
        print("Catalog reachable:", health.get("reachable"))
        print("Model listed:", health.get("model_available"))
        # Catalog listing may be blocked by token permissions; inference is the real test.
        schema = {"type": "object", "properties": {"route": {"type": "string",
                  "enum": ["direct", "agent"]}}, "required": ["route"]}
        result = await service.generate(
            [{"role": "user", "content": "Classify a greeting as direct or agent. Return JSON."}],
            schema=schema, num_predict=1024, purpose="router",
        )
        if result.get("truncated") or json.loads(result["content"]) != {"route": "direct"}:
            raise ValueError("Structured routing response did not match the smoke test.")
        print("Structured routing: PASS")
        chunks = []
        async def collect(token):
            chunks.append(token)
        result = await service.generate_stream(
            [{"role": "user", "content": "Explain gross profit in one sentence."}],
            on_token=collect, num_predict=1024, purpose="direct_chat",
        )
        if not chunks or not result["content"] or result.get("truncated") or result["used_fallback"]:
            raise ValueError("Streaming response missing, truncated, or used fallback.")
        print("Streaming: PASS")
        print("Answer:", result["content"])
        print("Workers AI smoke test passed.")
    except (LLMProviderError, ValueError) as exc:
        print("Workers AI smoke test failed:", type(exc).__name__,
              "HTTP status:", getattr(exc, "status_code", None), file=sys.stderr)
        return 1
    finally:
        await close_ollama_client()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
