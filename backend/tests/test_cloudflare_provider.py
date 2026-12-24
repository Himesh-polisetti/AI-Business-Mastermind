"""Offline Workers AI adapter tests. No credentials, network, or live quota."""
import json
import unittest
from unittest.mock import patch

import httpx
from backend.app.core.config import Settings
from backend.app.reliability.budget import bind_budget, budget_snapshot, reset_budget
from backend.app.reliability.response_intent import response_intent
from backend.app.services import llm

MODEL = "@cf/openai/gpt-oss-20b"
MESSAGES = [{"role": "user", "content": "Explain gross profit."}]
ACCOUNT = "a" * 32
BASE = f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT}/ai"


class WorkersAITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.settings = Settings(_env_file=None, llm_provider="cloudflare",
                                 cloudflare_account_id=ACCOUNT,
                                 cloudflare_api_token="test-token",
                                 cloudflare_model=MODEL,
                                 groq_api_key="unused-groq-token")
        self.service = llm.OllamaService()
        self.service.settings = self.settings
        self.requests = []
        self.budget = bind_budget(self.settings)

    def tearDown(self):
        reset_budget(self.budget)

    def client(self, handler):
        def handle(request):
            self.requests.append(request)
            return handler(request)
        client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        self.addAsyncCleanup(client.aclose)
        p = patch.object(llm, "_get_client", return_value=client)
        p.start()
        self.addCleanup(p.stop)
        return client

    @staticmethod
    def answer(content="Gross profit is revenue minus COGS.", finish="stop"):
        return httpx.Response(200, json={"model": MODEL, "choices": [
            {"message": {"content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 12}})

    async def test_generation_only_cloudflare_even_with_local_model_override(self):
        self.client(lambda r: self.answer())
        result = await self.service.generate(MESSAGES, model="local-model",
                                             num_predict=1024)
        req = self.requests[0]
        payload = json.loads(req.content)
        self.assertEqual(str(req.url), BASE + "/v1/chat/completions")
        self.assertEqual(req.headers["authorization"], "Bearer test-token")
        self.assertEqual(payload["model"], MODEL)
        self.assertEqual(payload["max_tokens"], 1024)
        self.assertNotIn("max_completion_tokens", payload)
        self.assertNotIn("reasoning_effort", payload)
        self.assertFalse(result["used_fallback"])
        self.assertEqual(result["timing"]["eval_tokens"], 12)
        self.assertEqual(budget_snapshot()["llm"], 1)

    async def test_structured_output_preserves_router_schema_instruction(self):
        self.client(lambda r: self.answer('{"route":"direct"}'))
        schema = {"type": "object", "properties": {"route": {"type": "string"}},
                  "required": ["route"]}
        result = await self.service.generate(MESSAGES, schema=schema, purpose="router")
        payload = json.loads(self.requests[0].content)
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertIn('"required":["route"]', payload["messages"][0]["content"])
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(json.loads(result["content"]), {"route": "direct"})
        self.assertEqual(MESSAGES, [{"role": "user", "content": "Explain gross profit."}])

    async def test_json_mode_and_length(self):
        self.client(lambda r: self.answer('{"sections":[]}', "length"))
        result = await self.service.generate(MESSAGES, schema="json")
        self.assertTrue(result["truncated"])
        self.assertEqual(json.loads(self.requests[0].content)["response_format"]["type"],
                         "json_object")

    async def test_stream_only_emits_answer_content(self):
        chunks = [
            {"choices": [{"delta": {"reasoning_content": "hidden"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "Gross "}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "profit"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 8, "completion_tokens": 2}},
        ]
        content = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
        self.client(lambda r: httpx.Response(200, text=content,
                                            headers={"content-type": "text/event-stream"}))
        received = []
        async def emit(token):
            received.append(token)
        result = await self.service.generate_stream(MESSAGES, on_token=emit)
        self.assertEqual(received, ["Gross ", "profit"])
        self.assertEqual(result["content"], "Gross profit")
        self.assertFalse(result["used_fallback"])
        self.assertEqual(budget_snapshot()["llm"], 1)

    async def test_interrupted_stream_not_replayed(self):
        self.client(lambda r: httpx.Response(200, text='data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'))
        with self.assertRaises(llm.CloudflareError):
            await self.service.generate_stream(MESSAGES)
        self.assertEqual(len(self.requests), 1)

    async def test_rate_limit_and_auth_and_outage_no_retry(self):
        for status in (429, 401, 403, 410, 503):
            with self.subTest(status=status):
                self.client(lambda r: httpx.Response(status, json={"error": "test-token"}))
                before = len(self.requests)
                with self.assertRaises(llm.CloudflareError) as caught:
                    await self.service.generate(MESSAGES)
                self.assertEqual(caught.exception.status_code, status)
                self.assertNotIn("test-token", str(caught.exception))
                self.assertEqual(len(self.requests), before+1)

    async def test_invalid_response_is_provider_error(self):
        self.client(lambda r: httpx.Response(200, json={"choices": []}))
        with self.assertRaises(llm.CloudflareError):
            await self.service.generate(MESSAGES)
        self.assertEqual(len(self.requests), 1)

    async def test_missing_token_no_request(self):
        self.service.settings = self.settings.model_copy(update={"cloudflare_api_token": type(self.settings.cloudflare_api_token)("")})
        self.client(lambda r: self.fail("Must not contact any provider"))
        with self.assertRaises(llm.CloudflareError):
            await self.service.generate(MESSAGES)
        self.assertFalse(self.requests)

    async def test_vision_rejected_without_other_provider(self):
        self.client(lambda r: self.fail("Must not contact any provider"))
        with self.assertRaises(llm.CloudflareError):
            await self.service.generate([{"role": "user", "content": "image", "images": ["image"]}])
        self.assertFalse(self.requests)

    async def test_catalog_health_does_not_generate(self):
        self.client(lambda r: httpx.Response(200, json={"success": True,
                                                          "result": [{"name": MODEL}]}))
        result = await self.service.health()
        self.assertTrue(result["reachable"])
        self.assertTrue(result["model_available"])
        self.assertEqual(result["provider"], "cloudflare")
        self.assertEqual(self.requests[0].method, "GET")
        self.assertEqual(self.requests[0].url.path, httpx.URL(BASE+"/models/search").path)
        self.assertEqual(budget_snapshot(), {})

    def test_cloud_budget_and_actual_model(self):
        self.assertEqual(self.settings.effective_router_model, MODEL)
        self.assertEqual(self.settings.effective_direct_model, MODEL)
        state = {"question": "Explain comprehensively", "complexity": "complex"}
        local = Settings(_env_file=None, llm_provider="ollama")
        self.assertGreater(response_intent(state, self.settings).tokens,
                           response_intent(state, local).tokens)

    async def test_groq_still_selected_explicitly(self):
        self.service.settings = self.settings.model_copy(update={"llm_provider": "groq"})
        self.client(lambda r: self.answer("OK"))
        await self.service.generate(MESSAGES)
        request = self.requests[0]
        payload = json.loads(request.content)
        self.assertEqual(request.url.host, "api.groq.com")
        self.assertEqual(request.headers["authorization"], "Bearer unused-groq-token")
        self.assertIn("max_completion_tokens", payload)
        self.assertNotIn("max_tokens", payload)

    async def test_ollama_still_selected_explicitly(self):
        self.service.settings = self.settings.model_copy(update={"llm_provider": "ollama"})
        self.client(lambda r: httpx.Response(200, json={"message": {"content": "OK"}, "done_reason": "stop"}))
        await self.service.generate(MESSAGES)
        request = self.requests[0]
        self.assertEqual(request.url.host, "127.0.0.1")
        self.assertEqual(request.url.path, "/api/chat")
        self.assertNotIn("authorization", request.headers)


if __name__ == "__main__":
    unittest.main()
