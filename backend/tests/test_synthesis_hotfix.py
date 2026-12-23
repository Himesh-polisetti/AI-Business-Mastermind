"""Network-free regression tests for the cloud synthesis hotfix."""
import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from backend.app.reliability.unified_synthesis import synthesize, parse_sections, compact_workspace
from backend.app.reliability.unit_economics import calculate_unit_economics


class ProviderError(RuntimeError):
    def __init__(self, status):
        self.status_code = status


Q = ("Average order value ₹650, gross margin 28%, delivery cost ₹55 per order, "
     "monthly fixed expenses ₹3 lakh, 2,000 monthly orders, CAC ₹300 per new customer, "
     "new customers acquired equal 20% of monthly orders. Calculate profitability and break-even.")

def reply(raw):
    return {"content": raw}, False

def answer():
    return reply(json.dumps({"sections": [{"title": "Market", "markdown": "Demand varies [E01]. Test repeat orders before scaling [E02]."}]}))

def review():
    return reply('{"issues":[],"missing":[]}')

def state():
    return {"question": Q + " Give an in-depth action plan.", "complexity": "complex",
            "decision": {"agents": ["market", "strategy", "finance"]},
            "findings": [
                {"agent": "market", "items": [{"text": ("Demand varies. "*100)+str(i), "url": f"https://example.org/{i}"} for i in range(6)]},
                {"agent": "strategy", "items": [{"text": "Test repeat orders. "*50, "source": "guide.pdf"}]},
                {"agent": "finance", "items": [{"calculation": calculate_unit_economics(Q)}]}]}

def run(mock):
    settings = SimpleNamespace(llm_provider="groq", cloud_response_max_tokens=5000,
                               cloud_evidence_char_budget=18000, evidence_char_budget=6400)
    with patch("backend.app.reliability.generation.selected_context", return_value=""):
        return asyncio.run(synthesize(state(), settings, mock, lambda findings: []))


class SynthesisHotfixTests(unittest.TestCase):
    def test_json_aliases(self):
        self.assertEqual(parse_sections('{"sections":[{"heading":"Market","content":"Evidence."}]}')[0]["text"], "Evidence.")
        self.assertEqual(parse_sections('{"answer":"A useful answer."}')[0]["text"], "A useful answer.")
        self.assertEqual(parse_sections('```json\n{"sections":[{"title":"T","markdown":"Body"}]}\n```')[0]["text"], "Body")

    def test_compact_retry_413(self):
        mock = AsyncMock(side_effect=[ProviderError(413), answer(), review()])
        r = run(mock)
        self.assertEqual(r["quality_status"], "checks_passed")
        self.assertIn("4,478", r["final_answer"])
        calls = mock.await_args_list
        self.assertEqual(len(calls), 3)
        self.assertLess(len(calls[1].args[0]), len(calls[0].args[0]))
        self.assertLess(calls[1].kwargs["limit"], calls[0].kwargs["limit"])
        self.assertNotIn('"inputs"', calls[0].args[0])

    def test_malformed_envelope_fallback(self):
        mock = AsyncMock(side_effect=[reply('{"unexpected":42}'), reply("## Market\nDemand varies [E01]."), review()])
        r = run(mock)
        self.assertIn("Demand varies [E01]", r["final_answer"])
        self.assertEqual(r["quality_status"], "checks_passed")
        self.assertIsNone(mock.await_args_list[1].kwargs["schema"])

    def test_429_no_retry(self):
        mock = AsyncMock(side_effect=ProviderError(429))
        r = run(mock)
        self.assertEqual(mock.await_count, 1)
        self.assertIn("quota or rate limit", r["final_answer"])
        self.assertIn("4,478", r["final_answer"])

    def test_review_quota_keeps_draft_with_warning(self):
        mock = AsyncMock(side_effect=[answer(), ProviderError(429)])
        r = run(mock)
        self.assertIn("Demand varies [E01]", r["final_answer"])
        self.assertEqual(r["quality_status"], "partial")
        self.assertIn("Semantic verification unavailable", r["final_answer"])
        self.assertEqual(mock.await_count, 2)
