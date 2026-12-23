import asyncio
import unittest
from unittest.mock import AsyncMock, patch
from backend.app.agents import nodes
from backend.app.core.config import Settings
from backend.tests.test_financial_diagnosis import DIAGNOSIS, BAD


class FinancialDiagnosisIntegrationTests(unittest.TestCase):
    def test_qualitative_finance_worker_avoids_calculation(self):
        with patch.object(nodes,"get_settings",return_value=Settings(unified_synthesis_enabled=True)), \
             patch.object(nodes,"ask",new_callable=AsyncMock) as ask:
            result=asyncio.run(nodes.worker({"id":"t1","agent":"finance","task":DIAGNOSIS},{"question":DIAGNOSIS},[]))
            self.assertTrue(result["items"])
            self.assertEqual(result["items"][0]["source_type"],"finance_diagnostic")
            self.assertNotIn("calculation",result["items"][0])
            ask.assert_not_awaited()

    def test_open_ended_accounting_draft_corrected_without_extra_call(self):
        with patch.object(nodes,"get_settings",return_value=Settings(unified_synthesis_enabled=True)), \
             patch.object(nodes,"ask",new_callable=AsyncMock) as ask:
            ask.return_value=({"content":BAD},False)
            result=asyncio.run(nodes.quick_answer({"question":"Why can a profitable business struggle to pay suppliers?",
                        "route":"direct","stream_tokens":True,"routing_method":"llm"}))
            self.assertIn("reduces net income", result["final_answer"])
            self.assertNotIn("boosts net income",result["final_answer"])
            self.assertFalse(ask.call_args.kwargs["stream_tokens"])
            ask.assert_awaited_once()

    def test_no_correction_on_source_required_text(self):
        with patch.object(nodes,"get_settings",return_value=Settings(unified_synthesis_enabled=True)), \
             patch.object(nodes,"ask",new_callable=AsyncMock) as ask:
            ask.return_value=({"content":BAD},False)
            result=asyncio.run(nodes.quick_answer({"question":"Explain depreciation from the supplied document",
                        "route":"direct","source_policy":{"required":["document"],"strict":True}}))
            self.assertEqual(result["final_answer"],BAD)
