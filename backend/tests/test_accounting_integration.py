"""Graph-level contract: on the user's installed backend, with no live APIs."""
import asyncio
import unittest
from unittest.mock import AsyncMock, patch
from backend.app.agents import nodes, router
from backend.app.agents.graph import business_graph
from backend.app.core.config import Settings
from backend.tests.test_accounting_examples import PROFIT, CASH


class AccountingIntegrationTests(unittest.TestCase):
    def test_zero_provider_calls_for_exact_teaching_intents(self):
        with patch.object(router,"get_settings",return_value=Settings(unified_synthesis_enabled=True)), \
             patch.object(nodes,"get_settings",return_value=Settings(unified_synthesis_enabled=True)), \
             patch.object(router.OllamaService,"generate",new_callable=AsyncMock) as generate, \
             patch.object(nodes,"ask",new_callable=AsyncMock) as ask:
            for question in (PROFIT,CASH):
                result=asyncio.run(business_graph.ainvoke({"question":question,"source_mode":"auto"}))
                self.assertEqual(result["routing_method"],"deterministic_accounting_example")
                self.assertEqual(result["quality_status"],"checks_passed")
                self.assertEqual(result["review_status"],"deterministic")
                self.assertFalse(result["verified"])
                self.assertIn("Hypothetical",result["final_answer"])
            generate.assert_not_awaited()
            ask.assert_not_awaited()

    def test_source_mode_not_bypassed(self):
        with patch.object(router,"get_settings",return_value=Settings(unified_synthesis_enabled=True)), \
             patch.object(router.OllamaService,"generate",new_callable=AsyncMock) as generate:
            generate.return_value={"content":'{"route":"agent","agents":["strategy"],"intent":"knowledge"}'}
            result=asyncio.run(router.route({"question":CASH,"source_mode":"knowledge"}))
            self.assertNotEqual(result["routing_method"],"deterministic_accounting_example")
            self.assertIn("strategy",result["decision"]["agents"])
            generate.assert_awaited()

    def test_open_ended_accounts_still_use_model_and_review(self):
        state={"question":"Why can a profitable company face bankruptcy?","route":"direct",
               "routing_method":"llm","complexity":"simple"}
        with patch.object(nodes,"get_settings",return_value=Settings(unified_synthesis_enabled=True)), \
             patch.object(nodes,"ask",new_callable=AsyncMock) as ask:
            ask.side_effect=[({"content":"A company can have a profit but lack liquidity."},False),
                             ({"content":'{"passes":true,"feedback":""}'},False)]
            answer=asyncio.run(nodes.quick_answer(state))
            result=asyncio.run(nodes.relevance_check({**state,**answer}))
            self.assertEqual(result["review_status"],"passed")
            self.assertEqual([x.kwargs["purpose"] for x in ask.await_args_list],["direct_chat","relevance_check"])
            self.assertIn("Net profit is not cash",ask.await_args_list[0].args[0])
            self.assertIn("material violations",ask.await_args_list[1].args[0])

    def test_unavailable_accounting_review_is_partial_not_rejected(self):
        with patch.object(nodes,"ask",new_callable=AsyncMock,side_effect=RuntimeError("offline")):
            result=asyncio.run(nodes.relevance_check({"question":"Explain profit and cash flow",
                "route":"direct","final_answer":"They can differ."}))
            self.assertEqual(result["quality_status"],"partial")
            self.assertFalse(result["verified"])
            self.assertNotIn("final_answer",result)

    def test_corrupted_template_does_not_skip_review(self):
        with patch.object(nodes,"ask",new_callable=AsyncMock) as ask:
            ask.return_value=({"content":'{"passes":false,"feedback":"Wrong accounting values."}'},False)
            result=asyncio.run(nodes.relevance_check({"question":CASH,"route":"direct",
                "routing_method":"deterministic_accounting_example","final_answer":"Cash and profit are always equal."}))
            self.assertEqual(result["review_status"],"revise")
            ask.assert_awaited_once()
