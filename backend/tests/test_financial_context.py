"""Network-free same-chat calculation follow-up regressions."""

import asyncio
import unittest
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

from backend.app.reliability.financial_context import (
    recover_financial_calculation,
)

from backend.app.reliability.unified_synthesis import synthesize

from backend.tests.test_report_completion import QUESTION


class FinancialContextTests(unittest.TestCase):

    def test_exact_followup_after_greeting_and_strategy(self):
        result = recover_financial_calculation(
            "perform the calculations",
            [
                QUESTION,
                "can you explain stratagies deeply",
                "hello",
            ],
        )

        self.assertIsNotNone(result)

        values = {
            r["tool"]: Decimal(r["value"])
            for r in result["results"]
        }

        self.assertEqual(
            values["break_even"],
            4478,
        )

        self.assertEqual(
            values["forecast_revenue"],
            27798550,
        )

        self.assertEqual(
            len(result["forecast"]),
            12,
        )

    def test_reference_after_pending_math(self):
        result = recover_financial_calculation(
            "based on the above context",
            [
                QUESTION,
                "hello",
                "perform the calculations",
            ],
        )

        self.assertIsNotNone(result)

    def test_reference_alone_not_math(self):
        self.assertIsNone(
            recover_financial_calculation(
                "based on the above context",
                [
                    QUESTION,
                    "hello",
                ],
            )
        )

    def test_no_cross_topic_or_overwrite(self):
        for intervening in (
            "I now run a clothing store.",
            "Change gross margin to 35%.",
            "My new business has revenue of ₹20,000.",
        ):
            self.assertIsNone(
                recover_financial_calculation(
                    "perform the calculations",
                    [
                        QUESTION,
                        intervening,
                    ],
                )
            )

    def test_no_guess_for_new_request(self):
        for q in (
            "hello",
            "Explain working capital",
            "perform the calculations with 15% growth",
            "calculate the above for a different startup",
        ):
            self.assertIsNone(
                recover_financial_calculation(
                    q,
                    [QUESTION],
                )
            )

        self.assertIsNone(
            recover_financial_calculation(
                "perform the calculations",
                [],
            )
        )

    def test_no_model_used_for_recovered_calculation(self):
        calc = recover_financial_calculation(
            "perform the calculations",
            [QUESTION],
        )

        state = {
            "question": "perform the calculations",
            "complexity": "moderate",
            "decision": {
                "agents": ["finance"],
            },
            "context_calculation": calc,
            "findings": [
                {
                    "agent": "finance",
                    "items": [
                        {
                            "calculation": calc,
                        }
                    ],
                }
            ],
        }

        settings = SimpleNamespace(
            llm_provider="groq",
            cloud_response_max_tokens=5000,
            cloud_evidence_char_budget=18000,
            evidence_char_budget=6400,
        )

        mock = AsyncMock()

        result = asyncio.run(
            synthesize(
                state,
                settings,
                mock,
                lambda _: [],
            )
        )

        self.assertEqual(mock.await_count, 0)

        self.assertEqual(
            result["quality_status"],
            "calculation_only",
        )

        self.assertIn(
            "4,478",
            result["final_answer"],
        )

        self.assertIn(
            "earlier in this conversation",
            result["final_answer"],
        )


def test_graph_finance_followup_no_provider_calls(monkeypatch):
    """
    Full graph integration test.

    Verifies that a recognized financial follow-up uses
    confirmed conversation inputs without calling Groq
    or Ollama.
    """

    from backend.app.agents import router
    from backend.app.agents import nodes
    from backend.app.agents.graph import business_graph
    from backend.app.core.config import Settings

    settings = Settings(
        _env_file=None,
        llm_provider="groq",
        unified_synthesis_enabled=True,
    )

    monkeypatch.setattr(
        router,
        "get_settings",
        lambda: settings,
    )

    monkeypatch.setattr(
        nodes,
        "get_settings",
        lambda: settings,
    )

    generate = AsyncMock(
        side_effect=AssertionError(
            "Provider must not be called"
        )
    )

    monkeypatch.setattr(
        router.OllamaService,
        "generate",
        generate,
    )

    result = asyncio.run(
        business_graph.ainvoke(
            {
                "question": "based on the above context",
                "source_mode": "auto",
                "user_turns": [
                    QUESTION,
                    "hello",
                    "perform the calculations",
                ],
                "context": "",
            }
        )
    )

    assert (
        result["routing_method"]
        == "deterministic_finance_context"
    )

    assert (
        result["quality_status"]
        == "calculation_only"
    )

    assert "4,478" in result["final_answer"]

    assert generate.await_count == 0


if __name__ == "__main__":
    unittest.main()