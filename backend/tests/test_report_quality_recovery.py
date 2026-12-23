"""Offline regressions for the observed local report reasoning and completion failures."""
import json
import time
import unittest
from unittest.mock import AsyncMock

from backend.app.reliability.report_integrity import interpretation_issues
from backend.app.reliability.unit_economics import calculate_unit_economics
from backend.tests.test_local_report_budget import (
    GROCERY, MARKET, FORCES, RETENTION, RISK, REVIEW, ROADMAP,
    response, run, state, section, settings, fits_local,
)


def markdown(text):
    return {"content":text,"truncated":False},False


ROADMAP_TEXT=(
    "Days 1–30: measure delivery cost per fulfilled order; aim for ≤₹50. "
    "Days 31–60: pilot subscriptions; measure repeat purchases by cohort weekly. "
    "Days 61–90: target contribution above the current ₹67 per order; pause expansion if it declines."
)


class ReportQualityRecoveryTests(unittest.TestCase):

    def test_actual_reasoning_errors_and_market_attribution(self):
        calc=calculate_unit_economics(GROCERY)
        for raw in (
            "New customers equal 20% of completed orders (churn rate ~80%).",
            "The contribution of ₹67/order after blended CAC; reducing this is critical for profitability.",
            "India microgreens market reached USD 87.67 million in 2026.",
        ):
            with self.subTest(raw=raw):
                self.assertTrue(interpretation_issues(raw,GROCERY,calc))

    def test_legitimate_assumptions_and_measures_not_rejected(self):
        calc=calculate_unit_economics(GROCERY)
        for raw in (
            "New customers equal 20% of orders, which does not imply a churn rate of 80%.",
            "If 10% of customers churn in a hypothetical scenario, investigate retention.",
            "Reduce CAC to improve contribution margin and profitability.",
            "Reducing delivery costs increases contribution per order.",
            "A proposed target of 60% repeat purchase is not a measured retention rate.",
            "If market size reached USD 87 million (hypothetical), validate this before relying on it.",
            "The microgreens market reached USD 87.67 million in 2026 [E01].",
        ):
            with self.subTest(raw=raw):
                self.assertEqual(interpretation_issues(raw,GROCERY,calc),[])
        self.assertFalse(interpretation_issues(
            "New customers equal 20% of orders; churn rate is 12%.",
            GROCERY+" Our churn rate was 12%.",calc))

    def test_single_section_markdown_and_larger_budget(self):
        mock=AsyncMock(side_effect=[response(MARKET,FORCES),response(RETENTION,RISK),
                                    markdown(ROADMAP_TEXT),REVIEW])
        result=run(mock)
        self.assertEqual(result["quality_status"],"checks_passed",result["quality_errors"])
        self.assertIn("Days 61–90",result["final_answer"])
        self.assertIn("4,478",result["final_answer"])
        self.assertIsNone(mock.await_args_list[2].kwargs["schema"])
        self.assertGreater(mock.await_args_list[2].kwargs["limit"],1024)

    def test_material_errors_repaired_only_for_affected_sections(self):
        bad_market=section("D01","Market trends","The market reached USD 87.67 million in 2026.")
        bad_retention=section("D06","Retention","New customers equal 20% of completed orders (churn rate ~80%).")
        mock=AsyncMock(side_effect=[response(bad_market,FORCES),response(bad_retention,RISK),
                                    markdown(ROADMAP_TEXT),response(MARKET),response(RETENTION),REVIEW])
        result=run(mock)
        self.assertNotIn("87.67 million",result["final_answer"])
        self.assertNotIn("churn rate ~80%",result["final_answer"])
        self.assertIn("Five forces",result["final_answer"])
        self.assertIn("Customer retention",result["final_answer"])
        self.assertIn("4,478",result["final_answer"])
        self.assertEqual(result["quality_status"],"checks_passed",result["quality_errors"])
        self.assertIn("Material correction to address",mock.await_args_list[3].args[0])
        self.assertIn("Material correction to address",mock.await_args_list[4].args[0])

    def test_scoped_review_when_integrated_report_does_not_fit(self):
        def long_section(item):
            return {**item,"markdown":item["markdown"]+" "+("Propose a bounded trial and measure the result before expanding. "*28)}
        mock=AsyncMock(side_effect=[response(long_section(MARKET),long_section(FORCES)),
                                    response(long_section(RETENTION),long_section(RISK)),
                                    markdown(ROADMAP_TEXT),*([REVIEW]*5)])
        result=run(mock)
        calls=[c for c in mock.await_args_list if c.kwargs["purpose"]=="unified_review"]
        self.assertEqual(len(calls),5)
        self.assertTrue(all("Review ONLY the requested_section" in c.args[0] for c in calls))
        self.assertTrue(all(fits_local(c.args[0],c.kwargs["limit"],settings()) for c in calls))
        self.assertEqual(result["quality_status"],"checks_passed",result["quality_errors"])

    def test_semantic_repair_preserves_other_sections(self):
        flagged=({"content":json.dumps({"issues":[{"id":"S03","reason":"Clarify retention measurement."}],"missing":[]})},False)
        mock=AsyncMock(side_effect=[response(MARKET,FORCES),response(RETENTION,RISK),
                                    markdown(ROADMAP_TEXT),flagged,
                                    markdown("Measure the 30-day repeat-customer rate using actual customer IDs and order dates."),
                                    REVIEW])
        result=run(mock)
        self.assertIn("actual customer IDs",result["final_answer"])
        self.assertIn("Five forces",result["final_answer"])
        self.assertIn("Days 61–90",result["final_answer"])
        self.assertEqual(result["corrections"],1)
        self.assertEqual(result["quality_status"],"checks_passed",result["quality_errors"])

    def test_expired_deadline_preserves_finance(self):
        s=state()
        s["request_deadline"]=time.monotonic()-1
        mock=AsyncMock()
        result=run(mock,s=s)
        self.assertEqual(mock.await_count,0)
        self.assertIn("4,478",result["final_answer"])
        self.assertEqual(result["quality_status"],"partial")

    def test_truncated_markdown_retry_uses_distinct_prompt(self):
        mock=AsyncMock(side_effect=[response(MARKET,FORCES),response(RETENTION,RISK),
                                    ({"content":"A roadmap that is not complete","truncated":True},False),
                                    markdown(ROADMAP_TEXT),REVIEW])
        result=run(mock)
        self.assertIn("Days 61–90",result["final_answer"])
        self.assertNotIn("A roadmap that is not complete",result["final_answer"])
        self.assertNotEqual(mock.await_args_list[2].args[0],mock.await_args_list[3].args[0])
        self.assertEqual(result["quality_status"],"checks_passed",result["quality_errors"])


if __name__=="__main__":
    unittest.main()
