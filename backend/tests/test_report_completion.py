"""Offline regression tests for explicit deliverables and typed forecast improvements."""
import asyncio
import json
import unittest
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from backend.app.reliability.deliverables import requested_deliverables, missing_deliverables
from backend.app.reliability.finance import format_calculation
from backend.app.reliability.unified_synthesis import synthesize, parse_sections, local_issues
from backend.app.reliability.unit_economics import calculate_unit_economics
from backend.tests.test_synthesis_hotfix import ProviderError

QUESTION = """I own an organic grocery startup in Hyderabad.
- Available capital: ₹50 lakh
- Average order value: ₹650
- Gross margin: 28%
- Monthly orders: 2,000
- Delivery cost: ₹55 per order
- Monthly fixed expenses: ₹3 lakh
- Customer acquisition cost: ₹300
- New customers represent 20% of monthly orders
- Expected monthly order growth: 10%

Prepare a comprehensive business analysis covering:

1. Current Indian organic grocery market trends with credible sources.
2. Porter's Five Forces and competitive analysis.
3. Unit economics, profitability and break-even analysis.
4. Twelve-month financial projections.
5. Impact of a 10% decrease in demand.
6. Customer acquisition and retention strategy.
7. Major business risks and mitigation strategies.
8. A practical 90-day execution roadmap with measurable KPIs.

Provide detailed reasoning, financial tables, evidence-based recommendations and clear assumptions."""

def response(sections):
    return {"content": json.dumps({"sections":sections})},False

def section(title, text, *ids):
    return {"title":title,"markdown":text,"deliverable_ids":list(ids)}

def initial():
    return response([
        section("Market trends","Demand varies [E01].","D01"),
        section("Five forces","Assess competition [E02].","D02"),
    ])

def continuation():
    return response([
        section("Customer retention","Pilot repeat orders [E02].","D06"),
        section("Risk management","Set weekly stock checks [E02].","D07"),
        section("90-day roadmap","Start small and track repeat orders [E02].","D08"),
    ])

def run(mock, question=QUESTION):
    calc=calculate_unit_economics(question)
    state={"question":question,"complexity":"complex","decision":{"agents":["market","strategy","finance"]},
           "findings":[{"agent":"market","items":[{"text":"Demand varies.","url":"https://example.org/market"}]},
                       {"agent":"strategy","items":[{"text":"Pilot repeat orders and check inventory.","source":"guide.pdf"}]},
                       {"agent":"finance","items":[{"calculation":calc}]}]}
    settings=SimpleNamespace(llm_provider="groq",cloud_response_max_tokens=5000,
                             cloud_evidence_char_budget=18000,evidence_char_budget=6400)
    with patch("backend.app.reliability.generation.selected_context",return_value=""):
        return asyncio.run(synthesize(state,settings,mock,lambda _:[]))

class ReportCompletionTests(unittest.TestCase):
    def test_exact_query_forecast(self):
        calc=calculate_unit_economics(QUESTION)
        rows=calc["forecast"]
        self.assertEqual(len(rows),12)
        self.assertEqual(calc["missing"],[])
        got={r["tool"]:Decimal(r["value"]) for r in calc["results"]}
        self.assertEqual(got["forecast_revenue"],Decimal("27798550"))
        self.assertEqual(got["forecast_operating_result"],Decimal("-734611"))
        self.assertEqual(got["scenario_profit"],Decimal("-179400"))
        self.assertEqual(sum(Decimal(r["revenue"]) for r in rows),got["forecast_revenue"])
        self.assertEqual(sum(Decimal(r["operating_result"]) for r in rows),got["forecast_operating_result"])
        self.assertEqual(rows[0]["orders"],2000)
        self.assertEqual(rows[-1]["orders"],5706)
        self.assertIn("| 12 | 5,706 |",format_calculation(calc))

    def test_horizon_variants_and_ambiguity(self):
        for wording in ["12-month financial projections","forecast for 12 months","twelve-month forecast"]:
            calc=calculate_unit_economics(QUESTION.replace("Twelve-month financial projections",wording))
            self.assertEqual(len(calc["forecast"]),12,wording)
        for wording in ["112-month financial projections","12-month forecast and 6-month projection"]:
            calc=calculate_unit_economics(QUESTION.replace("Twelve-month financial projections",wording))
            self.assertFalse(calc["forecast"])
            self.assertTrue(calc["missing"])

    def test_deliverable_tracking_excludes_completed_calculations(self):
        tasks=requested_deliverables(QUESTION)
        self.assertEqual(len(tasks),8)
        missing=missing_deliverables(tasks,parse_sections(initial()[0]["content"]),calculate_unit_economics(QUESTION))
        self.assertEqual([i["id"] for i in missing],["D06","D07","D08"])
        self.assertEqual(requested_deliverables("1. Apples\n2. Oranges\n3. Mangoes"),[])

    def test_targeted_continuation_then_one_review(self):
        mock=AsyncMock(side_effect=[initial(),continuation(),({"content":'{"issues":[],"missing":[]}'},False)])
        result=run(mock)
        self.assertEqual(result["quality_status"],"checks_passed")
        self.assertIn("90-day roadmap",result["final_answer"])
        self.assertIn("27,798,550",result["final_answer"])
        self.assertEqual([c.kwargs["purpose"] for c in mock.await_args_list],
                         ["unified_synthesis","unified_coverage","unified_review"])
        prompt=mock.await_args_list[1].args[0]
        self.assertNotIn("Demand varies [E01].",prompt)
        self.assertIn("D08",prompt)

    def test_quota_in_continuation_stops_more_calls(self):
        mock=AsyncMock(side_effect=[initial(),ProviderError(429)])
        result=run(mock)
        self.assertEqual(mock.await_count,2)
        self.assertEqual(result["quality_status"],"partial")
        self.assertIn("Market trends",result["final_answer"])
        self.assertIn("Requested deliverables not confirmed",result["final_answer"])
        self.assertIn("27,798,550",result["final_answer"])

    def test_grouped_unknown_citation_is_rejected(self):
        sections=parse_sections(response([section("Market","Claim [E01, E99].")])[0]["content"])
        self.assertIn("S01",local_issues(sections,[{"id":"E01","source":"guide.pdf","agent":"strategy"}]))
        self.assertIn("[E01][E99]",sections[0]["text"])

    def test_review_quota_preserves_completed_sections(self):
        mock=AsyncMock(side_effect=[initial(),continuation(),ProviderError(429)])
        result=run(mock)
        self.assertEqual(mock.await_count,3)
        self.assertEqual(result["quality_status"],"partial")
        self.assertIn("90-day roadmap",result["final_answer"])
        self.assertIn("Semantic verification unavailable",result["final_answer"])

if __name__=="__main__":
    unittest.main()
