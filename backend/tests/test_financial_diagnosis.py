"""Regression checks for qualitative diagnosis and material accounting direction errors."""
import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock
from backend.app.reliability.accounting_examples import accounting_guidance, correct_clear_accounting_errors
from backend.app.reliability.financial_intent import qualitative_finance_only
from backend.app.reliability.finance import format_calculation, has_calculated_results
from backend.app.reliability.evidence import evidence_rows, citation_errors
from backend.app.reliability.unified_synthesis import synthesize

DIAGNOSIS = ("My manufacturing company generates ₹20 lakh in monthly revenue, but we frequently "
             "struggle to pay salaries and suppliers. Identify possible reasons, explain what additional "
             "financial information is needed, and suggest a practical recovery strategy without inventing "
             "missing financial values.")
EMPTY = {"toolkit": True, "results": [], "missing": ["Need actual costs and collection timing."]}
BAD = ("Depreciation is a non-cash expense that boosts net income on the income statement "
       "but does not provide actual cash to pay bills.")


class FinancialDiagnosisTests(unittest.TestCase):
    def test_qualitative_only(self):
        self.assertTrue(qualitative_finance_only(DIAGNOSIS))
        self.assertTrue(qualitative_finance_only("Identify possible causes of cash shortages and what additional financial data is needed."))
        self.assertTrue(qualitative_finance_only("Diagnose poor margins and suggest a recovery plan."))

    def test_mixed_or_uncertain_tasks_not_skipped(self):
        for suffix in ("Calculate operating profit.", "Estimate cash runway.", "Provide a 12-month forecast.",
                       "Find break-even volume.", "How much cash is needed?", "Give a financial model."):
            with self.subTest(suffix=suffix):
                self.assertFalse(qualitative_finance_only(DIAGNOSIS + " " + suffix))
        self.assertFalse(qualitative_finance_only(DIAGNOSIS, continuation=True))
        self.assertFalse(qualitative_finance_only("Analyze my company's financial performance."))

    def test_adjective_matches_accounting_guidance(self):
        self.assertIn("Depreciation is a non-cash expense that reduces accounting profit",
                      accounting_guidance("Why can a profitable manufacturing company struggle to pay its suppliers?"))
        self.assertIn("Depreciation is a non-cash expense", accounting_guidance("Explain depreciation."))
        self.assertFalse(accounting_guidance("Explain SWOT with an example."))

    def test_unambiguous_direction_correction_preserves_rest(self):
        self.assertEqual(correct_clear_accounting_errors(BAD), BAD.replace("boosts","reduces"))
        self.assertEqual(correct_clear_accounting_errors("Depreciation increases operating profit."),
                         "Depreciation reduces operating profit.")
        self.assertEqual(correct_clear_accounting_errors("Depreciation raises accounting profit."),
                         "Depreciation reduces accounting profit.")

    def test_no_rewrite_for_comparisons_or_claim_discussion(self):
        for text in ("Lower depreciation increases net income.", "It is wrong to say depreciation boosts net income.",
                     '"Depreciation boosts net income" is a misconception.',
                     "Depreciation boosts net income?", "Depreciation boosts net income [E01].",
                     "Depreciation boosts net income compared with immediate expensing of the asset.",
                     "Depreciation reduces net income.", "Reducing depreciation increases net profit."):
            with self.subTest(text=text):
                self.assertEqual(correct_clear_accounting_errors(text),text)

    def test_missing_calculations_not_presented_as_results(self):
        self.assertFalse(has_calculated_results(EMPTY))
        rendered=format_calculation(EMPTY)
        self.assertIn("Calculation not completed",rendered)
        self.assertIn("Need actual costs",rendered)
        self.assertNotIn("| Metric |",rendered)
        rows=evidence_rows([{"agent":"finance","items":[{"calculation":EMPTY,"text":"Missing inputs."}]}])
        self.assertNotIn("calculation",rows[0])
        self.assertTrue(citation_errors("We know profit [E01].",rows))

    def test_diagnosis_has_no_spurious_calculation_section(self):
        settings=SimpleNamespace(llm_provider="groq",cloud_response_max_tokens=5000,
                                 cloud_evidence_char_budget=18000,evidence_char_budget=6400)
        draft={"content":json.dumps({"sections":[{"title":"Diagnosis","markdown":"Check actual collections, supplier terms and costs [E01]."}]})}
        mock=AsyncMock(side_effect=[(draft,False),({"content":'{"issues":[],"missing":[]}'},False)])
        state={"question":DIAGNOSIS,"complexity":"complex","decision":{"agents":["market","finance"]},
               "findings":[{"agent":"market","items":[{"url":"https://example.org/cash","text":"Check collection timing."}]},
                           {"agent":"finance","items":[{"source_type":"finance_diagnostic","text":"No arithmetic requested."}]}]}
        result=asyncio.run(synthesize(state,settings,mock,lambda _:[]))
        self.assertNotIn("Calculated results",result["final_answer"])
        self.assertNotIn("Some financial calculations require additional information",result["final_answer"])
        self.assertEqual(mock.await_count,2)
        self.assertEqual(result["quality_status"],"checks_passed")

    def test_explicit_but_incomplete_calculation_still_explained(self):
        settings=SimpleNamespace(llm_provider="groq",cloud_response_max_tokens=5000,
                                 cloud_evidence_char_budget=18000,evidence_char_budget=6400)
        state={"question":"Calculate cash flow with only revenue known.","complexity":"moderate",
               "decision":{"agents":["finance"]},"findings":[{"agent":"finance","items":[{"calculation":EMPTY}]}]}
        mock=AsyncMock(side_effect=RuntimeError("offline"))
        result=asyncio.run(synthesize(state,settings,mock,lambda _:[]))
        self.assertIn("Calculation requirements",result["final_answer"])
        self.assertIn("Need actual costs",result["final_answer"])
        self.assertNotIn("| Metric |",result["final_answer"])
        self.assertEqual(result["quality_status"],"partial")
