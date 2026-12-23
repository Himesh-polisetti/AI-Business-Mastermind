"""Offline arithmetic and routing-eligibility regression tests (stdlib unittest)."""
from dataclasses import replace
from decimal import Decimal as D
import unittest
from backend.app.reliability.accounting_examples import (
    ProfitExample, Period, cash_profit_ledger, accounting_example_kind,
    accounting_example_answer, accounting_guidance,
)

PROFIT = ("Explain the differences between gross profit, contribution margin, operating profit "
          "and net profit using one practical business example. Keep the explanation clear and concise.")
CASH = "Explain the difference between cash flow and profitability using a practical business example."


class AccountingExamplesTests(unittest.TestCase):
    def setUp(self):
        self.model = ProfitExample(100,D(100),D(40),D(10),D(500),D(1500),D(250),D(".2"))

    def test_profit_all_four(self):
        result = self.model.calculate()
        self.assertEqual([result[k] for k in ("gross_profit","contribution","operating_profit","net_profit")],
                         [5500,5000,3000,2200])
        self.assertEqual(result["taxes"],550)
        self.assertEqual(result["gross_profit"]-result["variable_selling"]-self.model.fixed_operating,
                         result["operating_profit"])

    def test_contribution_not_gross_with_fixed_cogs(self):
        result = replace(self.model,fixed_production=D(2500)).calculate()
        self.assertEqual(result["gross_profit"],3500)
        self.assertEqual(result["contribution"],5000)
        self.assertEqual(result["operating_profit"],1000)

    def test_negative_income_no_invented_tax_credit(self):
        result = replace(self.model,fixed_operating=D(6000)).calculate()
        self.assertEqual(result["taxes"],0)
        self.assertEqual(result["net_profit"],-1750)

    def test_exact_decimal_math(self):
        result = ProfitExample(3,D("9.99"),D("3.25"),D(".5"),D("2"),D("4"),D("1"),D(".1")).calculate()
        self.assertEqual(result["net_profit"],D("10.548"))

    def test_invalid_inputs(self):
        for model in [replace(self.model,units=0),replace(self.model,units=True),
                      replace(self.model,tax_rate=D("1.2")),replace(self.model,price=D("NaN")),
                      replace(self.model,variable_selling_per_unit=D(-1))]:
            with self.subTest(model=model),self.assertRaises(ValueError):
                model.calculate()

    def test_deposit_inventory_and_earlier_expenses(self):
        rows = cash_profit_ledger([Period(receipts=D(5000),overhead=D(2000)),
            Period(inventory_purchases=D(1500),overhead=D(2000)),
            Period(receipts=D(5000),overhead=D(2000),earned_revenue=D(10000),inventory_consumed=D(1500))])
        self.assertEqual([r["cash_flow"] for r in rows],[3000,-3500,3000])
        self.assertEqual([r["profit"] for r in rows],[-2000,-2000,6500])
        self.assertEqual([r["inventory"] for r in rows],[0,1500,0])
        self.assertEqual([r["advance"] for r in rows],[5000,5000,0])
        self.assertEqual(rows[-1]["cumulative_profit"],2500)
        self.assertEqual(rows[-1]["cumulative_cash_flow"],2500)
        self.assertEqual(rows[1]["cash"],-500)

    def test_credit_sale_and_collection_different_periods(self):
        rows = cash_profit_ledger([Period(inventory_purchases=D(600)),
            Period(earned_revenue=D(1000),inventory_consumed=D(600)),
            Period(receipts=D(1000))],opening_cash=D(750))
        self.assertEqual([r["profit"] for r in rows],[0,400,0])
        self.assertEqual([r["cash_flow"] for r in rows],[-600,0,1000])
        self.assertEqual([r["receivable"] for r in rows],[0,1000,0])
        self.assertEqual(rows[-1]["cash"],1150)

    def test_outstanding_receivable_inventory_bridge(self):
        rows = cash_profit_ledger([Period(inventory_purchases=D(600)),
            Period(earned_revenue=D(1000),inventory_consumed=D(300),receipts=D(250))])
        row=rows[-1]
        self.assertEqual(row["cumulative_profit"],700)
        self.assertEqual(row["cumulative_cash_flow"],-350)
        self.assertEqual(row["receivable"],750)
        self.assertEqual(row["inventory"],300)

    def test_invalid_ledger(self):
        for periods in ([],[Period(inventory_consumed=D(5))],[Period(receipts=D(-1))]):
            with self.subTest(periods=periods),self.assertRaises(ValueError):
                cash_profit_ledger(periods)

    def test_recognition_variants(self):
        for q,kind in [(PROFIT,"profit_metrics"),(CASH,"cash_vs_profit"),
                       ("Compare net profit vs. cash flow with a simple example.","cash_vs_profit"),
                       ("What is the difference between profitability and cash flow using an example?","cash_vs_profit"),
                       ("Compare net profit, operating profit, contribution margin and gross profit with a worked example.","profit_metrics")]:
            with self.subTest(q=q):
                self.assertEqual(accounting_example_kind(q),kind)

    def test_no_override_of_extra_intent(self):
        for q in (CASH+" Use my business data.", CASH+" Cite sources.", CASH+" Use USD.",
                  CASH+" Give ten examples.", CASH+" Explain liquidity risks too.",
                  CASH.replace("a practical business example","a manufacturing business example"),
                  CASH.replace("a practical business example","a ₹500 example"),
                  PROFIT+" Also calculate my income tax.", "Why can a profitable company run out of cash?",
                  "Compare cash flow and profitability with a practical example from the attached PDF.",
                  "What are the current tax rates for my business?"):
            with self.subTest(q=q):
                self.assertIsNone(accounting_example_answer(q))

    def test_requested_subset_no_extra_rows(self):
        q="Compare gross profit and net profit with a practical example."
        answer=accounting_example_answer(q)
        self.assertIn("| Gross profit |",answer)
        self.assertIn("| Net profit |",answer)
        self.assertNotIn("| Operating profit |",answer)
        self.assertNotIn("| Contribution margin |",answer)

    def test_rendered_values_and_labels(self):
        profit=accounting_example_answer(PROFIT)
        cash=accounting_example_answer(CASH)
        self.assertIn("Hypothetical",profit)
        self.assertIn("₹2,200",profit)
        self.assertIn("Net profit is not cash flow",profit)
        self.assertIn("₹6,500",cash)
        self.assertIn("₹2,500",cash)
        self.assertIn("deposit is a liability",cash)

    def test_guidance_only_relevant(self):
        self.assertIn("earlier period expenses",accounting_guidance("Analyze cash flow and profitability"))
        self.assertIn("material violations",accounting_guidance("Why do businesses go bankrupt?",review=True))
        self.assertEqual(accounting_guidance("Explain SWOT analysis with an example."),"")


class AccountingSynthesisTests(unittest.TestCase):
    def test_guidance_does_not_add_model_calls(self):
        import asyncio
        import json
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from backend.app.reliability.unified_synthesis import synthesize
        settings=SimpleNamespace(llm_provider="groq",cloud_response_max_tokens=5000,
                                 cloud_evidence_char_budget=18000,evidence_char_budget=6400)
        for question in ("Analyze cash flow and profitability in depth.", "Analyze customer retention in depth."):
            with self.subTest(question=question):
                mock=AsyncMock(side_effect=[
                    ({"content":json.dumps({"sections":[{"title":"Analysis","markdown":"Review the assumptions before acting."}]})},False),
                    ({"content":'{"issues":[],"missing":[]}'},False)])
                state={"question":question,"complexity":"complex","decision":{"agents":[]},"findings":[]}
                result=asyncio.run(synthesize(state,settings,mock,lambda _:[]))
                self.assertEqual(result["quality_status"],"checks_passed")
                self.assertEqual([c.kwargs["purpose"] for c in mock.await_args_list],
                                 ["unified_synthesis","unified_review"])
                for call in mock.await_args_list:
                    self.assertEqual("Accounting integrity:" in call.args[0],"cash flow" in question)
