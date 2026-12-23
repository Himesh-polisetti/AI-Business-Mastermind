"""Offline acceptance tests for the v2.2 finance-integrity patch."""
import asyncio
import json
import unittest
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from backend.app.reliability.unit_economics import calculate_unit_economics
from backend.app.reliability.finance import format_calculation
from backend.app.reliability.financial_reasoning import extract_numbers, execute_plan
from backend.app.reliability.deliverables import missing_deliverables
from backend.app.reliability.unified_synthesis import synthesize, local_issues

COCONUT = """Monthly production: 5,000 litres.
Selling price: ₹280 per litre
Variable cost: ₹190 per litre
Monthly fixed expenses: ₹3 lakh
Expected monthly sales growth: 5%
Calculate profitability, twelve-month financial projections, and impact of a 15% increase in raw material costs, assuming raw materials represent 60% of variable costs."""
SIMPLE = "My business sells 2,000 units monthly at ₹500 per unit. Variable cost is ₹300 per unit and fixed monthly expenses are ₹2 lakh. Calculate monthly revenue, contribution margin, operating profit and break-even volume."

def vals(q):
    c=calculate_unit_economics(q)
    return c,{r["tool"]:Decimal(r["value"]) for r in c["results"]}

class FinanceIntegrityTests(unittest.TestCase):
    def test_coconut_exact(self):
        c,v=vals(COCONUT)
        self.assertEqual(c["missing"],[])
        expected={"revenue":1400000,"variable_cost_total":950000,"contribution":90,"contribution_total":450000,
                  "operating_profit":150000,"break_even":3334,"forecast_revenue":22284080,"forecast_operating_result":3562740,
                  "raw_shock_cost":Decimal("207.10"),"raw_shock_profit":64500,"raw_shock_break_even":4116}
        for key,amount in expected.items(): self.assertEqual(v[key],amount,key)
        self.assertEqual(len(c["forecast"]),12)
        self.assertEqual(sum(Decimal(r["operating_result"]) for r in c["forecast"]),v["forecast_operating_result"])
        self.assertIn("| 12 | 8,552 |",format_calculation(c))
        self.assertEqual(c["quantity_unit"],"litres")

    def test_simple(self):
        c,v=vals(SIMPLE)
        self.assertEqual(c["missing"],[])
        self.assertEqual(v["contribution_margin_pct"],40)
        self.assertEqual((v["revenue"],v["contribution"],v["contribution_total"],v["operating_profit"],v["break_even"]),(1000000,200,400000,200000,1000))

    def test_rate_label_first(self):
        _,v=vals(COCONUT.replace("Selling price: ₹280 per litre","Selling price per litre: ₹280").replace("Variable cost: ₹190 per litre","Variable cost per litre: ₹190"))
        self.assertEqual(v["operating_profit"],150000)

    def test_ambiguous_units_and_values(self):
        self.assertIsNone(calculate_unit_economics(COCONUT.replace("₹190 per litre","₹190 per kg")))
        self.assertIsNone(calculate_unit_economics(COCONUT+" Selling price: ₹300 per litre."))

    def test_missing_raw_share(self):
        c,v=vals(COCONUT.split(", assuming")[0])
        self.assertNotIn("raw_shock_profit",v)
        self.assertTrue(c["missing"])

    def test_no_unsafe_binding(self):
        facts=extract_numbers("Selling price ₹280 per litre; variable cost ₹190 per litre; monthly fixed costs ₹3 lakh.")
        r,errors=execute_plan([{"tool":"operating_profit","inputs":[{"field":"revenue","id":"N1"},{"field":"cogs","id":"N2"},{"field":"fixed_cost","id":"N3"}]}],facts)
        self.assertFalse(r);self.assertTrue(errors)

    def test_valid_total_binding(self):
        facts=extract_numbers("Monthly revenue ₹14 lakh; monthly COGS ₹9.5 lakh; monthly fixed costs ₹3 lakh.")
        r,errors=execute_plan([{"tool":"operating_profit","inputs":[{"field":"revenue","id":"N1"},{"field":"cogs","id":"N2"},{"field":"fixed_cost","id":"N3"}]}],facts)
        self.assertEqual(Decimal(r[0]["value"]),150000)
        self.assertFalse(errors)

    def test_table_presence_is_not_heading(self):
        task=[{"id":"D01","request":"Twelve-month financial projections"}]
        sections=[{"title":"Financial projections","text":"Sales may grow in the future.","deliverable_ids":["D01"]}]
        c,_=vals(COCONUT)
        self.assertEqual(missing_deliverables(task,sections,None),task)
        self.assertEqual(missing_deliverables(task,sections,c),[])
        c["forecast"].pop()
        self.assertEqual(missing_deliverables(task,sections,c),task)

    def test_contradiction_and_conditional(self):
        c,_=vals(COCONUT)
        def check(text): return local_issues([{"id":"S01","text":text}],[],c)
        self.assertTrue(check("The business is currently operating at a loss."))
        self.assertTrue(check("Monthly operating profit is -₹2,99,910."))
        self.assertFalse(check("The business is currently profitable."))
        self.assertFalse(check("If costs rise, the business could operate at a loss."))

    def test_math_only_no_generation(self):
        c,_=vals(SIMPLE)
        state={"question":SIMPLE,"decision":{"agents":["finance"]},"findings":[{"agent":"finance","items":[{"calculation":c}]}]}
        settings=SimpleNamespace(llm_provider="ollama",ollama_num_ctx=4096,evidence_char_budget=6400)
        mock=AsyncMock()
        r=asyncio.run(synthesize(state,settings,mock,lambda _:[]))
        self.assertEqual(r["quality_status"],"calculation_only")
        self.assertEqual(mock.await_count,0)
        self.assertIn("200,000 INR/month",r["final_answer"])

if __name__=="__main__": unittest.main()
