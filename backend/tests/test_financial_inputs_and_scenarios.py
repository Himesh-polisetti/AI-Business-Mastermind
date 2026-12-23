"""Offline regressions for financial input parsing and same-chat what-if calculations."""
import asyncio
import json
import unittest
from decimal import Decimal
from math import ceil
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from backend.app.reliability.fast_paths import safe_calculation
from backend.app.reliability.financial_context import recover_financial_calculation
from backend.app.reliability.financial_reasoning import calculate_from_chat, extract_numbers, execute_plan
from backend.app.reliability.finance import format_calculation
from backend.app.reliability.unit_economics import calculate_unit_economics, parse_order_fields
from backend.app.reliability.unified_synthesis import synthesize

MANUFACTURING = """My manufacturing business sells 2,500 units per month at ₹800 per unit. Variable production cost is ₹420 per unit, variable selling cost is ₹60 per unit, and monthly fixed expenses are ₹4.8 lakh.
Calculate:
1. Monthly revenue
2. Total variable costs
3. Contribution per unit
4. Contribution margin percentage
5. Monthly operating profit
6. Break-even volume
7. Margin of safety percentage
8. Impact of a 15% reduction in sales volume
Explain whether the business remains profitable under the reduced-sales scenario."""

GROCERY = """I own an organic grocery startup in Hyderabad and want to compete with Blinkit, Zepto and Swiggy Instamart.
My current business metrics are:
- Available capital: ₹50 lakh
- Average order value: ₹650
- Gross margin: 28%
- Monthly orders: 2,000
- Delivery cost: ₹55 per order
- Monthly fixed expenses: ₹3 lakh
- Customer acquisition cost: ₹300 per new customer
- New customers acquired each month equal 20% of completed orders
- Expected monthly order growth: 10%
Prepare a comprehensive business analysis covering:
1. Current Indian organic grocery market trends with credible sources.
2. Porter's Five Forces and competitive analysis.
3. Unit economics, profitability and break-even analysis.
4. Twelve-month financial projections with a month-by-month table.
5. Impact of a 10% decrease in demand.
6. Customer acquisition and retention strategy.
7. Major business risks and mitigation strategies.
8. A practical 90-day execution roadmap with measurable KPIs.
Provide detailed reasoning, financial tables, evidence-based recommendations and clear assumptions. Distinguish sourced information from hypothetical projections."""

FOLLOWUP = """Based on my previous organic grocery business information, assume I reduce delivery costs to ₹45 per order while keeping all other business metrics unchanged.
Recalculate my contribution per order after customer acquisition costs, monthly operating profit and break-even order volume.
Compare the new results with my previous financial position.
Do not ask me to repeat the information I already provided."""

RECOVERY = """I own a small manufacturing business. My monthly revenue has fallen from ₹4.5 lakh to ₹2.8 lakh. Finished inventory is piling up, distributors are taking 45–60 days to pay, and some customers are switching to cheaper competitors. I do not have exact production costs, profit margins or available cash figures right now. Analyze the possible root causes, calculate whatever can be reliably calculated, and provide a practical 30-day business recovery plan. Explain what additional information is needed to make better decisions, but do not reject the entire question or invent missing financial figures."""

def values(calc):
    return {r["tool"]: Decimal(r["value"]) for r in calc["results"]}

class FinancialInputScenarioTests(unittest.TestCase):
    def test_manufacturing_exact_and_flattened(self):
        expected = {"revenue":2000000,"variable_cost_total":1200000,"contribution":320,
                    "contribution_margin_pct":40,"operating_profit":320000,"break_even":1500,
                    "margin_of_safety":40,"scenario_volume":2125,"scenario_revenue":1700000,
                    "scenario_profit":200000,"scenario_profit_change":-120000}
        for q in (MANUFACTURING," ".join(MANUFACTURING.split()),MANUFACTURING.replace("15%","15 percent")):
            with self.subTest(q=q[:70]):
                calc=safe_calculation(q)
                self.assertIsNotNone(calc)
                self.assertEqual(calc["missing"], [])
                self.assertEqual(values(calc), {**expected,"contribution_total":Decimal(800000)})
                self.assertIn("profitable",format_calculation(calc).lower())

    def test_exact_grocery_comprehensive_financials(self):
        for q in (GROCERY," ".join(GROCERY.split()),GROCERY.replace("20%","20 percent")):
            calc=calculate_unit_economics(q)
            self.assertEqual(calc["missing"],[])
            v=values(calc)
            for key,val in {"revenue":1300000,"gross_profit":364000,"contribution":67,
                            "break_even":4478,"operating_profit":-166000,
                            "forecast_revenue":27798550,"forecast_operating_result":-734611,
                            "scenario_profit":-179400}.items():
                self.assertEqual(v[key],val,key)
            self.assertEqual(len(calc["forecast"]),12)
            self.assertEqual(sum(Decimal(x["operating_result"]) for x in calc["forecast"]),v["forecast_operating_result"])
        self.assertIsNone(safe_calculation(GROCERY),"Mixed research task must not be replaced with math alone")

    def test_followup_exact_comparison(self):
        calc=recover_financial_calculation(FOLLOWUP,[GROCERY,"hello"])
        self.assertIsNotNone(calc)
        self.assertEqual(values(calc),{"contribution":77,"operating_profit":-146000,"break_even":3897})
        self.assertEqual({r["tool"]:(Decimal(r["before"]),Decimal(r["after"]),Decimal(r["change"])) for r in calc["comparison"]},
                         {"contribution":(67,77,10),"operating_profit":(-166000,-146000,20000),"break_even":(4478,3897,-581)})
        self.assertEqual(calc["missing"],[])
        self.assertEqual(len(calc["scenario_changes"]),1)
        self.assertEqual(values(calculate_unit_economics(GROCERY))["contribution"],67)

    def test_followup_synthesis_no_provider_call(self):
        calc=recover_financial_calculation(FOLLOWUP,[GROCERY])
        state={"question":FOLLOWUP,"decision":{"agents":["finance"]},"context_calculation":calc,
               "findings":[{"agent":"finance","items":[{"calculation":calc}]}]}
        mock=AsyncMock(side_effect=AssertionError("No provider calls for confirmed calculations"))
        r=asyncio.run(synthesize(state,SimpleNamespace(llm_provider="groq",cloud_response_max_tokens=5000,
                      cloud_evidence_char_budget=18000,evidence_char_budget=6400),mock,lambda _:[]))
        self.assertEqual(mock.await_count,0)
        self.assertEqual(r["quality_status"],"calculation_only")
        for expected in ("4,478","3,897","146,000","166,000","20,000"):
            self.assertIn(expected,r["final_answer"])

    def test_route_without_model_and_source_policy_guard(self):
        from backend.app.agents import router
        from backend.app.core.config import Settings
        settings=Settings(_env_file=None,llm_provider="groq",unified_synthesis_enabled=True)
        mock=AsyncMock(side_effect=AssertionError("No provider calls"))
        with patch.object(router,"get_settings",return_value=settings), patch.object(router.OllamaService,"generate",mock):
            for q,h,method in [(MANUFACTURING,[],"deterministic_finance"),
                               (FOLLOWUP,[GROCERY],"deterministic_finance_context")]:
                r=asyncio.run(router.route({"question":q,"source_mode":"auto","user_turns":h,"context":""}))
                self.assertEqual(r["routing_method"],method)
                self.assertEqual(r["decision"]["agents"],["finance"])
            r=asyncio.run(router.route({"question":FOLLOWUP,"source_mode":"document","user_turns":[GROCERY],"context":""}))
            self.assertEqual(r["routing_method"],"policy_block")
            self.assertNotIn("context_calculation",r)
        self.assertEqual(mock.await_count,0)

    def test_context_boundaries_and_unsupported_changes(self):
        for history in ([],[GROCERY,"I now own a clothing business."],[GROCERY,FOLLOWUP],
                        [GROCERY.replace("Gross margin: 28%","Gross margin unknown")]):
            self.assertIsNone(recover_financial_calculation(FOLLOWUP,history))
        for q in (FOLLOWUP.replace("to ₹45","by ₹45"),
                  FOLLOWUP.replace("₹45 per order","₹45 per month"),
                  FOLLOWUP.replace("₹45","₹70"),
                  FOLLOWUP.replace("₹45","$45"),
                  FOLLOWUP+" Also research competitors.",
                  FOLLOWUP.replace("while keeping all other business metrics unchanged",""),
                  FOLLOWUP.replace("delivery costs","unknown overhead")):
            self.assertIsNone(recover_financial_calculation(q,[GROCERY]),q)

    def test_multiple_changes_and_volume_model(self):
        q=FOLLOWUP.replace("₹45 per order while","₹45 per order and increase gross margin to 30% while")
        calc=recover_financial_calculation(q,[GROCERY])
        self.assertEqual(values(calc),{"contribution":90,"operating_profit":-120000,"break_even":3334})
        self.assertEqual(len(calc["scenario_changes"]),2)
        q="Using my earlier figures, set selling price to ₹850 per unit while keeping all other inputs unchanged. Calculate contribution per unit, monthly operating profit and break-even volume."
        calc=recover_financial_calculation(q,[MANUFACTURING])
        self.assertEqual(values(calc),{"contribution":370,"operating_profit":445000,"break_even":1298})

    def test_total_no_double_count_and_missing_component(self):
        q=MANUFACTURING.replace("and monthly fixed expenses","total variable cost is ₹480 per unit, and monthly fixed expenses")
        self.assertEqual(values(calculate_unit_economics(q))["contribution"],320)
        q=MANUFACTURING.replace("variable selling cost is ₹60 per unit","variable selling cost is unknown")
        c=calculate_unit_economics(q)
        self.assertEqual(values(c)["revenue"],2000000)
        self.assertNotIn("operating_profit",values(c))
        self.assertTrue(c["missing"])
        self.assertIsNone(safe_calculation(q))

    def test_ambiguous_share_rate_or_order_count(self):
        for q in (GROCERY.replace("20% of completed orders","20% of existing customers"),
                  GROCERY.replace("₹300 per new customer","₹300 per order"),
                  GROCERY+" New customers represent 25% of orders."):
            calc=calculate_unit_economics(q)
            self.assertNotIn("contribution",values(calc))
            self.assertTrue(calc["missing"])
            self.assertTrue(all(r["scenario"]!="baseline" for r in calc["results"] if r["tool"] in ("break_even","operating_profit")))
        fields=parse_order_fields(GROCERY+" Monthly orders: 2,500; 2,000 orders per month.")
        self.assertNotIn("orders",fields)
        self.assertIsNone(calculate_unit_economics(GROCERY+" Also $10."))

    def test_partial_revenue_no_duplicate_no_provider(self):
        mock=AsyncMock(side_effect=AssertionError("Explicit revenue pair does not need model planning"))
        calc=asyncio.run(calculate_from_chat(RECOVERY,mock))
        self.assertEqual(mock.await_count,0)
        self.assertEqual(values(calc),{"difference":-170000,"percent_change":Decimal("-37.7778")})
        self.assertEqual(len(calc["results"]),2)
        self.assertEqual(calc["missing"],[])

    def test_registered_duplicate_ignores_model_formula(self):
        f=extract_numbers("Revenue was ₹4.5 lakh to ₹2.8 lakh.")
        op={"tool":"difference","title":"Change","inputs":[{"field":"old","id":"N1"},{"field":"new","id":"N2"}]}
        r,err=execute_plan([op,dict(op,formula="new-old")],f)
        self.assertEqual(len(r),1)
        self.assertFalse(err)

    def test_planner_gets_fraction_once(self):
        q="Calculate saleable monthly revenue: 120 units per day, 26 days, 8% wastage, ₹150 per unit."
        plan={"operations":[{"tool":"expression","title":"Saleable revenue","inputs":[{"field":"units","id":"N1"},
               {"field":"days","id":"N2"},{"field":"waste","id":"N3"},{"field":"price","id":"N4"}],
               "formula":"units*days*(1-waste)*price","unit":"INR/month"}],"missing":[]}
        mock=AsyncMock(return_value=({"content":json.dumps(plan)},False))
        calc=asyncio.run(calculate_from_chat(q,mock))
        prompt=mock.await_args.args[0]
        self.assertIn('"value": "0.08", "unit": "fraction"',prompt)
        self.assertEqual(values(calc)["expression"],430560)

    def test_new_values_not_hardcoded_to_example(self):
        for n,price,production,selling,fixed in [(1000,450,200,30,120000),(3210,975,440,85,500000),(850,200,95,15,65900)]:
            q=f"My manufacturing business sells {n} units per month at ₹{price} per unit. Variable production cost is ₹{production} per unit, variable selling cost is ₹{selling} per unit, and monthly fixed expenses are ₹{fixed}. Calculate monthly revenue, contribution per unit, operating profit and break-even volume."
            v=values(safe_calculation(q))
            c=price-production-selling
            self.assertEqual(v["revenue"],n*price)
            self.assertEqual(v["operating_profit"],n*c-fixed)
            self.assertEqual(v["break_even"],ceil(fixed/c))


def test_graph_exact_scenario_and_manufacturing_without_network(monkeypatch):
    from backend.app.agents import router,nodes
    from backend.app.agents.graph import business_graph
    from backend.app.core.config import Settings
    settings=Settings(_env_file=None,llm_provider="groq",unified_synthesis_enabled=True)
    monkeypatch.setattr(router,"get_settings",lambda:settings)
    monkeypatch.setattr(nodes,"get_settings",lambda:settings)
    generate=AsyncMock(side_effect=AssertionError("Provider must not be called"))
    monkeypatch.setattr(router.OllamaService,"generate",generate)
    for q,history,method,expected in [(MANUFACTURING,[],"deterministic_finance","200,000"),
                                        (FOLLOWUP,[GROCERY],"deterministic_finance_context","3,897")]:
        result=asyncio.run(business_graph.ainvoke({"question":q,"source_mode":"auto","user_turns":history,"context":""}))
        assert result["routing_method"]==method
        assert result["quality_status"]=="calculation_only"
        assert expected in result["final_answer"]
    assert generate.await_count==0

if __name__=="__main__":
    unittest.main()
