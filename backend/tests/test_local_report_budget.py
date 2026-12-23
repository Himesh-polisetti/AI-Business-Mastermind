"""Offline regressions for the 4096-token local report truncation failure."""
import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from backend.app.reliability.report_generation import (
    fits_local, recover_complete_sections, batch_workspace, plan_batches, local_batch_capacity,
)
from backend.app.reliability.unified_synthesis import parse_generated_sections, synthesize
from backend.app.reliability.deliverables import requested_deliverables
from backend.app.reliability.unit_economics import calculate_unit_economics
from backend.tests.test_financial_inputs_and_scenarios import GROCERY
from backend.tests.test_synthesis_hotfix import ProviderError

def section(id,title,text):
    return {"title":title,"markdown":text,"deliverable_ids":[id]}

def response(*sections, truncated=False):
    return {"content":json.dumps({"sections":sections}),"truncated":truncated},False

def state(question=GROCERY):
    return {"question":question,"complexity":"complex","route":"planned",
            "decision":{"agents":["market","strategy","finance"]},
            "findings":[{"agent":"market","items":[{"text":"Online organic grocery demand varies by area. Verify local demand.","url":"https://example.org/market"}]},
                        {"agent":"strategy","items":[{"text":"Track repeat orders, supplier risks, trial inventory, and competitive alternatives.","source":"guide.pdf"}]},
                        {"agent":"finance","items":[{"calculation":calculate_unit_economics(question)}]}]}
def settings(context=4096):
    return SimpleNamespace(llm_provider="ollama",ollama_num_ctx=context,evidence_char_budget=6400)
def run(mock, context=4096, s=None):
    return asyncio.run(synthesize(s or state(),settings(context),mock,lambda _:[]))

MARKET=section("D01","Market trends","Online organic grocery demand varies [E01]. Test local demand.")
FORCES=section("D02","Five forces","Compare competitor offerings and evaluate alternatives [E02].")
RETENTION=section("D06","Customer retention","Test repeat-order quality and measure retention [E02].")
RISK=section("D07","Risks and mitigation","Track supplier concentration and stock risks [E02].")
ROADMAP=section("D08","90-day roadmap","First test local demand; then track repeat orders each week [E02].")
REVIEW=({"content":'{"issues":[],"missing":[]}'},False)

class LocalReportBudgetTests(unittest.TestCase):
    def test_prefix_recovery_never_completes_unfinished_json(self):
        raw='{"sections":['+json.dumps(MARKET)+','+json.dumps(FORCES)+',{"title":"Incomplete","markdown":"never finished'
        self.assertEqual(recover_complete_sections(raw),[MARKET,FORCES])
        sections=parse_generated_sections({"content":raw,"truncated":True})
        self.assertEqual([s["id"] for s in sections],["S01","S02"])
        self.assertNotIn("never finished",str(sections))
        with self.assertRaises(ValueError):
            parse_generated_sections({"content":raw,"truncated":False})

    def test_no_recovery_from_arbitrary_text(self):
        self.assertEqual(recover_complete_sections('Invalid: {"sections":['+json.dumps(MARKET)),[])
        self.assertEqual(recover_complete_sections('{"sections":[{"title":"x","markdown":"incomplete'),[])

    def test_full_grocery_report_uses_bounded_batches(self):
        mock=AsyncMock(side_effect=[response(MARKET,FORCES),response(RETENTION,RISK),response(ROADMAP),REVIEW])
        r=run(mock)
        self.assertEqual(r["quality_status"],"checks_passed",r["quality_errors"])
        for text in ("Market trends","Five forces","Customer retention","Risks and mitigation","90-day roadmap","27,798,550","4,478"):
            self.assertIn(text,r["final_answer"])
        self.assertEqual([c.kwargs["purpose"] for c in mock.await_args_list],
                         ["unified_synthesis_batch"]*3+["unified_review"])
        for n,call in enumerate(mock.await_args_list[:3]):
            self.assertTrue(fits_local(call.args[0],call.kwargs["limit"],settings()))
            self.assertIn(GROCERY.replace("\n","\\n"),call.args[0])
            self.assertLessEqual(call.kwargs["limit"],local_batch_capacity(settings(),1 if n==2 else 2))
            self.assertEqual(call.kwargs["schema"],None if n==2 else "json")
        self.assertGreater(mock.await_args_list[2].kwargs["limit"],1024)

    def test_truncated_batch_retains_completed_section_and_retries_only_missing(self):
        raw='{"sections":['+json.dumps(MARKET)+',{"title":"Incomplete forces","markdown":"unfinished'
        mock=AsyncMock(side_effect=[({"content":raw,"truncated":True},False),response(RETENTION,RISK),
                                    response(ROADMAP),response(FORCES),REVIEW])
        r=run(mock)
        self.assertEqual(r["quality_status"],"checks_passed",r["quality_errors"])
        self.assertFalse(r["answer_truncated"])
        self.assertEqual(r["final_answer"].count("## Market trends"),1)
        last=mock.await_args_list[3]
        self.assertEqual(last.kwargs["purpose"],"unified_coverage_batch")
        self.assertIn('"requested_sections":[{"id":"D02"',last.args[0])
        self.assertNotIn("unfinished",r["final_answer"])

    def test_provider_failure_preserves_sections_and_finance(self):
        mock=AsyncMock(side_effect=[response(MARKET,FORCES),RuntimeError("offline"),REVIEW])
        r=run(mock)
        self.assertIn("Market trends",r["final_answer"])
        self.assertIn("27,798,550",r["final_answer"])
        self.assertEqual(r["quality_status"],"partial")
        self.assertIn("Requested deliverables not confirmed",r["final_answer"])
        self.assertLessEqual(mock.await_count,3)
        self.assertNotIn("90-day roadmap\n\nFirst test",r["final_answer"])

    def test_fabricated_citation_never_published(self):
        bad=section("D02","Five forces","Unsupported claim [E99]")
        mock=AsyncMock(side_effect=[response(MARKET,bad),response(RETENTION,RISK),
                                    response(ROADMAP),response(FORCES),REVIEW])
        r=run(mock)
        self.assertNotIn("E99",r["final_answer"])
        self.assertNotIn("Unsupported claim",r["final_answer"])
        self.assertIn("Compare competitor offerings",r["final_answer"])

    def test_context_budget_fail_closed_preserves_calculations(self):
        mock=AsyncMock(side_effect=AssertionError("Must not call when context too small"))
        r=run(mock,context=512)
        self.assertEqual(mock.await_count,0)
        self.assertIn("4,478",r["final_answer"])
        self.assertEqual(r["quality_status"],"partial")

    def test_flattened_deliverables(self):
        flat=" ".join(GROCERY.split())
        self.assertEqual(len(requested_deliverables(flat)),8)
        self.assertEqual(requested_deliverables("Inputs: 1. Apples 2. Oranges 3. Mangoes"),[])

    def test_batch_count_bounded(self):
        tasks=[{"id":f"D{i:02}","request":f"Task {i}"} for i in range(1,17)]
        self.assertLessEqual(len(plan_batches(tasks)),4)
        self.assertEqual([t for b in plan_batches(tasks) for t in b],tasks)

    def test_strict_source_mode_keeps_existing_review_guard(self):
        s=state()
        s["source_policy"]={"required":["strategy"],"forbidden":["market","document"],"strict":True}
        mock=AsyncMock(side_effect=[response(section("D02","Five forces","Check competitive alternatives [E01].")),ProviderError(429)])
        r=run(mock,s=s)
        self.assertNotIn("unified_synthesis_batch",[c.kwargs["purpose"] for c in mock.await_args_list])
        self.assertEqual(r["quality_status"],"partial")
        self.assertNotIn("Check competitive alternatives [E01].",r["final_answer"])

if __name__=="__main__":
    unittest.main()
