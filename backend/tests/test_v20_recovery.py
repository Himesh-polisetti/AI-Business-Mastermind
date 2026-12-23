"""v2.0 regression cases; all providers mocked, no remote credentials needed."""
import asyncio
import json
import time
from decimal import Decimal
from unittest.mock import AsyncMock
import pytest
from backend.app.agents import nodes, router
from backend.app.agents.graph import business_graph
from backend.app.core.config import Settings
from backend.app.core.telemetry import bind_emitter, reset_emitter
from backend.app.reliability.budget import bind_budget, reset_budget, reserve, budget_snapshot, BudgetExceeded
from backend.app.reliability.calculator import safe_calculate, registered_calculation, CalculationError
from backend.app.reliability.claims import Claim, check_claim, parse_claims
from backend.app.reliability.claim_synthesis import synthesize
from backend.app.reliability.financial_reasoning import extract_numbers, calculate_from_chat, execute_plan
from backend.app.reliability.retrieval import retrieve, rank_candidates, alternative_queries
from backend.app.services.rag import RAGService

def run(coro): return asyncio.run(coro)
def response(text, **other): return ({"content":text, **other},False)

def test_explicit_revenue_changes_without_model():
    result=run(calculate_from_chat("Monthly revenue fell from INR 4.5 lakh to 2.8 lakh.", AsyncMock(side_effect=RuntimeError())))
    assert [x["value"] for x in result["results"]]==["-170000.0000","-37.7778"]
    assert all(x["status"]=="registered" for x in result["results"])
    assert extract_numbers("₹1.2 crore.")[0]["value"]=="12000000.0"

def test_custom_calculation_with_exact_natural_language_inputs():
    q="Calculate saleable monthly revenue: 120 units per day, 26 days, 8% wastage, ₹150 per unit."
    fields=["units","days","waste","price"]
    plan={"operations":[{"tool":"expression","title":"custom","inputs":[{"field":k,"id":f"N{i+1}"} for i,k in enumerate(fields)],"formula":"units*days*(1-waste)*price","unit":"INR"}],"missing":[]}
    r=run(calculate_from_chat(q,AsyncMock(return_value=response(json.dumps(plan)))))
    assert r["results"][0]["value"]=="430560.0000"
    assert r["results"][0]["status"]=="conditional_formula"
    assert not r["missing"]

@pytest.mark.parametrize("formula",["__import__('os')", "x.__class__", "x[0]", "x**100", "x/0", "x+999", "[x for x in x]", "open('file')"])
def test_unsafe_formula_rejected(formula):
    with pytest.raises(CalculationError): safe_calculate(formula,{"x":Decimal("3")})

def test_registered_and_basic_stats():
    val,_=registered_calculation("break_even",{"fixed_cost":Decimal("1000"),"price":Decimal("100"),"variable_cost":Decimal("40")})
    assert val==17 and safe_calculate("mean(a,b,c)",{"a":Decimal(2),"b":Decimal(4),"c":Decimal(6)})==4
    assert safe_calculate("stdev(a,b,c)",{"a":Decimal(2),"b":Decimal(4),"c":Decimal(6)})==2

@pytest.mark.parametrize("question,ids",[("₹500 and USD 200",("N1","N2")),("Monthly revenue ₹500 and annual costs ₹200",("N1","N2")),("₹500 and ₹200",("N1","N99"))])
def test_invalid_finance_bindings_are_not_calculated(question,ids):
    r,errors=execute_plan([{"tool":"gross_profit","inputs":[{"field":"revenue","id":ids[0]},{"field":"cogs","id":ids[1]}]}],extract_numbers(question))
    assert not r and errors

def test_weak_retrieval_switches_to_related_concepts_and_deduplicates():
    q="My distributors delay payment and cash flow is poor"
    rows=[{"source":"cash.pdf#page=7","text":"Receivables credit terms collections working capital","score":.85},{"source":"cash.pdf#page=8","text":"Improve cash flow by monitoring receivables","score":.9}]
    fetch=AsyncMock(side_effect=[[{"source":"unrelated.pdf","text":"machinery maintenance","score":.05}],rows+rows])
    result,meta=run(retrieve(q,q,"kb",fetch,max_attempts=2,limit=3))
    assert fetch.await_count==2 and meta["queries"]==2
    assert result[0]["source"].startswith("cash.pdf") and len(result)==3
    assert result[-1]["weak_relevance"]
    assert not result[0]["weak_relevance"]

def test_broader_web_scope_and_related_nonexact_match():
    rows=rank_candidates("local coconut demand",[{"url":"https://example.org","text":"Indian edible oil wholesale sales","score":.85}],5,location="Srikakulam")
    assert rows[0]["evidence_scope"]=="broader/non-local evidence"
    assert rows[0]["relevance_score"]>.2

def test_query_redaction_and_budget_bounds():
    qs=alternative_queries("coconut demand api_key=EXAMPLESECRET test@example.com ₹450000","coconut demand","web","Srikakulam",2)
    assert all("EXAMPLESECRET" not in x and "test@example.com" not in x and "450000" not in x for x in qs)
    async def check():
        token=bind_budget(Settings(max_web_calls=1,max_llm_calls=4))
        try:
            await asyncio.gather(asyncio.create_task(asyncio.sleep(0)))
            reserve("web")
            with pytest.raises(BudgetExceeded): reserve("web")
            assert budget_snapshot()=={"web":1}
        finally:reset_budget(token)
        assert budget_snapshot()=={}
        token=bind_budget(Settings(),deadline=time.monotonic()-1)
        try:
            with pytest.raises(BudgetExceeded):reserve("llm")
        finally:reset_budget(token)
    run(check())

def test_claim_levels_no_exact_action_match_required():
    rows=[{"id":"E01","agent":"strategy","source":"book.pdf","text":"Working capital and collections."}]
    assert not check_claim(Claim("C1","recommendation","Negotiate earlier collection milestones."),rows,"What should I do?")
    assert check_claim(Claim("C1","fact","The market is growing."),rows,"What should I do?")
    assert check_claim(Claim("C1","fact","Market grew 20% [E01]."),rows,"What should I do?")
    assert check_claim(Claim("C1","recommendation","Negotiate earlier payment."),rows,"What should I do?",source_only=True)
    assert check_claim(Claim("C1","fact","Market is growing [E99]."),rows,"What should I do?")
    assert check_claim(Claim("C1","recommendation","Compare quotes at https://bad.invalid"),rows,"What should I do?")
    assert not check_claim(Claim("C1","fact","Cost was ₹450000 [E01]."),rows,"Cost was ₹4.5 lakh.")

def test_truncation_preserves_complete_claim():
    c=parse_claims("R| Compare supplier quotes.\nF| Incomplete last",truncated=True)
    assert len(c)==1

def sample_state():
    return {"question":"How can I improve retention and current local sales?","route":"planned","complexity":"complex",
            "decision":{"agents":["market","strategy"]},"source_policy":{},
            "findings":[{"id":"M","agent":"market","items":[{"url":"https://example.com/local","text":"Seasonal demand.","score":.8}]},
                        {"id":"S","agent":"strategy","items":[{"source":"guide.pdf#page=4","text":"Measure repeat purchases.","retrieval_method":"pinecone_dense"}]}],
            "stream_tokens":True}

def test_claim_review_cannot_erase_valid_proposals_or_prior_sections():
    s=sample_state()
    mock=AsyncMock(side_effect=[response("F| Demand is seasonal [E01].\nR| Compare local quotes."),response('{"unsupported_ids":[]}'),
            response("F| Retention guarantees profitability [E02].\nR| Pilot repeat purchase offers."),response('{"unsupported_ids":["C1"]}')])
    events=[]
    async def invoke():
        async def emit(e,p):events.append((e,p))
        token=bind_emitter(emit)
        try:return await synthesize(s,Settings(),mock,nodes._extract_sources)
        finally:reset_emitter(token)
    r=run(invoke())
    assert "Pilot repeat purchase offers" in r["final_answer"] and "guarantees profitability" not in r["final_answer"]
    assert "Demand is seasonal" in r["final_answer"] and r["quality_status"]=="partial"
    assert [x[1]["id"] for x in events if x[0]=="section"]==["S01","S02"]

def test_provider_failure_in_auto_yields_actions_not_fake_facts():
    s=sample_state();s["findings"]=[];s["question"]="My inventory is unsold, distributors delay payment, help me recover."
    r=run(synthesize(s,Settings(),AsyncMock(side_effect=RuntimeError()),nodes._extract_sources))
    assert "Classify stock" in r["final_answer"] and "invoice aging" in r["final_answer"]
    assert r["quality_status"]=="partial" and not r["sources"]

def test_explicit_pinecone_only_never_substitutes_missing_evidence():
    s=sample_state();s["findings"]=[];s["source_policy"]={"required":["strategy"],"forbidden":["market","document"],"mode":"vector"}
    s["decision"]={"agents":["strategy"]}
    mock=AsyncMock()
    r=run(synthesize(s,Settings(),mock,nodes._extract_sources))
    assert r["quality_status"]=="source_unavailable" and not r["sources"]
    mock.assert_not_awaited()

def test_mixed_end_to_end_revenue_and_strategy(monkeypatch):
    from backend.app.core.config import get_settings
    settings=get_settings().model_copy(update={"unified_synthesis_enabled":False,"claim_aware_enabled":True,"adaptive_retrieval_enabled":True})
    monkeypatch.setattr(nodes,"get_settings",lambda:settings)
    d={"route":"planned","agents":["market","strategy","finance","opportunity"],"rag_mode":"vector","intent":"research"}
    monkeypatch.setattr(router.OllamaService,"generate",AsyncMock(return_value={"content":json.dumps(d)}))
    monkeypatch.setattr(RAGService,"_dense_search",AsyncMock(return_value=[{"source":"guide.pdf#page=4","text":"Measure cash flow and repeat customer purchases.","retrieval_method":"pinecone_dense","source_type":"knowledge_base","score":.9}]))
    monkeypatch.setattr(nodes.ResearchService,"search",AsyncMock(return_value=[{"url":"https://example.com/local","text":"Coconut oil demand is seasonal.","score":.9}]))
    async def ask(prompt,**kw):
        purpose=kw.get("purpose")
        if purpose=="finance_plan":return response('{"operations":[],"missing":[]}')
        if purpose=="claim_review":return response('{"unsupported_ids":[]}')
        return response("R| Compare supplier quotes and pilot repeat purchase offers.")
    monkeypatch.setattr(nodes,"ask",ask)
    r=run(business_graph.ainvoke({"question":"My coconut oil monthly revenue fell from INR 4.5 lakh to 2.8 lakh. Raw material costs increased, retention is poor. Analyze current market, financial losses and give a recovery roadmap.","source_mode":"auto"}))
    assert {"market","strategy","finance"}<=set(r["decision"]["agents"])
    assert "170,000" in r["final_answer"] and "37.7778" in r["final_answer"]
    assert "Compare supplier quotes" in r["final_answer"] and r["quality_status"]=="partial"
    assert {"web","knowledge_base"}<={s["type"] for s in r["sources"]}
