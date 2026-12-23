"""v1.7 regressions for the user-reported all-or-nothing failure."""
import asyncio
import json
import time
from unittest.mock import AsyncMock
import pytest
from backend.app.agents import nodes, router
from backend.app.agents.graph import business_graph
from backend.app.core.config import Settings
from backend.app.core.telemetry import bind_emitter, reset_emitter
from backend.app.reliability.synthesis import adaptive_synthesis
from backend.app.reliability.section_planner import plan_sections, select_evidence
from backend.app.reliability.evidence import evidence_rows
from backend.app.reliability.policy import source_policy
from backend.app.reliability.validation import deterministic_review
from backend.app.services.rag import RAGService

def run(coro): return asyncio.run(coro)

def state():
    return {"question":"Compare current market conditions and customer retention strategies for a struggling firm.",
            "complexity":"complex","route":"planned","decision":{"agents":["market","strategy"],"rag_mode":"vector"},
            "findings":[{"id":"M","agent":"market","items":[{"url":"https://example.com/local","text":"Local demand is seasonal."}]},
                        {"id":"S","agent":"strategy","items":[{"source":"guide.pdf#page=4","text":"Measure retention with repeat purchase rate.","retrieval_method":"pinecone_dense"}]}],
            "source_policy":{"mode":"vector","required":["market","strategy"]},"stream_tokens":True}

def model_result(text, truncated=False): return ({"content":text,"truncated":truncated},False)

async def invoke(s, mock, settings=None):
    events=[]
    async def emit(event,payload): events.append((event,payload))
    token=bind_emitter(emit)
    try:
        result=await adaptive_synthesis(s, settings or Settings(), mock, nodes._extract_sources)
        return result, events
    finally: reset_emitter(token)

def test_section_plan_bounded_to_selected_research():
    s=state()
    s["decision"]["agents"]=["market","strategy","document","opportunity","finance"]
    plan=plan_sections(s,4)
    assert len(plan)==4 and len({a for x in plan for a in x.agents})==5
    assert plan[-1].agents==("opportunity",)
    assert len(plan_sections(state(),4))==2

def test_evidence_selection_stable_ids():
    s=state(); rows=evidence_rows(s["findings"],24000)
    p=plan_sections(s)
    assert [r["id"] for r in select_evidence(p[0],rows,s["question"],1800)]==["E01"]
    assert [r["id"] for r in select_evidence(p[1],rows,s["question"],1800)]==["E02"]

def test_invalid_citations_and_truncation_require_repair():
    rows=evidence_rows(state()["findings"],24000)
    assert deterministic_review("Unsupported [E99]",rows,("market",),False).status=="repair"
    assert deterministic_review("Market [E01]",rows,("market",),True).status=="repair"
    assert deterministic_review("Market [E01]",rows,("market",),False).status=="pass"
    assert deterministic_review("Market https://bad.invalid [E01]",rows,("market",),False).status=="repair"

def test_all_sections_pass_and_stream_once():
    mock=AsyncMock(side_effect=[model_result("Demand is seasonal [E01]."),model_result('{"passes":true,"feedback":""}'),
                                model_result("Measure repeat purchase rate [E02]."),model_result('{"passes":true,"feedback":""}')])
    r,events=run(invoke(state(),mock))
    assert r["quality_status"]=="checks_passed" and r["section_pipeline_complete"]
    assert "guide.pdf#page=4" in r["final_answer"] and "https://example.com/local" in r["final_answer"]
    assert [e["id"] for kind,e in events if kind=="section"]==["S01","S02"]
    assert not any(kind=="token" for kind,e in events)
    assert r["corrections"]==0

def test_rejection_of_second_section_preserves_first_and_quotes_evidence():
    mock=AsyncMock(side_effect=[model_result("Demand is seasonal [E01]."),model_result('{"passes":true,"feedback":""}'),
                                model_result("Fabrication [E99]."),model_result("Still fabricated [E99].")])
    r,events=run(invoke(state(),mock))
    assert r["quality_status"]=="partial" and r["corrections"]==1
    assert "Demand is seasonal [E01]" in r["final_answer"]
    assert "Measure retention with repeat purchase rate." in r["final_answer"]
    assert "Still fabricated" not in r["final_answer"] and "Fabrication" not in r["final_answer"]
    assert [e["status"] for kind,e in events if kind=="section"]==["pass","partial"]
    assert mock.await_count==4

def test_semantic_reviewer_rejects_only_own_section():
    mock=AsyncMock(side_effect=[model_result("Made up [E01]."),model_result('{"passes":false,"feedback":"Unsupported claim"}'),
                                model_result("Still unsupported [E01]."),model_result('{"passes":false,"feedback":"Wrong"}'),
                                model_result("Measure repeat purchases [E02]."),model_result('{"passes":true,"feedback":""}')])
    r,_=run(invoke(state(),mock))
    assert r["quality_status"]=="partial" and "Made up" not in r["final_answer"]
    assert "Measure repeat purchases [E02]" in r["final_answer"]
    assert r["sections"][0]["status"]=="partial"

def test_reviewer_outage_no_generated_draft_exposed():
    mock=AsyncMock(side_effect=[model_result("Unsupported generated text [E01]."),RuntimeError("offline"),
                                model_result("Measure repeat purchases [E02]."),model_result('{"passes":true,"feedback":""}')])
    r,_=run(invoke(state(),mock))
    assert "Unsupported generated text" not in r["final_answer"]
    assert "Local demand is seasonal." in r["final_answer"]
    assert r["quality_status"]=="partial"

def test_missing_strategy_does_not_discard_market():
    s=state(); s["findings"]=s["findings"][:1]
    mock=AsyncMock(side_effect=[model_result("Demand is seasonal [E01]."),model_result('{"passes":true,"feedback":""}')])
    r,_=run(invoke(s,mock))
    assert r["quality_status"]=="partial" and "Demand is seasonal [E01]" in r["final_answer"]
    assert "strategy evidence unavailable" in r["final_answer"]
    assert mock.await_count==2

def test_forbidden_evidence_not_emitted():
    s=state(); s["source_policy"]["forbidden"]=["market"]
    mock=AsyncMock()
    r,events=run(invoke(s,mock))
    assert r["quality_status"]=="source_unavailable" and not r["sources"]
    assert not events and mock.await_count==0

def test_expired_budget_gives_only_original_evidence():
    s=state(); s["request_deadline"]=time.monotonic()-1
    mock=AsyncMock()
    r,_=run(invoke(s,mock))
    assert r["quality_status"]=="partial" and "time budget" in r["final_answer"]
    assert mock.await_count==0

def test_deterministic_only_not_claimed_as_semantic_pass():
    mock=AsyncMock(side_effect=[model_result("Demand is seasonal [E01]."),model_result("Repeat purchases [E02].")])
    r,_=run(invoke(state(),mock,Settings(section_review_mode="deterministic")))
    assert r["quality_status"]=="partial"
    assert all(x["status"]=="limited" for x in r["sections"])

def test_agentic_vector_no_local_tools(monkeypatch):
    dense=AsyncMock(return_value=[{"text":"unrelated","source":"guide.pdf#page=4","retrieval_method":"pinecone_dense","score":.3}])
    monkeypatch.setattr(RAGService,"_dense_search",dense)
    hybrid=AsyncMock(side_effect=AssertionError("No BM25"))
    graph=AsyncMock(side_effect=AssertionError("No graph"))
    monkeypatch.setattr(RAGService,"_hybrid_once",hybrid); monkeypatch.setattr(RAGService,"_graph_search",graph)
    r=run(RAGService().search_adaptive("customer retention operational risk",requested_mode="agentic_vector"))
    assert r["strategy"]=="agentic_vector" and 1<=r["iterations"]<=2
    assert dense.await_count==r["iterations"] and len(r["items"])==1
    hybrid.assert_not_awaited(); graph.assert_not_awaited()

def test_knowledge_policy_vector_and_legacy_explicit():
    assert source_policy("Explain screening","knowledge").mode=="vector"
    assert source_policy("Explain screening","agentic").mode=="agentic_vector"
    assert source_policy("Explain relationships","graph").mode=="graph"
    assert source_policy("Use graph RAG","knowledge").conflict

def test_live_graph_mock_end_to_end_both_sources(monkeypatch):
    # Historical compatibility path: v2 default is tested separately.
    from backend.app.core.config import get_settings
    settings=get_settings().model_copy(update={"unified_synthesis_enabled":False,"claim_aware_enabled":False,"adaptive_retrieval_enabled":False})
    monkeypatch.setattr(nodes,"get_settings",lambda:settings)
    decision={"route":"planned","agents":["market","strategy"],"rag_mode":"vector","intent":"research"}
    monkeypatch.setattr(router.OllamaService,"generate",AsyncMock(return_value={"content":json.dumps(decision)}))
    monkeypatch.setattr(RAGService,"_dense_search",AsyncMock(return_value=[{"source":"guide.pdf#page=4","text":"Measure repeat purchases.","retrieval_method":"pinecone_dense"}]))
    monkeypatch.setattr(nodes.ResearchService,"search",AsyncMock(return_value=[{"url":"https://example.com/local","text":"Demand is seasonal."}]))
    async def ask(prompt,**kwargs):
        if kwargs.get("purpose")=="section_review": return model_result('{"passes":true,"feedback":""}')
        assert kwargs.get("purpose")=="section_synthesis"
        # IDs depend on actual planner task order, not assumed.
        import re
        id_=re.search(r'"id": "(E\d+)"',prompt).group(1)
        return model_result("Evidence-based observation ["+id_+"].")
    monkeypatch.setattr(nodes,"ask",ask)
    r=run(business_graph.ainvoke({"question":"Use Pinecone and use web search to compare current demand and retention strategies."}))
    assert r["route"]=="planned" and r["rag_strategy"]=="vector"
    assert r["section_pipeline_complete"] and r["quality_status"]=="checks_passed"
    assert len(r["sections"])==2 and len(r["sources"])==2

def test_sse_section_survives_global_timeout(client, monkeypatch):
    from backend.app.api.routes import chat
    from backend.app.core.telemetry import emit_event
    async def graph(*args,**kwargs):
        yield {"supervisor":{"route":"planned","complexity":"complex"}}
        await emit_event("section",{"id":"S01","status":"pass","text":"## Market\nDemand [E01]","with_references":"## Market\nDemand [E01]\n\n- [E01] example.pdf"})
        raise TimeoutError()
    monkeypatch.setattr(chat.business_graph,"astream",graph)
    r=client.post("/api/v1/chat/stream",json={"question":"a complex question"},headers={"Accept":"text/event-stream"})
    assert r.status_code==200
    events=[(part.splitlines()[0],json.loads(part.splitlines()[1][6:])) for part in r.text.split("\n\n") if part.startswith("event: ")]
    assert any(name=="event: section" for name,p in events)
    data=next(p for name,p in events if name=="event: done")
    assert data["quality_status"]=="partial"
    assert "Demand [E01]" in data["answer"] and "remaining sections" in data["answer"]
    assert "example.pdf" in data["answer"]
