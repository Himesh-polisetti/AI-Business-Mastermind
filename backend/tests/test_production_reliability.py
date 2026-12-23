import asyncio
import json
from unittest.mock import AsyncMock
import pytest
from backend.app.agents import router, nodes
from backend.app.agents.graph import business_graph
from backend.app.reliability.context import resolve_context
from backend.app.reliability.policy import source_policy, capability_hints
from backend.app.reliability.evidence import evidence_rows, source_errors, citation_errors
from backend.app.services.rag import RAGService
from backend.app.services.rag_selector import select_rag_strategy

def run(coro): return asyncio.run(coro)

def direct(): return {"content":json.dumps({"route":"direct","agents":[],"intent":"clarification"})}

@pytest.mark.parametrize("q,mode,required,forbidden",[
    ("Using the internal knowledge base only, explain opportunity screening. Do not use web search.","auto",{"strategy"},{"market"}),
    ("Search Pinecone for relevant passages", "auto", {"strategy"}, set()),
    ("Explain retention without RAG","auto",set(),{"strategy"}),
    ("Find suppliers without using web search","auto",set(),{"market"}),
    ("Explain working capital","vector",{"strategy"},{"market","document"}),
    ("Find sources","web",{"market"},{"strategy","document"}),
    ("Summarize my file","document",{"document"},{"market","strategy"}),
])
def test_source_policy(q,mode,required,forbidden):
    policy=source_policy(q,mode)
    assert required <= set(policy.required)
    assert forbidden <= set(policy.forbidden)

def test_source_conflict():
    assert source_policy("Use web search", "knowledge").conflict
    assert source_policy("Use Pinecone. Do not use Pinecone.").conflict

def test_pending_followup():
    state={"question":"Vizag","context":"user: Analyze current weather and market competition\nassistant: Which city or district should I use?"}
    task=resolve_context(state)
    assert task.continuation and "weather" in task.resolved and "Vizag" in task.resolved
    assert "market" in capability_hints(task.resolved,state,source_policy(task.resolved)) or "market" in capability_hints("current weather in Vizag",state,source_policy(task.resolved))

def test_new_topic_does_not_carry_prior_constraints():
    task=resolve_context({"question":"What is working capital?","context":"user: Use Pinecone to compare coconut processing businesses\nassistant: Here are five ideas."})
    assert not task.continuation and task.resolved=="What is working capital?"
    assert not source_policy(task.resolved).required

@pytest.mark.parametrize("q,agent",[
    ("Current shrimp prices in Andhra Pradesh","market"),
    ("How do I retain customers?","strategy"),
    ("Using the internal knowledge base only, explain business screening. Do not use web search.","strategy"),
])
def test_under_routing_repaired(monkeypatch,q,agent):
    monkeypatch.setattr(router.OllamaService,"generate",AsyncMock(return_value=direct()))
    r=run(router.route({"question":q}))
    assert agent in r["decision"]["agents"] and r["route"]=="agent"

def test_invalid_document_never_runs(monkeypatch):
    response={"content":json.dumps({"route":"agent","agents":["document"]})}
    monkeypatch.setattr(router.OllamaService,"generate",AsyncMock(return_value=response))
    r=run(router.route({"question":"Explain pricing"}))
    assert "document" not in r["decision"]["agents"]

def test_policy_still_routes_when_model_fails(monkeypatch):
    monkeypatch.setattr(router.OllamaService,"generate",AsyncMock(side_effect=RuntimeError("offline")))
    r=run(router.route({"question":"Explain opportunity screening","source_mode":"vector"}))
    assert r["decision"]["rag_mode"]=="vector" and r["routing_method"]=="policy_fallback"

def test_vector_only_calls_dense(monkeypatch):
    dense=AsyncMock(return_value=[{"text":"Relevant","source":"a.pdf#page=3","retrieval_method":"pinecone_dense"}])
    monkeypatch.setattr(RAGService,"_dense_search",dense)
    hybrid=AsyncMock(side_effect=AssertionError("Hybrid forbidden"))
    monkeypatch.setattr(RAGService,"_hybrid_once",hybrid)
    result=run(RAGService().search_adaptive("question",requested_mode="vector"))
    assert result["strategy"]=="vector" and result["items"]
    dense.assert_awaited_once()
    hybrid.assert_not_awaited()

def test_graph_selection_is_graph_only():
    mode=select_rag_strategy("relationships",requested_mode="graph")
    assert mode.use_graph and not mode.use_hybrid

def test_evidence_validation():
    rows=evidence_rows([{"agent":"strategy","items":[{"source":"a.pdf#page=5","text":"Market demand","retrieval_method":"pinecone_dense","metadata":{"page_number":5}}]}])
    policy=source_policy("Use Pinecone only").dump()
    assert not source_errors(policy,rows)
    assert source_errors(policy,[])
    assert citation_errors("Invented [E99]",rows,True,["strategy"])
    assert not citation_errors("Market demand [E01]",rows,True,["strategy"])
    assert citation_errors("Source https://invented.invalid [E01]",rows,True)

def test_prohibited_worker_never_invokes_web(monkeypatch):
    web=AsyncMock()
    monkeypatch.setattr(nodes.ResearchService,"search",web)
    with pytest.raises(RuntimeError,match="blocked"):
        run(nodes.worker({"id":"t1","task":"search","agent":"market"},{"source_policy":{"forbidden":["market"]}},[]))
    web.assert_not_awaited()

def test_end_to_end_vector_policy(monkeypatch):
    # This fixture uses the previous release's wire protocol; exercise its compatibility switch.
    from backend.app.core.config import get_settings
    legacy_settings = get_settings().model_copy(update={"unified_synthesis_enabled": False})
    monkeypatch.setattr(nodes, "get_settings", lambda: legacy_settings)
    response=AsyncMock(side_effect=[direct(),{"content":"F| The screening document advises evaluating customer demand [E01]."},{"content":'{"unsupported_ids":[]}'}])
    monkeypatch.setattr(router.OllamaService,"generate",response)
    dense=AsyncMock(return_value=[{"text":"Evaluate customer demand","source":"screening.pdf#page=4","retrieval_method":"pinecone_dense","source_type":"knowledge_base","score":.9}])
    monkeypatch.setattr(RAGService,"_dense_search",dense)
    web=AsyncMock()
    monkeypatch.setattr(nodes.ResearchService,"search",web)
    r=run(business_graph.ainvoke({"question":"Explain screening","source_mode":"vector"}))
    assert r["rag_strategy"]=="vector" and r["review_status"]=="passed"
    assert "screening.pdf#page=4" in r["final_answer"]
    web.assert_not_awaited()
    assert 1 <= dense.await_count <= 2

def test_missing_required_source_fails_closed(monkeypatch):
    monkeypatch.setattr(router.OllamaService,"generate",AsyncMock(return_value=direct()))
    monkeypatch.setattr(RAGService,"_dense_search",AsyncMock(return_value=[]))
    r=run(business_graph.ainvoke({"question":"Explain screening","source_mode":"vector"}))
    assert r["quality_status"]=="source_unavailable" and not r["sources"]
    assert "cannot answer" in r["final_answer"].lower()

def test_truncated_response_repaired(monkeypatch):
    monkeypatch.setattr(nodes,"ask",AsyncMock(side_effect=AssertionError("No judge needed for known truncation")))
    result=run(nodes.relevance_check({"route":"direct","question":"Explain","answer_truncated":True,"final_answer":"Partial"}))
    assert result["review_status"]=="revise"

def test_review_outage_strict_preserves_only_raw_evidence(monkeypatch):
    monkeypatch.setattr(nodes,"ask",AsyncMock(side_effect=RuntimeError("offline")))
    rows=[{"id":"E01","source":"a.pdf","agent":"strategy","text":"A"}]
    state={"route":"agent","question":"Use KB","source_policy":{"strict":True,"required":["strategy"]},"evidence_records":rows,"final_answer":"A [E01]","corrections":1}
    r=run(nodes.relevance_check(state))
    assert r["review_status"]=="partial"
    assert "retrieved excerpts" in r["final_answer"] and "[E01]" in r["final_answer"]
    assert "not a verified conclusion" in r["final_answer"]

def test_limiter_window():
    from backend.app.reliability.security import AdmissionLimiter
    limiter=AdmissionLimiter(2)
    assert limiter.allow("a",0) and limiter.allow("a",1)
    assert not limiter.allow("a",2)
    assert limiter.allow("b",2) and limiter.allow("a",60)

def test_agentic_rag_bounded_iterations(monkeypatch):
    hits=[{"text":"limited unrelated context","source":"a.pdf#page=1","retrieval_method":"pinecone_dense"}]
    retrieve=AsyncMock(return_value=(hits,{"dense_count":1,"bm25_count":0}))
    monkeypatch.setattr(RAGService,"_hybrid_once",retrieve)
    result=run(RAGService().search_adaptive("cold chain regulation customer demand",requested_mode="agentic_hybrid"))
    assert 1 <= result["iterations"] <= 3
    assert retrieve.await_count==result["iterations"]

def test_graph_retrieval_real_sqlite(tmp_path, monkeypatch):
    from backend.app.services.knowledge_graph import KnowledgeGraphStore, extract_relations
    graph=KnowledgeGraphStore(tmp_path/"graph.sqlite")
    nodes_, edges=extract_relations("CGTMSE supports MSME units with collateral-free loans.","sample.pdf#page=4")
    graph.add_document_graph(entities=nodes_,relations=edges)
    service=RAGService()
    service._kg=graph
    dense=AsyncMock(side_effect=AssertionError("graph-only should not use dense"))
    monkeypatch.setattr(service,"_dense_search",dense)
    result=run(service.search_adaptive("How does CGTMSE support MSME?",requested_mode="graph"))
    assert result["graph_hits"]>=1
    assert result["items"][0]["source"]=="sample.pdf#page=4"
    dense.assert_not_awaited()

def test_financial_calculation_no_llm_recomputation(monkeypatch):
    mock=AsyncMock(return_value=direct())
    monkeypatch.setattr(router.OllamaService,"generate",mock)
    r=run(business_graph.ainvoke({"question":"Calculate profit","financial_inputs":{"price":50,"variable_cost":30,"fixed_cost":1000,"units":100,"investment":2000}}))
    assert r["quality_status"]=="calculation_only" and "1,000.00" in r["final_answer"]
    assert mock.await_count==1
