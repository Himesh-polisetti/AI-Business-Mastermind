import asyncio
import json
from unittest.mock import AsyncMock
import pytest
from backend.app.agents import router, nodes
from backend.app.agents.task_plan import Plan, validate_plan, default_plan
from backend.app.agents.graph import business_graph

def decision(route='direct', agents=None, **kw):
    return {'route':route,'request':'Fish business in Vizag','response':'Hello! How can I help?' if route=='direct' else '', 'agents':agents or [],**kw}

def test_direct_bypasses_tools(monkeypatch):
    generate=AsyncMock(side_effect=[
        {"content":json.dumps(decision())},{"content":"Hello! How can I help?"},
        {"content":'{"passes":true,"feedback":""}'},
    ])
    monkeypatch.setattr(router.OllamaService,'generate',generate)
    monkeypatch.setattr(nodes,'worker',AsyncMock(side_effect=AssertionError('No tools expected')))
    result=asyncio.run(business_graph.ainvoke({'question':'hello'}))
    assert result['route']=='direct' and result['routing_method']=='deterministic_direct'
    assert 'business' in result['final_answer']
    assert generate.await_count==0

    # A non-special-cased direct request must still use the model.
    llm_result=asyncio.run(business_graph.ainvoke({'question':'Tell me something encouraging about resilience in family enterprises'}))
    assert llm_result['final_answer']=='Hello! How can I help?'
    assert llm_result['routing_method']=='llm'
    assert [c.kwargs["purpose"] for c in generate.await_args_list]==["router","direct_chat","relevance_check"]

def test_local_search_only(monkeypatch):
    # This fixture uses the previous release's wire protocol; exercise its compatibility switch.
    from backend.app.core.config import get_settings
    legacy_settings = get_settings().model_copy(update={"unified_synthesis_enabled": False})
    monkeypatch.setattr(nodes, "get_settings", lambda: legacy_settings)
    generate=AsyncMock(side_effect=[{'content':json.dumps(decision('agent',['market'],search_queries=['Vizag fish suppliers']))},{'content':'F| Vizag supplier information is supplied [E01].'},{'content':'{"unsupported_ids":[]}'}])
    monkeypatch.setattr(router.OllamaService,'generate',generate)
    search=AsyncMock(return_value=[{'content':'Vizag fish suppliers: supplier information','url':'https://example.org','score':.9}])
    monkeypatch.setattr(nodes.ResearchService,'search',search)
    monkeypatch.setattr(nodes.RAGService,'search',AsyncMock(side_effect=AssertionError('No RAG expected')))
    result=asyncio.run(business_graph.ainvoke({'question':'Check current fish supplier rates and reliability','context':'user: Vizag'}))
    assert result['complexity']=='moderate' and 'Vizag supplier information is supplied [E01]' in result['final_answer']
    assert 1 <= search.await_count <= 2
    assert search.await_args_list[0].args[0] == 'Vizag fish suppliers'
    assert generate.await_count==3

def test_strategy_only(monkeypatch):
    # This fixture uses the previous release's wire protocol; exercise its compatibility switch.
    from backend.app.core.config import get_settings
    legacy_settings = get_settings().model_copy(update={"unified_synthesis_enabled": False})
    monkeypatch.setattr(nodes, "get_settings", lambda: legacy_settings)
    monkeypatch.setattr(router.OllamaService,'generate',AsyncMock(side_effect=[{'content':json.dumps(decision('agent',['strategy'],rag_query='customer retention'))},{'content':'F| The document describes a retention framework [E01].\nR| Test a referral pilot and measure repeat orders.'},{'content':'{"unsupported_ids":[]}'}]))
    monkeypatch.setattr(nodes.RAGService,'search',AsyncMock(return_value=[{'text':'Retention framework','source':'retention.pdf#page=1','retrieval_method':'pinecone_dense'}]))
    monkeypatch.setattr(nodes.ResearchService,'search',AsyncMock(side_effect=AssertionError('No web expected')))
    result=asyncio.run(business_graph.ainvoke({'question':'Which retention playbook works for repeat seafood buyers?'}))
    assert 'Test a referral pilot' in result['final_answer'] and 'retention.pdf#page=1' in result['final_answer']

def test_dependency_and_parallel(monkeypatch):
    d=decision('planned',['market','opportunity'],search_queries=['demand','suppliers'])
    plan=default_plan(d); active=0; peak=0; completed=set()
    async def worker(t,state,prior):
        nonlocal active,peak
        assert set(t['depends_on'])<=completed
        active+=1; peak=max(peak,active)
        await asyncio.sleep(.01)
        active-=1; completed.add(t['id'])
        return {'id':t['id'],'agent':t['agent'],'items':[{'text':t['task']}]}
    monkeypatch.setattr(nodes,'worker',worker)
    result=asyncio.run(nodes.execute({'plan':plan}))
    assert peak==2 and len(result['findings'])==3

def test_cycle_rejected():
    p=Plan.model_validate({'tasks':[{'id':'a','agent':'market','task':'search','depends_on':['a']}]})
    with pytest.raises(ValueError): validate_plan(p,['market'])

def test_missing_evidence_keeps_opportunity(monkeypatch):
    async def worker(t,state,prior):
        if t['agent']=='market': raise RuntimeError('offline')
        return {'id':t['id'],'agent':t['agent'],'items':[{'text':'Preliminary ideas'}]}
    monkeypatch.setattr(nodes,'worker',worker)
    result=asyncio.run(nodes.execute({'plan':default_plan(decision('agent',['market','opportunity']))}))
    assert result['errors'] and result['findings'][0]['agent']=='opportunity'
