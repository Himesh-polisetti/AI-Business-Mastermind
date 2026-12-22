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
    generate=AsyncMock(return_value={'content':json.dumps(decision())})
    monkeypatch.setattr(router.OllamaService,'generate',generate)
    monkeypatch.setattr(nodes,'worker',AsyncMock(side_effect=AssertionError('No tools expected')))
    result=asyncio.run(business_graph.ainvoke({'question':'hello'}))
    assert result['final_answer']=='Hello! How can I help?'
    assert generate.await_count==1

def test_local_search_only(monkeypatch):
    generate=AsyncMock(side_effect=[{'content':json.dumps(decision('agent',['market'],search_queries=['Vizag fish suppliers']))},{'content':'Preliminary advice'}])
    monkeypatch.setattr(router.OllamaService,'generate',generate)
    search=AsyncMock(return_value=[{'content':'Supplier information','url':'https://example.org'}])
    monkeypatch.setattr(nodes.ResearchService,'search',search)
    monkeypatch.setattr(nodes.RAGService,'search',AsyncMock(side_effect=AssertionError('No RAG expected')))
    result=asyncio.run(business_graph.ainvoke({'question':'fish suppliers','context':'user: Vizag'}))
    assert result['complexity']=='moderate' and result['final_answer']=='Preliminary advice'
    search.assert_awaited_once_with('Vizag fish suppliers')
    assert generate.await_count==2

def test_strategy_only(monkeypatch):
    monkeypatch.setattr(router.OllamaService,'generate',AsyncMock(side_effect=[{'content':json.dumps(decision('agent',['strategy'],rag_query='customer retention'))},{'content':'Try a referral pilot'}]))
    monkeypatch.setattr(nodes.RAGService,'search',AsyncMock(return_value=[{'text':'Retention framework'}]))
    monkeypatch.setattr(nodes.ResearchService,'search',AsyncMock(side_effect=AssertionError('No web expected')))
    result=asyncio.run(business_graph.ainvoke({'question':'customer retention strategy'}))
    assert result['final_answer']=='Try a referral pilot'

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
