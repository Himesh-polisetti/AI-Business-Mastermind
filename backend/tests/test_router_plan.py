import pytest
from backend.app.agents.router import Decision
from backend.app.agents.task_plan import default_plan, Plan, validate_plan

def test_direct():
    assert Decision(route='direct',request='hello',response='Hi').agents==[]

def test_direct_response_normalization():
    decision = Decision(
        route="direct",
        request="hello",
        response="Hi",
        agents=["market"],
        search_queries=["unnecessary search"],
        rag_query="unnecessary retrieval"
    )

    assert decision.route == "direct"
    assert decision.response == "Hi"
    assert decision.agents == []
    assert decision.search_queries == []
    assert decision.rag_query == ""

def test_parallel_plan():
    d=Decision(route='planned',request='fish in Vizag',agents=['market','opportunity'],search_queries=['demand','suppliers'])
    p=default_plan(d.model_dump()); assert len(p)==3 and p[2]['depends_on']==['t1','t2']

def test_cycle():
    with pytest.raises(ValueError): validate_plan(Plan.model_validate({'tasks':[{'id':'a','agent':'market','task':'search','depends_on':['a']}]}),['market'])
