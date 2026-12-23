import asyncio
from unittest.mock import AsyncMock
from backend.app.agents import nodes
from backend.app.agents.router import Decision


def test_single_specialist_avoids_planner():
    assert Decision(route='planned', request='risks', agents=['strategy']).route == 'agent'


def test_relevance_rejects_old_task(monkeypatch):
    ask = AsyncMock(return_value=({'content':'{"passes":false,"feedback":"Answer risks only"}'}, False))
    monkeypatch.setattr(nodes, 'ask', ask)
    state = {'question':'What are coconut business limitations?', 'final_answer':'Five business opportunities', 'route':'direct'}
    assert asyncio.run(nodes.relevance_check(state))['review_status'] == 'revise'
    result = asyncio.run(nodes.relevance_check({**state, 'corrections':1}))
    assert result['review_status'] == 'failed'
    assert result['sources'] == []
    assert 'coconut business limitations' in ask.call_args.args[0]


def test_review_failure_is_not_verified(monkeypatch):
    ask=AsyncMock(side_effect=RuntimeError('offline'))
    monkeypatch.setattr(nodes, 'ask', ask)
    # A real candidate must exist to reach the semantic reviewer.
    result = asyncio.run(nodes.relevance_check({'question':'risks','route':'direct',
                           'final_answer':'Potential risks include supplier delays.'}))
    assert result == {'review_status':'unavailable','verified':False}
    ask.assert_awaited_once()


def test_empty_answer_requests_repair_before_review(monkeypatch):
    ask=AsyncMock(side_effect=AssertionError('Empty answer should be caught before LLM review.'))
    monkeypatch.setattr(nodes, 'ask', ask)
    result=asyncio.run(nodes.relevance_check({'question':'risks','route':'direct','final_answer':''}))
    assert result['review_status']=='revise'
    assert result['verified'] is False
    assert any('Empty answer' in error for error in result['quality_errors'])
    ask.assert_not_awaited()
