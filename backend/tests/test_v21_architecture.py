"""v2.1 acceptance tests: current unified pipeline, mocked provider, no network."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.app.core.config import Settings
from backend.app.reliability.response_intent import response_intent
from backend.app.reliability.unit_economics import calculate_unit_economics
from backend.app.reliability.unified_synthesis import (
    synthesize,
    parse_sections,
    apply_repairs,
)
from backend.app.agents import nodes, router
from backend.app.agents.graph import business_graph


def wire(title, body):
    return json.dumps({
        "sections": [
            {
                "title": title,
                "markdown": body,
            }
        ]
    })


def reply(content):
    return {"content": content}, False


def accepted():
    return reply('{"issues":[],"missing":[]}')


@pytest.mark.parametrize(
    "question,complexity,depth,fmt",
    [
        ("Hello", "simple", "brief", "natural answer"),
        ("Explain SWOT in depth", "simple", "deep", "natural answer"),
        (
            "Compare alternatives briefly",
            "complex",
            "brief",
            "comparison",
        ),
        ("Give me a workflow", "moderate", "standard", "workflow"),
        ("Give me a 90-day plan", "complex", "deep", "roadmap"),
        ("Summarize my report", "moderate", "standard", "summary"),
        ("Only the result", "complex", "brief", "natural answer"),
    ],
)
def test_depth_and_format(question, complexity, depth, fmt):
    p = response_intent(
        {
            "question": question,
            "complexity": complexity,
        },
        Settings(llm_provider="groq"),
    )

    assert (p.depth, p.format) == (depth, fmt)


# Fixed: isolate cloud and local configurations from .env.
def test_cloud_budget_not_local_context_cap():
    q = {
        "question": "Explain this comprehensively",
        "complexity": "complex",
    }

    cloud_settings = Settings(
        _env_file=None,
        llm_provider="groq",
        cloud_response_max_tokens=5000,
    )

    local_settings = Settings(
        _env_file=None,
        llm_provider="ollama",
        ollama_num_ctx=4096,
    )

    cloud_intent = response_intent(q, cloud_settings)
    local_intent = response_intent(q, local_settings)

    assert cloud_intent.tokens > local_intent.tokens


Q = (
    "Average order value ₹650, gross margin 28%, "
    "delivery cost ₹55 per order, monthly fixed expenses ₹3 lakh, "
    "2,000 monthly orders, CAC ₹300 per new customer, "
    "new customers acquired equal 20% of monthly orders. "
    "Calculate profitability and break-even."
)


def test_typed_finance():
    from decimal import Decimal

    result = calculate_unit_economics(Q)

    values = {
        r["tool"]: r["value"]
        for r in result["results"]
    }

    assert Decimal(values["revenue"]) == 1300000
    assert Decimal(values["gross_profit"]) == 364000
    assert Decimal(values["contribution"]) == 67
    assert Decimal(values["break_even"]) == 4478
    assert Decimal(values["operating_profit"]) == -166000
    assert not result["missing"]


def test_unknown_cac_never_zero():
    result = calculate_unit_economics(
        Q.replace(
            "CAC ₹300 per new customer, "
            "new customers acquired equal 20% of monthly orders.",
            "",
        )
    )

    assert result["missing"]

    assert any(
        "before CAC" in r["title"]
        for r in result["results"]
    )

    assert not any(
        r["tool"] == "contribution"
        for r in result["results"]
    )


def test_mixed_currency_not_guessed():
    assert calculate_unit_economics(
        Q + " Also $500."
    ) is None


def test_ambiguous_price_not_guessed():
    assert calculate_unit_economics(
        Q + " Average order value ₹700."
    ) is None


def state(source_only=False):
    return {
        "question": "Analyze current market in depth and give a roadmap",
        "complexity": "complex",
        "route": "planned",
        "decision": {
            "agents": ["market", "strategy"],
        },
        "source_policy": {
            "required": ["market"] if source_only else [],
            "forbidden": (
                ["strategy", "document"] if source_only else []
            ),
        },
        "findings": [
            {
                "agent": "market",
                "items": [
                    {
                        "text": "Retail demand varies seasonally.",
                        "url": "https://example.org/market",
                        "source_type": "web",
                    }
                ],
            },
            {
                "agent": "strategy",
                "items": [
                    {
                        "text": "Test repeat orders.",
                        "source": "guide.pdf#page=1",
                        "source_type": "knowledge_base",
                    }
                ],
            },
        ],
    }


def execute(s, mock):
    return asyncio.run(
        synthesize(
            s,
            Settings(llm_provider="groq"),
            mock,
            nodes._extract_sources,
        )
    )


def test_long_natural_output_and_one_reviewer():
    text = (
        "Retail demand varies seasonally [E01].\n\n"
        + "A detailed conditional planning paragraph with clear context. "
        * 35
    )

    mock = AsyncMock(
        side_effect=[
            reply(wire("Market", text)),
            accepted(),
        ]
    )

    r = execute(state(), mock)

    assert len(r["final_answer"]) > 1800
    assert "F|" not in r["final_answer"]

    assert r["quality_status"] == "checks_passed"
    assert mock.await_count == 2


def test_repair_only_rejected_section_preserves_valid_content():
    draft = json.dumps({
        "sections": [
            {
                "title": "Market",
                "markdown": "Demand varies [E01].",
            },
            {
                "title": "Plan",
                "markdown": "Invented claim [E99].",
            },
        ]
    })

    mock = AsyncMock(
        side_effect=[
            reply(draft),
            reply(
                '{"issues":[{"id":"S02",'
                '"reason":"Invalid citation"}],"missing":[]}'
            ),
            reply(
                '{"replacements":[{"id":"S02",'
                '"markdown":"Test repeat orders [E02]."}],'
                '"additions":[]}'
            ),
            accepted(),
        ]
    )

    r = execute(state(), mock)

    assert "Demand varies [E01]" in r["final_answer"]
    assert "Test repeat orders [E02]" in r["final_answer"]

    assert "E99" not in r["final_answer"]
    assert r["corrections"] == 1


def test_unknown_citation_never_published_if_repair_fails():
    mock = AsyncMock(
        side_effect=[
            reply(
                wire(
                    "Market",
                    "Invented claim [E99].",
                )
            ),
            accepted(),
            RuntimeError("offline"),
        ]
    )

    r = execute(state(), mock)

    assert "E99" not in r["final_answer"]
    assert r["quality_status"] == "partial"


def test_source_only_reviewer_failure_keeps_allowed_excerpts():
    mock = AsyncMock(
        side_effect=[
            reply(
                wire(
                    "Market",
                    "Fabricated bold assertion [E01].",
                )
            ),
            RuntimeError("offline"),
        ]
    )

    r = execute(state(True), mock)

    assert "Fabricated bold assertion" not in r["final_answer"]
    assert "guide.pdf" not in r["final_answer"]

    assert "Retail demand varies" in r["final_answer"]
    assert r["quality_status"] == "partial"


def test_source_only_missing_blocks_without_generation():
    s = state(True)

    s["findings"] = s["findings"][1:]

    mock = AsyncMock()

    r = execute(s, mock)

    assert r["quality_status"] == "source_unavailable"
    assert mock.await_count == 0


def test_financial_calculation_survives_provider_failure():
    s = state()

    s["findings"].append({
        "agent": "finance",
        "items": [
            {
                "calculation": calculate_unit_economics(Q),
            }
        ],
    })

    s["decision"]["agents"].append("finance")

    r = execute(
        s,
        AsyncMock(side_effect=RuntimeError("quota")),
    )

    assert "4,478" in r["final_answer"]
    assert "166,000" in r["final_answer"]
    assert r["quality_status"] == "partial"


def test_repair_cannot_overwrite_good_sections():
    s = parse_sections(
        wire("Good", "Original")
    )

    with pytest.raises(ValueError):
        apply_repairs(
            '{"replacements":[{"id":"S01",'
            '"markdown":"Changed"}]}',
            s,
            {},
            False,
        )


def test_real_graph_unified_market(monkeypatch):
    generate = AsyncMock(
        side_effect=[
            {
                "content": json.dumps({
                    "route": "agent",
                    "agents": ["market"],
                    "intent": "market",
                    "search_queries": ["grocery market"],
                })
            },
            {
                "content": wire(
                    "Market trends",
                    "Seasonal demand varies [E01].\n\n"
                    "A proposed action is to pilot inventory changes.",
                )
            },
            {
                "content": '{"issues":[],"missing":[]}',
            },
        ]
    )

    monkeypatch.setattr(
        router.OllamaService,
        "generate",
        generate,
    )

    monkeypatch.setattr(
        nodes.ResearchService,
        "search",
        AsyncMock(
            return_value=[
                {
                    "url": "https://example.org/market",
                    "text": "Grocery market seasonal demand varies",
                    "score": 0.9,
                }
            ]
        ),
    )

    r = asyncio.run(
        business_graph.ainvoke({
            "question": "Research latest grocery market trends in depth",
            "source_mode": "web",
        })
    )

    assert r["quality_status"] == "checks_passed"
    assert "pilot inventory" in r["final_answer"]

    assert [
        c.kwargs["purpose"]
        for c in generate.await_args_list
    ] == [
        "router",
        "unified_synthesis",
        "unified_review",
    ]


def test_explicit_demand_decline_and_forecast():
    from decimal import Decimal

    result = calculate_unit_economics(
        Q
        + " Include a 10% reduction in demand and "
        "a 12-month forecast with monthly growth 10%."
    )

    got = {
        r["tool"]: Decimal(r["value"])
        for r in result["results"]
    }

    assert got["scenario_profit"] == -179400

    assert got["forecast_revenue"] > 12 * 1300000

    assert (
        got["forecast_operating_result"]
        > -12 * 166000
    )


def test_groq_429_is_provider_specific_and_not_retried(monkeypatch):
    import httpx

    from backend.app.services import llm
    from pydantic import SecretStr
    from backend.app.reliability.budget import (
        bind_budget,
        reset_budget,
        budget_snapshot,
    )

    settings = Settings(
        llm_provider="groq",
        groq_api_key=SecretStr("mock-only"),
    )

    svc = llm.OllamaService()
    svc.settings = settings

    client = SimpleNamespace(
        post=AsyncMock(
            return_value=httpx.Response(
                429,
                request=httpx.Request(
                    "POST",
                    "https://example.org",
                ),
            )
        )
    )

    monkeypatch.setattr(
        llm,
        "_get_client",
        lambda *a: client,
    )

    async def run():
        token = bind_budget(settings)

        try:
            with pytest.raises(llm.GroqError) as caught:
                await svc.generate([
                    {
                        "role": "user",
                        "content": "test",
                    }
                ])

            assert caught.value.status_code == 429
            assert budget_snapshot()["llm"] == 1

        finally:
            reset_budget(token)

    asyncio.run(run())

    assert client.post.await_count == 1


def test_groq_retry_is_bounded_and_accounted(monkeypatch):
    import httpx

    from backend.app.services import llm
    from pydantic import SecretStr
    from backend.app.reliability.budget import (
        bind_budget,
        reset_budget,
        budget_snapshot,
    )

    settings = Settings(
        llm_provider="groq",
        groq_api_key=SecretStr("mock-only"),
    )

    svc = llm.OllamaService()
    svc.settings = settings

    req = httpx.Request(
        "POST",
        "https://example.org",
    )

    client = SimpleNamespace(
        post=AsyncMock(
            side_effect=[
                httpx.Response(
                    503,
                    request=req,
                ),
                httpx.Response(
                    200,
                    request=req,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "content": "OK",
                                },
                                "finish_reason": "stop",
                            }
                        ]
                    },
                ),
            ]
        )
    )

    monkeypatch.setattr(
        llm,
        "_get_client",
        lambda *a: client,
    )

    async def run():
        token = bind_budget(settings)

        try:
            result = await svc.generate([
                {
                    "role": "user",
                    "content": "test",
                }
            ])

            assert result["content"] == "OK"
            assert budget_snapshot()["llm"] == 2

        finally:
            reset_budget(token)

    asyncio.run(run())

    assert client.post.await_count == 2