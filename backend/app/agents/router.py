
"""Adaptive LLM router with validation and controlled recovery."""

import json
import logging
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from backend.app.services.llm import OllamaService
from backend.app.core.config import get_settings


log = logging.getLogger("uvicorn.error")


Agent = Literal[
    "market",
    "strategy",
    "finance",
    "document",
    "opportunity"
]


class Decision(BaseModel):

    route: Literal["direct", "agent", "planned"]

    response: str = ""

    request: str = Field(
        min_length=1,
        max_length=3000
    )

    agents: list[Agent] = Field(
        default_factory=list,
        max_length=5
    )

    search_queries: list[str] = Field(
        default_factory=list,
        max_length=4
    )

    rag_query: str = ""

    @model_validator(mode="after")
    def validate_route(self):

        self.response = self.response.strip()

        self.agents = list(
            dict.fromkeys(self.agents)
        )

        self.search_queries = list(
            dict.fromkeys(
                query.strip()
                for query in self.search_queries
                if query.strip()
            )
        )

        # Direct conversations never require tools.
        # A missing answer can be generated later.
        if self.route == "direct":

            self.agents = []
            self.search_queries = []
            self.rag_query = ""

            return self

        if not self.agents:
            raise ValueError(
                "Research routes require at least one agent"
            )

        # Escalate to planning only when necessary.
        if self.route == "agent" and len(self.agents) > 2:
            self.route = "planned"

        return self


PROMPT = """
You are AI Business Mastermind.

You are a friendly business assistant and intelligent
router responsible for selecting the minimum sufficient
execution path for the user's request.

Understand the latest message first.

Use conversation history only when relevant.
Understand spelling mistakes and natural language.
Never invent missing user information.

AVAILABLE ROUTES:

1. direct

Use for:
- Greetings and casual conversations.
- General questions.
- Basic business concepts.
- General brainstorming.
- Natural clarification.
- Users who want to start a business but have not
  provided enough details for personalized research.

Respond naturally and helpfully.

If a user wants to start a business, encourage them
and ask about relevant interests, skills, budget,
location or resources.

Do not refuse to brainstorm because external
evidence is unavailable.

For direct:
- agents must be an empty list.
- search_queries must be an empty list.
- rag_query must be empty.
- response should contain a helpful answer when possible.

2. agent

Use when one or two specialized agents are sufficient.

Available agents:

market:
    Current information, local markets, demand,
    competition, suppliers, prices and market trends.
    Uses Tavily web search.

strategy:
    Marketing, customer acquisition, customer retention,
    business growth, operations and business frameworks.
    Uses Pinecone knowledge retrieval.

finance:
    Investment, revenue, expenses, profit,
    break-even and financial calculations.

document:
    Analysis of an uploaded business document.

opportunity:
    Discover, compare and evaluate business opportunities.

Use only the agents necessary for the question.

3. planned

Use only for complex, multi-step requests that require
task decomposition and coordination between agents.

A comprehensive feasibility analysis involving demand,
suppliers, competition, strategy and profitability
should include market, strategy, finance and opportunity.

Do not select planned for ordinary conversations
or simple research requests.

TOOL SELECTION:

- Current or location-specific facts require market.
- Specialized business strategies require strategy.
- Financial calculations require finance.
- Uploaded report analysis requires document.
- Local business opportunity evaluation may require
  market and opportunity together.

Generate targeted standalone search queries containing
the known location and industry when market is selected.

Generate a focused rag_query when strategy is selected.

The request field must restate the user's latest request
using relevant conversation information.

Never fabricate statistics, sources, user information
or guaranteed profits.

Return only the structured JSON decision.

EXAMPLES:

User: hello how its goin

{
    "route": "direct",
    "response": "Hey! I'm doing well. How can I help you today?",
    "request": "Casual greeting",
    "agents": [],
    "search_queries": [],
    "rag_query": ""
}

User: i wanna start a bussiness

{
    "route": "direct",
    "response": "Wonderful! Do you have a business idea in mind, or would you like me to suggest opportunities based on your skills and interests?",
    "request": "Help the user explore starting a business",
    "agents": [],
    "search_queries": [],
    "rag_query": ""
}

User: what is SWOT analysis

{
    "route": "direct",
    "response": "SWOT analysis evaluates Strengths, Weaknesses, Opportunities and Threats to support business decisions.",
    "request": "Explain SWOT analysis",
    "agents": [],
    "search_queries": [],
    "rag_query": ""
}

User: major markets in Vizag

{
    "route": "agent",
    "response": "",
    "request": "Identify major markets in Visakhapatnam",
    "agents": ["market"],
    "search_queries": [
        "Major commercial markets in Visakhapatnam",
        "Visakhapatnam wholesale and retail markets"
    ],
    "rag_query": ""
}

User: how can I attract customers to my fish shop

{
    "route": "agent",
    "response": "",
    "request": "Develop customer acquisition strategies for a fish shop",
    "agents": ["strategy"],
    "search_queries": [],
    "rag_query": "Customer acquisition strategies for small seafood retail businesses"
}

User: Analyze demand, suppliers, competition, strategy
and profitability for a fish business in Vizag with
a budget of 2 lakh.

{
    "route": "planned",
    "response": "",
    "request": "Evaluate fish business feasibility in Visakhapatnam with a budget of INR 200000",
    "agents": [
        "market",
        "strategy",
        "finance",
        "opportunity"
    ],
    "search_queries": [
        "Visakhapatnam seafood market demand",
        "Visakhapatnam fish wholesale suppliers",
        "Vizag fish retail competition"
    ],
    "rag_query": "Seafood retail business feasibility and operations"
}
"""


async def route(state):

    settings = get_settings()

    question = state["question"]

    service = OllamaService()

    decision = None

    last_error = None

    user_context = {
        "latest": question[:3000],
        "history": state.get("context", "")[-2000:],
        "attachment_present": bool(
            state.get("document")
        ),
        "confirmed_finance": bool(
            state.get("financial_inputs")
        )
    }

    messages = [
        {
            "role": "system",
            "content": PROMPT
        },
        {
            "role": "user",
            "content": json.dumps(
                user_context,
                ensure_ascii=False
            )
        }
    ]

    # Try the lightweight router first.
    # Use the primary model only if routing fails.
    models = list(dict.fromkeys([
        settings.ollama_secondary_model,
        settings.ollama_primary_model
    ]))

    for model in models:

        try:

            log.info(
                "[ROUTER] Attempt using model: %s",
                model
            )

            result = await service.generate(
                messages,
                model=model,
                num_predict=800,
                schema=Decision.model_json_schema()
            )

            if result.get("truncated"):
                raise ValueError(
                    "Truncated routing decision"
                )

            candidate = Decision.model_validate_json(
                result["content"]
            )

            decision = candidate

            log.info(
                "[ROUTER] Valid decision: %s",
                decision.route
            )

            break

        except Exception as exc:

            last_error = exc

            log.exception(
                "[ROUTER] Model %s failed: %s",
                model,
                exc
            )

    # Recover safely when both routing models fail.
    if decision is None:

        log.error(
            "[ROUTER] All routing attempts failed: %s",
            last_error
        )

        required_agents = []

        if state.get("document"):
            required_agents.append("document")

        if state.get("financial_inputs"):
            required_agents.append("finance")

        if required_agents:

            decision = Decision(
                route="agent",
                request=question[:3000],
                agents=required_agents
            )

        else:

            return {
                "route": "fallback",
                "complexity": "simple",
                "intent": "chat",
                "resolved_request": question,
                "errors": [
                    "Routing unavailable; live research was not performed."
                ]
            }

    # Preserve required agents without discarding
    # other agents selected by the router.
    required_agents = []

    if state.get("document"):
        required_agents.append("document")

    if state.get("financial_inputs"):
        required_agents.append("finance")

    if required_agents:

        agents = list(dict.fromkeys(
            decision.agents + required_agents
        ))

        selected_route = (
            "planned"
            if decision.route == "planned" or len(agents) > 2
            else "agent"
        )

        decision = Decision(
            route=selected_route,
            request=decision.request,
            agents=agents,
            search_queries=decision.search_queries,
            rag_query=decision.rag_query
        )

    complexity_map = {
        "direct": "simple",
        "agent": "moderate",
        "planned": "complex"
    }

    log.info(
        "[ROUTER] Route=%s | Complexity=%s | Agents=%s",
        decision.route,
        complexity_map[decision.route],
        decision.agents
    )

    for query in decision.search_queries:

        log.info(
            "[ROUTER] Search query: %s",
            query
        )

    if decision.rag_query:

        log.info(
            "[ROUTER] RAG query: %s",
            decision.rag_query
        )

    return {
        "route": decision.route,
        "complexity": complexity_map[decision.route],
        "intent": decision.route,
        "decision": decision.model_dump(),
        "resolved_request": decision.request
    }
