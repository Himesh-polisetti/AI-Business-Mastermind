"""Four real local router calls, no Tavily, Pinecone or answer generation."""
import asyncio
import json
import time
from backend.app.agents.router import route
from backend.app.core.config import get_settings

CASES = [
    ("Hello!", "direct", []),
    ("Research current shrimp demand and competitors in Vizag with source links.", "agent", ["market"]),
    ("Use the business knowledge base to recommend customer retention strategies.", "agent", ["strategy"]),
    ("I live in Srikakulam, Andhra Pradesh. I have 3 acres, INR 10 lakh, access to coconut farmers and a small warehouse. Compare five business opportunities with current web research and knowledge-base strategies. Analyze demand, competitors, buyers, costs, profit scenarios, SWOT, risks and a 12-month roadmap. Rank them.", "planned", ["market","strategy","finance","opportunity"]),
]

async def main():
    print("Router model:", get_settings().effective_router_model, flush=True)
    passed = 0
    for question, expected, agents in CASES:
        print("\nTesting:", question, flush=True)
        start = time.monotonic()
        result = await route({"question":question})
        picked = result.get("decision",{}).get("agents",[])
        ok = result["route"] == expected and set(picked) == set(agents)
        passed += ok
        print(json.dumps({"expected":expected, "actual":result["route"],
                          "expected_agents":agents, "agents":picked,
                          "method":result.get("routing_method"),
                          "seconds":round(time.monotonic()-start,1),
                          "pass":ok, "errors":result.get("errors",[])}, indent=2), flush=True)
    print(f"\n{passed}/{len(CASES)} live routing checks passed.")
    if passed != len(CASES):
        raise SystemExit(1)

if __name__ == "__main__":
    asyncio.run(main())
