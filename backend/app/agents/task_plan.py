"""Task IDs (not agent names) allow multiple independent tasks per agent."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from backend.app.agents.router import Agent


class Task(BaseModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,32}$")
    agent: Agent
    task: str = Field(min_length=1, max_length=400)
    depends_on: list[str] = Field(default_factory=list, max_length=8)


class Plan(BaseModel):
    tasks: list[Task] = Field(min_length=1, max_length=8)


def validate_plan(plan: Plan, required: list[str] | set[str]) -> list[dict[str, Any]]:
    tasks = plan.tasks
    ids = {t.id for t in tasks}
    if len(ids) != len(tasks) or {t.agent for t in tasks} != set(required):
        raise ValueError("Plan must cover exactly selected agents with unique task IDs")
    for agent in required:
        limit = 3 if agent == "market" else 2 if agent == "strategy" else 1
        if sum(t.agent == agent for t in tasks) > limit:
            raise ValueError(f"Too many tasks for {agent}")
    done: set[str] = set()
    while len(done) < len(tasks):
        ready = {t.id for t in tasks if t.id not in done and set(t.depends_on) <= done}
        if not ready:
            raise ValueError("Cycle or missing dependency")
        done.update(ready)
    for t in tasks:
        if t.agent == "opportunity" and any(
            x.agent in ("market", "strategy", "finance", "document") and x.id not in t.depends_on for x in tasks
        ):
            raise ValueError("Opportunity must depend on research and finance tasks")
    return [t.model_dump() for t in tasks]


def repair_plan_dependencies(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Best-effort cleanup for minor planner mistakes before falling back."""
    valid_ids = {t.get("id") for t in tasks if isinstance(t, dict) and t.get("id")}
    repaired: list[dict[str, Any]] = []
    research_ids = [
        t["id"] for t in tasks if isinstance(t, dict) and t.get("agent") in ("market", "strategy", "finance", "document") and t.get("id")
    ]
    for raw in tasks:
        if not isinstance(raw, dict):
            continue
        deps = [d for d in (raw.get("depends_on") or []) if d in valid_ids and d != raw.get("id")]
        if raw.get("agent") == "opportunity":
            deps = list(dict.fromkeys(deps + [rid for rid in research_ids if rid != raw.get("id")]))
        repaired.append({**raw, "depends_on": list(dict.fromkeys(deps))})
    return repaired


def default_plan(decision: dict[str, Any]) -> list[dict[str, Any]]:
    tasks: list[Task] = []
    req = (decision.get("request") or "Analyze business request")[:400]
    for agent in decision["agents"]:
        if agent == "market":
            queries = decision.get("search_queries") or [req]
            for query in queries[:3]:
                tasks.append(Task(id=f"t{len(tasks) + 1}", agent=agent, task=query[:400]))
        elif agent != "opportunity":
            task_text = (decision.get("rag_query") if agent == "strategy" else "") or req
            tasks.append(Task(id=f"t{len(tasks) + 1}", agent=agent, task=task_text[:400]))
    if "opportunity" in decision["agents"]:
        tasks.append(
            Task(
                id=f"t{len(tasks) + 1}",
                agent="opportunity",
                task=req,
                depends_on=[t.id for t in tasks],
            )
        )
    return validate_plan(Plan(tasks=tasks), decision["agents"])
