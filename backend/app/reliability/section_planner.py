"""Bounded response plan derived from actual specialist tasks; no extra LLM call."""
from dataclasses import dataclass
import json
import re
from typing import Any

@dataclass(frozen=True)
class Section:
    id: str
    title: str
    agents: tuple[str, ...]
    scope: str

LABELS = {
    "market": ("Market and current conditions", "Current conditions, demand, competition or other requested external facts."),
    "strategy": ("Diagnosis and business strategy", "Apply relevant internal frameworks and address requested strategic problems."),
    "document": ("Document findings", "Answer the requested document-specific questions using supplied excerpts."),
    "finance": ("Financial analysis", "Address requested economics, calculations, assumptions and missing inputs."),
    "opportunity": ("Recommendation and execution", "Synthesize prior evidence for the requested alternatives, ranking, tradeoffs or implementation plan."),
}

def plan_sections(state: dict[str, Any], maximum: int = 4) -> list[Section]:
    selected = set((state.get("decision") or {}).get("agents", ()))
    if not selected:
        selected = {f.get("agent") for f in state.get("findings", ())}
    groups = [(a,) for a in ("document", "market", "strategy", "finance", "opportunity") if a in selected]
    if len(groups) > maximum:
        # Merge adjacent evidence-oriented groups, not a new deliverable.
        groups[0:2] = [groups[0] + groups[1]]
    while len(groups) > maximum:
        groups[-2:] = [groups[-2] + groups[-1]]
    result = []
    for i, agents in enumerate(groups):
        tasks = [str(t.get("task", ""))[:400] for t in state.get("plan", ()) if t.get("agent") in agents]
        title = " / ".join(LABELS[a][0] for a in agents)
        scope = " ".join(LABELS[a][1] for a in agents)
        if tasks: scope += " Research task focus: " + " | ".join(tasks)[:650]
        result.append(Section(f"S{i+1:02}", title, agents, scope))
    return result

def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", s.lower()))

def select_evidence(section: Section, rows: list[dict], question: str, budget: int) -> list[dict]:
    """Preserve global evidence IDs; prioritize the section's agents, then related data."""
    focus = _tokens(question + " " + section.scope)
    relevant = set(section.agents)
    if "opportunity" in relevant or "finance" in relevant:
        relevant.update(("market", "strategy", "document", "finance"))
    candidates = [r for r in rows if r["agent"] in relevant]
    # Put one row for each primary source first to avoid dropping all of one agent.
    first = []
    for agent in section.agents:
        options = [r for r in candidates if r["agent"] == agent and (r.get("source") or r.get("calculation") is not None)]
        if options:
            first.append(max(options, key=lambda r: len(focus & _tokens(r.get("text", "")))))
    ordered = first + sorted(candidates, key=lambda r: (r["agent"] in section.agents, r.get("calculation") is not None,
                            len(focus & _tokens(r.get("text", "")))), reverse=True)
    chosen = []
    for row in ordered:
        if any(r["id"] == row["id"] for r in chosen):
            continue
        for width in (750, 450, 220, 100):
            copy = {**row, "text": str(row.get("text", ""))[:width]}
            if len(json.dumps(chosen+[copy], ensure_ascii=False)) <= budget:
                chosen.append(copy)
                break
    return chosen
