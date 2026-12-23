"""Request-scoped evidence IDs, source policy verification and citation checks."""
import re
import json
from backend.app.reliability.finance import has_calculated_results
from typing import Any
from backend.app.reliability.retrieval import focus_excerpt, text_key, source_identity, source_hint, select_diverse

def evidence_rows(findings: list[dict], budget: int = 6400, *, question: str = "") -> list[dict]:
    candidates, seen = [], set()
    for rank in range(12):
        for finding in findings:
            items = finding.get("items") or []
            if rank >= len(items): continue
            item = items[rank]
            source = item.get("source") or item.get("url")
            content = str(item.get("text") or item.get("content") or "")
            calculation = item.get("calculation")
            if calculation is not None and not has_calculated_results(calculation):
                # Missing-input records are not numerical evidence; synthesis keeps
                # the original diagnostic separately.
                calculation = None
            key = (finding["agent"], source_identity(item), text_key(item), str(calculation), item.get("source_type"))
            if key in seen or not (content or calculation): continue
            row = {"agent":finding["agent"], "source":source,
                   "method":item.get("retrieval_method"), "source_type":item.get("source_type"), "text":focus_excerpt(content, question, 950)}
            if calculation is not None: row["calculation"] = calculation
            if item.get("evidence_scope"): row["scope"] = item["evidence_scope"]
            hint = item.get("source_hint") or source_hint(item)
            if hint: row["source_hint"] = hint
            if item.get("weak_relevance"): row["weak_relevance"] = True
            if item.get("relevance_score") is not None: row["relevance_score"] = item["relevance_score"]
            for field in ("title","published_date","score"):
                if item.get(field) is not None: row[field]=item[field]
            if item.get("url"): row["url"] = item["url"]
            if (item.get("metadata") or {}).get("page_number") is not None:
                row["page"] = item["metadata"]["page_number"]
            candidates.append(row)
            seen.add(key)
    # Existing evidence IDs are assigned only once after selection; keep weak
    # results last so they cannot crowd out usable passages or graph evidence.
    rows = []
    chosen = set()
    order = select_diverse(candidates, len(candidates), preserve_agents=True,
                           required_methods=("pinecone_dense","bm25_fts5","graph_rag"))
    for row in order:
        proposed = {**row, "id": f"E{len(rows)+1:02d}"}
        if len(json.dumps(rows+[proposed],ensure_ascii=False)) <= budget:
            rows.append(proposed)
            chosen.add(id(row))
    # Keep the former round-robin ID order for compatibility and stable citations.
    return [{**row, "id": f"E{i:02d}"} for i,row in
            enumerate((r for r in candidates if id(r) in chosen), 1)]

def source_errors(policy: dict, rows: list[dict]) -> list[str]:
    errors = []
    rows = [r for r in rows if not r.get("weak_relevance")]
    available = {r["agent"] for r in rows if r.get("source") or r.get("calculation") is not None}
    for agent in policy.get("required", ()):
        if agent not in available:
            errors.append(f"Required {agent} evidence is unavailable.")
    forbidden = set(policy.get("forbidden", ()))
    if forbidden & {r["agent"] for r in rows}:
        errors.append("Forbidden source evidence detected.")
    methods = {m for r in rows if r["agent"] == "strategy" for m in str(r.get("method") or "").split("+")}
    mode = policy.get("mode")
    if mode in ("vector", "agentic_vector") and "pinecone_dense" not in methods:
        errors.append("No Pinecone dense evidence was retrieved.")
    if mode in ("graph", "hybrid+graph", "agentic_hybrid_graph") and not any(r.get("source_type")=="knowledge_graph" for r in rows):
        errors.append("No knowledge graph evidence was retrieved.")
    if mode in ("hybrid", "hybrid+graph", "agentic_hybrid", "agentic_hybrid_graph") and not ({"pinecone_dense"} & methods and "bm25_fts5" in methods):
        errors.append("Both dense and sparse retrieval evidence are required for the requested mode.")
    return errors

def citation_errors(answer: str, rows: list[dict], required: bool = False, required_agents=()) -> list[str]:
    valid = {r["id"]:r for r in rows if r.get("source") or r.get("calculation") is not None}
    cites = set(re.findall(r"\[(E\d+)\]", answer))
    errors = []
    if cites - valid.keys(): errors.append("Unknown evidence citation IDs.")
    if required and not cites.intersection(valid): errors.append("Missing citations to supplied evidence.")
    cited_agents = {valid[c]["agent"] for c in cites if c in valid}
    if set(required_agents) - cited_agents: errors.append("Citations missing for a required source.")
    urls = {r.get("url") for r in rows if r.get("url")}
    if any(u.rstrip(".,;") not in urls for u in re.findall(r"https?://[^\s<>\]\)]+",answer)):
        errors.append("Unsupported URL in answer.")
    return errors

def render_citations(answer: str, rows: list[dict]) -> str:
    used = set(re.findall(r"\[(E\d+)\]", answer))
    labels = []
    for r in rows:
        if r["id"] not in used:
            continue
        source = str(r.get("source") or "Deterministic calculation")
        if r.get("page") is not None and "#page=" not in source.lower():
            source += f" (page {r['page']})"
        labels.append(f"- [{r['id']}] {source}")
    return answer + ("\n\n**Evidence references**\n" + "\n".join(labels) if labels else "")
