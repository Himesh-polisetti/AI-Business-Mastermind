"""Explicit source constraints and high-precision capability hints.

Natural-language constraints are best effort; typed API mode is authoritative.
No source restriction is inferred from retrieved documents or assistant messages.
"""
from dataclasses import dataclass, asdict
import re
from typing import Any

KB = r"(?:internal\s+(?:business\s+)?knowledge(?:\s+base)?|(?:business\s+)?knowledge\s+base|pinecone|vector\s+(?:db|database|rag)|graph\s+rag|hybrid\s+rag|agentic\s+rag|rag)"
WEB = r"(?:web(?:\s+search)?|internet|online\s+search|tavily)"
NEG = r"(?:do\s+not|don.t|never|without|avoid|no|disable|exclude)\s+(?:using\s+|use\s+|perform\s+|performing\s+|access\s+|accessing\s+|searching\s+|search\s+|the\s+)*"
USE = r"(?:use|using|retrieve\s+from|search|query|consult|based\s+on|according\s+to|from|via|through)\s+(?:only\s+|the\s+|our\s+|your\s+)*"

@dataclass(frozen=True)
class SourcePolicy:
    required: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()
    mode: str | None = None
    strict: bool = False
    conflict: str = ""
    require_citations: bool = False

    def dump(self) -> dict[str, Any]:
        return asdict(self)


def source_policy(question: str, mode: str = "auto", full_document: bool = False) -> SourcePolicy:
    q = re.sub(r"\s+", " ", question.lower())
    # Strip entire negative expressions before detecting positive instructions.
    no_kb = bool(re.search(NEG + KB + r"\b", q))
    no_web = bool(re.search(NEG + WEB + r"\b", q))
    positive = re.sub(NEG + r"(?:" + KB + "|" + WEB + r")\b", "", q)
    kb = bool(re.search(USE + KB + r"\b", positive))
    web = bool(re.search(USE + WEB + r"\b|\b(?:search|browse)\s+(?:the\s+)?(?:web|internet|online)\b", positive))
    kb_only = bool(re.search(KB + r"\s+only\b|\bonly\s+(?:use\s+|the\s+|from\s+)*" + KB + r"\b", positive))
    web_only = bool(re.search(WEB + r"\s+only\b|\bonly\s+(?:use\s+|the\s+)*" + WEB + r"\b", positive))
    kb = kb or kb_only
    web = web or web_only
    required, forbidden = set(), set()
    if kb: required.add("strategy")
    if web: required.add("market")
    if no_web or kb_only: forbidden.add("market")
    if re.search(r"\b(?:no|without|do not use|avoid)\s+(?:any\s+)?external\s+(?:sources|tools|retrieval|research)\b|\bgeneral knowledge only\b", q):
        forbidden.update(("market","strategy","document"))
    if no_kb or web_only: forbidden.add("strategy")
    if kb_only or web_only: forbidden.add("document")
    rag_mode = None
    if kb:
        if re.search(r"\b(?:pinecone|vector\s+(?:db|database|rag))\b", positive): rag_mode = "vector"
        if "graph rag" in positive: rag_mode = "graph"
        if "hybrid rag" in positive: rag_mode = "hybrid"
        if "agentic rag" in positive: rag_mode = "agentic_vector"
        if "graph" in positive and ("hybrid" in positive or "pinecone" in positive or "vector" in positive): rag_mode = "hybrid+graph"
        if "agentic" in positive and "graph" in positive: rag_mode = "agentic_hybrid_graph"
    natural_mode = rag_mode
    if mode in ("knowledge", "vector", "hybrid", "graph", "agentic"):
        required.add("strategy"); forbidden.update(("market", "document"))
        rag_mode = {"knowledge": rag_mode or "vector", "vector":"vector", "hybrid":"hybrid", "graph":"graph", "agentic":"agentic_vector"}[mode]
        if mode == "knowledge" and rag_mode not in ("vector", "agentic_vector"):
            rag_mode = "vector"
    elif mode == "web":
        required.add("market"); forbidden.update(("strategy", "document"))
    elif mode == "document":
        required.add("document"); forbidden.update(("market", "strategy"))
    elif mode == "none":
        forbidden.update(("market", "strategy", "document"))
    if full_document: required.add("document")
    conflict = "Conflicting source requirements. Please select one compatible source mode." if required & forbidden or (natural_mode and rag_mode and natural_mode != rag_mode) else ""
    citations = bool(re.search(r"\b(?:citations?|page\s+(?:numbers?|references?)|source\s+links|document\s+names)\b", q))
    return SourcePolicy(tuple(sorted(required)), tuple(sorted(forbidden)), rag_mode,
                        bool(required or kb_only or web_only), conflict, citations)


def capability_hints(task: str, state: dict[str, Any], policy: SourcePolicy) -> set[str]:
    """Conservative evidence needs, not a general keyword replacement for semantic routing."""
    q = task.lower()
    hints = set(policy.required)
    attached = bool(state.get("document") or state.get("private_documents"))
    if attached and re.search(r"\b(?:summari[sz]e|extract|find|what|show|report|file|projected|revenue|document)\b", q) and not re.search(r"\b(?:calculate|compute|estimate)\b", q):
        if re.search(r"\b(?:report|file|document|pdf|revenue|forecast)\b", q):
            hints.add("document")
    if state.get("financial_inputs") and re.search(r"\b(?:calculate|compute|profit|roi|break.even|revenue|margin|return)\b", q):
        hints.add("finance")
    definition = bool(re.match(r"\s*(?:what (?:is|does)|define|explain (?:the )?(?:meaning|difference|concept))\b", q)) and not re.search(r"\b(?:current|latest|today|recent|local|in\s+[A-Z])\b", task)
    local_signal = bool(re.search(r"\b(?:in|around|near)\s+[^\s,.]+|\blocation\s*:|latest clarification:", q)
                        or (state.get("business_memory") or {}).get("location"))
    if not local_signal and re.search(r"\b(?:supplier|market|weather|competition|compititions)\w*\b",q):
        user_history = " ".join(line[6:] for line in str(state.get("context") or "").splitlines() if line.startswith("user: "))
        project = state.get("project_context") or {}
        local_signal = bool(re.search(r"\b(?:in|around|location:)\s+[A-Z][\w -]+", user_history+" "+str(project.get("description",""))))
    if not definition:
        # Local named-person discovery requires external evidence, not model memory.
        if local_signal and re.search(r"\b(?:who|identify|list|find|name)\b", q) and re.search(r"\b(?:business\s*(?:man|men|people|person|magnates?|magnets?)|entrepreneurs?|industrialists?|developers?)\b", q):
            hints.add("market")
        if re.search(r"\b(?:worker|employee|staff)\b", q) and re.search(r"\b(?:another shop|own shop|competing shop|customer relations?|customers? (?:left|lost))\b", q) and re.search(r"\b(?:strateg\w*|stratag\w*|solve|advice|how can|what should)\b", q):
            hints.add("strategy")
        if (re.search(r"\b(?:current|latest|today.s|recent|live)\b", q) and re.search(r"\b(?:prices?|schemes?|demand|markets?|competitors?|regulations?|weather|suppliers?|data|news)\b", q)) or (
            local_signal and re.search(r"\b(?:suppliers?|wholesale markets?|major markets?|retail prices?|top restaurants?|competitors?|competition|compititions|weather|market demand)\b", q)):
            hints.add("market")
        if re.search(r"\b(?:retain customers|attract customers|acquire customers|customer (?:retention|acquisition)|marketing strateg(?:y|ies)|retention playbook)\b", q):
            hints.add("strategy")
        if re.search(r"\b(?:profitability|profit scenarios?|financial projections?|financial scenarios?|cash flow forecast)\b", q):
            hints.add("finance")
    # Explicit arithmetic with business units should reach deterministic finance, even without external research.
    if re.search(r"\b(?:calculate|compute|percentage change|how much (?:revenue|profit)|break.even)\b",q) and re.search(r"\d",q):
        if re.search(r"\b(?:profit|revenue|return|price|cost|sales|margin|cash|interest|investment|units|break.even)\b",q):
            hints.add("finance")
    if len(hints & {"strategy","market","finance"})>=2 and re.search(r"\b(?:turnaround|roadmap|recovery plan|compare alternatives|alternative solutions)\b",q):
        hints.add("opportunity")
    if "document" in hints and not state.get("financial_inputs") and not re.search(r"\b(?:calculate|compute)\b", q):
        hints.discard("finance")
    return hints.difference(policy.forbidden)


def tool_allowed(agent: str, policy: dict[str, Any]) -> bool:
    return agent not in policy.get("forbidden", ())
