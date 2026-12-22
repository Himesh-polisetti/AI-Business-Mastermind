"""Claim-level protocol and proportionate validation.

Facts require source IDs; conditional actions do not have to be literal text in the
evidence. Checks cannot establish the truth of a natural-language claim.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from decimal import Decimal
from backend.app.reliability.evidence import citation_errors
from backend.app.reliability.financial_reasoning import extract_numbers

@dataclass(frozen=True)
class Claim:
    id: str
    kind: str
    text: str

PREFIXES={"F":"fact","R":"recommendation","A":"assumption","G":"gap"}
CITE=re.compile(r"\[E\d+\]")
ACTION=re.compile(r"^(?:consider|review|assess|test|track|compare|verify|measure|prioriti[sz]e|prepare|establish|analy[sz]e|identify|reduce|negotiate|offer|introduce|monitor|collect|segment|audit|review|focus|explore|pilot|develop|create|implement|use|evaluate|calculate|avoid|start|limit|if|where|when|validate|ask|set|contact|check|record|conduct|map|adjust|improve|target|build|reassess|pause|standardize|separate|document|schedule|hold|request|confirm)\b",re.I)

def parse_claims(text,truncated=False):
    """Simple line protocol; tolerate bullet prefixes and explicitly labeled prose.
    Unclassified unsupported prose is not promoted to facts.
    """
    lines=[l.strip() for l in str(text).splitlines() if l.strip()]
    if truncated and lines and not re.search(r"[.!?\]]\s*$",lines[-1]): lines.pop()
    claims=[]
    for line in lines[:12]:
        line=re.sub(r"^\s*(?:[-*•]\s+|\d+[.)]\s+)","",line).strip()
        m=re.match(r"^(?:\*\*)?([FRAG])\s*\|\s*(.+)$",line)
        if m:
            kind=PREFIXES[m.group(1)]; value=m.group(2).strip()
        else:
            match=re.match(r"^(?:\*\*)?(recommendation|proposed action|assumption|gap|limitation|finding|fact)\s*:\s*(?:\*\*)?(.+)",line,re.I)
            if match:
                kind={"proposed action":"recommendation","limitation":"gap","finding":"fact"}.get(match.group(1).lower(),match.group(1).lower())
                value=match.group(2)
            elif CITE.search(line):
                kind="fact"; value=line
            elif ACTION.match(line):
                kind="recommendation"; value=line
            else: continue
        if 5<=len(value)<=900:
            claims.append(Claim(f"C{len(claims)+1}",kind,value))
    return claims

def _norm_numbers(text):
    return {Decimal(r["value"]) for r in extract_numbers(CITE.sub("",text))}

def check_claim(claim, rows, question, *, source_only=False):
    ids=set(re.findall(r"\[(E\d+)\]",claim.text))
    cited=[r for r in rows if r["id"] in ids]
    errors=citation_errors(claim.text,rows,required=claim.kind=="fact" or (source_only and claim.kind in ("recommendation","assumption")))
    if errors: return "; ".join(errors)
    if claim.kind=="gap":
        # A gap must not contain claims, URLs or numeric predictions.
        if ids or _norm_numbers(claim.text): return "Gap must be a concise missing-information statement."
        if not re.match(r"^(?:need|missing|not enough|insufficient|unknown|cannot|could not|no verified|no reliable|local|exact|verify|confirm|additional|requires?|availability|data|information)\b",claim.text,re.I):
            return "Gap must describe uncertainty, not a factual assertion."
        return ""
    known=_norm_numbers(question)
    for row in cited:
        known |= _norm_numbers(row.get("text",""))
        if row.get("calculation"):
            known |= _norm_numbers(str(row["calculation"]))
    if claim.kind=="fact" and cited and all(r.get("weak_relevance") for r in cited):
        return "Only weakly related evidence supports the claim."
    # Avoid publishing new numerical predictions as verified facts or advice.
    numbers=_norm_numbers(claim.text)
    if numbers-known:
        if claim.kind=="recommendation":
            # Proposed timelines are not market statistics, allow day/week/month action intervals.
            stripped=re.sub(r"\b(?:day|week|month)s?\s*\d+(?:\s*[-–]\s*\d+)?\b|\b\d+(?:\s*[-–]\s*\d+)?\s*[- ]?(?:day|week|month)s?\b","",claim.text,flags=re.I)
            if _norm_numbers(stripped)-known: return "Unattributed numerical recommendation."
        else: return "Numerical claim not present in supplied evidence or inputs."
    if claim.kind=="recommendation" and not ACTION.match(claim.text) and not re.match(r"^(?:i recommend|a possible action|one option|propose|try|considering)\b",claim.text,re.I):
        return "Recommendation must be an actionable or conditional proposal."
    if claim.kind=="assumption" and not re.match(r"^(?:assume|if|assuming|conditional|hypothetical|suppose)\b",claim.text,re.I):
        return "Assumption must be explicitly conditional."
    return ""

def render_claim(claim, status=""):
    prefix={"fact":"Evidence-based finding","recommendation":"Proposed action","assumption":"Conditional assumption","gap":"Information needed"}[claim.kind]
    if status=="limited" and claim.kind=="fact": prefix="Cited summary (support not independently checked)"
    return f"- **{prefix}:** {claim.text}"
