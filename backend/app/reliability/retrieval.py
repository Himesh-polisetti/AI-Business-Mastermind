"""Lightweight relevance ranking and bounded alternatives, not exact-match retrieval."""
from __future__ import annotations
import re
from typing import Callable, Awaitable

# Domain concepts are intentionally generic; expansions are selected only for symptoms present.
CONCEPTS = [
    (r"cash flow|working capital|receivabl|late payment|delay.{0,35}payment|distributor.{0,35}delay", "cash flow receivables credit terms collections working capital"),
    (r"unsold|inventory|finished stock|stock turn|overstock", "inventory turnover stock aging demand forecasting batch production"),
    (r"retention|repeat purchas|customer loyalty|customers purchase only once", "customer retention repeat purchase loyalty feedback customer relationship"),
    (r"raw material|procure|supplier cost|costs increased", "procurement supplier negotiation sourcing cost control"),
    (r"revenue (?:fell|dropped|declin)|falling revenue|struggl|turnaround|recovery", "business turnaround root cause revenue recovery operational efficiency"),
    (r"competition|competitor|competiti|lower prices|price competition", "competitive differentiation pricing positioning customer value"),
    (r"capacity|machinery|production capacity", "capacity utilization operations production scheduling"),
    (r"distribution|retailer|direct.to.consumer|market channel", "retail distribution sales channels direct customers"),
]
STOP=set("a an the of and or in for to with from by on as is are this that has have my our your business explain use search find current latest analyse analyze regarding related relevant strategies strategy".split())

def tokens(text):
    return {t for t in re.findall(r"[a-z0-9]{3,}", str(text).lower()) if t not in STOP}

def relevant_concepts(question):
    return [phrase for pattern,phrase in CONCEPTS if re.search(pattern,question,re.I)]

def _body(row):
    return " ".join(str(row.get(k) or "") for k in ("title","text","content","source"))

def rank_candidates(query, rows, limit, *, concepts=(), location=""):
    target=tokens(query)
    concept_tokens=tokens(" ".join(concepts))
    loc=tokens(location)
    scored=[]
    seen=set()
    for r in rows:
        body=_body(r)
        if not body.strip() or not (r.get("source") or r.get("url")):
            continue
        key=(str(r.get("url") or r.get("source")), re.sub(r"\s+"," ",str(r.get("text") or r.get("content") or ""))[:160].lower())
        if key in seen: continue
        seen.add(key)
        words=tokens(body)
        topical=len(words & target)/max(1,len(target))
        related=len(words & concept_tokens)/max(1,min(8,len(concept_tokens))) if concept_tokens else 0
        try: semantic=max(0,min(1,float(r.get("score") or 0)))
        except (ValueError,TypeError): semantic=0
        local=bool(loc and words & loc)
        # Score never requires exact lexical match: strong semantic similarity still contributes.
        score=.48*semantic+.38*min(1,topical)+.14*min(1,related)+(.07 if local else 0)
        scope="location mentioned; applicability unverified" if local else ("broader/non-local evidence" if loc else "scope unverified")
        row={**r,"relevance_score":round(score,4),"evidence_scope":scope}
        scored.append((score,row))
    scored.sort(key=lambda x:x[0], reverse=True)
    return [r for _,r in scored[:limit]]

def sufficiently_relevant(ranked, location="", minimum=.20):
    if not ranked: return False
    if location and not any(x.get("evidence_scope","").startswith("location mentioned") for x in ranked[:3]):
        # Broad evidence may still be useful; make one targeted retry for a local task.
        return False
    return ranked[0].get("relevance_score",0)>=minimum and len(ranked)>=2

def alternative_queries(query, question, kind, location, max_attempts):
    """Only known domain phrases or the explicit intended search query, never document excerpts.
    Avoid sending full user narrative, amounts, private context or credentials to web providers.
    """
    concepts=relevant_concepts(question)
    focused=[p for p in concepts if tokens(p)&tokens(query)]
    others=[p for p in concepts if p not in focused]
    if kind=="kb":
        extras = focused + others if concepts else [" ".join(dict.fromkeys(re.findall(r"[a-zA-Z]{3,}",query)))[:140]+" framework practical methods"]
    else:
        # Localize the same market topic, not user financial details.
        safe=re.sub(r"\b\d[\d,.]*\s*(?:lakh|crore|rupees|INR|USD)?\b","",query,flags=re.I)
        safe=re.sub(r"https?://\S+|\S+@\S+","",safe)
        if location:
            extras=[f"{location} {safe[:140]} local market suppliers competitors", f"{safe[:140]} regional market industry report"]
        else:
            extras=[f"{safe[:140]} market industry report official statistics"]
    initial=query.strip()[:400]
    if kind=="web":
        initial=re.sub(r"(?i)(?:api[_ -]?key|password|secret|token|credential)\s*[:=]\s*[^\s,;]+","[redacted]",initial)
        initial=re.sub(r"\S+@\S+|https?://\S+|(?:₹|INR\s*|USD\s*|\$)\s*\d[\d,.]*(?:\s*(?:lakh|crore|million))?","",initial,flags=re.I)
        initial=" ".join(initial.split()) or "business market research"
    output=[initial]
    for e in extras:
        if kind=="web":
            e=re.sub(r"(?i)(?:api[_ -]?key|password|secret|token|credential)\s*[:=]\s*[^\s,;]+","[redacted]",e)
            e=re.sub(r"\S+@\S+|https?://\S+","",e)
        e=" ".join(e.split())[:400]
        if e and e.casefold() not in {x.casefold() for x in output}: output.append(e)
        if len(output)>=max_attempts: break
    return output[:max_attempts]

async def retrieve(query, question, kind, fetch: Callable[[str],Awaitable[list[dict]]], *, location="", limit=5, max_attempts=2, min_attempts=1):
    collected=[]
    queries=[]
    errors=[]
    concepts=relevant_concepts(question)
    for q in alternative_queries(query,question,kind,location,max_attempts):
        queries.append(q)
        try:
            rows=await fetch(q)
            collected.extend(rows or [])
        except Exception as exc:
            errors.append(type(exc).__name__)
        ranked=rank_candidates(query,collected,limit,concepts=concepts,location=location if kind=="web" else "")
        if len(queries)>=min_attempts and sufficiently_relevant(ranked,location if kind=="web" else ""): break
    ranked=rank_candidates(query,collected,limit,concepts=concepts,location=location if kind=="web" else "")
    # Keep candidates for contextual use; low relevance is explicitly marked. Don't claim they prove local facts.
    for r in ranked:
        r["weak_relevance"] = r["relevance_score"] < .20
    return ranked, {"queries":len(queries),"errors":errors,"weak":not sufficiently_relevant(ranked,location if kind=="web" else "")}
