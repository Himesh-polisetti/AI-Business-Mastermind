"""Lightweight relevance ranking and bounded alternatives, not exact-match retrieval."""
from __future__ import annotations
import re
import math
from urllib.parse import urlsplit, parse_qsl, urlencode
from typing import Callable, Awaitable

# Domain concepts are intentionally generic; expansions are selected only for symptoms present.
CONCEPTS = [
    (r"(?:worker|employee|staff|salesperson|manager).{0,180}(?:another shop|own shop|competitor|competing|customer relation)|(?:customer relation).{0,180}(?:another shop|own shop|beside|switch)", "customer loyalty retention switching customer relationship management competitive differentiation service quality employee dependency"),
    (r"(?:customers?|people).{0,55}(?:attracted|switch|left|lost|went to)|(?:lost|losing) customers", "customer retention win back loyalty customer feedback service differentiation"),
    (r"another shop|shop beside|new shop nearby|competing shop", "local retail competition differentiation customer value convenience pricing"),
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
    # Paths and hostnames identify the evidence; they are not evidence themselves.
    return " ".join(str(row.get(k) or "") for k in ("title", "text", "content"))

def methods(row):
    return set(str(row.get("retrieval_method") or row.get("method") or "").split("+")) - {""}

def source_identity(row):
    source = str(row.get("url") or row.get("source") or "")
    try:
        u = urlsplit(source)
        if u.scheme in ("http", "https") and u.hostname:
            # Strip tracking only from identity, never from the published citation URL.
            params = [(k,v) for k,v in parse_qsl(u.query, keep_blank_values=True)
                      if not k.lower().startswith("utm_") and k.lower() not in {"gclid","fbclid"}]
            return (u.hostname.lower().removeprefix("www.") + u.path.rstrip("/")
                    + ("?" + urlencode(sorted(params)) if params else ""))
    except ValueError:
        pass
    return source.replace(chr(92), "/")

def source_family(row):
    source = str(row.get("url") or row.get("source") or "")
    try:
        u = urlsplit(source)
        if u.scheme in ("http", "https") and u.hostname:
            return u.hostname.lower().removeprefix("www.")
    except ValueError:
        pass
    return source_identity(row).split("#", 1)[0].casefold()

def text_key(row):
    return " ".join(str(row.get("text") or row.get("content") or "").casefold().split())

def source_hint(row):
    host = source_family(row)
    if not str(row.get("url") or row.get("source") or "").startswith(("http://","https://")):
        return ""
    if host.endswith((".gov", ".gov.in", ".nic.in")):
        return "government domain (heuristic; not verified)"
    if host.endswith((".edu", ".ac.in", ".int")):
        return "institutional domain (heuristic; not verified)"
    if any(host == d or host.endswith("." + d) for d in ("worldbank.org", "imf.org", "oecd.org", "sebi.gov.in", "rbi.org.in")):
        return "institutional publisher (heuristic; not verified)"
    if any(host == d or host.endswith("." + d) for d in ("medium.com","wordpress.com","blogspot.com","linkedin.com","wixsite.com","einpresswire.com")):
        return "hosted commentary or press release (check original evidence)"
    return "publisher authority unknown"


def credibility_bonus(row):
    hint=source_hint(row)
    if hint.startswith(("government", "institutional")): return .12
    if hint.startswith("hosted"): return -.12
    return 0.0

def scoped_location(query, question, known_location):
    """Use memory location only for a user-intended local search."""
    loc = str(known_location or "").strip()[:100]
    if not loc:
        return ""
    lower = f"{question} {query}".casefold()
    if loc.casefold() in lower or re.search(r"\b(?:local(?:ly)?|nearby|near me|my (?:city|area|region)|in this city)\b", lower):
        return loc
    return ""

def _finite_score(value):
    try:
        val = float(value)
        return min(1.0, max(0.0, val)) if math.isfinite(val) else 0.0
    except (ValueError, TypeError):
        return 0.0

def select_diverse(rows, limit, *, required_methods=(), preserve_agents=False):
    """Soft penalties for repetition; reserve useful independent retrieval lanes.
    This is a ranking heuristic, not a credibility or entailment verifier.
    """
    rows = list(rows)
    selected = []
    used_families = {}
    used_methods = set()
    used_agents = set()
    while rows and len(selected) < limit:
        def key(row):
            weak = bool(row.get("weak_relevance"))
            # Unscored legacy/document sources retain input order without raw score comparisons.
            relevance = row.get("relevance_score")
            relevance = float(relevance) if relevance is not None else .45
            family = source_family(row)
            duplicate = any(text_key(row) == text_key(x) and text_key(row) for x in selected)
            score = relevance + credibility_bonus(row) - min(.18, .09 * used_families.get(family, 0))
            if duplicate: score -= .16
            # Never displace a useful item with a weak one just to fill a lane.
            if not weak:
                score += .24 * bool((set(required_methods) - used_methods) & methods(row))
                if preserve_agents and row.get("agent") not in used_agents: score += .25
            # Prefer a missing agent first; then a missing genuine retrieval lane.
            new_agent = preserve_agents and row.get("agent") not in used_agents
            new_lane = bool((set(required_methods) - used_methods) & methods(row))
            return (not weak, bool(not weak and new_agent), bool(not weak and new_lane), score)
        best = max(rows, key=key)
        rows.remove(best)
        selected.append(best)
        family = source_family(best)
        used_families[family] = used_families.get(family, 0) + 1
        used_methods.update(methods(best))
        used_agents.add(best.get("agent"))
    return selected

def rank_candidates(query, rows, limit, *, concepts=(), location="", required_methods=()):
    target=tokens(query)
    relationship_case = any("employee dependency" in p for p in concepts)
    concept_tokens=tokens(" ".join(concepts))
    loc=tokens(location)
    scored=[]
    seen={}
    for rank, r in enumerate(rows):
        body=_body(r)
        if not text_key(r) or not (r.get("source") or r.get("url")):
            continue
        key=(source_identity(r), text_key(r))
        words=tokens(body)
        topical=len(words & target)/max(1,min(8,len(target)))
        related=len(words & concept_tokens)/max(1,min(8,len(concept_tokens))) if concept_tokens else 0
        lane=methods(r)
        # Dense similarity and web relevance are bounded provider signals. Sparse
        # BM25, graph depth and RRF are NOT probabilities or cosine similarities.
        semantic=0.0
        if "pinecone_dense" in lane:
            semantic=_finite_score(r.get("dense_score", r.get("score")))
        elif r.get("url") or not lane:
            semantic=_finite_score(r.get("score"))
        rank_prior = .06/(1+rank/5) if words & (target | concept_tokens) else 0.0
        local=bool(loc and loc <= words)
        score=.48*semantic+.48*min(1,topical)+.14*min(1,related)+rank_prior
        if {"pinecone_dense","bm25_fts5"} <= lane and (topical or related): score += .04
        if topical or related or semantic >= .45:
            score += .06 if local else 0.0
        if relationship_case and not r.get("url"):
            # Dense similarity to generic employee/production passages is insufficient.
            anchors = len(words & {"customer", "customers", "loyalty", "retention", "switching", "competition", "competitive", "differentiation", "service", "relationship", "relationships"})
            if anchors < 2:
                score = min(score, .19)
            else:
                score += .12 * min(1, anchors / 4)
        hint=source_hint(r)
        if score >= .20:
            if hint.startswith("institutional"): score += .025
            if hint.startswith("hosted blog"): score -= .025
        scope="location mentioned; applicability unverified" if local else ("broader/non-local evidence" if loc else "scope unverified")
        row={**r,"relevance_score":round(score,4),"evidence_scope":scope,"weak_relevance":score < .20}
        if hint: row["source_hint"]=hint
        if key in seen:
            idx=seen[key]
            old=scored[idx]
            winner=dict(row if row["relevance_score"] > old["relevance_score"] else old)
            merged=methods(old)|methods(row)
            if merged: winner["retrieval_method"]="+".join(sorted(merged))
            dense=[v.get("dense_score",v.get("score")) for v in (old,row) if "pinecone_dense" in methods(v)]
            if dense: winner["dense_score"]=max(map(_finite_score,dense))
            scored[idx]=winner
            continue
        seen[key]=len(scored)
        scored.append(row)
    return select_diverse(scored,limit,required_methods=required_methods)

def sufficiently_relevant(ranked, location="", minimum=.20):
    usable=[r for r in ranked if not r.get("weak_relevance") and r.get("relevance_score",0)>=minimum]
    if location and not any(x.get("evidence_scope","").startswith("location mentioned") for x in usable[:3]):
        return False
    return len({text_key(r) for r in usable})>=2

def focus_excerpt(text, query, limit):
    """Return one verbatim contiguous span; favor relevant terms over boilerplate."""
    text = str(text or "")
    if len(text) <= limit: return text
    if limit <= 0: return ""
    target = tokens(query)
    if not target: return text[:limit]
    # Test overlapping windows starting at word boundaries, bounded to the chunk.
    step = max(20, limit//3)
    starts = list(range(0, len(text)-limit+1, step)) + [len(text)-limit]
    best, best_score = text[:limit], -1
    for start in starts:
        if start and not text[start-1].isspace() and not text[start].isspace():
            boundary = text.find(" ", start, min(len(text), start+step))
            if boundary != -1: start = boundary+1
        piece = text[start:start+limit]
        if start+limit < len(text) and not piece[-1:].isspace() and not text[start+limit].isspace():
            boundary = piece.rfind(" ")
            if boundary >= limit*.8: piece = piece[:boundary]
        score = len(tokens(piece)&target)
        if score > best_score: best, best_score = piece, score
    return best.strip()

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
    if kind=="kb" and len(concepts)>1:
        # Separate distinct knowledge needs instead of embedding an entire narrative.
        initial=concepts[0]
        extras=list(dict.fromkeys(concepts[1:]+extras))
    if kind=="kb" and any("employee dependency" in p for p in concepts):
        initial = concepts[0]
        extras = ["local retail customer win back loyalty service differentiation employee customer relationships"] + extras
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
        from backend.app.reliability.evidence_sufficiency import assess
        coverage=assess(question, ranked) if kind=="kb" else None
        if len(queries)>=min_attempts and sufficiently_relevant(ranked,location if kind=="web" else "") and (not coverage or not coverage['missing']): break
    ranked=rank_candidates(query,collected,limit,concepts=concepts,location=location if kind=="web" else "")
    # Keep candidates for contextual use; low relevance is explicitly marked. Don't claim they prove local facts.
    from backend.app.reliability.evidence_sufficiency import assess
    return ranked, {"queries":len(queries),"errors":errors,"weak":not sufficiently_relevant(ranked,location if kind=="web" else ""),
                    "coverage":assess(question, ranked) if kind=="kb" else None}
