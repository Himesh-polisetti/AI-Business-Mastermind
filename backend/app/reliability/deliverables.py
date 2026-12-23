"""Track explicit numbered request deliverables without imposing a fixed report template.

Presence tracking is not semantic verification; the reviewer still checks accuracy and depth.
"""
import re

_STOP = set("a an the and or of for with in on to by from using current latest credible sources source analysis detailed comprehensive practical provide include give explain prepare report".split())

def _words(text):
    return {w.rstrip("s") for w in re.findall(r"[a-z]+", text.lower()) if w not in _STOP and len(w)>2}

def requested_deliverables(question):
    """Only infer a checklist from a sequential numbered list introduced as a request."""
    lines = question.splitlines()
    groups=[]; current=[]; intro=""
    for i,line in enumerate(lines):
        m=re.match(r"^\s*(?:\*\*)?(\d{1,2})[.)]\s+(.+?)\s*$",line)
        if m:
            n=int(m.group(1))
            if n==1:
                if current: groups.append((intro,current))
                current=[]; intro=" ".join(lines[max(0,i-4):i])
            if n==len(current)+1 and (n==1 or current):
                current.append(m.group(2).strip("* ")[:220])
            elif current:
                groups.append((intro,current)); current=[]
        elif line.strip() and current:
            groups.append((intro,current)); current=[]
    if current: groups.append((intro,current))
    eligible=[g for pre,g in groups if 3<=len(g)<=16 and re.search(r"\b(?:cover(?:ing)?|include|following|deliverables|address|analy[sz]e|provide|answer|requested|prepare)\b",pre,re.I)]
    if not eligible:
        # Some clients flatten line breaks. Only accept a sequential list
        # after an explicit request cue; do not mistake numeric inputs for a
        # list of deliverables.
        for intro in re.finditer(r"\b(?:cover(?:ing)?|include|address|answer|provide|calculate|compute)(?:\s+the following)?\s*:\s*(?=1[.)]\s)",question,re.I):
            tail=question[intro.end():]
            markers=list(re.finditer(r"(?<!\S)(\d{1,2})[.)]\s+",tail))
            if not 3<=len(markers)<=16 or [int(m[1]) for m in markers]!=list(range(1,len(markers)+1)):
                continue
            items=[tail[m.end():markers[i+1].start() if i+1<len(markers) else len(tail)].strip("* ")[:220] for i,m in enumerate(markers)]
            if all(items): eligible.append(items)
    if not eligible: return []
    return [{"id":f"D{i:02d}","request":v} for i,v in enumerate(eligible[-1],1)]

def requires_forecast(request):
    # Restrict the hard table gate to explicitly financial or month-horizon requests.
    return bool(re.search(r"\b(?:forecast\w*|projection\w*)\b",request,re.I)
                and not re.search(r"\b(?:market|industry|sector)\b",request,re.I)
                and re.search(r"\b(?:financial|revenue|sales|profit|month\w*|table|volume|order)\b",request,re.I))

def needs_narrative(request):
    return bool(re.search(r"\b(?:strategy|recommendations?|risks?|mitigat\w*|roadmap|plan|compare|explain|interpret)\b",request,re.I))

def forecast_completed(request,calc):
    if not calc or not calc.get("toolkit"): return False
    from backend.app.reliability.unit_economics import _forecast_horizon
    horizon=_forecast_horizon(request)
    rows=calc.get("forecast") or []
    tools={r["tool"] for r in calc.get("results",[])}
    if not {"forecast_revenue","forecast_operating_result"}<=tools or not rows:
        return False
    if horizon and len(rows)!=int(horizon["value"]): return False
    return all(row.get("month")==i and "revenue" in row and "operating_result" in row
               and ("quantity" in row or "orders" in row) for i,row in enumerate(rows,1))

def calculation_covers(request, calc):
    if not calc or not calc.get("toolkit"): return False
    text=request.lower()
    tools={r["tool"] for r in calc.get("results",[])}
    # Only mark computational deliverables as represented; mixed strategy/forecast
    # requests still need their own narrative sections.
    if needs_narrative(text):
        return False
    if requires_forecast(text):
        return forecast_completed(request,calc)
    if re.search(r"raw material",text) and re.search(r"increase|rise|impact",text):
        return {"raw_shock_profit","raw_shock_cost"}<=tools
    if re.search(r"\b(?:decline|decrease|drop|reduction)\b",text) and re.search(r"\b(?:demand|orders|volume)\b",text):
        return "scenario_profit" in tools
    if re.search(r"\b(?:unit economics|profitability|break[- ]?even)\b",text):
        return {"revenue","contribution","operating_profit","break_even"}<=tools
    return False

def missing_deliverables(checklist, sections, calc=None):
    """Explicit IDs or matching headings signal representation, not factual quality."""
    missing=[]
    for item in checklist:
        if calculation_covers(item["request"],calc): continue
        # A prose model cannot satisfy an uncomputed numeric forecast artifact.
        if requires_forecast(item["request"]) and not forecast_completed(item["request"],calc):
            missing.append(item)
            continue
        target=_words(item["request"])
        represented=False
        for section in sections:
            body=section.get("text","")
            if not body.strip(): continue
            if item["id"] in section.get("deliverable_ids",[]):
                represented=True; break
            headings=[section.get("title","")]+re.findall(r"(?m)^#{1,6}\s+(.+)$",body)
            for heading in headings:
                hits=len(target & _words(heading))
                if hits and (hits>=2 or (len(target)<=2 and hits==len(target))):
                    represented=True; break
            if represented: break
        if not represented: missing.append(item)
    return missing
