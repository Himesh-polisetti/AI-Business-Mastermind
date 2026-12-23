"""Validated absolute what-if updates over same-conversation user-authored inputs.

No assistant figures, no project/user cross-chat memory and no automatic mutation
of a baseline. Unsupported or ambiguous scope falls back to semantic routing.
"""
from __future__ import annotations

import re
from decimal import Decimal
from backend.app.reliability.unit_economics import (
    parse_order_fields, calculate_order_fields, ORDER_FIELDS, has_inr_inputs,
    _value, _forecast_horizon,
)
from backend.app.reliability.volume_economics import parse_volume_fields, calculate_volume_fields

_REFERENCE = re.compile(
    r"^(?:based on|using|given)\s+(?:(?:my|our|the)\s+)?"
    r"(?:previous|earlier|above|same)\s+[^,;.!?]{1,140}[,:]\s*", re.I)
_UNCHANGED = re.compile(
    r"\s*(?:,?\s*while keeping|,?\s*keeping|,?\s*and keep|,?\s*with)"
    r"\s+(?:all\s+)?(?:other|remaining)\s+(?:business\s+)?"
    r"(?:metrics|figures|inputs|assumptions|costs|values|parameters)\s+unchanged\s*[.;]?\s*$", re.I)
_ACTION = r"(?:set|change|update|reduce|decrease|lower|increase|raise|adjust)"
_MONEY = r"(?:₹|INR\s*|Rs\.?\s*)\d[\d,]*(?:\.\d+)?(?:\s+(?:lakhs?|lacs?|crores?|thousand))?"
_PCT = r"\d+(?:\.\d+)?\s*(?:%|percent|per cent)"
_COUNT = r"\d[\d,]*"
# Field, label, value type, optional/required unit. Explicit contradictory units
# must never be silently stripped or converted.
_ORDER_UPDATES = (
    ("delivery",r"delivery costs?(?: per order)?", "money",r"(?:\s+per\s+(?:completed )?order)?"),
    ("price",r"(?:average order value|order value|aov|price per order)","money",r"(?:\s+per\s+order)?"),
    ("fixed",r"(?:monthly fixed (?:expenses|costs?)|fixed monthly (?:expenses|costs?))","money",r"(?:\s+per\s+month)?"),
    ("margin",r"gross margin(?: percentage)?","pct",""),
    ("cac",r"(?:customer acquisition costs?|cac)(?: per new customer)?","money",r"(?:\s+per\s+new customer)?"),
    ("new_share",r"new customer share of orders","pct",r"(?:\s+of\s+(?:completed |monthly )?orders)?"),
    ("new_share",r"new customer share","pct",r"\s+of\s+(?:completed |monthly )?orders"),
    ("orders",r"(?:monthly (?:completed )?orders|monthly order volume)","count",r"(?:\s+(?:completed )?orders(?:\s+per month)?)?"),
)
_VOLUME_UPDATES = (
    ("price",r"(?:selling price|sale price|unit price|price)","money","UNIT"),
    ("variable_cost",r"(?:total\s+)?variable costs?","money","UNIT"),
    ("fixed_cost",r"(?:monthly fixed (?:expenses|costs?)|fixed monthly (?:expenses|costs?))","money",r"(?:\s+per\s+month)?"),
    ("volume",r"(?:monthly (?:sales volume|quantity|units sold|volume)|sales volume)","count","VOLUME"),
)
_METRICS = (
    ("contribution",r"(?:my\s+)?(?:contribution per (?:order|unit)|unit contribution)(?: after (?:customer acquisition costs?|(?:blended )?cac))?"),
    ("operating_profit",r"(?:my\s+)?(?:monthly\s+)?operating (?:profit|loss|result)"),
    ("break_even",r"(?:my\s+)?(?:monthly\s+)?break[- ]even (?:order volume|volume|orders|units|point)"),
    ("revenue",r"(?:my\s+)?(?:monthly\s+)?revenue"),
    ("gross_profit",r"(?:my\s+)?monthly gross profit"),
    ("contribution_total",r"(?:my\s+)?(?:monthly|total) contribution"),
    ("contribution_margin_pct",r"(?:my\s+)?contribution margin(?: percentage| ratio)?"),
    ("variable_cost_total",r"(?:my\s+)?(?:monthly |total )?variable costs?"),
)
_COMPARE = re.compile(r"\s*compare (?:the|these|my) (?:new|updated|recalculated) (?:results|figures|metrics|numbers) (?:with|to|against) (?:my|our|the) (?:previous|original|baseline) (?:financial position|results|figures|metrics|scenario|numbers)[.!?]?\s*$",re.I)
_NO_REPEAT = re.compile(r"(?:please\s+)?(?:do not|don't) ask me to repeat (?:the |my )?(?:information|figures|numbers|data|metrics)(?: I already provided| (?:I|we) provided)?[.!?]?\s*$",re.I)

def parse_scenario_request(question):
    """Recognize an entire math-only request, not a substring in a larger task."""
    q=" ".join(str(question or "").split())
    prefix=_REFERENCE.match(q)
    if prefix:
        q=q[prefix.end():]
    first=re.search(r"(?<=[.;])\s+(?:recalculate|calculate|compute|find)\b",q,re.I)
    if not first: return None
    change=q[:first.start()].strip()
    unchanged=_UNCHANGED.search(change)
    if not unchanged: return None
    change=change[:unchanged.start()].strip(" ,;")
    change=re.sub(r"^(?:assume\s+(?:that\s+)?(?:(?:i|we)\s+)?|please\s+)","",change,flags=re.I)
    # Must be an explicit absolute change relative to the conversational baseline.
    if not re.match(_ACTION+r"\b",change,re.I): return None
    tail=q[first.end():].strip()
    tail=_NO_REPEAT.sub("",tail).strip()
    compare=bool(_COMPARE.search(tail))
    tail=_COMPARE.sub("",tail).strip(" .;")
    request=re.sub(r"^(?:recalculate|calculate|compute|find)\s*:?\s*","",tail,flags=re.I)
    # Allow a plain list of requested metrics, never consume extra advisory tasks.
    parts=re.split(r"\s*(?:,\s*(?:and\s+)?|;\s*|\s+and\s+)\s*",request)
    keys=[]
    for part in parts:
        key=next((k for k,p in _METRICS if re.fullmatch(p,part.strip(" ."),re.I)),None)
        if not key: return None
        if key not in keys: keys.append(key)
    return {"changes_text":change,"metrics":keys,"comparison":compare} if keys else None

def _parse_updates(text, fields, model, quantity_unit=None):
    specs=_ORDER_UPDATES if model=="typed_order" else _VOLUME_UPDATES
    clauses=re.split(r"\s*(?:,\s*(?:and\s+)?|\s+and\s+)(?="+_ACTION+r"\b)",text,flags=re.I)
    updates={}
    for clause in clauses:
        matched=False
        for key,label,kind,unit in specs:
            amount={"money":_MONEY,"pct":_PCT,"count":_COUNT}[kind]
            if unit in ("UNIT","VOLUME"):
                aliases={"units":r"units?","pieces":r"pieces?","litres":r"lit(?:re|er)s?|ltrs?","kg":r"kg|kilograms?"}
                actual=aliases.get(quantity_unit)
                if not actual: continue
                unit=r"\s+per\s+(?:"+actual+")" if unit=="UNIT" else r"\s+(?:"+actual+r")(?:\s+(?:per month|monthly))?"
            pattern=r"(?P<action>"+_ACTION+r")\s+(?:my\s+|our\s+|the\s+)?(?:"+label+r")\s+to\s+(?P<value>"+amount+r")"+unit
            m=re.fullmatch(pattern,clause,re.I)
            if not m: continue
            if key not in fields or key in updates: return None
            record=_value("input: "+m["value"],"input",kind=="pct")
            if not record: return None
            v=record["value"]
            if kind=="pct" and not 0<=v<=1: return None
            if kind=="count" and v!=v.to_integral_value(): return None
            if key=="price" and v<=0: return None
            old=fields[key]["value"]
            action=m["action"].lower()
            if action in ("reduce","decrease","lower") and v>old: return None
            if action in ("increase","raise") and v<old: return None
            updates[key]={**fields[key],"value":v,"quote":clause}
            matched=True
            break
        if not matched: return None
    return updates or None

def replay_scenario(question, baseline_question):
    """Compute from original labeled facts plus explicitly stated absolute changes."""
    request=parse_scenario_request(question)
    if not request or not has_inr_inputs(baseline_question) or re.search(r"\b(?:another|second|different|other)\s+(?:business|startup|company|store|scenario)\b",baseline_question,re.I):
        return None
    order=parse_order_fields(baseline_question)
    volume=parse_volume_fields(baseline_question,_value)
    unit=None
    if order and all(k in order for k in ORDER_FIELDS) and not volume:
        fields=order
        model="typed_order"
        calculate=lambda data:calculate_order_fields(data)
    elif volume and all(k in volume[0] for k in ("price","variable_cost","volume","fixed_cost")) and not order:
        fields,unit=volume
        model="typed_volume"
        calculate=lambda data:calculate_volume_fields(data,unit,"",_value,_forecast_horizon)
    else:
        # Incomplete or competing models are not silently merged.
        return None
    changes=_parse_updates(request["changes_text"],fields,model,unit)
    if not changes: return None
    previous=calculate(fields)
    revised=calculate({**fields,**changes})
    if not previous or not revised: return None
    old={r["tool"]:r for r in previous.get("results",[])}
    new={r["tool"]:r for r in revised.get("results",[])}
    selected=[]; comparisons=[]; missing=[]
    for metric in request["metrics"]:
        if metric not in new or metric not in old:
            missing.append("Requested "+metric.replace("_"," ")+" cannot be computed for both scenarios from these inputs.")
            continue
        a,b=old[metric],new[metric]
        if a["unit"]!=b["unit"]: return None
        selected.append(b)
        comparisons.append({"tool":metric,"title":b["title"],"unit":b["unit"],"before":a["value"],
                            "after":b["value"],"change":str(Decimal(b["value"])-Decimal(a["value"]))})
    if not selected: return None
    # New values are hypothetical. Do not store them as actual business metrics.
    return {**revised,"results":selected,"forecast":[],"missing":list(dict.fromkeys(missing+revised.get("missing",[]))),
            "comparison":comparisons,
            "scenario_changes":[{"field":k,"before":str(fields[k]["value"]),"after":str(v["value"]),
                                 "quote":v["quote"],"before_quote":fields[k]["quote"]} for k,v in changes.items()],
            "context_update":True,
            "provenance":"Recalculated from validated earlier user inputs in this conversation, changing only explicitly stated scenario inputs."}
