"""Typed, conservative unit economics for explicitly stated monthly order businesses.

Only calculate unambiguous labels; unknown costs are not zero. All arithmetic Decimal.
"""
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP, InvalidOperation
import re

AMOUNT=r"(?:₹|INR\s*|Rs\.?\s*)?(\d[\d,]*(?:\.\d+)?)\s*(lakh(?:s)?|lac(?:s)?|crore(?:s)?|thousand)?(?!\d|,\d|\.\d)"
PREFIX=r"\s*(?:is\s+|are\s+|of\s+|at\s+)?[:=]?\s*"

def _values(q, label, pct=False):
    pattern="(?:"+label+")"+PREFIX+(r"([\d]+(?:\.\d+)?)\s*(?:%|percent\b|per cent\b)" if pct else AMOUNT)
    found=[]
    for m in re.finditer(pattern,q,re.I):
        try:
            v=Decimal(m.group(1).replace(",",""))
        except InvalidOperation:
            continue
        if not pct:
            scale=(m.group(2) or "").lower().rstrip("s")
            v*= {"lakh":100000,"lac":100000,"crore":10000000,"thousand":1000}.get(scale,1)
        if not v.is_finite() or v<0 or v>Decimal("1e12"):
            return None
        # Do not partially match a number/percentage by regex backtracking.
        if re.match(r"\d|,\d|\.\d",q[m.end():]) or (not pct and re.match(r"\s*(?:%|percent\b|per cent\b)",q[m.end():],re.I)):
            continue
        # Retain explicit per-unit / per-order qualifier in provenance.
        suffix=re.match(r"\s*(?:per|/)\s+(?:new customer|customer|completed order|order|unit|piece|litre|liter|kg)\b",q[m.end():],re.I)
        quote=q[m.start():m.end()+(suffix.end() if suffix else 0)].strip()
        found.append({"value":v/100 if pct else v,"quote":quote})
    return found

def _value(q, label, pct=False):
    found=_values(q,label,pct)
    if not found or len({f["value"] for f in found})!=1:
        return None
    return found[0]


ORDER_LABELS = {
    "price":r"\b(?:average order value|order value|aov|price per order)",
    "margin":r"\bgross margin(?: percentage| ratio)?",
    "delivery":r"\b(?:delivery costs? per order|per.order delivery costs?|delivery costs?)",
    "fixed":r"\b(?:monthly fixed (?:expenses|costs?)|fixed monthly (?:expenses|costs?))",
    "orders":r"\b(?:monthly orders|orders per month|monthly order volume|completed orders per month)",
    "cac":r"\b(?:customer acquisition costs?|cac)(?: per new customer)?",
}

ORDER_FIELDS = ("price","margin","delivery","fixed","orders","cac","new_share")

def _order_share(q):
    # Explicit denominator required: a share of *orders*, not the customer base.
    pct=r"(\d+(?:\.\d+)?)\s*(?:%|percent\b|per cent\b)"
    order_basis=r"(?:monthly |completed |total |all |monthly completed )?orders"
    patterns=[
        r"\bnew customers(?: acquired)?(?: each month| every month| monthly)?\s+(?:equal(?:s)?|represent|account for|constitute|make up|are)\s+"+pct+r"\s+of\s+"+order_basis+r"\b",
        r"\b(?:new customer share of orders|new customers as a share of orders)"+PREFIX+pct,
        r"\bnew customer share"+PREFIX+pct+r"\s+of\s+"+order_basis+r"\b",
        pct+r"\s+of\s+"+order_basis+r"\s+(?:are|come from|acquire)\s+new customers\b",
    ]
    found=[{"value":Decimal(m[1])/100,"quote":m[0]} for pattern in patterns for m in re.finditer(pattern,q,re.I)]
    return found[0] if found and len({f["value"] for f in found})==1 and 0<=found[0]["value"]<=1 else None

def has_inr_inputs(q):
    return bool(re.search(r"₹|\bINR\b|\bRs\.",q,re.I) and not re.search(r"\$|\bUSD\b|\bEUR\b|£|\bGBP\b",q,re.I))

def parse_order_fields(q):
    """Parse user-authored monthly order inputs, with provenance. No guessed values."""
    if not has_inr_inputs(q):
        return None
    fields={k:_value(q,label,k=="margin") for k,label in ORDER_LABELS.items()}
    # Count-first or verb-first order volume: reconcile, don't override a conflict.
    counts=[{"value":Decimal(m[1].replace(",","")),"quote":m[0]} for m in re.finditer(
        r"\b(\d[\d,]*)\s+(?:monthly (?:completed )?orders|(?:completed )?orders (?:per month|monthly|each month))\b",q,re.I)]
    labeled_counts=_values(q,ORDER_LABELS["orders"])
    if labeled_counts is None: return None
    counts.extend(labeled_counts)
    if counts:
        fields["orders"]=counts[0] if len({x["value"] for x in counts})==1 else None
    fields["new_share"]=_order_share(q)
    # A per-order acquisition expense is not CAC per newly acquired customer.
    if fields["cac"] and any(re.search(r"\b(?:per|/)\s+(?:completed )?order\b",item["quote"],re.I) for item in (_values(q,ORDER_LABELS["cac"]) or [])):
        fields["cac"]=None
    if not fields["price"] or not fields["margin"]:
        return None
    if fields["price"]["value"]<=0 or not 0<=fields["margin"]["value"]<=1:
        return None
    if fields["orders"] and fields["orders"]["value"]!=fields["orders"]["value"].to_integral_value():
        fields["orders"]=None
    return {k:v for k,v in fields.items() if v is not None}

def _forecast_horizon(q):
    """Recognize explicit numeric or spelled-out month horizons, including plurals."""
    words = {"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,
             "seven":7,"eight":8,"nine":9,"ten":10,"eleven":11,"twelve":12,
             "thirteen":13,"fourteen":14,"fifteen":15,"sixteen":16,
             "seventeen":17,"eighteen":18,"nineteen":19,"twenty":20,
             "twenty-one":21,"twenty-two":22,"twenty-three":23,"twenty-four":24}
    unit = r"(?<!\w)(\d{1,2}|" + "|".join(sorted(words,key=len,reverse=True)) + r")"
    patterns = [
        unit+r"[- ]months?\s+(?:(?:financial|revenue|sales|volume|profit|order)\s+)*(?:forecasts?|projections?)\b",
        r"(?:forecasts?|projections?)\s+(?:for|over)\s+(?:the\s+next\s+)?"+unit+r"\s+months?\b",
    ]
    matches = [m for pattern in patterns for m in re.finditer(pattern,q,re.I)]
    found = {int(m.group(1)) if m.group(1).isdigit() else words[m.group(1).lower()] for m in matches}
    if len(found) != 1:
        return None
    months = found.pop()
    return {"value":Decimal(months),"quote":matches[0].group()} if 1 <= months <= 24 else None


def calculate_unit_economics(q):
    # Restrict typed models to INR and recognizable business math.
    if not has_inr_inputs(q):
        return None
    if not re.search(r"\b(?:profit(?:ability)?|break[- ]?even|unit economics|financial analysis|financial projections?|revenue|margin|cash flow)\b",q,re.I):
        return None
    from backend.app.reliability.extended_finance import calculate_components
    components = calculate_components(q, _value, _forecast_horizon)
    if components is not None:
        return components
    from backend.app.reliability.volume_economics import calculate_volume_economics
    volume = calculate_volume_economics(q, _value, _forecast_horizon)
    if volume is not None:
        return volume
    fields=parse_order_fields(q)
    return calculate_order_fields(fields,q) if fields is not None else None

def calculate_order_fields(fields,q=""):
    """The same arithmetic for an initial request or a validated scenario update."""
    # Copy the input records so hypothetical updates never change the baseline.
    fields={k:dict(f) for k,f in fields.items() if f is not None}
    v={k:f["value"] for k,f in fields.items()}
    if not {"price","margin"}<=v.keys() or v["price"]<=0 or not 0<=v["margin"]<=1 or any(a<0 or a>Decimal("1e12") for a in v.values()) or ("new_share" in v and not 0<=v["new_share"]<=1):
        return None
    results=[]; missing=[]; forecast=[]
    def add(tool,title,formula,value,unit,keys,note,scenario="baseline"):
        results.append({"tool":tool,"title":title,"formula":formula,"value":str(value),"unit":unit,"status":"registered","scenario":scenario,
                        "inputs":{k:{"quote":fields[k]["quote"],"value":str(v[k]),"unit":"fraction" if k in ("margin","new_share","growth","decline") else "months" if k=="months" else "INR or count"} for k in keys},"note":note})
    gross=v["price"]*v["margin"]
    add("gross_profit_per_order","Gross profit per order","order value × gross margin",gross,"INR/order",["price","margin"],"Gross margin is a fraction.")
    if "orders" in v:
        add("revenue","Monthly revenue","price × orders",v["price"]*v["orders"],"INR/month",["price","orders"],"All stated orders completed.")
        add("gross_profit","Monthly gross profit","price × margin × orders",gross*v["orders"],"INR/month",["price","margin","orders"],"Before other operating costs.")
    else: missing.append("Monthly completed order count.")
    if "delivery" in v:
        # Clearly conditional on delivery not already included in COGS. Do not silently assume CAC=0.
        contribution=gross-v["delivery"]
        keys=["price","margin","delivery"]
        add("contribution_before_cac","Contribution per order before acquisition and other costs","price × margin − delivery",contribution,"INR/order",keys,"Assumes delivery is additional to COGS.")
        if "cac" in v and "new_share" in v:
            contribution-=v["cac"]*v["new_share"]
            keys+=["cac","new_share"]
            note="Assumes CAC applies once per new customer, new customer share is relative to orders, delivery and CAC are additional to COGS, and there are no other variable costs."
            add("contribution","Contribution per order after blended CAC","price × margin − delivery − CAC × new customer share",contribution,"INR/order",keys,note)
        else:
            missing.append("Acquisition cost and share of orders acquiring new customers (or confirmation of zero acquisition cost).")
            note="Illustrative pre-acquisition result; excludes CAC and other variable costs, assumes delivery is additional to COGS."
        if "fixed" in v:
            if contribution>0:
                add("break_even","Monthly break-even orders" if "cac" in keys else "Illustrative break-even before CAC","ceil(fixed costs ÷ contribution)",(v["fixed"]/contribution).to_integral_value(rounding=ROUND_CEILING),"orders/month",keys+["fixed"],note,"baseline" if "cac" in keys else "pre_cac")
            else:
                missing.append("Positive unit contribution is required for a finite break-even.")
            if "orders" in v:
                add("operating_profit","Monthly operating result" if "cac" in keys else "Monthly result before CAC","contribution × orders − fixed costs",contribution*v["orders"]-v["fixed"],"INR/month",keys+["orders","fixed"],note,"baseline" if "cac" in keys else "pre_cac")
        else: missing.append("Monthly fixed costs.")
    else: missing.append("Delivery and other per-order costs outside gross margin.")
    full = all(k in v for k in ("price","margin","delivery","fixed","orders","cac","new_share"))
    if full:
        cost_keys=["price","margin","delivery","fixed","orders","cac","new_share"]
        c=v["price"]*v["margin"]-v["delivery"]-v["cac"]*v["new_share"]
        note="Conditional scenario: unchanged prices, costs, gross margin and customer acquisition share; volume rounded half-up to whole orders."
        growth=_value(q,r"\b(?:monthly order growth|monthly growth|month.on.month growth|monthly volume growth)",True)
        period=_forecast_horizon(q)
        if growth is not None and period and 0<=growth["value"]<=1:
            fields["growth"]=growth;v["growth"]=growth["value"]
            fields["months"]=period;v["months"]=period["value"]
            months=int(v["months"])
            for i in range(months):
                units=(v["orders"]*(1+v["growth"])**i).quantize(Decimal("1"),rounding=ROUND_HALF_UP)
                forecast.append({"month":i+1,"orders":int(units),
                                 "revenue":str(units*v["price"]),
                                 "operating_result":str(units*c-v["fixed"])})
            forecast_units=sum(row["orders"] for row in forecast)
            add("forecast_revenue",f"{months}-month projected revenue","sum(round(orders × (1+growth)^month)) × price",forecast_units*v["price"],"INR",cost_keys+["growth","months"],note+" First month uses supplied order volume.","forecast")
            add("forecast_operating_result",f"{months}-month projected operating result","sum(projected orders × contribution − fixed costs)",forecast_units*c-v["fixed"]*months,"INR",cost_keys+["growth","months"],note+" Excludes taxes and non-operating cash flows.","forecast")
        elif re.search(r"\b(?:forecasts?|projections?)\b",q,re.I):
            if growth is None or not 0<=growth["value"]<=1:
                missing.append("Unambiguous monthly order growth between 0% and 100%.")
            if period is None:
                missing.append("Unambiguous forecast horizon from 1 to 24 months.")
        decline=re.search(r"\b(\d+(?:\.\d+)?)\s*(?:%|percent\b|per cent\b)\s*(?:decline|drop|reduction|decrease)\s+in\s+(?:orders|demand|sales volume)\b",q,re.I)
        if decline and 0<=Decimal(decline.group(1))<=100:
            v["decline"]=Decimal(decline.group(1))/100;fields["decline"]={"value":v["decline"],"quote":decline.group()}
            reduced=(v["orders"]*(1-v["decline"])).quantize(Decimal("1"),rounding=ROUND_HALF_UP)
            add("scenario_profit","Monthly operating result under demand decline","round(orders × (1−decline)) × contribution − fixed costs",reduced*c-v["fixed"],"INR/month",cost_keys+["decline"],note+" Assumes demand decline translates into completed order decline.","demand_decline")
        elif re.search(r"\b(?:sensitivity|scenarios?)\b",q,re.I):
            missing.append("Specify scenario changes to volume, margin or costs.")
    elif re.search(r"\b(?:forecasts?|projections?|sensitivity|scenarios?)\b",q,re.I):
        missing.append("Complete unit economics and explicit forecast/scenario assumptions.")
    if re.search(r"\b(?:runway|cash flow|roi)\b",q,re.I):
        missing.append("Cash-flow timing, starting cash after setup, receivables, capital expenses and other relevant inputs for cash flow, runway or investment return.")
    return {"toolkit":True,"model":"typed_order","results":results,"missing":missing,"forecast":forecast,
            "provenance":"Typed order economics; Python Decimal arithmetic; assumptions shown with each calculation."}
