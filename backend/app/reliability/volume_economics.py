"""Explicit INR per-unit business model. No LLM-selected arithmetic."""
import re
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP

# Keep parsing conservative: a value must have an explicit label or unit.
def parse_volume_fields(q, value):
    unit = r"(?:units?|lit(?:re|er)s?|ltrs?|kg|kilograms?|pieces?)"
    money = r"(?:₹|INR\s*|Rs\.?\s*)"
    num = r"(?<![\w.,+−-])(\d[\d,]*(?:\.\d+)?)"
    def canonical(s):
        s=s.lower()
        return "litres" if s.startswith(("lit","ltr")) else "kg" if s.startswith(("kg","kilogram")) else "pieces" if s.startswith("piece") else "units"
    def collect(patterns):
        found=[]
        for pattern in patterns:
            for m in re.finditer(pattern,q,re.I):
                found.append((Decimal(m.group(1).replace(",","")),canonical(m.group(2)),m.group().strip()))
        if len({(x[0],x[1]) for x in found})>1:
            return False
        if not found:
            return None
        return found[0]
    sep=r"\s*(?:is\s+|are\s+|of\s+|at\s+)?[:=]?\s*"
    per=r"\s*(?:per\s+|/\s*)"
    def rate_label(label):
        pattern=label+per+"("+unit+")"+sep+money+num
        # Convert unit-first into the same representation as amount-first.
        found=[(Decimal(m[2].replace(",","")),canonical(m[1]),m[0]) for m in re.finditer(pattern,q,re.I)]
        return found
    price=collect([r"\b(?:selling price|sale price|unit price|price)"+sep+money+num+per+"("+unit+")",
                   r"\bat\s+"+money+num+per+"("+unit+")"])
    cost=collect([r"\b(?:total\s+)?variable costs?"+sep+money+num+per+"("+unit+")"])
    # Common explicit variable-cost components. Distinct components may be
    # summed; aliases inside one component must agree. Never add a total twice.
    component_labels={
        "production":r"(?:production|manufacturing)",
        "selling":r"(?:selling|sales)",
        "packaging":r"packaging",
        "delivery":r"(?:delivery|shipping|distribution)",
    }
    components=[]
    incomplete_components=False
    for key,label in component_labels.items():
        component_label=r"\b(?:variable "+label+r" costs?|"+label+r" variable costs?)"
        component=collect([component_label+sep+money+num+per+"("+unit+")"])
        alternatives=rate_label(component_label)
        if component is False: return None
        if component: alternatives.append(component)
        if len({(x[0],x[1]) for x in alternatives})>1: return None
        if alternatives:
            components.append(alternatives[0])
        elif re.search(component_label,q,re.I):
            incomplete_components=True
    # A total expressed in unit-first form is also authoritative.
    total_alternatives=rate_label(r"\b(?:total\s+)?variable costs?")
    if cost is False: return None
    if cost: total_alternatives.append(cost)
    if len({(x[0],x[1]) for x in total_alternatives})>1: return None
    cost=total_alternatives[0] if total_alternatives else None
    if components:
        if len({item[1] for item in components})!=1: return None
        total=sum(item[0] for item in components)
        if cost is not False and cost is not None:
            if cost[1]!=components[0][1] or cost[0]<total: return None
        elif cost is None and not incomplete_components:
            cost=(total,components[0][1]," + ".join(item[2] for item in components))

    if price is False or cost is False: return None
    for label,current in [(r"\b(?:selling price|sale price|unit price|price)",price)]:
        alternatives=rate_label(label)
        if alternatives:
            if current: alternatives.append(current)
            if len({(x[0],x[1]) for x in alternatives})!=1: return None
            price=alternatives[0]
    volume=collect([r"\b(?:monthly (?:sales(?: volume)?|volume|production(?: volume)?|units sold|quantity)|sales volume)"+sep+num+r"\s+("+unit+r")\b",
                    num+r"\s+("+unit+r")\s*(?:monthly|per\s+month|/\s*month)\b"])
    fixed=value(q,r"\b(?:monthly fixed (?:expenses|costs?)|fixed monthly (?:expenses|costs?))")
    if volume is False or not price or not volume:
        return None
    if (cost and len({price[1],cost[1],volume[1]})!=1) or price[1]!=volume[1]:
        return None
    p,n=price[0],volume[0]
    if p<=0 or n<0 or max(p,n)>Decimal("1e12"):
        return None
    u=price[1]
    fields={"price":{"value":p,"quote":price[2],"unit":"INR/"+u},
            "volume":{"value":n,"quote":volume[2],"unit":u+"/month"}}
    if cost:
        if cost[0]<0 or cost[0]>Decimal("1e12"): return None
        # Explicitly labeled components are included only once; other costs
        # remain an assumption, not facts asserted by the parser.
        fields["variable_cost"]={"value":cost[0],"quote":cost[2],"unit":"INR/"+u}
    if fixed:
        fields["fixed_cost"]=dict(fixed,unit="INR/month")
    return fields,u

def calculate_volume_economics(q, value, horizon):
    parsed=parse_volume_fields(q,value)
    if parsed is None: return None
    fields,u=parsed
    return calculate_volume_fields(fields,u,q,value,horizon)

def calculate_volume_fields(fields,u,q,value,horizon):
    fields={k:dict(v) for k,v in fields.items()}
    p,n=fields["price"]["value"],fields["volume"]["value"]
    c=fields.get("variable_cost",{}).get("value")
    f=fields.get("fixed_cost",{}).get("value")
    if p<=0 or min(p,n)<0 or any(v["value"]<0 or v["value"]>Decimal("1e12") for v in fields.values()):
        return None
    results=[]; missing=[]; forecast=[]
    base_note="Assumes all stated monthly volume is sold, variable cost includes all variable expenses and fixed costs do not overlap. Excludes taxes and non-operating cash flows."
    def add(tool,title,formula,amount,unit,keys,note=base_note,scenario="baseline"):
        results.append({"tool":tool,"title":title,"formula":formula,"value":str(amount),"unit":unit,
                        "status":"registered","scenario":scenario,"note":note,
                        "inputs":{k:dict(fields[k],value=str(fields[k]["value"])) for k in keys}})
    keys=list(fields)
    add("revenue","Monthly revenue","price × sold volume",p*n,"INR/month",["price","volume"])
    if c is None:
        missing.append("Variable cost per sold unit (or non-overlapping variable cost components).")
    if f is None:
        missing.append("Monthly fixed expenses.")
    if c is None:
        if re.search(r"\b(?:forecast|projections?|scenarios?|decline|decrease|reduction)\b",q,re.I):
            missing.append("Variable and fixed costs are needed for operating-profit forecasts and scenarios.")
        return {"toolkit":True,"model":"typed_volume","results":results,"missing":missing,"forecast":[],"quantity_unit":u}
    contribution=p-c
    add("variable_cost_total","Monthly variable costs","variable cost × volume",c*n,"INR/month",["variable_cost","volume"])
    add("contribution","Contribution per unit","price − variable cost",contribution,"INR/"+u,["price","variable_cost"])
    add("contribution_margin_pct","Contribution margin ratio","unit contribution ÷ price × 100",contribution/p*100,"%",["price","variable_cost"])
    add("contribution_total","Monthly contribution","(price − variable cost) × volume",contribution*n,"INR/month",["price","variable_cost","volume"])
    if f is None:
        return {"toolkit":True,"model":"typed_volume","results":results,"missing":missing,"forecast":[],"quantity_unit":u}
    add("operating_profit","Monthly operating profit","unit contribution × volume − fixed costs",contribution*n-f,"INR/month",keys)
    if contribution>0:
        be=(f/contribution).to_integral_value(rounding=ROUND_CEILING)
        add("break_even","Monthly break-even volume","ceil(fixed costs ÷ unit contribution)",be,u+"/month",["price","variable_cost","fixed_cost"],base_note+" Rounded up to whole sale units.")
        if n>0 and re.search(r"\bmargin of safety\b",q,re.I):
            # Use theoretical break-even for the ratio, not the rounded sale-unit threshold.
            add("margin_of_safety","Margin of safety percentage","(volume − unrounded break-even) ÷ volume × 100",(n-f/contribution)/n*100,"%",keys)
        elif n==0 and re.search(r"\bmargin of safety\b",q,re.I):
            missing.append("Positive sold volume is required for margin of safety percentage.")
    else:
        missing.append("No finite positive-volume break-even at the supplied unit contribution.")
    growth=value(q,r"\b(?:expected\s+)?monthly (?:sales(?: volume)?|order|volume)?\s*growth(?: rate)?",True)
    period=horizon(q)
    if growth and period and 0<=growth["value"]<=1:
        fields.update(growth=dict(growth,unit="fraction"),months=dict(period,unit="months"))
        months=int(period["value"])
        for i in range(months):
            qty=(n*(1+growth["value"])**i).quantize(Decimal("1"),rounding=ROUND_HALF_UP)
            forecast.append({"month":i+1,"quantity":int(qty),"revenue":str(p*qty),"operating_result":str(contribution*qty-f)})
        note=base_note+" Conditional growth scenario, constant prices and costs; first month uses supplied volume, rounded half-up to whole units."
        add("forecast_revenue",f"{months}-month projected revenue","sum(monthly revenue)",sum(Decimal(r["revenue"]) for r in forecast),"INR",keys+["growth","months"],note,"forecast")
        add("forecast_operating_result",f"{months}-month projected operating profit","sum(monthly profit)",sum(Decimal(r["operating_result"]) for r in forecast),"INR",keys+["growth","months"],note,"forecast")
    elif re.search(r"\b(?:forecasts?|projections?)\b",q,re.I):
        missing.append("Explicit monthly volume growth and forecast horizon (1–24 months).")
    decline=re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b|per cent\b)\s*(?:decline|drop|reduction|decrease)\s+in\s+(?:demand|sales(?: volume)?|volume|orders)",q,re.I)
    if decline and 0<=Decimal(decline[1])<=100:
        d=Decimal(decline[1])/100
        fields["decline"]={"value":d,"quote":decline[0],"unit":"fraction"}
        qty=(n*(1-d)).quantize(Decimal("1"),rounding=ROUND_HALF_UP)
        scenario_keys=keys+["decline"]
        scenario_note=base_note+" Demand decline translates into sold volume decline."
        add("scenario_volume","Monthly sold volume under demand decline","round(volume × (1 − decline))",qty,u+"/month",scenario_keys,scenario_note,"demand_decline")
        add("scenario_revenue","Monthly revenue under demand decline","reduced volume × price",qty*p,"INR/month",scenario_keys,scenario_note,"demand_decline")
        add("scenario_profit","Monthly operating profit under demand decline","round(volume × (1 − decline)) × contribution − fixed costs",qty*contribution-f,"INR/month",scenario_keys,scenario_note,"demand_decline")
        add("scenario_profit_change","Change in monthly operating profit","(reduced volume − baseline volume) × contribution",(qty-n)*contribution,"INR/month",scenario_keys,scenario_note,"demand_decline")
    shocks=list(re.finditer(r"(\d+(?:\.\d+)?)\s*%\s*(?:increase|rise|growth)\s+in\s+raw material costs?",q,re.I))
    shares=list(re.finditer(r"raw materials?\s+(?:represent|account for|constitute|are|make up)\s*(\d+(?:\.\d+)?)\s*%\s+of\s+(?:total\s+)?variable costs?",q,re.I))
    if len(shocks)==len(shares)==1 and 0<=Decimal(shares[0][1])<=100:
        shock,share=Decimal(shocks[0][1])/100,Decimal(shares[0][1])/100
        fields.update(shock={"value":shock,"quote":shocks[0][0],"unit":"fraction"},raw_share={"value":share,"quote":shares[0][0],"unit":"fraction"})
        new_cost=c*(1+share*shock); new_contribution=p-new_cost
        sk=keys+["shock","raw_share"]
        note=base_note+" Only the raw-material component changes; other variable costs, volume and price remain constant."
        add("raw_shock_cost","Unit variable cost after raw material increase","variable cost × (1 + raw share × increase)",new_cost,"INR/"+u,sk,note,"raw_material_shock")
        add("raw_shock_contribution","Unit contribution after raw material increase","price − revised unit cost",new_contribution,"INR/"+u,sk,note,"raw_material_shock")
        add("raw_shock_profit","Monthly operating profit after raw material increase","revised contribution × volume − fixed costs",new_contribution*n-f,"INR/month",sk,note,"raw_material_shock")
        add("raw_shock_profit_change","Monthly operating profit change","revised profit − baseline profit",(new_contribution-contribution)*n,"INR/month",sk,note,"raw_material_shock")
        if new_contribution>0:
            add("raw_shock_break_even","Break-even volume after raw material increase","ceil(fixed costs ÷ revised contribution)",(f/new_contribution).to_integral_value(rounding=ROUND_CEILING),u+"/month",sk,note,"raw_material_shock")
    elif shocks:
        missing.append("Explicit raw-material share of total variable costs and one unambiguous cost increase.")
    if re.search(r"\b(?:runway|cash flow|roi)\b",q,re.I):
        missing.append("Cash flow timing, available cash after setup and other cash-flow or investment inputs.")
    return {"toolkit":True,"model":"typed_volume","results":results,"missing":missing,"forecast":forecast,"quantity_unit":u,
            "provenance":"Typed unit-volume model; Decimal arithmetic; baseline and scenarios separate."}
