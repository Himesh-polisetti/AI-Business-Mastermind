"""Extract exact user numbers and bind model-selected tools to those numbers only."""
from __future__ import annotations
import json,re
from decimal import Decimal
from backend.app.reliability.calculator import TOOLS, decimal, safe_calculate, registered_calculation, CalculationError

NUM=re.compile(r"(?<![\w./-])(?P<currency>₹|Rs\.?\s*|INR\s*|USD\s*|\$|EUR\s*|£)?(?P<num>[+-]?\d[\d,]*(?:\.\d+)?)\s*(?P<scale>lakhs?|lacs?|crores?|thousand|million|billion)?\s*(?P<unit>%|percent|units?|days?|months?|years?|hours?|kg|litres?|ltrs?)?(?![\w/]|\.(?=\d))",re.I)
SCALE={"lakh":100000,"lac":100000,"crore":10000000,"thousand":1000,"million":1000000,"billion":1000000000}
SCHEMA={"type":"object","properties":{"operations":{"type":"array","items":{"type":"object","properties":{
    "tool":{"type":"string","enum":[*TOOLS,"expression"]},"title":{"type":"string"},
    "inputs":{"type":"array","items":{"type":"object","properties":{"field":{"type":"string"},"id":{"type":"string"}},"required":["field","id"]}},
    "formula":{"type":"string"},"unit":{"type":"string"},"assumption":{"type":"string"}
    },"required":["tool","title","inputs"]}},"missing":{"type":"array","items":{"type":"string"}}},"required":["operations","missing"]}

def extract_numbers(question):
    facts=[]
    for m in NUM.finditer(question[:8000]):
        try:
            raw=m.group("num").replace(",","")
            scale=(m.group("scale") or "").lower().rstrip("s")
            unit=(m.group("unit") or "").lower()
            currency=(m.group("currency") or "").strip().lower()
            d=decimal(Decimal(raw)*SCALE.get(scale,1))
            if currency: unit="INR" if currency.startswith(("₹","rs","inr")) else "USD" if currency in ("usd","$") else "EUR" if currency=="eur" else "GBP"
            elif unit in ("%","percent"): unit="%"
            elif scale: unit="amount, currency to confirm"
            else: unit=unit or "number"
            prefix=question[max(0,m.start()-45):m.start()]
            periods=re.findall(r"\b(monthly|annually|annual|yearly|daily|weekly)\b",prefix,re.I)
            period={"monthly":"month","annually":"year","annual":"year","yearly":"year","daily":"day","weekly":"week"}.get(periods[-1].lower(),"") if periods else ""
            facts.append({"id":f"N{len(facts)+1}","value":str(d),"unit":unit,"period_hint":period,"quote":m.group().strip(),
                          "near":question[max(0,m.start()-38):min(len(question),m.end()+22)].strip(),"start":m.start(),"end":m.end()})
        except (CalculationError,ArithmeticError): continue
        if len(facts)>=24: break
    return facts

def _known_revenue_change(question,facts):
    # Only match explicitly paired old/new revenue in a single clause; no guessed pairing.
    match=re.search(r"\brevenue\b[^.!?;\n]{0,55}\b(?:from|was)\s+([^\n;]+?)\s+\bto\b\s+([^\n;]+)",question,re.I)
    if not match: return []
    f=[x for x in facts if match.start(1)<=x["start"]<match.end(1)]
    g=[x for x in facts if match.start(2)<=x["start"]<match.end(2)]
    if len(f)!=1 or not g: return []
    a,b=f[0],g[0]
    currencies=("INR","USD","EUR","GBP")
    if a["unit"] in currencies and b["unit"]=="amount, currency to confirm":
        # Explicit from/to phrasing in the same clause shares the stated currency.
        b["unit"]=a["unit"]
    if a["unit"]!=b["unit"] or a["unit"] not in (*currencies,"amount, currency to confirm"): return []
    return [{"tool":name,"title":title,"confirmed_revenue_pair":True,"inputs":[{"field":"old","id":a["id"]},{"field":"new","id":b["id"]}]}
            for name,title in [("difference","Revenue change"),("percent_change","Revenue change (%)")]]

def _same_money_units(facts):
    units={f["unit"] for f in facts if f["unit"] in ("INR","USD","EUR","GBP")}
    if len(units)>1: raise CalculationError("Mixed currencies require explicit conversion data.")
    return next(iter(units),"currency")

def execute_plan(operations,facts):
    lookup={f["id"]:f for f in facts}
    results=[]; rejected=[]; seen=set()
    for op in operations[:8]:
        try:
            name=op["tool"]
            links=op["inputs"]
            if not isinstance(links,list) or not links or len(links)>16: raise CalculationError("Invalid input bindings.")
            if any(not isinstance(x,dict) or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}",str(x.get("field",""))) or x.get("id") not in lookup for x in links): raise CalculationError("Unknown or invalid input reference.")
            if len({x["field"] for x in links})!=len(links): raise CalculationError("Duplicate field.")
            bindings={x["field"]:lookup[x["id"]] for x in links}
            signature=(name,tuple(sorted((k,v["id"]) for k,v in bindings.items())),op.get("formula",""))
            if signature in seen: continue
            values={k:decimal(v["value"])/100 if v["unit"]=="%" else decimal(v["value"]) for k,v in bindings.items()}
            unit=_same_money_units(list(bindings.values()))
            if name=="expression":
                formula=str(op.get("formula") or "")
                # Every supplied number is a named binding; no model-invented values.
                result=safe_calculate(formula,values)
                if not any(re.search(r"\b"+re.escape(k)+r"\b",formula) for k in values): raise CalculationError("Formula does not use supplied values.")
                note="Dynamic model-proposed formula; verify financial interpretation and period. Percent inputs normalized to fractions."
                output_unit=str(op.get("unit") or "formula units (confirm)")[:40]
                status="conditional_formula"
            else:
                # Basic dimension protection for approved tools.
                for k,f in bindings.items():
                    if k=="units" and f["unit"] in ("INR","USD","EUR","GBP","%","days","months","years"): raise CalculationError("Sales units have incompatible dimension.")
                    if k!="units" and f["unit"] in ("%","days","months","years","units","unit","hours","kg","litres"): raise CalculationError("Financial amount has incompatible dimension.")
                periods={f.get("period_hint") for f in bindings.values() if f.get("period_hint")}
                if name in ("difference","percent_change","gross_profit","operating_profit","margin","net_cash_flow","inventory_turnover","scenario_profit") and len(periods)>1:
                    raise CalculationError("Mismatched accounting periods.")
                result,tool=registered_calculation(name,values)
                formula=tool.expression; note=tool.note; output_unit=unit if tool.unit in ("currency","input unit") else tool.unit
                status="registered"
            seen.add(signature)
            title = ("Revenue change (%)" if name=="percent_change" else "Revenue change") if op.get("confirmed_revenue_pair") and name in ("difference","percent_change") else ("Custom proposed formula" if name=="expression" else name.replace("_"," ").capitalize())
            results.append({"tool":name,"title":title,
                            "formula":formula,"inputs":{k:{"quote":v["quote"],"value":str(values[k]),"unit":v["unit"]} for k,v in bindings.items()},
                            "value":str(result.quantize(Decimal("0.0001"))),"unit":output_unit,
                            "note":note,"status":status})
        except (CalculationError,KeyError,TypeError,AttributeError,ArithmeticError) as exc:
            rejected.append("Skipped a proposed calculation: incompatible or missing inputs or unsafe formula.")
    return results,rejected

async def calculate_from_chat(question, ask, *, dynamic=True):
    facts=extract_numbers(question)
    initial=_known_revenue_change(question,facts)
    operations=list(initial)
    missing=[]
    # Always compute explicit paired revenue changes deterministically, even if model fails.
    if facts and dynamic:
        try:
            compact=[{k:x[k] for k in ("id","value","unit","period_hint","quote","near")} for x in facts]
            response,_=await ask(
                "Plan only requested meaningful arithmetic. Do not solve the arithmetic. Bind EVERY input to exact IDs below. "
                "Never invent inputs or collect outside data. Prefer registered tools. For a genuinely custom formula use expression "
                "with named fields, allowed constants 0,1,2,100 and +,-,*,/,**,abs,min,max,sqrt,mean,stdev,ln,log10,ceil. "
                "Percentage inputs arrive as fractions. Do not confuse monthly, yearly, per-unit or one-time amounts; if uncertain list missing information. "
                "Do not estimate absent costs, profit or cash burn. Maximum 4 proposed operations. "
                "Given request: "+question[:2400]+"\nInputs: "+json.dumps(compact,ensure_ascii=False)+
                "\nRegistered tools: "+json.dumps({k:list(v.fields) for k,v in TOOLS.items()}),
                schema=SCHEMA,limit=480,purpose="finance_plan")
            data=json.loads(response["content"])
            if not response.get("truncated"):
                operations.extend({k:v for k,v in op.items() if k!="confirmed_revenue_pair"} for op in data.get("operations",[])[:4] if isinstance(op,dict))
                missing=[str(x)[:160] for x in data.get("missing",[])[:4]]
        except Exception:
            missing.append("Additional calculation intent could not be safely resolved.")
    results,rejected=execute_plan(operations,facts)
    if not results:
        missing.append("Provide the specific quantities, costs or cash flows and matching time periods needed for the requested calculation.")
    return {"toolkit":True,"results":results,"missing":list(dict.fromkeys(missing+rejected))[:6],
            "provenance":"Numbers extracted from the latest user message; arithmetic executed by Python. Tool bindings and formula meanings may require confirmation."}
