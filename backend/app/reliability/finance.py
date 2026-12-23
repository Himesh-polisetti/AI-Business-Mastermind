"""Render calculated figures without asking an LLM to copy or recompute them."""

def has_calculated_results(values: dict) -> bool:
    return bool(values and (not values.get("toolkit") or values.get("results") or values.get("forecast")))


def format_calculation(values: dict) -> str:
    from backend.app.reliability.extended_finance import reconcile
    values = reconcile(values)
    if values.get("toolkit"):
        from decimal import Decimal
        import re
        def clean(text):
            return re.sub(r"https?://[^\s<>]+","[link omitted]",re.sub(r"[\r\n]+"," ",str(text))).replace("|","\\|").replace("<","&lt;").replace(">", "&gt;")[:240]
        def number(value):
            return f"{Decimal(value):,.4f}".rstrip("0").rstrip(".")
        if not has_calculated_results(values):
            missing = "; ".join(clean(x) for x in values.get("missing", []))
            return "**Calculation not completed.** " + (missing or "No validated numerical result was produced.")
        parts=["**Calculated from supplied inputs (Python)**",
               "| Metric | Result | Formula |",
               "|---|---:|---|"]
        inputs={}; notes=[]
        for r in values.get("results",[]):
            label=clean(r["title"])
            parts.append(f"| {label} | {number(r['value'])} {clean(r['unit'])} | {clean(r['formula'])} |")
            for k,v in r["inputs"].items():
                inputs.setdefault(k, v["quote"])
            if r.get("note") and r["note"] not in notes:
                notes.append(r["note"])
        # Join table rows with single newlines to keep Markdown rendering valid.
        parts=[parts[0], "\n".join(parts[1:])]
        if values.get("comparison"):
            table=["| Metric | Previous | Updated | Change |","|---|---:|---:|---:|"]
            for row in values["comparison"]:
                unit=clean(row["unit"])
                table.append(f"| {clean(row['title'])} | {number(row['before'])} {unit} | {number(row['after'])} {unit} | {number(row['change'])} {unit} |")
            parts=[parts[0],"**Previous vs. updated scenario**","\n".join(table)]
            if values.get("scenario_changes"):
                parts.append("**Changed inputs:** "+"; ".join(
                    clean(change["quote"])+" (previous: "+clean(change.get("before_quote",change["before"]))+")"
                    for change in values["scenario_changes"]))
            # The comparison is computed, not copied from a prose answer.
            op=next((r for r in values["comparison"] if r["tool"]=="operating_profit"),None)
            if op:
                b,d=map(Decimal,(op["after"],op["change"]))
                direction="improves" if d>0 else "declines" if d<0 else "is unchanged"
                status="profitable" if b>0 else "loss-making" if b<0 else "at operating break-even"
                parts.append(f"Monthly operating performance {direction}"+(f" by {number(abs(d))} {clean(op['unit'])}" if d else "")+f". Under these assumptions, the updated business is {status}.")
        else:
            scenario=next((r for r in values.get("results",[]) if r.get("tool")=="scenario_profit" and r.get("scenario")=="demand_decline"),None)
            if scenario:
                profit=Decimal(scenario["value"])
                status="profitable" if profit>0 else "loss-making" if profit<0 else "at operating break-even"
                parts.append(f"**Demand-decline scenario:** Under the stated assumptions, the business is {status}, with a monthly operating result of {number(profit)} INR.")
        if values.get("forecast"):
            quantity=clean(values.get("quantity_unit", "Orders"))
            table=[f"| Month | {quantity} | Revenue (INR) | Operating result (INR) |",
                   "|---:|---:|---:|---:|"]
            for row in values["forecast"]:
                table.append(f"| {row['month']} | {row.get('quantity',row.get('orders')):,} | {number(row['revenue'])} | {number(row['operating_result'])} |")
            parts.extend(["**Monthly forecast — conditional scenario**", "\n".join(table)])
        if inputs:
            parts.append("**Inputs:** " + "; ".join(clean(v) for v in inputs.values()))
        if notes:
            # Split shared assumption sentences from scenario-specific additions.
            notes = list(dict.fromkeys(sentence.strip() for note in notes for sentence in re.split(r"(?<=\.)\s+", note) if sentence.strip()))
            parts.append("**Assumptions:**\n" + "\n".join("- "+clean(n) for n in notes))
        if values.get("missing"):
            parts.append("**Limitations / additional inputs needed:** " + "; ".join(clean(x) for x in values["missing"]))
        return "\n\n".join(parts)
    def f(v):
        return "Not applicable" if v is None else f"{v:,.2f}"
    return (
        "**Financial calculation from your confirmed inputs**\n\n"
        "| Metric | Calculated value |\n|---|---:|\n"
        + "\n".join(f"| {name} | {f(values[key])} |" for name,key in (
            ("Monthly revenue","revenue"),("Monthly operating profit","operating_profit"),
            ("Operating margin (%)","margin_pct"),("Break-even units","break_even_units"),
            ("Annualized operating return (%)","annualized_operating_return_pct")))
        + "\n\n**Monthly volume scenarios**\n"
        + "\n".join(f"- {float(k)*100:g}% of expected sales: {f(v)} operating profit" for k,v in values["scenario_profit"].items())
        + "\n\n" + values["assumptions"]
    )
