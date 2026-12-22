"""Render calculated figures without asking an LLM to copy or recompute them."""

def format_calculation(values: dict) -> str:
    if values.get("toolkit"):
        from decimal import Decimal
        import re
        def clean(text):
            return re.sub(r"https?://[^\s<>]+","[link omitted]",re.sub(r"[\r\n]+"," ",str(text))).replace("|","\\|").replace("<","&lt;").replace(">", "&gt;")[:240]
        parts=["**Calculated from supplied inputs (Python)**"]
        for r in values.get("results",[]):
            label=clean(r["title"])
            parts.append(f"- **{label}:** {Decimal(r['value']):,.4f}".rstrip("0").rstrip(".") + " " + clean(r["unit"]))
            parts.append("  - Formula: " + clean(r["formula"]) + "; inputs: " + ", ".join(clean(k)+"="+clean(v["quote"]) for k,v in r["inputs"].items()) + ". " + clean(r["note"]))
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
