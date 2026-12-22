"""Render calculated figures without asking an LLM to copy or recompute them."""

def format_calculation(values: dict) -> str:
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
