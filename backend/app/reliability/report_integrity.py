"""Material interpretation checks used by business-report generation.

These are narrow, explainable checks, not proof of general claim accuracy.
Uncertain scenarios and explicitly supplied metrics remain valid.
"""
import re


def report_guidance(question, calc=None):
    guidance=(
        " Match the scope of evidence: niche product/category data, textbook examples and a competitor's single "
        "case do not establish broad sector trends or local demand. Prefer dated primary evidence for current facts; disclose missing dates. Cite evidence in the same paragraph for factual "
        "market numbers and specific real-world claims. Label unverified inferences and proposed KPI targets explicitly. "
        "For a roadmap provide dated or time-bounded steps, measurable targets, measurement method and decision triggers "
        "rather than repeating an overview. Treat financial projections as conditional, not actual cash flow. "
    )
    if re.search(r"\b(?:cac|acquisition|retention|churn|unit economics|contribution|profitability)\b",question,re.I):
        guidance+=(
            "Customer acquisition share is not churn or retention; retention requires customer/cohort history. "
            "Do not infer a churn or retention percentage from a new-customer share of completed orders. "
            "Holding other business inputs constant, increasing contribution per order improves operating profit; "
            "reduce variable costs/CAC, not contribution. Positive contribution does not establish overall profit or cash flow. "
        )
    return guidance


def interpretation_issues(text, question, calc=None):
    """Detect narrow contradictions; do not reject unknown actual inputs or conditional advice."""
    errors=[]
    # Only when the user gave a new-customer share of orders, with no stated churn.
    typed=(calc or {}).get("model")=="typed_order"
    share=typed and any("new_share" in (r.get("inputs") or {}) for r in (calc or {}).get("results",[]))
    stated_churn=bool(re.search(r"\bchurn(?: rate)?\s*(?:is|was|=|:|of|at)\s*\d+(?:\.\d+)?\s*%",question,re.I))
    if share and not stated_churn:
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
            if not re.search(r"\b(?:new customers?|acqui(?:red|sition)|completed orders|new customer share)\b",sentence,re.I):
                continue
            if re.search(r"\b(?:not|cannot|doesn't|does not|unknown|hypothetical|if|assume|suppose)\b",sentence,re.I):
                continue
            if re.search(r"\bchurn(?: rate)?\s*(?:is|of|=|:|at|~|≈|approximately|about)?\s*[~≈]?\s*\d+(?:\.\d+)?\s*(?:%|percent)",sentence,re.I):
                errors.append("New-customer share of completed orders cannot establish a customer churn rate.")
                break
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        if re.search(r"\b(?:not|never|if|assuming|hypothetical|trade.off|tradeoff|temporarily|temporar(?:y|ily)|may|might|even if)\b",sentence,re.I):
            continue
        reverse = re.search(r"\b(?:reduc(?:e|ing)|lower(?:ing)?|decreas(?:e|ing))\s+(?:the\s+|your\s+)?(?:unit\s+)?contribution(?:\s+(?:margin|per order|per unit))?\b.{0,80}\b(?:profitability|increase profit|improve profit)\b",sentence,re.I)
        referent = re.search(r"\bcontribution(?:\s+(?:margin|per order|per unit))?\s+(?:of|is|=|:)\s*(?:₹|INR\s*)?\d[\d,.]*(?:\s*(?:INR|rupees))?(?:\s*(?:/|per\s+)(?:order|unit|units))?(?:\s+after\s+(?:blended\s+)?CAC)?\s*;\s*(?:reduc(?:e|ing)|lower(?:ing)?|decreas(?:e|ing))\s+(?:this|it)\b.{0,70}\bprofitability\b",sentence,re.I)
        if reverse or referent:
            errors.append("Reducing unit contribution, with other inputs unchanged, does not improve profitability.")
            break
    # Require attribution only for clearly stated external market statistics.
    # Do not require citations for hypothetical business metrics or recommendations.
    if re.search(r"\b(?:market|industry)\b",question,re.I):
        for paragraph in re.split(r"\n\s*\n",text):
            external=re.search(
                r"\b(?:market\s+(?:size|value|valuation|reached|was valued|is valued|is projected)|CAGR)\b.{0,100}"
                r"(?:USD|US\$|\$|EUR|₹|\d+(?:\.\d+)?\s*%)",paragraph,re.I)
            if external and not re.search(r"\[E\d+\]",paragraph) and not re.search(
                    r"\b(?:if|hypothetical|illustrative|not available|unavailable)\b",paragraph,re.I):
                errors.append("An external market statistic needs a supporting evidence citation in the same paragraph or must be omitted.")
                break
    return errors
