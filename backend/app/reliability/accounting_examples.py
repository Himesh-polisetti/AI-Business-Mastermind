"""Auditable, provider-independent arithmetic for introductory accounting examples.

The examples contain invented teaching data, never user/company facts. Recognition is
deliberately narrow: any extra task, actual figures, specific industry, or source
request goes to the normal pipeline. The calculation helpers are independent of
wording and currency and use exact decimal arithmetic.
"""
from dataclasses import dataclass
from decimal import Decimal
import re
from typing import Iterable

ZERO = Decimal(0)


def amount(value):
    d = Decimal(str(value))
    if not d.is_finite() or d < 0:
        raise ValueError("Amounts must be finite and non-negative.")
    return d


@dataclass(frozen=True)
class ProfitExample:
    units: int
    price: Decimal
    variable_production_per_unit: Decimal
    variable_selling_per_unit: Decimal
    fixed_production: Decimal
    fixed_operating: Decimal
    interest: Decimal
    tax_rate: Decimal  # illustrative fraction, not a real tax rate

    def calculate(self):
        if type(self.units) is not int or self.units <= 0:
            raise ValueError("Positive whole units required.")
        price, production, selling, fixed_prod, fixed_ops, interest, rate = (
            amount(v) for v in (self.price, self.variable_production_per_unit,
                                self.variable_selling_per_unit, self.fixed_production,
                                self.fixed_operating, self.interest, self.tax_rate))
        if rate > 1:
            raise ValueError("Tax rate must be a fraction from 0 to 1.")
        revenue = price * self.units
        variable_cogs = production * self.units
        variable_selling = selling * self.units
        cogs = variable_cogs + fixed_prod
        gross = revenue - cogs
        contribution = revenue - variable_cogs - variable_selling
        operating = contribution - fixed_prod - fixed_ops
        pretax = operating - interest
        taxes = max(ZERO, pretax) * rate  # assumes no tax benefit from a loss
        return dict(revenue=revenue, cogs=cogs, variable_cogs=variable_cogs,
                    variable_selling=variable_selling, gross_profit=gross,
                    contribution=contribution, operating_profit=operating,
                    pretax=pretax, taxes=taxes, net_profit=pretax - taxes)


@dataclass(frozen=True)
class Period:
    """Simplified product sale ledger: advance, inventory and credit collections.

    Cash movements for each period are explicit; delivery earns revenue and
    consumes existing inventory. Overhead is expensed and paid in that period.
    No taxes, depreciation, liabilities to suppliers, loans, or other transactions.
    """
    receipts: Decimal = ZERO
    inventory_purchases: Decimal = ZERO
    overhead: Decimal = ZERO
    earned_revenue: Decimal = ZERO
    inventory_consumed: Decimal = ZERO


def cash_profit_ledger(periods: Iterable[Period], *, opening_cash=ZERO):
    cash = amount(opening_cash)
    inventory = ZERO
    contract_balance = ZERO  # positive = advance; negative = receivable (one contract)
    total_profit = ZERO
    total_cash_flow = ZERO
    rows = []
    for period in periods:
        receipts, purchase, overhead, revenue, cogs = (
            amount(v) for v in (period.receipts, period.inventory_purchases,
                                period.overhead, period.earned_revenue,
                                period.inventory_consumed))
        inventory += purchase - cogs
        if inventory < 0:
            raise ValueError("Cannot expense more inventory than purchased.")
        contract_balance += receipts - revenue
        cash_flow = receipts - purchase - overhead
        profit = revenue - cogs - overhead
        cash += cash_flow
        total_profit += profit
        total_cash_flow += cash_flow
        # Under the simplified assumptions, profit bridges to cash exactly.
        # Negative cash indicates a funding gap, not an actual bank overdraft.
        if total_profit - inventory + contract_balance != total_cash_flow:
            raise ValueError("Cash/profit reconciliation failed.")
        rows.append(dict(receipts=receipts, purchases=purchase, overhead=overhead,
                         revenue=revenue, cogs=cogs, profit=profit, cash_flow=cash_flow,
                         cash=cash, inventory=inventory, advance=max(ZERO, contract_balance),
                         receivable=max(ZERO, -contract_balance),
                         cumulative_profit=total_profit, cumulative_cash_flow=total_cash_flow))
    if not rows:
        raise ValueError("At least one period is required.")
    return rows


# Controlled wording only. Do not use a keyword match to replace the user's actual task.
_TERM = r"(?:gross profit|contribution margin|operating profit|net profit|cash flow|profitability|net income)"
_LIST = rf"{_TERM}(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+|\s+vs\.?\s+|\s+versus\s+){_TERM})+"
_QUESTION = re.compile(
    rf"(?:please )?(?:(?:explain|describe) (?:the )?differences? between|compare|what (?:is|are) the differences? between) "
    rf"(?P<terms>{_LIST}) (?:using|with) (?:a|one|an) (?:simple |practical |hypothetical |worked )*(?:business |numerical )?example"
    r"[.?!]?(?:\s+(?:keep (?:it|the explanation|the answer) (?:clear and )?concise|keep it simple|keep it brief))?[.?!]?",
    re.I,
)


_PROFIT_TERMS = {"gross profit", "contribution margin", "operating profit", "net profit"}


def _accounting_terms(question):
    match = _QUESTION.fullmatch(" ".join(question.strip().lower().split()))
    return re.findall(_TERM, match.group("terms")) if match else []


def accounting_example_kind(question: str):
    terms = _accounting_terms(question)
    if 2 <= len(terms) <= 4 and len(terms) == len(set(terms)) and set(terms) <= _PROFIT_TERMS:
        return "profit_metrics"
    if len(terms) == 2 and "cash flow" in terms and (
            "profitability" in terms or "net profit" in terms or "net income" in terms):
        return "cash_vs_profit"
    return None


def _money(n):
    # All built-in example values are integral; retain cents for other data if used.
    return f"-₹{abs(n):,.2f}".removesuffix(".00") if n < 0 else f"₹{n:,.2f}".removesuffix(".00")


def render_profit_example(terms=None):
    example = ProfitExample(100, Decimal(100), Decimal(40), Decimal(10),
                            Decimal(500), Decimal(1500), Decimal(250), Decimal(".20"))
    v = example.calculate()
    terms = _PROFIT_TERMS if terms is None else set(terms)
    rows = {
        "gross profit": f"| Gross profit | Revenue − COGS ({_money(v['cogs'])}, including fixed production cost) | {_money(v['gross_profit'])} |",
        "contribution margin": f"| Contribution margin | Revenue − all variable costs ({_money(v['variable_cogs'] + v['variable_selling'])}) | {_money(v['contribution'])} |",
        "operating profit": f"| Operating profit | Revenue − all operating costs ({_money(v['revenue'] - v['operating_profit'])}) | {_money(v['operating_profit'])} |",
        "net profit": f"| Net profit | Operating profit ({_money(v['operating_profit'])}) − interest ({_money(example.interest)}) − tax ({_money(v['taxes'])}) | {_money(v['net_profit'])} |",
    }
    explanations = {
        "gross profit": "Gross profit measures sales after production costs.",
        "contribution margin": "Contribution measures what remains after every variable cost to cover fixed costs and profit.",
        "operating profit": "Operating profit measures core operations before interest and tax.",
        "net profit": "Net profit includes financing and taxes. **Net profit is not cash flow**: credit sales, inventories and non-cash expenses can make them differ.",
    }
    explanation = " ".join(explanations[term] for term in rows if term in terms)
    if {"gross profit", "contribution margin"} <= terms:
        explanation += " Gross profit and contribution differ because COGS can contain fixed production costs, and contribution subtracts variable selling costs."
    return (
        "**Hypothetical example — one day at a small café.** Assume 100 items sold at ₹100 each; "
        "variable production cost ₹40 and selling cost ₹10 per item; fixed production cost ₹500; "
        "fixed operating cost ₹1,500; interest ₹250; illustrative income tax 20% of positive pre-tax profit. "
        "All items made are sold; no other income or expenses.\n\n"
        f"Revenue: 100 × ₹100 = **{_money(v['revenue'])}**.\n\n"
        "| Metric | Calculation | Result |\n|---|---|---:|\n"
        + "\n".join(row for term, row in rows.items() if term in terms)
        + "\n\n" + explanation
    )


def render_cash_example():
    periods = [Period(receipts=Decimal(5000), overhead=Decimal(2000)),
               Period(inventory_purchases=Decimal(1500), overhead=Decimal(2000)),
               Period(receipts=Decimal(5000), overhead=Decimal(2000),
                      earned_revenue=Decimal(10000), inventory_consumed=Decimal(1500))]
    ledger = cash_profit_ledger(periods, opening_cash=Decimal(1000))
    table = ["| Month | Cash received | Cash paid | Revenue earned | Expenses recognized | Net cash flow | Profit |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for i, r in enumerate(ledger, 1):
        cells = [r["receipts"], r["purchases"]+r["overhead"], r["revenue"],
                 r["cogs"]+r["overhead"], r["cash_flow"], r["profit"]]
        table.append(f"| {i} | " + " | ".join(_money(n) for n in cells) + " |")
    end = ledger[-1]
    return (
        "**Profitability** measures revenue earned minus expenses recognized over a period. "
        "**Cash flow** measures actual cash received minus cash paid during that period.\n\n"
        "**Hypothetical example — a bakery:** a ₹10,000 order is delivered in month 3. "
        "The customer pays ₹5,000 upfront in month 1 and the rest on delivery. "
        "The bakery buys ₹1,500 of ingredients in month 2, uses them on delivery, "
        "and pays ₹2,000 in overhead each month. Assume accrual accounting, no tax or other transactions.\n\n"
        + "\n".join(table) + "\n\n"
        f"Month 1 has positive cash flow but a loss; the deposit is a liability until delivery. "
        f"Month 2's ingredients remain inventory until consumed in month 3. "
        f"Month 3 recognizes the sale and its cost, without expensing earlier overhead twice. "
        f"Total profit: **{_money(end['cumulative_profit'])}**; total net cash flow: "
        f"**{_money(end['cumulative_cash_flow'])}**. The totals coincide here because the entire "
        "order is settled, not because profit always equals cash.\n\n"
        "A profitable business can still face a cash shortage if collections arrive after payments are due."
    )


def accounting_example_answer(question):
    kind = accounting_example_kind(question)
    if kind == "profit_metrics":
        return render_profit_example(_accounting_terms(question))
    if kind == "cash_vs_profit":
        return render_cash_example()
    return None


_ACCOUNTING = re.compile(r"\b(?:(?:un)?profit(?:s|ability|able|ably)?|depreciation|cash[ -]flow|liquidity|break[ -]even|contribution margin|"
                         r"accrual|cogs|income statement|working capital|insolven\w*|bankrupt\w*|"
                         r"financial projections?|unit economics|operating costs?)\b", re.I)


def accounting_guidance(question: str, *, review=False) -> str:
    """Targeted instructions for unrestricted LLM explanations and complex reports."""
    if not _ACCOUNTING.search(re.sub(r"\bnon-profit\b", "", question)):
        return ""
    return (
        " Accounting integrity: " +
        ("Check these only when applicable; flag material violations, not missing irrelevant metrics. " if review else
         "Use these when applicable; leave unknowns explicit, never assume missing actual data are zero. ") +
        "Use aligned units and periods; distinguish per-unit, period and cumulative results. "
        "Gross profit subtracts COGS (which may include fixed production costs); contribution subtracts ALL variable "
        "costs, including variable selling costs. Do not count costs twice. "
        "Under accrual assumptions, recognize earned revenue, not deposits or collection; inventory is expensed as sold, "
        "and earlier period expenses must not be deducted again. Net profit is not cash or ending cash balance. "
        "Depreciation is a non-cash expense that reduces accounting profit; adding it back under the indirect cash flow method "
        "does not create cash or increase net profit. Distinguish principal and capital purchases from expenses; "
        "do not equate liquidity stress with an inevitable "
        "legal bankruptcy. Clearly mark hypothetical data and assumptions; never present them as actual rates or facts."
    )

# Only correct a narrow, unambiguous direction-of-effect error in unrestricted
# model-authored educational prose. Do not rewrite comparisons, quotations,
# hypotheticals, source-backed text, or discussion of misconceptions.
_WRONG_DEPRECIATION = re.compile(
    r"\bdepreciation(?:\s+expense)?\s+"
    r"(?:is\s+(?:a\s+)?non[- ]cash\s+expense\s+(?:that|which)\s+)?"
    r"(?P<verb>boosts|raises|increases)\s+(?:the\s+)?"
    r"(?P<metric>net\s+(?:profit|income)|operating\s+profit|accounting\s+profit|reported\s+profit)\b",
    re.I,
)
_AMBIGUOUS_CLAIM = re.compile(
    r"\b(?:lower|less|reducing|reduced|decreasing|smaller|no|not|never|"
    r"myth|misconception|incorrect|wrong|false|claim|suppose|if|whether|compared|versus|instead)\b",
    re.I,
)


def correct_clear_accounting_errors(text: str) -> str:
    """Correct the clear sign error without changing the rest of a valid draft."""
    # Operate on original spans, preserving whitespace; restrict sentence prefix
    # (e.g. 'Lower depreciation ...' and 'It is wrong to say depreciation ...').
    spans = []
    for match in _WRONG_DEPRECIATION.finditer(text):
        start = max(text.rfind(c, 0, match.start()) for c in ".!?\n") + 1
        stops = [text.find(c, match.end()) for c in ".!?\n"]
        end = min((x for x in stops if x >= 0), default=len(text))
        prefix = text[start:match.start()]
        suffix = text[match.end():end]
        # Quoted and comparison/counterfactual statements require semantic review.
        if any(x in prefix + suffix for x in ('"', '“', '”', '`')) or _AMBIGUOUS_CLAIM.search(prefix):
            continue
        if re.search(r"\b(?:if|when|compared|versus|instead|by reducing|by lowering|relative to)\b",suffix,re.I):
            continue
        if "[" in text[start:end] or "?" in text[start:end+1]:
            continue
        spans.append(match.span("verb"))
    for start,end in reversed(spans):
        text = text[:start] + "reduces" + text[end:]
    return text
