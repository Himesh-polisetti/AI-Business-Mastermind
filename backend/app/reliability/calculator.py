"""Restricted Decimal expression evaluator and reviewed calculation registry.
No eval, exec, imports, attributes, arbitrary calls, indexing or code execution.
"""
from __future__ import annotations
import ast
from decimal import Decimal, localcontext, ROUND_CEILING
from dataclasses import dataclass

MAX=Decimal("1e18")
class CalculationError(ValueError): pass

def decimal(value):
    try:
        d=Decimal(str(value))
        if not d.is_finite() or abs(d)>MAX: raise ValueError()
        return d
    except Exception as exc: raise CalculationError("Number outside supported range.") from exc

def safe_calculate(expression: str, variables: dict[str, Decimal]) -> Decimal:
    if len(expression)>400 or len(variables)>30: raise CalculationError("Expression too large.")
    try:
        tree=ast.parse(expression,mode="eval")
    except (SyntaxError,ValueError,RecursionError) as exc: raise CalculationError("Invalid expression.") from exc
    if sum(1 for _ in ast.walk(tree))>80: raise CalculationError("Expression too complex.")
    def visit(node,depth=0):
        if depth>12: raise CalculationError("Expression nesting too deep.")
        child=lambda n:visit(n,depth+1)
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):
            # Literal constants limited to mathematical identities/scaling; user values must be named.
            v=decimal(node.value)
            if v not in {Decimal("0"),Decimal("1"),Decimal("2"),Decimal("100")}:
                raise CalculationError("Use named supplied inputs rather than arbitrary numeric constants.")
            return v
        if isinstance(node,ast.Name) and node.id in variables: return decimal(variables[node.id])
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
            return decimal(child(node.operand) if isinstance(node.op,ast.UAdd) else -child(node.operand))
        if isinstance(node,ast.BinOp):
            a,b=child(node.left),child(node.right)
            if isinstance(node.op,ast.Add): v=a+b
            elif isinstance(node.op,ast.Sub): v=a-b
            elif isinstance(node.op,ast.Mult): v=a*b
            elif isinstance(node.op,ast.Div): v=a/b
            elif isinstance(node.op,ast.Pow):
                if b!=b.to_integral_value() or abs(b)>10: raise CalculationError("Exponent must be an integer between -10 and 10.")
                v=a**int(b)
            else: raise CalculationError("Operation not allowed.")
            return decimal(v)
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and not node.keywords:
            name=node.func.id
            args=[child(x) for x in node.args]
            if not args or len(args)>20: raise CalculationError("Invalid function arity.")
            if name=="abs" and len(args)==1: v=abs(args[0])
            elif name=="sqrt" and len(args)==1: v=args[0].sqrt()
            elif name=="ln" and len(args)==1: v=args[0].ln()
            elif name=="log10" and len(args)==1: v=args[0].log10()
            elif name=="min": v=min(args)
            elif name=="max": v=max(args)
            elif name=="mean": v=sum(args)/Decimal(len(args))
            elif name=="stdev" and len(args)>=2:
                mean=sum(args)/Decimal(len(args)); v=(sum((x-mean)**2 for x in args)/Decimal(len(args)-1)).sqrt()
            elif name=="ceil" and len(args)==1: v=args[0].to_integral_value(rounding=ROUND_CEILING)
            else: raise CalculationError("Function or arity not allowed.")
            return decimal(v)
        raise CalculationError("Unapproved expression syntax.")
    try:
        with localcontext() as ctx:
            ctx.prec=32
            return visit(tree.body)
    except CalculationError: raise
    except (ArithmeticError,ValueError,OverflowError) as exc: raise CalculationError("Undefined or out-of-range calculation.") from exc

@dataclass(frozen=True)
class Tool:
    expression: str
    fields: tuple[str,...]
    unit: str
    note: str

TOOLS={
    "difference":Tool("new-old",("old","new"),"input unit","Signed change: new minus old."),
    "percent_change":Tool("(new-old)/old*100",("old","new"),"%","Old value must be positive; signed relative change."),
    "revenue":Tool("price*units",("price","units"),"currency","Same period; all supplied units sold."),
    "gross_profit":Tool("revenue-cogs",("revenue","cogs"),"currency","Same accounting period; excludes other expenses."),
    "operating_profit":Tool("revenue-cogs-fixed_cost",("revenue","cogs","fixed_cost"),"currency","Same period; supplied costs must not overlap."),
    "margin":Tool("profit/revenue*100",("profit","revenue"),"%","Same period and profit definition."),
    "break_even":Tool("ceil(fixed_cost/(price-variable_cost))",("fixed_cost","price","variable_cost"),"units","Positive contribution required; constant costs and prices."),
    "roi":Tool("profit/investment*100",("profit","investment"),"%","Return for the supplied period, not an annualized forecast."),
    "working_capital":Tool("current_assets-current_liabilities",("current_assets","current_liabilities"),"currency","Balances for the same date."),
    "net_cash_flow":Tool("inflows-outflows",("inflows","outflows"),"currency","Same period; cash flows, not accounting profit."),
    "runway":Tool("cash/burn",("cash","burn"),"burn periods","Assumes constant positive net cash burn."),
    "inventory_turnover":Tool("cogs/average_inventory",("cogs","average_inventory"),"times/period","Matching period; inventory valued at cost."),
    "payback":Tool("investment/net_cash_flow",("investment","net_cash_flow"),"cash-flow periods","Constant positive net cash flow; ignores discounting."),
    "scenario_profit":Tool("price*units-variable_cost*units-fixed_cost",("price","units","variable_cost","fixed_cost"),"currency","Conditional scenario using supplied assumptions."),
}

POSITIVE={"old","revenue","investment","average_inventory","burn","net_cash_flow"}
def registered_calculation(name: str, inputs: dict[str, Decimal]):
    if name not in TOOLS: raise CalculationError("Unknown tool.")
    tool=TOOLS[name]
    if set(inputs)!=set(tool.fields): raise CalculationError("Inputs do not match the registered formula.")
    for k,v in inputs.items():
        if k in POSITIVE and decimal(v)<=0: raise CalculationError(f"{k} must be positive.")
        if k in {"price","units","cogs","fixed_cost","variable_cost","cash","inflows","outflows","current_assets","current_liabilities"} and decimal(v)<0: raise CalculationError(f"{k} must not be negative.")
    if name=="break_even" and inputs["price"]<=inputs["variable_cost"]: raise CalculationError("Positive contribution required.")
    return safe_calculate(tool.expression,inputs),tool
