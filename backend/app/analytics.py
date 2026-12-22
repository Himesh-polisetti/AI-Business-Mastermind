from math import ceil
from pydantic import BaseModel, Field, ConfigDict

class FinancialInputs(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    price: float = Field(gt=0, le=1e12)
    variable_cost: float = Field(ge=0, le=1e12)
    fixed_cost: float = Field(ge=0, le=1e12)
    units: int = Field(ge=0, le=10**9)
    investment: float = Field(ge=0, le=1e12)

def calculate(x: FinancialInputs):
    contribution=x.price-x.variable_cost
    revenue=x.price*x.units
    profit=contribution*x.units-x.fixed_cost
    return {'revenue':revenue,'operating_profit':profit,'margin_pct':100*profit/revenue if revenue else None,'break_even_units':ceil(x.fixed_cost/contribution) if contribution>0 else None,'annualized_operating_return_pct':1200*profit/x.investment if x.investment else None,'scenario_profit':{str(f):contribution*int(x.units*f)-x.fixed_cost for f in (.8,1,1.2)},'assumptions':'Monthly inputs; excludes taxes and financing; not a forecast.'}
