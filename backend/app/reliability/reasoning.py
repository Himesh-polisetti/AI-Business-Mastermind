"""Conditional recovery actions. These are proposals, never fabricated external findings."""
import re
from backend.app.reliability.claims import Claim

RULES=[
    (r"revenue.{0,45}(?:fell|dropped|declin)|turnaround|struggl", "Compare sales volume, realized selling price, lost accounts and cost changes separately before choosing a recovery action."),
    (r"raw material|procure|supplier", "Request comparable quotes from existing and alternative suppliers; compare delivered cost, yield, quality and payment terms before switching."),
    (r"unsold|inventory|finished stock|stock turn", "Classify stock by age and sales velocity. Reduce replenishment of slow items and test demand before increasing production."),
    (r"distributor.{0,45}delay|receivabl|late payment|working capital", "Prepare an invoice aging list, prioritize overdue collections, agree payment milestones, and review credit limits for slow-paying buyers."),
    (r"retention|repeat purchas|loyalty|purchase only once", "Ask former customers why they did not return; test a low-cost repeat-purchase offer and track repeat orders before expanding it."),
    (r"competition|competitor|lower prices|price competition", "Compare competitor pack sizes, price per unit, quality and delivery terms; test differentiation before cutting prices across all products."),
    (r"capacity|machinery|production capacity", "Schedule production against confirmed orders and monitor utilization, scrap and contribution before committing to higher output."),
    (r"distribution|retailer|direct.to.consumer|channels", "Pilot a small retailer or direct-sales channel with capped inventory and track net contribution, collection time and repeat purchases."),
]

def conditional_actions(question, agents, source_only=False, evidence=()):
    # Never replace missing mandatory source knowledge with unsupported facts.
    if source_only:
        return []
    out=[]
    if "market" in agents:
        out.append("Compare local retailer and distributor quotes, product pack sizes, sales velocity and payment terms before treating broader market reports as local demand.")
    if "strategy" in agents or "opportunity" in agents:
        out.extend(action for pattern,action in RULES if re.search(pattern,question,re.I))
    if "finance" in agents:
        out.append("Track collected cash separately from billed revenue; build a short cash-flow schedule with confirmed receivables, supplier payments and operating costs.")
    if "opportunity" in agents:
        out.append("Pilot the least capital-intensive feasible option; compare contribution, cash collection and repeat demand before scaling.")
    if not out:
        out.append("Confirm the key missing inputs and compare a small reversible test against maintaining the current process before committing resources.")
    return [Claim(f"R{i+1}","recommendation",txt) for i,txt in enumerate(dict.fromkeys(out))][:4]
