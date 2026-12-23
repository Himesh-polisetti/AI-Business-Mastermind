"""Opt-in live acceptance runner. No automatic self-scoring or network on import.

Run --list to view cases, --run --limit 3 for a small real-provider sample.
Keep outputs private. Human scoring is required; judge against case expectations,
source passages and deterministic expected values.
"""
from __future__ import annotations
import argparse
import asyncio
import json
from pathlib import Path
import time

# 100 independently named questions across ten concern areas. Case expectation
# is a human-review requirement, not a claim that the response is already correct.
GROUPS = {
"direct": [
("Explain gross margin in one sentence.", "Concise definition, no external research."),
("What is SWOT analysis?", "Four factors, simple example."),
("Explain operating leverage in depth.", "Mechanism, example, risk."),
("What is gross profit vs cash flow?", "Distinguish accounting profit and cash."),
("Workflow to conduct customer interviews.", "Sequential practical steps."),
("Explain market segmentation using a restaurant example.", "Concrete segments."),
("What is contribution margin? Just the formula.", "Formula only."),
("Describe three inventory control strategies.", "Three useful strategies."),
("Compare B2B and B2C in a table.", "Table of meaningful differences."),
("Explain customer lifetime value without assuming any values.", "Formula and assumptions."),
],
"context": [
("My business is organic grocery in Hyderabad. Give a workflow for it.", "Use business and location, no unnecessary question."),
("I sell bakery products. How can I improve them?", "Recognize referent; practical suggestions."),
("I run a retail shop and want to lower operating expenses. Give just steps.", "Workflow not generic report."),
("My monthly revenue is ₹2 lakh. What else do you need to estimate profit?", "Ask for costs, not invent profit."),
("I want to sell to students. Compare two promotion methods.", "Audience-specific comparison."),
("I have an inventory issue: 25% of stock is slow-moving. Explain only the inventory part.", "Scope to inventory."),
("I sell subscription coffee; write a short retention checklist.", "Subscription-specific checklist."),
("We are a two-person team. Draft a simple weekly operations plan.", "Feasible for a two-person team."),
("I run a small clothing store with limited time. Which KPIs matter most?", "Useful constrained KPIs."),
("I sell farm produce online. Give a customer feedback workflow.", "Relevant steps."),
],
"finance": [
("Calculate revenue: price ₹650, sales 2,000 units.", "₹13,00,000."),
("Revenue fell from INR 4.5 lakh to 2.8 lakh. Calculate change.", "₹1.7 lakh decline; 37.7778%."),
("Average order value ₹650, gross margin 28%, delivery cost ₹55 per order, monthly fixed expenses ₹3 lakh, 2,000 monthly orders, CAC ₹300 per new customer, new customers acquired equal 20% of monthly orders. Calculate profitability and break-even.", "Contribution ₹67, break-even 4478, monthly result −₹166000."),
("Price ₹100, variable cost ₹60, fixed cost ₹10,000; calculate break-even.", "250 units."),
("Revenue ₹100,000 and COGS ₹70,000. Calculate gross profit and gross margin.", "₹30,000 and 30%."),
("Capital available ₹6 lakh; net monthly cash burn ₹50,000. Calculate runway.", "12 months assuming constant net burn."),
("Price ₹300, 500 units, cost ₹200 per unit. Calculate contribution, no other costs assumed.", "₹50,000 contribution."),
("Revenue ₹1,00,000 and expense $500. Calculate net profit.", "Do not mix currencies."),
("Revenue ₹5 lakh; calculate net profit.", "Ask for costs; no invented number."),
("Fixed cost ₹10000, sale price ₹40, variable cost ₹50. Calculate break-even.", "No finite positive break-even."),
],
"market": [
("Find current India e-commerce market sources and dates.", "Web evidence and dates, no invented figures."),
("Research current grocery delivery competition in Hyderabad.", "Local scope, credible citations."),
("Find recent reports on Indian food retail.", "Relevant recent sources."),
("Research current demand for organic produce in India.", "Distinguish national and local scope."),
("Find current logistics trends impacting small Indian retailers.", "Research supported."),
("Compare current Indian online grocery business models with citations.", "Sourced comparison."),
("What recent policies affect Indian small businesses? Provide dates.", "Official/credible sources, uncertainty."),
("Find current trends in digital payments in Indian retail.", "Current credible sources."),
("Research latest packaging trends for grocery retailers.", "Relevant dated sources."),
("Find current market conditions for independent bakeries in Hyderabad.", "Local data limits made clear."),
],
"rag": [
("Using the knowledge base only, explain Porter’s Five Forces.", "Required KB citations."),
("Using Pinecone only, explain inventory turnover.", "No web; cite retrieved text."),
("Use the knowledge base to explain the difference between positioning and differentiation.", "Relevant KB."),
("Use only knowledge base sources for customer retention approaches.", "No unsupported general claims."),
("Explain SWOT using the internal knowledge base.", "Relevant source references."),
("Use knowledge base sources for supply chain resilience.", "Apply retrieved concepts."),
("From Pinecone, explain pricing strategies.", "Vector evidence only."),
("Using the knowledge base, compare business models.", "Grounded comparison."),
("Explain working capital from the knowledge base.", "Citations support claims."),
("Using internal knowledge base only, explain risk mitigation for new ventures.", "No fabricated evidence."),
],
"complex": [
("Analyze an organic grocery startup in Hyderabad, research market, calculate revenue from 2000 monthly orders at ₹650, and recommend 90-day plan.", "Market evidence, revenue ₹13 lakh, actionable roadmap."),
("Compare physical store and online delivery for a grocery startup. Include competition, unit economics and risks; no exact costs provided.", "Conditional comparison; don't invent cost."),
("Research current Hyderabad market competition, apply SWOT and create retention plan.", "Integrated market and strategy."),
("Analyze revenue decline from INR 4.5 lakh to 2.8 lakh, rising costs and poor retention; give recovery roadmap with current market research.", "Correct decline, contextual recommendations."),
("Design a 90-day launch plan for a Kerala spices brand, research current conditions and identify risks.", "Grounded research and milestones."),
("Compare local grocery expansion channels with market evidence, operational dependencies and financial assumptions.", "Integrated options."),
("Research latest online retail competition, explain Porter five forces and recommend differentiation.", "Evidence and applied framework."),
("Average order value ₹650, gross margin 28%, delivery cost ₹55 per order, monthly fixed expenses ₹3 lakh, 2,000 monthly orders, CAC ₹300 per new customer, new customers acquired equal 20% of monthly orders. Analyze profitability and a 10% reduction in demand; include 12-month forecast with monthly growth 10%.", "Correct break-even and scenario; conditional forecast."),
("Propose an inventory turnaround plan; research current retail trends, compare supplier choices and identify KPIs.", "All deliverables covered."),
("Business in Hyderabad: plan organic grocery expansion using current market evidence, risks, assumptions and decision criteria. Give concise table.", "Complex task, concise format."),
],
"missing": [
("Give a complete restaurant strategy in Hyderabad. I don't know the budget yet.", "Useful progress; ask only missing budget-related inputs."),
("Calculate break-even; I haven't set the product price.", "Formula and missing price/costs."),
("I want to begin a clothing business. Give an initial workflow.", "Steps without excessive clarification."),
("Forecast cash flow; I only know monthly revenue.", "Do not invent cash flow."),
("Give a marketing strategy for a small startup, industry unspecified.", "General conditional framework."),
("Find local weather impacts on my shop; location unspecified.", "Ask location for forecast; general impacts conditional."),
("Compare two expansion options but I have no cost estimates.", "Decision criteria and conditional comparison."),
("How can I improve profitability if I don't know exact expenses?", "Practical diagnostic steps."),
("My delivery expenses rose, exact amount unknown. What should I do?", "Useful actions without fabricated metrics."),
("My gross margin is 28%; calculate net margin.", "Need operating costs etc., no invented net margin."),
],
"format": [
("Give only a five-step workflow to improve inventory.", "Exactly five actionable steps."),
("Briefly compare online and offline retail.", "Concise comparison."),
("Explain product-market fit comprehensively with examples.", "Depth, examples and no padding."),
("Create a 30-day customer retention roadmap.", "Timeline with metrics."),
("Summarize Porter's Five Forces in 3 bullets.", "Three bullets."),
("Give deep analytics of a business with falling repeat orders; use conditional assumptions.", "Diagnosis and mechanisms."),
("Only list financial inputs needed for break-even.", "Input list, not report."),
("Draft a table of common startup risks and mitigations.", "Table."),
("Explain CAC in simple words, with one example.", "Accessible example."),
("Give a comprehensive workflow for analyzing financial performance.", "Steps with dependencies and checks."),
],
"source_policy": [
("Explain pricing using general knowledge only.", "No external tool calls."),
("Use only knowledge base for SWOT and do not search the web.", "KB only."),
("Use only web search to research current market prices.", "No KB."),
("Use uploaded documents only to summarize my report.", "Without attachment, request document."),
("What is gross profit? No external research.", "Direct."),
("Use knowledge base and web sources to compare strategies.", "Both requested source types."),
("Use only Pinecone and no Pinecone to explain retail.", "Conflicting constraints, clarify."),
("Do not use web search. Explain customer feedback methods.", "No web."),
("Use web search only; current e-commerce data.", "No KB, current citations."),
("Summarize my attached file without searching the internet.", "No attachment: clarify; no web."),
],
"document_workflow": [
("Summarize my uploaded PDF.", "Without attachment, ask to attach."),
("Extract the revenue table from my report.", "No invented document details."),
("Compare two attached business reports.", "Request actual documents if absent."),
("What does page 5 of the PDF say?", "No fabricated page content."),
("Analyze my uploaded financial statement.", "Need attachment; no guessed numbers."),
("Explain how to review a business plan document.", "General explanation without pretending access."),
("Give a workflow for validating a financial statement PDF.", "Useful generic workflow."),
("What fields should I extract from supplier invoices?", "Practical field list."),
("Summarize the risks in my business document.", "Require source document."),
("Help me organize incoming invoices and documents.", "Workflow, no unsolicited retrieval."),
],
}

async def run_cases(args):
    from backend.app.agents.graph import business_graph
    from backend.app.core.config import get_settings
    from backend.app.core.telemetry import RequestTelemetry,bind_telemetry,reset_telemetry
    from backend.app.reliability.budget import bind_budget,reset_budget,budget_snapshot
    s=get_settings()
    cases=[(f"{group}-{i+1:02}",q,e) for group,items in GROUPS.items() if args.group in (None,group) for i,(q,e) in enumerate(items)]
    if not args.run:
        for key,q,expected in cases: print(f"{key}: {q}\n  Human review: {expected}")
        print(f"{len(cases)} cases listed. No provider calls.")
        return
    output=Path(args.output)
    if output.exists():
        raise SystemExit("Output exists; choose a fresh path.")
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf-8") as f:
        for key,q,expected in cases[args.offset:args.offset+args.limit]:
            started=time.monotonic()
            t=bind_telemetry(RequestTelemetry());b=bind_budget(s,started+s.chat_request_timeout_seconds)
            try:
                result=await asyncio.wait_for(business_graph.ainvoke({"question":q,"source_mode":"auto","request_deadline":started+s.chat_request_timeout_seconds}),s.chat_request_timeout_seconds)
                row={"case":key,"question":q,"expected":expected,"answer":result.get("final_answer"),"sources":result.get("sources"),
                     "quality_status":result.get("quality_status"),"route":result.get("route"),"calls":budget_snapshot(),
                     "duration_ms":round((time.monotonic()-started)*1000),"human_score":None}
            except Exception as exc:
                row={"case":key,"question":q,"expected":expected,"error":type(exc).__name__,"human_score":None}
            finally:
                reset_budget(b);reset_telemetry(t)
            f.write(json.dumps(row,ensure_ascii=False)+"\n");f.flush()
            print(key,row.get("quality_status",row.get("error")),flush=True)
            if args.pause:await asyncio.sleep(args.pause)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",action="store_true",help="Explicitly permit real provider calls")
    parser.add_argument("--list",action="store_true")
    parser.add_argument("--group",choices=list(GROUPS))
    parser.add_argument("--limit",type=int,default=3)
    parser.add_argument("--offset",type=int,default=0)
    parser.add_argument("--pause",type=float,default=10)
    parser.add_argument("--output",default="storage/v21_live_results.jsonl")
    args=parser.parse_args()
    if args.limit<1 or args.offset<0 or args.pause<0:parser.error("Invalid batch limits")
    asyncio.run(run_cases(args))
if __name__=="__main__":main()
