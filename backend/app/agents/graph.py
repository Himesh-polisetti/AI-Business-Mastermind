from langgraph.graph import StateGraph, START, END
from backend.app.agents.state import BusinessState
from backend.app.agents.nodes import supervisor, quick_answer, moderate_plan, planner, execute, synthesis_agent, critic, relevance_check, bounded_correction

def build_business_graph():
    g=StateGraph(BusinessState)
    for name,fn in [('supervisor',supervisor),('quick_answer',quick_answer),('moderate_plan',moderate_plan),('planner',planner),('execute',execute),('synthesis',synthesis_agent),('critic',critic),('relevance_check',relevance_check),('bounded_correction',bounded_correction)]:
        g.add_node(name,fn)
    g.add_edge(START,'supervisor')
    g.add_conditional_edges('supervisor',lambda s: {'direct':'quick_answer','fallback':'quick_answer','agent':'moderate_plan','planned':'planner'}[s['route']],{n:n for n in ('quick_answer','moderate_plan','planner')})
    g.add_edge('quick_answer','relevance_check')
    g.add_edge('moderate_plan','execute')
    g.add_edge('planner','execute')
    g.add_conditional_edges('execute',lambda s:'critic' if s.get('complexity')=='complex' else 'synthesis',{'critic':'critic','synthesis':'synthesis'})
    g.add_conditional_edges('critic',lambda s:'execute' if s.get('replan') else 'synthesis',{'execute':'execute','synthesis':'synthesis'})
    g.add_conditional_edges('synthesis',lambda s: END if s.get('section_pipeline_complete') else 'relevance_check',{END:END,'relevance_check':'relevance_check'})
    g.add_conditional_edges('relevance_check',lambda s:'bounded_correction' if s.get('review_status')=='revise' else END,{'bounded_correction':'bounded_correction',END:END})
    g.add_edge('bounded_correction','relevance_check')
    return g.compile()

business_graph=build_business_graph()
