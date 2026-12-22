from langgraph.graph import StateGraph, START, END
from backend.app.agents.state import BusinessState
from backend.app.agents.nodes import supervisor, quick_answer, moderate_plan, planner, execute, synthesis_agent, critic

def build_business_graph():
    g=StateGraph(BusinessState)
    for name,fn in [('supervisor',supervisor),('quick_answer',quick_answer),('moderate_plan',moderate_plan),('planner',planner),('execute',execute),('synthesis',synthesis_agent),('critic',critic)]: g.add_node(name,fn)
    g.add_edge(START,'supervisor')
    g.add_conditional_edges('supervisor',lambda s: {'direct':'quick_answer','fallback':'quick_answer','agent':'moderate_plan','planned':'planner'}[s['route']],{n:n for n in ('quick_answer','moderate_plan','planner')})
    g.add_edge('quick_answer',END)
    g.add_edge('moderate_plan','execute'); g.add_edge('planner','execute'); g.add_edge('execute','synthesis')
    g.add_conditional_edges('synthesis',lambda s:'critic' if s['complexity']=='complex' else END,{'critic':'critic',END:END})
    g.add_conditional_edges('critic',lambda s:'execute' if s.get('replan') else END,{'execute':'execute',END:END})
    return g.compile()
business_graph=build_business_graph()
