"""Task IDs (not agent names) allow multiple independent tasks per agent."""
from pydantic import BaseModel, Field
from backend.app.agents.router import Agent
class Task(BaseModel):
    id: str = Field(pattern=r'^[A-Za-z0-9_-]{1,32}$')
    agent: Agent
    task: str = Field(min_length=1,max_length=400)
    depends_on: list[str] = Field(default_factory=list,max_length=8)
class Plan(BaseModel):
    tasks: list[Task] = Field(min_length=1,max_length=8)

def validate_plan(plan, required):
    tasks=plan.tasks; ids={t.id for t in tasks}
    if len(ids)!=len(tasks) or set(t.agent for t in tasks)!=set(required):
        raise ValueError('Plan must cover exactly selected agents with unique task IDs')
    done=set()
    while len(done)<len(tasks):
        ready={t.id for t in tasks if t.id not in done and set(t.depends_on)<=done}
        if not ready: raise ValueError('Cycle or missing dependency')
        done.update(ready)
    for t in tasks:
        if t.agent=='opportunity' and any(x.agent in ('market','strategy','finance') and x.id not in t.depends_on for x in tasks):
            raise ValueError('Opportunity must depend on research and finance tasks')
    return [t.model_dump() for t in tasks]

def default_plan(decision):
    tasks=[]
    for a in decision['agents']:
        if a=='market':
            for q in decision.get('search_queries') or [decision['request'][:400]]:
                tasks.append(Task(id=f't{len(tasks)+1}',agent=a,task=q[:400]))
        elif a!='opportunity':
            tasks.append(Task(id=f't{len(tasks)+1}',agent=a,task=((decision.get('rag_query') if a=='strategy' else '') or decision['request'])[:400]))
    if 'opportunity' in decision['agents']:
        tasks.append(Task(id=f't{len(tasks)+1}',agent='opportunity',task=decision['request'][:400],depends_on=[t.id for t in tasks]))
    # Finance may use research as context, but only confirmed numeric inputs are calculated.
    return validate_plan(Plan(tasks=tasks),decision['agents'])
