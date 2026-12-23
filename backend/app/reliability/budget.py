"""Request-local, shared call limits. Counter checks are synchronous between awaits."""
from contextvars import ContextVar
from dataclasses import dataclass, field
import time

class BudgetExceeded(RuntimeError):
    pass

@dataclass
class ExecutionBudget:
    deadline: float
    limits: dict[str, int]
    used: dict[str, int] = field(default_factory=dict)

    def reserve(self, kind: str):
        if time.monotonic() >= self.deadline:
            raise BudgetExceeded("Request deadline reached.")
        count = self.used.get(kind, 0)
        if count >= self.limits.get(kind, 0):
            raise BudgetExceeded(f"{kind} call budget exhausted.")
        self.used[kind] = count + 1

_current = ContextVar("abm_execution_budget", default=None)

def bind_budget(settings, deadline=None):
    return _current.set(ExecutionBudget(
        deadline if deadline is not None else time.monotonic()+settings.chat_request_timeout_seconds,
        {"llm":settings.max_llm_calls,"pinecone":settings.max_pinecone_calls,"web":settings.max_web_calls}))

def reset_budget(token):
    _current.reset(token)

def reserve(kind):
    budget = _current.get()
    if budget is not None:
        budget.reserve(kind)

def budget_snapshot():
    b = _current.get()
    return dict(b.used) if b else {}


def remaining_calls(kind):
    b = _current.get()
    return max(0, b.limits.get(kind, 0)-b.used.get(kind, 0)) if b else None
