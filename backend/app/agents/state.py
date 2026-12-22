from typing import TypedDict, Any
class BusinessState(TypedDict, total=False):
    question: str
    complexity: str
    plan: list[dict]
    findings: list[dict[str, Any]]
    draft: str
    critique: str
    final_answer: str
    replans: int
    errors: list[str]
    context: str
    replan: bool
    intent: str
    financial_inputs: dict | None
    document: str
    retry_agents: list[str]
    failed_agents: list[str]
    verified: bool
    route: str
    decision: dict
    resolved_request: str
