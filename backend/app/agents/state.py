from typing import Any, TypedDict


class BusinessState(TypedDict, total=False):
    question: str
    complexity: str
    plan: list[dict[str, Any]]
    findings: list[dict[str, Any]]
    sources: list[dict[str, Any]]
    draft: str
    critique: str
    final_answer: str
    replans: int
    errors: list[str]
    context: str
    user_turns: list[str]
    context_calculation: dict[str, Any]
    business_memory: dict[str, str]
    project_context: dict[str, str]
    replan: bool
    intent: str
    financial_inputs: dict[str, Any] | None
    document: str | None
    private_documents: list[dict[str, Any]]
    full_document_summary: bool
    retry_agents: list[str]
    failed_agents: list[str]
    verified: bool
    route: str
    routing_method: str
    rag_strategy: str
    rag_iterations: int
    decision: dict[str, Any]
    resolved_request: str
    stream_tokens: bool
    answer_streamed: bool
    review_status: str
    corrections: int
    source_mode: str
    source_policy: dict[str, Any]
    task_context: dict[str, Any]
    evidence_records: list[dict[str, Any]]
    answer_truncated: bool
    quality_errors: list[str]
    quality_status: str
    sections: list[dict[str, Any]]
    request_deadline: float
    first_section_ms: float
    section_pipeline_complete: bool
