"""Severity-based checks for bounded sections. Checks are not a truth guarantee."""
from dataclasses import dataclass
from backend.app.reliability.evidence import citation_errors

@dataclass(frozen=True)
class Verdict:
    status: str
    reason: str = ""

def deterministic_review(text: str, rows: list[dict], required_agents: tuple[str, ...], truncated: bool) -> Verdict:
    if not text.strip():
        return Verdict("repair", "Empty section.")
    errors = citation_errors(text, rows, required=bool(required_agents), required_agents=required_agents)
    if errors:
        return Verdict("repair", " ".join(errors))
    if truncated:
        return Verdict("repair", "Section reached its output limit. Return a shorter complete section.")
    return Verdict("pass")

def public_section(section, text: str, status: str, reason: str = "") -> dict:
    return {"id": section.id, "title": section.title, "text": text, "status":status, "reason":reason}
