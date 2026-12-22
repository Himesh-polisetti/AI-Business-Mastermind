"""Bounded conversation resolution; previous assistant text is never a policy."""
from dataclasses import dataclass, asdict
import re
from typing import Any

_CONTINUE = re.compile(r"^(?:yes|sure|both|go ahead|proceed|continue|(?:analy[sz]e|analyse)(?: it)?|do it|please do)[.!?\s]*$", re.I)
_LOCATION_QUESTION = re.compile(r"\b(?:which|what|where)\b.{0,80}\b(?:city|district|location|region|area|state|country)\b", re.I)
_PENDING = re.compile(r"\b(?:analy[sz]e|analyse|research|compare|find|check|search|calculate|evaluate|explain|summari[sz]e)\b", re.I)

@dataclass(frozen=True)
class TaskContext:
    latest: str
    resolved: str
    continuation: bool
    needs_context: bool
    recent: str

    def dump(self) -> dict[str, Any]:
        return asdict(self)


def resolve_context(state: dict[str, Any]) -> TaskContext:
    latest = str(state["question"]).strip()
    lines = str(state.get("context") or "").splitlines()[-10:]
    users = [x[6:].strip() for x in lines if x.startswith("user: ")]
    last_assistant = next((x[11:] for x in reversed(lines) if x.startswith("assistant: ")), "")
    pending = next((x for x in reversed(users) if _PENDING.search(x) and not _CONTINUE.fullmatch(x)), "")
    location_reply = bool(_LOCATION_QUESTION.search(last_assistant) and
                          re.fullmatch(r"[\w .,'’-]{2,70}", latest) and len(latest.split()) <= 5
                          and not _PENDING.search(latest) and not re.search(r"\b(?:budget|hello|hi|thanks|no|stop|cancel|forget|new)\b", latest, re.I))
    continuation = bool(pending and (location_reply or (_CONTINUE.fullmatch(latest) and (not last_assistant or "?" in last_assistant))))
    if continuation:
        # Include only user-authored pending task and earlier user context; the latest reply stays authoritative.
        earlier = next((x for x in reversed(users) if x != pending and not _CONTINUE.fullmatch(x)), "")
        resolved = f"{pending}\nLatest clarification: {latest}" + (f"\nRelevant earlier user context: {earlier}" if earlier else "")
    else:
        resolved = latest
    needs_context = continuation or bool(re.search(r"\b(?:it|that|those|these|second|previous|above|my|our|both|same)\b|\bfor me\b|\bfit me\b", latest, re.I))
    return TaskContext(latest, resolved[:3000], continuation, needs_context, "\n".join(lines)[-2400:] if needs_context else "")
