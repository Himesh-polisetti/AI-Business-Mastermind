"""Conservative replay and absolute scenario changes from user-authored inputs.

Never extract figures from assistant answers, unrelated chats, or silently
combine multiple business scenarios.
"""
import re
from backend.app.reliability.unit_economics import calculate_unit_economics
from backend.app.reliability.financial_scenarios import parse_scenario_request, replay_scenario

_MATH = re.compile(r"(?:please\s+)?(?:can you\s+|could you\s+)?(?:perform|solve|do|run|repeat|show|recalculate)\s+(?:(?:the|these|those|above|previous|same)\s+)?calculations?(?:\s+(?:again|based on (?:the )?(?:above|previous) context))?[.!?]*$",re.I)
_REFERENCE = re.compile(r"(?:based on|using|from)\s+(?:the\s+)?(?:above|previous|earlier|same)\s+(?:context|data|numbers|information|figures)[.!?]*$",re.I)
_GREETING = re.compile(r"(?:hello|hi|hey|thanks|thank you|ok|okay)[.!?]*$",re.I)
_RELATED = re.compile(r"(?:can you\s+|please\s+)?(?:explain|elaborate on|expand on)\s+(?:(?:the|these|those|above)\s+)?(?:strateg(?:y|ies)|stratagies|recommendations)(?:\s+(?:deeply|in detail|further))?[.!?]*$",re.I)

def recover_financial_calculation(question, user_turns):
    latest=" ".join(str(question or "").split())
    # Resolve only against the latest substantive prior *user* turn. Greetings
    # and explicit elliptical requests may be skipped; unrelated tasks,
    # incomplete new scenarios, and prior changes are stopping boundaries.
    if parse_scenario_request(latest):
        for raw in reversed(list(user_turns or [])[-20:]):
            if not isinstance(raw,str): return None
            turn=" ".join(raw.split())
            if not turn or _MATH.fullmatch(turn) or _REFERENCE.fullmatch(turn) or _GREETING.fullmatch(turn) or _RELATED.fullmatch(turn):
                continue
            return replay_scenario(latest,raw)
        return None
    explicit=bool(_MATH.fullmatch(latest))
    reference=bool(_REFERENCE.fullmatch(latest))
    if not (explicit or reference): return None
    math_requested=explicit
    for raw in reversed(list(user_turns or [])[-20:]):
        if not isinstance(raw,str): break
        turn=" ".join(raw.split())
        if not turn: continue
        if _MATH.fullmatch(turn):
            math_requested=True; continue
        if _REFERENCE.fullmatch(turn) or _GREETING.fullmatch(turn) or _RELATED.fullmatch(turn):
            continue
        if not math_requested: return None
        # First substantive user turn must itself contain a usable scenario.
        # New/ambiguous scenarios, changes, and unrelated tasks are stopping boundaries.
        candidate=calculate_unit_economics(raw)
        if candidate:
            tools={x["tool"] for x in candidate.get("results",[])}
            if {"revenue","contribution","operating_profit"}<=tools:
                return candidate
        return None
    return None
