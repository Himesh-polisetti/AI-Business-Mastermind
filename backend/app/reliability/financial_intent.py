"""High-precision guard for qualitative financial diagnosis.

Unknown, mixed, numerical or context-dependent tasks retain the model's finance
plan. Merely supplying revenue does not itself request a calculation.
"""
import re

_DIAGNOSIS = re.compile(
    r"\b(?:diagnos\w*|(?:identify|explain|list|discuss|analy[sz]e)\s+(?:the\s+)?(?:possible|potential|likely|main|major|root|key)?\s*(?:causes?|reasons?|problems?|risks?)|"
    r"what\s+(?:might|could|may)\s+(?:be\s+)?(?:caus\w*|wrong)|why\s+(?:can|could|does|do|is|are))\b", re.I)
_MISSING = re.compile(
    r"\b(?:additional|missing|more|further|required)\s+(?:financial\s+)?(?:information|data|inputs|details|figures)|"
    r"\bwhat\s+(?:financial\s+)?(?:information|data|inputs|details|figures)\s+(?:is|are|would be)\s+(?:needed|required)|"
    r"\b(?:recovery\s+(?:strategy|plan)|cash\s*flow\s+(?:improvement|management))\b", re.I)
_NUMERIC_TASK = re.compile(
    r"\b(?:calculat\w*|comput\w*|quantif\w*|estimat\w*|project\w*|forecast\w*|"
    r"break[- ]?even|unit economics|return on investment|roi|how much|how many|"
    r"what (?:is|are|would be) (?:the|my|our) (?:profit|margin|revenue|cash|runway|cost)|"
    r"(?:give|find|show|determine|derive|work out)\s+(?:the\s+|my\s+|our\s+)?(?:profit|margin|cash balance|cash runway|revenue|costs?)|"
    r"runway|burn rate|cash conversion cycle|financial model|scenario analysis|sensitivity analysis|percentage|ratio|numerical|month[- ]by[- ]month|financial tables?)\b", re.I)


def qualitative_finance_only(question: str, *, continuation=False) -> bool:
    if continuation or not question:
        return False
    return bool(_DIAGNOSIS.search(question) and _MISSING.search(question)
                and not _NUMERIC_TASK.search(question))
