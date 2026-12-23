"""Conservative provider-independent paths. Unknown language stays on semantic routing."""
import re
from backend.app.reliability.unit_economics import calculate_unit_economics

_GREETING = re.compile(r'(?:hello|hi|hey|good morning|good afternoon|good evening)[!. ]*', re.I)
_CAPABILITIES = re.compile(r'(?:(?:hello|hi|hey)[!. ,]+)?what can you (?:help me with|do)(?: as a business strategy assistant)?[?.! ]*', re.I)
_CONCEPT = re.compile(r'^\s*(?:explain|define|what (?:is|are)|describe)\b', re.I)
_RISK = re.compile(r'\b(?:current|latest|today|recent|live|statistics|sources?|citations?|research|forecast|predict|recommend|should|my|our|actual|tax rates?|regulations?|law|legal|invest|investment advice|calculate|compute|verify|document|report|market size|competitors?)\b', re.I)

def conversational_kind(question):
    q=question.strip()
    if _GREETING.fullmatch(q): return 'greeting'
    if _CAPABILITIES.fullmatch(q): return 'capabilities'
    return None

def low_risk_concept(question):
    # Definitions only, not general advice or fact checking. Examples are hypothetical.
    return bool(_CONCEPT.search(question) and not _RISK.search(question) and not re.search(r'\d|https?://',question) and len(question)<450 and re.search(r'\b(?:meaning|difference|concept|define|what is|what are|profit|margin|revenue|cash flow|accounting|depreciation|working capital|break.even)\b',question,re.I))

_METRIC = r'(?:monthly revenue|revenue|total variable costs?|monthly variable costs?|contribution per unit|unit contribution|total contribution|monthly contribution|contribution margin(?: percentage| ratio)?|operating profit|monthly operating profit|break[- ]even volume|break[- ]even units|break[- ]even point)'
# Full grammar, not just presence of a few numbers. Extra facts or instructions
# (including conflicting revenue, taxes, scenarios and negation) force semantic routing.
_AMOUNT=r'(?:₹|INR\s*|Rs\.?\s*)\d[\d,]*(?:\.\d+)?(?:\s+(?:lakh|crore|thousand)s?)?'
_UNIT=r'(?:units?|pieces?|litres?|liters?|kg)'
_VOLUME=r'\d[\d,]*(?:\.\d+)?\s+'+_UNIT
_PATTERN=re.compile(r'\s*(?:my business|we|i|the business)\s+sells?\s+'+_VOLUME+r'\s+(?:monthly|per month)\s+at\s+'+_AMOUNT+r'\s+per\s+'+_UNIT+r'\s*[.;,]\s*(?:variable costs?)\s+(?:is|are)\s+'+_AMOUNT+r'\s+per\s+'+_UNIT+r'\s*(?:and|[,;])\s*fixed monthly (?:expenses|costs)\s+(?:are|is)\s+'+_AMOUNT+r'\s*[.;]\s*(?:calculate|compute|find)\s+(?:my\s+)?'+_METRIC+r'(?:\s*(?:,\s*(?:and\s+)?|\s+and\s+)'+_METRIC+r')*\s*[.!?]?\s*',re.I)

# Expanded math-only grammar: explicit volume, unit price, variable components
# and monthly fixed cost. Unknown prose still uses normal semantic routing.
_COST_FIELD=r"(?:total\s+)?variable(?:\s+(?:production|manufacturing|selling|sales|packaging|delivery|shipping|distribution))?\s+costs?"
_RATE=_AMOUNT+r"\s+per\s+"+_UNIT
_COST_CLAUSE=_COST_FIELD+r"\s*(?:is|are|:)\s*"+_RATE
_VOLUME_INPUT=re.compile(
    r"\s*(?:my(?:\s+\w+){0,3}\s+business|we|i|the business)\s+sells?\s+"+_VOLUME+
    r"\s+(?:monthly|per month|each month)\s+at\s+"+_RATE+r"\s*[.;,]\s*"+
    _COST_CLAUSE+r"(?:\s*[,;]\s*(?:and\s+)?"+_COST_CLAUSE+r")*"+
    r"\s*(?:,\s*(?:and\s+)?|;\s*|\band\s+)(?:(?:monthly fixed|fixed monthly)\s+(?:expenses|costs))\s*(?:is|are|:)\s*"+
    _AMOUNT+r"\s*[.;]?\s*",re.I)
_SCENARIO_METRIC=r"(?:impact of (?:a\s+)?\d+(?:\.\d+)?\s*(?:%|percent)\s*(?:reduction|decline|drop|decrease)\s+in\s+(?:sales volume|demand|volume|orders))"
_EXTRA_METRIC=r"(?:margin of safety(?: percentage| ratio)?)"
_INTERPRET=re.compile(r"\s*explain whether (?:the|my|our) business (?:remains|is still|would remain) profitable (?:under|in) the (?:reduced[- ]sales|reduced[- ]volume|demand decline) scenario[.!?]?\s*$",re.I)

def _expanded_volume_math(question):
    match=re.search(r"\b(?:calculate|compute|find)\s*:?\s*",question,re.I)
    if not match or not _VOLUME_INPUT.fullmatch(question[:match.start()]):
        return False
    request=question[match.end():].strip()
    explanation=_INTERPRET.search(request)
    if explanation:
        request=request[:explanation.start()].rstrip(". ;")
    # Numbered items may be on separate lines or flattened by the UI.
    request=re.sub(r"(?<!\w)\d{1,2}[.)]\s+",", ",request).strip(" ,")
    metric=r"(?:"+_METRIC+"|"+_EXTRA_METRIC+"|"+_SCENARIO_METRIC+")"
    if not re.fullmatch(metric+r"(?:\s*(?:,\s*(?:and\s+)?|;\s*|\s+and\s+)"+metric+r")*\s*[.!?]?\s*",request,re.I):
        return False
    if explanation and not re.search(_SCENARIO_METRIC,request,re.I):
        return False
    return True

def safe_calculation(question):
    if not (_PATTERN.fullmatch(question) or _expanded_volume_math(question)):
        return None
    result=calculate_unit_economics(question)
    if not result or result.get('model')!='typed_volume':
        return None
    tools={r["tool"] for r in result.get("results",[])}
    if not {"revenue","contribution","operating_profit"}<=tools:
        return None
    # Do not label a requested scenario as complete if its input was rejected.
    if re.search(_SCENARIO_METRIC,question,re.I) and "scenario_profit" not in tools:
        return None
    return result
