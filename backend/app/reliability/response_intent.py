"""Response depth is independent of tool complexity; explicit user preferences win."""
from dataclasses import dataclass
import re

@dataclass(frozen=True)
class ResponseIntent:
    depth: str
    format: str
    tokens: int

    def instructions(self):
        return (
            f"Response depth: {self.depth}; preferred format: {self.format}. "
            "Follow the user's requested format, length and deliverables. "
            "A brief request can require deep analysis; a complex task can request a short answer. "
            "Use clear Markdown headings, short paragraphs separated by blank lines, and lists or tables when useful. "
            "Keep evidence IDs for citations; do not print internal file paths, PDF page identifiers, tool or provider names unless the user explicitly asks. "
            "Present explanations, examples and recommendations, not raw retrieved snippets. "
            "Do not impose fixed sections. Answer all requested parts; explain assumptions and "
            "ask only for facts that genuinely block progress. Avoid padding and repetition."
        )

def response_intent(state, settings):
    q = str(state.get("question", "")).lower().strip()
    complexity = state.get("complexity", "simple")
    greeting = bool(re.fullmatch(r"(hello|hi|hey|thanks|thank you|good morning|bye)[!. ]*", q))
    brief = bool(re.search(r"\b(?:brief(?:ly)?|concise|short answer|keep it short|just tell me|only (?:the )?(?:answer|result|steps|workflow)|one sentence|no explanation|summary only)\b", q))
    deep = bool(re.search(r"\b(?:in[- ]depth|deep(?:ly| analytics| analysis)?|detailed|comprehensive|thorough|step by step explanation|explain every|full analysis|extremely complex)\b", q))
    if greeting or (brief and not deep):
        depth = "brief"
    elif deep or complexity == "complex":
        depth = "deep"
    else:
        depth = "standard"
    if re.search(r"\b(?:workflow|flowchart|process steps)\b", q):
        fmt = "workflow"
    elif re.search(r"\b(?:roadmap|execution plan|action plan|\d+[- ]day plan)\b", q):
        fmt = "roadmap"
    elif re.search(r"\b(?:compare|comparison|versus|trade-offs)\b", q):
        fmt = "comparison"
    elif re.search(r"\b(?:summari[sz]e|summary)\b", q):
        fmt = "summary"
    else:
        fmt = "natural answer"
    cloud = getattr(settings, "llm_provider", "ollama") in ("groq", "cloudflare")
    cap = getattr(settings, "cloud_response_max_tokens", 5000) if cloud else max(128, getattr(settings, "ollama_num_ctx", 4096)//2)
    tokens = {"brief": 450, "standard": 1500, "deep": cap}[depth] if cloud else {"brief": 320, "standard": 1000, "deep": 2000}[depth]
    if greeting:
        tokens = 96
    return ResponseIntent(depth, fmt, min(tokens, cap))


def direct_generation_budget(state, settings, *, repair=False):
    """Separate desired answer length from provider completion headroom."""
    profile = response_intent(state, settings)
    cloud = getattr(settings, "llm_provider", "ollama") in ("groq", "cloudflare")
    cap = getattr(settings, "cloud_response_max_tokens", 5000) if cloud else max(128, getattr(settings, "ollama_num_ctx", 4096)//2)
    base = max(profile.tokens, 1024 if cloud else 640)
    return min(cap, max(base + 256, base * 2) if repair else base)
