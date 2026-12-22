"""Output budgets calibrated to the configured context window."""
import re

def output_budget(state, settings, *, repair=False):
    q = state.get("question", "").strip().lower()
    ctx = getattr(settings, "ollama_num_ctx", 4096)
    complexity = state.get("complexity", "simple")
    if re.fullmatch(r"(hello|hi|hey|thanks|thank you|good morning|bye)[!. ]*", q):
        return min(128, ctx//4)
    base = {"simple": max(640, settings.ollama_direct_num_predict),
            "moderate":max(1200, settings.ollama_moderate_num_predict),
            "complex":max(1800, settings.ollama_complex_num_predict)}.get(complexity, 1200)
    return max(128, min(base * (2 if repair else 1), 4096, ctx//2))

def selected_context(state):
    from backend.app.agents.memory import context_text
    task = state.get("task_context") or {}
    if task and not task.get("needs_context"):
        return "No prior context required for this standalone request."
    return context_text(state, history_limit=1600)
