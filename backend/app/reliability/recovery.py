"""Safe evidence-only fallback when a generated section cannot be accepted."""
import re

def evidence_fallback(rows: list[dict], primary: tuple[str, ...]) -> str:
    rows = [r for r in rows if r["agent"] in primary and r.get("source") and r.get("text")]
    if not rows:
        return "Insufficient validated information to complete this section."
    # Literal, limited extracts only, quoted so they cannot be mistaken for a recommendation.
    lines = ["The generated analysis could not pass review. Relevant retrieved excerpts (not a verified conclusion):"]
    for r in rows[:2]:
        quote = re.sub(r"https?://[^\s<>]+", "[link omitted]", str(r["text"]))
        quote = re.sub(r"\[(E\d+)\]", r"(quoted ID \1)", quote)
        quote = " ".join(quote.split())[:320]
        quote = quote.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("[","&#91;").replace("]","&#93;")
        lines.append(f"> {quote}… [{r['id']}]")
    return "\n\n".join(lines)
