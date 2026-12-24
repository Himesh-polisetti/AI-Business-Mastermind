"""Public presentation metadata. Keep evidence records and authoritative answer intact."""
import re
from urllib.parse import urlsplit


def web_citation_index(rows, sources):
    """Map real evidence IDs to web URLs already in the response source list.

    Internal PDF paths, retrieval modes, scores and model names are not part
    of this presentation index. The original records remain in the workflow.
    """
    def web_url(value):
        if not isinstance(value, str):
            return None
        try:
            parsed = urlsplit(value)
            return value if parsed.scheme in ("http", "https") and parsed.hostname and not parsed.username and not parsed.password else None
        except ValueError:
            return None

    allowed = {url for s in sources or [] if isinstance(s, dict)
               and (url := web_url(s.get("url")))}
    index = {}
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        evidence_id = row.get("id")
        url = web_url(row.get("url")) or web_url(row.get("source"))
        if isinstance(evidence_id, str) and re.fullmatch(r"E\d+", evidence_id) and url in allowed:
            index[evidence_id] = url
    return index
