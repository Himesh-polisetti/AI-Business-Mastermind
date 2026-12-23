"""Conservative topical coverage checks; not semantic entailment verification."""
import re
from backend.app.reliability.retrieval import relevant_concepts, tokens, text_key


def assess(question, rows, *, agent=None):
    usable = [r for r in rows if not r.get('weak_relevance') and (r.get('source') or r.get('url')) and (not agent or r.get('agent', agent)==agent) and text_key(r)]
    concepts = relevant_concepts(question)
    covered = []
    missing = []
    for concept in concepts:
        target = tokens(concept)
        matched = any(len(target & tokens(str(r.get('text') or r.get('content') or ''))) >= min(2,len(target)) for r in usable)
        (covered if matched else missing).append(concept)
    return {'usable':len(usable), 'distinct_passages':len({text_key(r) for r in usable}), 'covered':covered, 'missing':missing,
            'status':'unavailable' if not usable else 'partial' if missing else 'topically_supported'}
