from datetime import date, datetime


def _recency_boost(document_date: str | None) -> float:
    if not document_date:
        return 0.0
    try:
        parsed = datetime.fromisoformat(document_date.replace("Z", "+00:00")).date()
    except ValueError:
        return 0.0
    age_days = max((date.today() - parsed).days, 0)
    # Decays from 1.0 (today) to ~0 over a year; a small, deliberately
    # gentle nudge — relevance score still dominates.
    return max(1.0 - age_days / 365, 0.0) * 0.1


def _keyword_overlap_boost(text: str, query: str) -> float:
    query_terms = {t.lower() for t in query.split() if len(t) > 2}
    if not query_terms:
        return 0.0
    text_lower = text.lower()
    hits = sum(1 for t in query_terms if t in text_lower)
    return (hits / len(query_terms)) * 0.1


def rerank(matches: list[dict], query: str, *, top_n: int) -> list[dict]:
    """Lightweight, dependency-free reranking: combine Pinecone's cosine
    score with a small recency boost and keyword-overlap boost, then trim
    to top_n. Not a cross-encoder — flagged in the plan as a later
    enhancement, not required for correctness."""

    def score(match: dict) -> float:
        metadata = match.get("metadata", {})
        base = match.get("score", 0.0)
        return base + _recency_boost(metadata.get("documentDate")) + _keyword_overlap_boost(
            metadata.get("chunkText", ""), query
        )

    ranked = sorted(matches, key=score, reverse=True)
    return ranked[:top_n]
