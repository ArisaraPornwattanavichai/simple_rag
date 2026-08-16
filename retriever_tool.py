"""Retrieval tool for the Data Retriever agent.

Implements a small, dependency-free search over a local text knowledge base:
paragraphs are scored by keyword overlap with the query (a "basic semantic
search" via normalized token overlap plus a fuzzy-match bonus), and the
highest-scoring paragraphs are returned as raw, unmodified snippets.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

KNOWLEDGE_BASE_PATH = Path(__file__).parent / "knowledge_base.txt"

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "on", "in", "of", "for",
    "to", "and", "or", "what", "what's", "does", "do", "how", "i", "we",
    "our", "my", "can", "about", "with", "as", "it", "its", "be", "this",
    "that", "there", "policy",
}


@dataclass
class Snippet:
    heading: str
    text: str
    score: float


def _load_paragraphs(kb_path: Path = KNOWLEDGE_BASE_PATH) -> list[Snippet]:
    """Split the knowledge base into (heading, paragraph) blocks."""
    raw = kb_path.read_text(encoding="utf-8").strip()
    blocks = [b.strip() for b in raw.split("\n\n") if b.strip()]

    snippets = []
    for block in blocks[1:]:  # blocks[0] is the document title
        lines = block.splitlines()
        heading, body = lines[0].strip(), " ".join(l.strip() for l in lines[1:])
        snippets.append(Snippet(heading=heading, text=body, score=0.0))
    return snippets


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z']+", text.lower())
    return {w for w in words if w not in _STOPWORDS and len(w) > 1}


def _score(query_tokens: set[str], snippet: Snippet) -> float:
    haystack = f"{snippet.heading} {snippet.text}"
    haystack_tokens = _tokenize(haystack)
    if not query_tokens or not haystack_tokens:
        return 0.0

    overlap = query_tokens & haystack_tokens
    keyword_score = len(overlap) / len(query_tokens)

    # Basic semantic fuzziness: rewards near-matches (e.g. "traveling" vs "travel")
    fuzzy_bonus = 0.0
    for qt in query_tokens - overlap:
        best = max((SequenceMatcher(None, qt, ht).ratio() for ht in haystack_tokens), default=0)
        if best > 0.8:
            fuzzy_bonus += 0.5 * best / len(query_tokens)

    return keyword_score + fuzzy_bonus


def search_knowledge_base(
    query: str,
    kb_path: Path = KNOWLEDGE_BASE_PATH,
    top_k: int = 3,
    relative_threshold: float = 0.6,
    min_score: float = 0.3,
) -> list[Snippet]:
    """Return the paragraphs most relevant to `query`.

    Paragraphs are ranked by score, then filtered to those scoring at least
    `relative_threshold` of the top score, so that a strong single match
    (e.g. a query specific to one policy section) isn't diluted with
    weakly-related paragraphs that merely share a common word. `min_score`
    is an absolute floor on the *top* match: if nothing clears it, the query
    is treated as having no relevant snippets at all (rather than returning
    whatever scored highest even if that's just one incidental shared word).

    `kb_path` selects which knowledge base file to search -- each tenant
    passes its own path (see tenant_config.py) so tenants never see each
    other's data.
    """
    query_tokens = _tokenize(query)
    snippets = _load_paragraphs(kb_path)

    for s in snippets:
        s.score = _score(query_tokens, s)

    relevant = [s for s in snippets if s.score > 0]
    relevant.sort(key=lambda s: s.score, reverse=True)
    if not relevant or relevant[0].score < min_score:
        return []

    top_score = relevant[0].score
    relevant = [s for s in relevant if s.score >= relative_threshold * top_score]
    return relevant[:top_k]


def format_snippets(snippets: list[Snippet]) -> str:
    """Render snippets as raw, numbered text chunks for the Report Generator."""
    if not snippets:
        return "No relevant information was found in the knowledge base for this query."

    parts = []
    for i, s in enumerate(snippets, start=1):
        parts.append(f"[Snippet {i} | Source section: {s.heading}]\n{s.text}")
    return "\n\n".join(parts)
