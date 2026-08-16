"""Unit tests for the RAG retrieval mechanism (retriever_tool.py).

These exercise the actual scoring/threshold logic against the real
knowledge_base.txt and tenants/globex/knowledge_base.txt files -- no mocking
of the retrieval layer, since that layer *is* the thing under test.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import retriever_tool  # noqa: E402
from tenant_config import TENANTS  # noqa: E402

ACME_KB = TENANTS["acme"].kb_path
GLOBEX_KB = TENANTS["globex"].kb_path


def test_relevant_query_returns_matching_section():
    results = retriever_tool.search_knowledge_base(
        "What is the policy on international travel?", kb_path=ACME_KB
    )
    assert results, "expected at least one matching snippet"
    assert results[0].heading == "International Travel Policy"


def test_unrelated_query_returns_nothing():
    results = retriever_tool.search_knowledge_base(
        "What is the SLA for customer support?", kb_path=ACME_KB
    )
    assert results == []


def test_weak_incidental_overlap_does_not_pass_absolute_floor():
    """A query sharing only one common word (e.g. 'business') with many
    paragraphs should NOT be treated as relevant just because it scores
    highest among equally-weak candidates."""
    results = retriever_tool.search_knowledge_base(
        "What is the passport and visa requirement for international business travel?",
        kb_path=GLOBEX_KB,
    )
    assert results == []


def test_top_k_limits_result_count():
    results = retriever_tool.search_knowledge_base(
        "travel policy business trip", kb_path=ACME_KB, top_k=1
    )
    assert len(results) <= 1


def test_format_snippets_renders_headings_and_numbers():
    results = retriever_tool.search_knowledge_base(
        "vacation days carry over", kb_path=ACME_KB
    )
    formatted = retriever_tool.format_snippets(results)
    assert "[Snippet 1 | Source section:" in formatted


def test_format_snippets_empty_list_says_no_results():
    formatted = retriever_tool.format_snippets([])
    assert "No relevant information" in formatted


def test_tenants_are_isolated_by_kb_path():
    """The same query must be able to score differently per tenant, proving
    each tenant's search only ever sees its own file."""
    acme_hits = retriever_tool.search_knowledge_base("pricing plans included", kb_path=ACME_KB)
    globex_hits = retriever_tool.search_knowledge_base("pricing plans included", kb_path=GLOBEX_KB)

    assert acme_hits == []
    assert globex_hits and globex_hits[0].heading == "Pricing Plans"
