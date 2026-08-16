"""End-to-end integration tests: runs the real two-agent pipeline (Data
Retriever -> Report Generator, via the OpenAI Agents SDK's agent-as-tool
orchestration) against the offline mock model, with no network access and no
API key required.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import main  # noqa: E402


def _clear_credential_env(monkeypatch):
    for var in ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)


def test_pipeline_answers_the_sample_query_from_the_assignment_brief(monkeypatch):
    _clear_credential_env(monkeypatch)
    answer = asyncio.run(main.ask("What is the policy on international travel?", "acme"))

    assert "International Travel Policy" in answer
    assert "corporate travel insurance" in answer


def test_pipeline_does_not_leak_data_across_tenants(monkeypatch):
    _clear_credential_env(monkeypatch)
    answer = asyncio.run(
        main.ask(
            "What is the passport and visa requirement for international business travel?",
            "globex",
        )
    )

    # The model politely declines, echoing the query text itself -- but must
    # NOT leak any actual content from acme's (a different tenant's) file.
    assert "could not find" in answer.lower()
    assert "corporate travel insurance" not in answer.lower()
    assert "travel request form" not in answer.lower()


def test_pipeline_answers_are_deduplicated_across_overlapping_snippets(monkeypatch):
    _clear_credential_env(monkeypatch)
    answer = asyncio.run(main.ask("What is the policy on international travel?", "acme"))

    # The mock synthesizer dedupes repeated sentences; the same sentence
    # should not appear twice in the final answer.
    sentence = "automatically enrolled in the corporate travel insurance plan"
    assert answer.lower().count(sentence) <= 1
