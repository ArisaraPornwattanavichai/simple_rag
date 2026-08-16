"""Unit tests for per-tenant LLM backend selection (llm_config.py)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from llm_config import get_model_name  # noqa: E402


def _clear_all_credential_env(monkeypatch):
    for var in (
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_DEPLOYMENT",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "TENANT_ACME_AZURE_OPENAI_API_KEY",
        "TENANT_ACME_AZURE_OPENAI_ENDPOINT",
        "TENANT_ACME_OPENAI_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)


def test_defaults_to_mock_with_no_credentials(monkeypatch):
    _clear_all_credential_env(monkeypatch)
    assert get_model_name("acme") == "mock"


def test_openai_key_selects_openai_model(monkeypatch):
    _clear_all_credential_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")
    assert get_model_name("acme") == "gpt-4o-mini"


def test_azure_credentials_take_priority_over_openai(monkeypatch):
    _clear_all_credential_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "azure-fake")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com/")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5-mini")
    assert get_model_name("acme") == "gpt-5-mini"


def test_tenant_scoped_credentials_do_not_leak_to_other_tenants(monkeypatch):
    _clear_all_credential_env(monkeypatch)
    monkeypatch.setenv("TENANT_ACME_OPENAI_API_KEY", "acme-only")
    monkeypatch.setenv("TENANT_ACME_OPENAI_MODEL", "gpt-4o-mini")

    assert get_model_name("acme") == "gpt-4o-mini"
    assert get_model_name("globex") == "mock"
