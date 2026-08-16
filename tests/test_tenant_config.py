"""Unit tests for per-tenant env var scoping (tenant_config.py)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest  # noqa: E402

from tenant_config import get_tenant, tenant_env  # noqa: E402


def test_get_tenant_returns_registered_tenant():
    tenant = get_tenant("acme")
    assert tenant.tenant_id == "acme"
    assert tenant.kb_path.name == "knowledge_base.txt"


def test_get_tenant_raises_on_unknown_id():
    with pytest.raises(ValueError, match="Unknown tenant"):
        get_tenant("wayne-enterprises")


def test_tenant_env_prefers_scoped_var(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "shared-key")
    monkeypatch.setenv("TENANT_ACME_OPENAI_API_KEY", "acme-only-key")

    assert tenant_env("acme", "OPENAI_API_KEY") == "acme-only-key"
    assert tenant_env("globex", "OPENAI_API_KEY") == "shared-key"


def test_tenant_env_falls_back_to_unscoped_var(monkeypatch):
    monkeypatch.delenv("TENANT_ACME_OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "shared-key")

    assert tenant_env("acme", "OPENAI_API_KEY") == "shared-key"


def test_tenant_env_returns_none_when_unset(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("TENANT_ACME_OPENAI_API_KEY", raising=False)

    assert tenant_env("acme", "OPENAI_API_KEY") is None
