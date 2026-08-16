"""Tenant registry: which knowledge base file and which LLM credentials each
tenant uses.

Each tenant gets:
- its own knowledge base file (data isolation for the RAG retriever)
- its own LLM credentials, via env vars scoped as TENANT_<ID>_<VAR_NAME>
  (falling back to the unscoped <VAR_NAME> so single-tenant setups keep
  working unchanged)

Add a new tenant by dropping tenants/<id>/knowledge_base.txt on disk and
registering it in TENANTS below.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).parent


@dataclass(frozen=True)
class Tenant:
    tenant_id: str
    kb_path: Path
    display_name: str


TENANTS: dict[str, Tenant] = {
    "acme": Tenant(
        tenant_id="acme",
        kb_path=BASE_DIR / "knowledge_base.txt",
        display_name="Acme Corp (Travel & HR policy)",
    ),
    "globex": Tenant(
        tenant_id="globex",
        kb_path=BASE_DIR / "tenants" / "globex" / "knowledge_base.txt",
        display_name="Globex Inc (Product & support docs)",
    ),
}


def get_tenant(tenant_id: str) -> Tenant:
    try:
        return TENANTS[tenant_id]
    except KeyError:
        known = ", ".join(sorted(TENANTS))
        raise ValueError(f"Unknown tenant '{tenant_id}'. Known tenants: {known}") from None


def tenant_env(tenant_id: str, var_name: str) -> str | None:
    """Read TENANT_<ID>_<VAR_NAME>, falling back to the unscoped <VAR_NAME>.

    This lets each tenant have its own API key/endpoint while a single
    unscoped env var still works as a shared default for every tenant.
    """
    scoped = os.getenv(f"TENANT_{tenant_id.upper()}_{var_name}")
    return scoped if scoped is not None else os.getenv(var_name)
