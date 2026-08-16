"""Selects which LLM backend each tenant's agents run on, based on env vars.

Priority order per tenant:
1. Azure OpenAI (the gpt-5-mini endpoint provided in the assignment brief), if
   AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT are set for that tenant.
2. Standard OpenAI API, if OPENAI_API_KEY is set for that tenant.
3. Offline mock model (see mock_model.py) — lets the full agent pipeline run
   and be demoed without any API credentials.

Credentials are looked up per tenant via tenant_env(), which checks
TENANT_<ID>_<VAR> first and falls back to the unscoped <VAR> -- so tenants can
share one global key, or each be given their own (e.g. TENANT_ACME_OPENAI_API_KEY
vs TENANT_GLOBEX_AZURE_OPENAI_API_KEY), without any code changes.

No code in main.py needs to change to switch backends; just set env vars.
"""

from __future__ import annotations

from agents import ModelProvider, OpenAIChatCompletionsModel, OpenAIProvider

from tenant_config import tenant_env


def get_model_provider(tenant_id: str) -> tuple[ModelProvider, str]:
    """Return (model_provider, description) for the given tenant's configured backend."""

    azure_key = tenant_env(tenant_id, "AZURE_OPENAI_API_KEY")
    azure_endpoint = tenant_env(tenant_id, "AZURE_OPENAI_ENDPOINT")
    if azure_key and azure_endpoint:
        from openai import AsyncAzureOpenAI

        deployment = tenant_env(tenant_id, "AZURE_OPENAI_DEPLOYMENT") or "gpt-5-mini"
        client = AsyncAzureOpenAI(
            api_key=azure_key,
            azure_endpoint=azure_endpoint,
            api_version=tenant_env(tenant_id, "AZURE_OPENAI_API_VERSION") or "2024-12-01-preview",
        )
        model = OpenAIChatCompletionsModel(model=deployment, openai_client=client)

        class _StaticProvider(ModelProvider):
            def get_model(self, model_name: str | None = None):
                return model

        return _StaticProvider(), f"Azure OpenAI ({deployment}) [tenant={tenant_id}]"

    if tenant_env(tenant_id, "OPENAI_API_KEY"):
        model_name = tenant_env(tenant_id, "OPENAI_MODEL") or "gpt-4o-mini"
        return OpenAIProvider(), f"OpenAI API ({model_name}) [tenant={tenant_id}]"

    from mock_model import MockModelProvider

    return MockModelProvider(), f"Offline mock model (no API key configured) [tenant={tenant_id}]"


def get_model_name(tenant_id: str) -> str:
    if tenant_env(tenant_id, "AZURE_OPENAI_API_KEY") and tenant_env(tenant_id, "AZURE_OPENAI_ENDPOINT"):
        return tenant_env(tenant_id, "AZURE_OPENAI_DEPLOYMENT") or "gpt-5-mini"
    if tenant_env(tenant_id, "OPENAI_API_KEY"):
        return tenant_env(tenant_id, "OPENAI_MODEL") or "gpt-4o-mini"
    return "mock"
