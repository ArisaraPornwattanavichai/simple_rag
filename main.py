"""Two-agent, multi-tenant RAG system built with the OpenAI Agents SDK.

Data Retriever   -- searches the calling tenant's knowledge base file and
                    returns raw, relevant text snippets. It never answers
                    the question itself.
Report Generator -- calls Data Retriever as a tool (agent-as-tool pattern)
                    and synthesizes the snippets into one polished answer.

Multi-tenancy: each tenant (see tenant_config.py) has its own knowledge base
file and its own LLM credentials, so tenants are fully isolated -- one
tenant's data or API key is never visible to another. The LLM backend (Azure
gpt-5-mini / OpenAI / offline mock) is selected per tenant by llm_config.py
based on which environment variables are set; the agent definitions and
orchestration below are unaffected either way.
"""

from __future__ import annotations

import argparse
import asyncio

from agents import Agent, Runner, RunConfig, function_tool

import console
import retriever_tool
from llm_config import get_model_name, get_model_provider
from tenant_config import TENANTS, get_tenant


def build_report_generator(tenant_id: str) -> Agent:
    """Build a Data Retriever + Report Generator pair scoped to one tenant's data."""
    kb_path = get_tenant(tenant_id).kb_path

    @function_tool
    def search_knowledge_base(query: str) -> str:
        """Search this tenant's knowledge base for text snippets relevant to the query.

        Args:
            query: The user's question or topic to search for.
        """
        snippets = retriever_tool.search_knowledge_base(query, kb_path=kb_path)
        return retriever_tool.format_snippets(snippets)

    data_retriever = Agent(
        name="Data Retriever",
        instructions=(
            "You are an expert in information retrieval. Your ONLY job is to call the "
            "search_knowledge_base tool with the user's request and return its result "
            "verbatim as your final answer. Do NOT answer the question yourself, and do "
            "NOT add commentary, explanation, or opinions -- only return the raw "
            "snippets the tool gives you."
        ),
        tools=[search_knowledge_base],
    )

    return Agent(
        name="Report Generator",
        instructions=(
            "You are an expert writer and synthesizer. For every user question, call the "
            "data_retriever tool to fetch relevant raw snippets from the tenant's knowledge "
            "base, then write a single, cohesive, well-formatted answer based ONLY on those "
            "snippets. Merge overlapping information, remove redundancy, organize the "
            "answer with clear structure (headings/bullets where helpful), and do not "
            "invent facts that are not present in the retrieved snippets. If the snippets "
            "say nothing relevant was found, say so plainly instead of guessing."
        ),
        tools=[
            data_retriever.as_tool(
                tool_name="data_retriever",
                tool_description=(
                    "Retrieve relevant raw text snippets from the tenant's knowledge base "
                    "for a given user query."
                ),
            )
        ],
    )


async def ask(query: str, tenant_id: str = "acme") -> str:
    """Run the full Data Retriever -> Report Generator pipeline for one tenant's query."""
    report_generator = build_report_generator(tenant_id)
    provider, _ = get_model_provider(tenant_id)
    run_config = RunConfig(
        model_provider=provider,
        model=get_model_name(tenant_id),
        tracing_disabled=True,
    )
    result = await Runner.run(report_generator, query, run_config=run_config)
    return result.final_output


# (tenant_id, query) pairs. The last query for each tenant intentionally asks
# about the OTHER tenant's topic, to demonstrate that knowledge bases are
# isolated per tenant (no cross-tenant data leakage).
SAMPLE_QUERIES: list[tuple[str, str]] = [
    ("acme", "What is the policy on international travel?"),
    ("acme", "How many vacation days do I get and can I carry them over?"),
    ("acme", "Can I work from home, and is there any stipend for it?"),
    ("acme", "What is the SLA for customer support?"),  # globex-only topic
    ("globex", "What are the pricing plans and what's included?"),
    ("globex", "What happens if uptime drops below the SLA target?"),
    ("globex", "What is the passport and visa requirement for international business travel?"),  # acme-only topic
]


def _print_tenant_roster() -> None:
    print(console.banner("Registered tenants"))
    for t in TENANTS.values():
        print(f"  {console.tenant(t.tenant_id):>18}  {t.display_name}  {console.dim('(' + t.kb_path.name + ')')}")
    print()


async def _print_answer(tenant_id: str, query: str) -> None:
    _, backend_desc = get_model_provider(tenant_id)
    print(console.rule())
    print(f"{console.label('TENANT')}: {console.tenant(tenant_id)}   {console.dim(backend_desc)}")
    print(f"{console.label('QUERY')}:  {console.query(query)}")
    print(console.rule())
    answer = await ask(query, tenant_id)
    print(answer)
    print()


async def run_demo() -> None:
    """Run the full scripted demo matrix (default mode -- no arguments needed)."""
    _print_tenant_roster()
    for tenant_id, query in SAMPLE_QUERIES:
        await _print_answer(tenant_id, query)
    print(console.success("Demo complete -- all sample queries answered."))


async def run_interactive() -> None:
    """Drop into a REPL: pick a tenant, type queries, see the pipeline run live."""
    _print_tenant_roster()
    print(console.dim("Interactive mode -- type 'exit' to quit, 'tenants' to relist them.\n"))

    tenant_id = next(iter(TENANTS))
    try:
        while True:
            raw = input(f"{console.tenant(tenant_id)} > ").strip()
            if not raw:
                continue
            if raw.lower() in {"exit", "quit"}:
                break
            if raw.lower() == "tenants":
                _print_tenant_roster()
                continue
            if raw.lower().startswith("use "):
                candidate = raw[4:].strip()
                if candidate in TENANTS:
                    tenant_id = candidate
                    print(console.success(f"Switched to tenant '{tenant_id}'."))
                else:
                    print(console.warn(f"Unknown tenant '{candidate}'. Known: {', '.join(TENANTS)}"))
                continue

            await _print_answer(tenant_id, raw)
    except (EOFError, KeyboardInterrupt):
        pass
    print(console.dim("\nGoodbye."))


async def run_one_shot(tenant_id: str, query: str) -> None:
    """Run a single query for a single tenant, then exit -- useful for scripting."""
    await _print_answer(tenant_id, query)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Two-agent RAG demo (Data Retriever -> Report Generator).",
    )
    parser.add_argument(
        "-i", "--interactive",
        action="store_true",
        help="drop into a REPL to type your own tenant + query instead of running the scripted demo",
    )
    parser.add_argument(
        "-t", "--tenant",
        choices=sorted(TENANTS),
        help="run a single query for this tenant, then exit (requires --query)",
    )
    parser.add_argument(
        "-q", "--query",
        help="the query to run when --tenant is given",
    )
    return parser


async def main() -> None:
    args = build_arg_parser().parse_args()

    if args.tenant and not args.query:
        build_arg_parser().error("--tenant requires --query")

    if args.tenant:
        await run_one_shot(args.tenant, args.query)
    elif args.interactive:
        await run_interactive()
    else:
        await run_demo()


if __name__ == "__main__":
    asyncio.run(main())
