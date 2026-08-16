<div align="center">

```
██████╗  █████╗  ██████╗       █████╗  ██████╗ ███████╗███╗   ██╗████████╗███████╗
██╔══██╗██╔══██╗██╔════╝      ██╔══██╗██╔════╝ ██╔════╝████╗  ██║╚══██╔══╝██╔════╝
██████╔╝███████║██║  ███╗     ███████║██║  ███╗█████╗  ██╔██╗ ██║   ██║   ███████╗
██╔══██╗██╔══██║██║   ██║     ██╔══██║██║   ██║██╔══╝  ██║╚██╗██║   ██║   ╚════██║
██║  ██║██║  ██║╚██████╔╝     ██║  ██║╚██████╔╝███████╗██║ ╚████║   ██║   ███████║
╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝      ╚═╝  ╚═╝ ╚═════╝ ╚══════╝╚═╝  ╚═══╝   ╚═╝   ╚══════╝
```

### Two-Agent, Multi-Tenant RAG Pipeline &middot; OpenAI Agents SDK

*Data Retriever → Report Generator, orchestrated via the agent-as-tool pattern*

[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/framework-OpenAI%20Agents%20SDK-412991.svg)](https://github.com/openai/openai-agents-python)
[![Tests](https://img.shields.io/badge/tests-19%20passing-brightgreen.svg)](tests/)
[![Offline Demo](https://img.shields.io/badge/demo-runs%20offline%2C%20no%20API%20key-success.svg)](#run--demo)
[![License](https://img.shields.io/badge/license-MIT-lightgrey.svg)](#)

</div>

---

Runs fully offline out of the box — **no API key required** — and can be
pointed at a real LLM (Azure `gpt-5-mini`, OpenAI, or any per-tenant mix of
the two) purely via environment variables, with **zero code changes**.

## Contents

- [Highlights](#highlights)
- [Architecture](#architecture)
- [Multi-tenancy](#multi-tenancy)
- [Setup](#setup)
- [Choosing an LLM backend](#choosing-an-llm-backend)
- [Run / Demo](#run--demo)
- [Sample output](#sample-output)
- [Testing](#testing)
- [Project layout](#project-layout)
- [Assignment requirements checklist](#assignment-requirements-checklist)

## Highlights

| | |
|---|---|
| **Real RAG mechanism** | Dependency-free keyword + fuzzy semantic scoring over local `.txt` files — no vector DB needed |
| **Agent-as-tool orchestration** | Report Generator calls Data Retriever *as a tool*, guaranteeing retrieval always runs before synthesis |
| **Multi-tenant by design** | Separate knowledge base **and** separate LLM credentials per tenant, fully isolated |
| **Playable demo** | Scripted matrix, one-shot CLI, or a full interactive REPL — pick your mode |
| **Swap-in real LLM** | Azure `gpt-5-mini` / OpenAI / offline mock, auto-selected per tenant from env vars only |
| **Actually tested** | 19 passing pytest cases covering retrieval scoring, tenant isolation, and full pipeline runs |

## Architecture

Two agents, orchestrated sequentially via the **agent-as-tool** pattern — the
Report Generator calls the Data Retriever as one of its tools, so retrieval
always completes before synthesis begins:

```mermaid
sequenceDiagram
    actor User
    participant RG as Report Generator agent
    participant DR as Data Retriever agent
    participant KB as Tenant knowledge_base.txt

    User->>RG: query + tenant_id
    RG->>DR: call as tool (data_retriever)
    DR->>KB: search_knowledge_base(query)
    KB-->>DR: scored paragraphs
    DR-->>RG: raw, relevant snippets only
    RG->>RG: merge, dedupe, format
    RG-->>User: cohesive final answer
```

- **Data Retriever** — expert in information retrieval only. Its one tool,
  `search_knowledge_base`, reads the tenant's `knowledge_base.txt`, scores
  every paragraph against the query (keyword overlap + fuzzy matching, with
  both a relative and an absolute score floor), and returns the raw top
  matches. It never answers the question itself.
- **Report Generator** — expert writer, no other tools. Takes the raw
  snippets and produces one cohesive, non-redundant, well-formatted answer —
  or plainly says nothing relevant was found. It never invents facts outside
  the retrieved snippets.

## Multi-tenancy

Each tenant is fully isolated: its own knowledge base file, and its own LLM
credentials. Tenants are registered in [`tenant_config.py`](tenant_config.py):

| Tenant | Knowledge base | Topic |
|---|---|---|
| `acme` | `knowledge_base.txt` | Company travel & HR policy |
| `globex` | `tenants/globex/knowledge_base.txt` | SaaS product pricing & support docs |

Add a new tenant by dropping `tenants/<id>/knowledge_base.txt` on disk and
registering it in `TENANTS` in `tenant_config.py` — no other code changes.

LLM credentials can be shared globally or scoped per tenant via
`TENANT_<ID>_<VAR>` env vars (falling back to the unscoped `<VAR>` if unset):

```bash
# Shared across all tenants
export OPENAI_API_KEY=sk-...

# Or scoped to one tenant only
export TENANT_ACME_AZURE_OPENAI_API_KEY=...
export TENANT_ACME_AZURE_OPENAI_ENDPOINT="https://oaibblinnocandiddate01.openai.azure.com/"
export TENANT_GLOBEX_OPENAI_API_KEY=sk-...
```

## Setup

<table>
<tr><th>venv</th><th>conda</th></tr>
<tr valign="top"><td>

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

</td><td>

```bash
conda create -n rag-agent python=3.11 -y
conda activate rag-agent
pip install -r requirements.txt
```

</td></tr>
</table>

Want to run the test suite too? `pip install -r requirements-dev.txt` instead.

## Choosing an LLM backend

`llm_config.py` picks a backend **per tenant** automatically, in this order —
no code changes needed:

| Priority | Backend | Enable by setting |
|---|---|---|
| 1 | Azure OpenAI (`gpt-5-mini`, as provided in the assignment) | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT` (optionally `AZURE_OPENAI_DEPLOYMENT`, default `gpt-5-mini`) — or the `TENANT_<ID>_`-prefixed equivalents |
| 2 | Standard OpenAI API | `OPENAI_API_KEY` (optionally `OPENAI_MODEL`, default `gpt-4o-mini`) — or the `TENANT_<ID>_`-prefixed equivalents |
| 3 | Offline mock model | *(default — nothing set)* |

With no credentials set, the system runs against [`mock_model.py`](mock_model.py),
a small offline stand-in that exercises the **exact same** tool-calling /
agent-as-tool orchestration path — so the pipeline can be demoed end-to-end
without any API access — but performs deterministic text merging instead of
real LLM synthesis. Set real credentials as above to get genuine
LLM-generated answers, per tenant if desired.

## Run / Demo

Three ways to play with it:

<table>
<tr><th>Mode</th><th>Command</th><th>What it does</th></tr>
<tr valign="top">
<td>Scripted demo</td>
<td>

```bash
python main.py
```

</td>
<td>Runs the full sample-query matrix across both tenants, including two deliberate cross-tenant checks that must come back "not found".</td>
</tr>
<tr valign="top">
<td>One-shot</td>
<td>

```bash
python main.py -t acme \
  -q "What is the policy on international travel?"
```

</td>
<td>Runs a single query for a single tenant, then exits. Great for scripting or a quick sanity check.</td>
</tr>
<tr valign="top">
<td>Interactive</td>
<td>

```bash
python main.py --interactive
```

</td>
<td>Drops into a REPL. Type any question; type <code>use globex</code> to switch tenants, <code>tenants</code> to relist them, <code>exit</code> to quit.</td>
</tr>
</table>

## Sample output

```
TENANT: acme   Offline mock model (no API key configured) [tenant=acme]
QUERY:  What is the policy on international travel?
========================================================================================
## What is the policy on international travel

**International Travel Policy**
All international business travel must be approved by the employee's direct
manager and the Finance department at least 14 calendar days before
departure. ... Employees traveling internationally for business purposes are
automatically enrolled in the corporate travel insurance plan, which covers
medical emergencies, trip cancellation, and lost luggage. ...

**Travel Expense Reimbursement**
All travel-related expenses ... Meal per-diem rates are set at 1,500 THB per
day for international travel and 800 THB per day for domestic travel. ...

_Source: tenant knowledge base_
```

```
TENANT: globex   Offline mock model (no API key configured) [tenant=globex]
QUERY:  What is the passport and visa requirement for international business travel?
========================================================================================
I could not find information about "What is the passport and visa
requirement for international business travel?" in this tenant's knowledge
base. Please rephrase the question or check with the relevant team directly.
```

*(Cross-tenant leakage check: `globex` correctly has no knowledge of `acme`'s
passport/visa policy — and vice versa.)*

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

19 tests, no network access required, covering:

- retrieval scoring, thresholds, and the absolute-floor fix for weak incidental keyword overlap (`tests/test_retriever_tool.py`)
- per-tenant env var scoping and fallback rules (`tests/test_tenant_config.py`)
- LLM backend selection priority (Azure → OpenAI → mock) (`tests/test_llm_config.py`)
- full pipeline runs end-to-end against the mock model, including the cross-tenant isolation guarantee (`tests/test_integration.py`)

## Project layout

```
.
├── main.py                          # agent definitions + CLI (demo / one-shot / interactive), built per tenant
├── console.py                       # zero-dependency ANSI styling for the demo CLI
├── retriever_tool.py                # RAG mechanism: scores paragraphs against the query, returns raw snippets
├── tenant_config.py                 # tenant registry: knowledge base + scoped credentials per tenant
├── llm_config.py                    # picks the LLM backend per tenant from environment variables
├── mock_model.py                    # offline fallback model used when no API key is set
├── knowledge_base.txt               # acme tenant's knowledge base (travel & HR policy)
├── tenants/
│   └── globex/
│       └── knowledge_base.txt       # globex tenant's knowledge base (product & support docs)
├── tests/                           # pytest suite (19 tests, no network required)
├── requirements.txt
└── requirements-dev.txt             # + pytest, for running tests/
```

## Assignment requirements checklist

| Requirement | Where |
|---|---|
| Local `.txt` knowledge base | `knowledge_base.txt`, `tenants/globex/knowledge_base.txt` |
| Data Retriever agent, custom retrieval tool, returns raw snippets only | `retriever_tool.py`, `main.py` (`search_knowledge_base` tool) |
| Report Generator agent, synthesizes into one cohesive answer, no extra tools | `main.py` (`Report Generator` agent) |
| Sequential orchestration (agent-as-tool / handoff pattern) | `main.py` (`data_retriever.as_tool(...)`) |
| Runnable end-to-end without a real LLM, for demo purposes | `mock_model.py` + `llm_config.py` fallback |
| Swappable to a real LLM (e.g. `gpt-5-mini`) via config only | `llm_config.py` (Azure/OpenAI/mock priority) |
| Code structure, readability, Python best practices | type hints, docstrings throughout, `tests/` (19 passing) |
