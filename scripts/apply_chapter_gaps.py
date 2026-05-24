#!/usr/bin/env python3
"""Insert 2026 gap/supplement sections and fix prerequisites in chapters 02-26."""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent / "chapters" / "python"

MARKER = "<!-- gap-section-2026 -->"

PREREQ_FIXES: dict[str, str] = {
    "02_javascript_frontend.md": "**Prerequisites:** Chapter 1 (Python async). Read Chapter 15 (FastAPI/SSE) before building a full-stack chat — or skim it first if you prefer frontend-first.",
    "07_model_evaluation.md": "**Prerequisites:** Chapters 5, 9, and 10 (RAG + retrieval). Eval metrics only matter once you have a pipeline to measure.",
    "08_prompt_engineering.md": "**Prerequisites:** Chapter 3 (LangChain prompts). Best studied after Chapter 5 — prompts sit on top of retrieval context.",
    "13_containers_microservices.md": "**Prerequisites:** Chapters 1 and 3 (Python services). Complete Chapter 15 (FastAPI) before deploying containers — or read 15 first if you learn backend-first.",
    "19_llm_inferencing.md": "**Prerequisites:** Chapters 6 and 15 (ML basics + API layer). Add Chapter 13 after you containerize.",
    "21_enterprise_usecases.md": "**Prerequisites:** Chapters 5, 15, and 25 (RAG, APIs, security). Read Chapter 22 (Responsible AI) after this chapter for governance depth.",
}

GAP_SECTIONS: dict[str, str] = {
    "02_javascript_frontend.md": """## 2.6 Modern AI frontend stack (2026 supplement)

**Tutor's framing:** Greenfield AI UIs in 2026 rarely start from raw fetch + DOM. Teams standardize on React meta-frameworks and AI-specific SDKs.

| Approach | When to use |
|----------|-------------|
| **Vercel AI SDK** (`useChat`, `useCompletion`) | Fastest path to streaming chat with tool-call UI — handles SSE parsing and message state |
| **Next.js App Router** | Production SSR/edge + API routes proxying LLM keys server-side |
| **Raw fetch + ReadableStream** | Full control; what this chapter teaches — still the foundation |

**SSE vs WebSocket for LLM streams:** SSE is one-way (server → client) and works through most corporate proxies — use it for token streaming. WebSocket fits bidirectional flows (live tool status, multi-user collab, voice). Most RAG chat apps use SSE.

```tsx
// Vercel AI SDK — industry default for React chat UIs (2026)
import { useChat } from "ai/react";

export function Chat() {
  const { messages, input, handleSubmit, handleInputChange, isLoading } = useChat({
    api: "/api/chat",  // Your FastAPI or Next.js route proxy
  });
  return (
    <form onSubmit={handleSubmit}>
      {messages.map(m => <div key={m.id}>{m.role}: {m.content}</div>)}
      <input value={input} onChange={handleInputChange} disabled={isLoading} />
    </form>
  );
}
```
""",
    "03_langchain_langgraph.md": """## 3.8 Production patterns (2026 supplement)

**Tutor's framing:** LangGraph moved beyond `create_react_agent` — production agents need persistence, MCP tools, and structured outputs.

### MCP tools in LangChain

```python
# langchain-mcp-adapters: connect MCP servers as LangChain tools
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI

client = MultiServerMCPClient({
    "github": {"url": "http://localhost:8080/sse", "transport": "sse"},
})
tools = await client.get_tools()
agent = create_react_agent(ChatOpenAI(model="gpt-4o"), tools)
```

### Structured outputs (prefer over manual parsing)

```python
from pydantic import BaseModel
from openai import OpenAI

class Answer(BaseModel):
    text: str
    sources: list[str]

client = OpenAI()
completion = client.beta.chat.completions.parse(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Summarize the refund policy."}],
    response_format=Answer,
)
parsed = completion.choices[0].message.parsed
```

### LangGraph checkpointing (required for production agents)

```python
from langgraph.checkpoint.memory import MemorySaver

checkpointer = MemorySaver()  # Production: SqliteSaver or PostgresSaver
graph = builder.compile(checkpointer=checkpointer)
# Enables: resume after crash, human-in-the-loop interrupt, thread history
config = {"configurable": {"thread_id": "user-123"}}
graph.invoke({"messages": [("user", "Continue my research")]}, config)
```

> **Note:** `create_react_agent` remains valid for learning; add checkpointing and MCP adapters before shipping.
""",
    "04_model_context_protocol.md": """## 4.6 Remote MCP & security (2026 supplement)

**Tutor's framing:** Stdio MCP suits local dev; production agents connect to remote servers over streamable HTTP with auth.

| Transport | Use case |
|-----------|----------|
| **stdio** | Local tools, Claude Desktop, dev servers |
| **SSE / streamable HTTP** | Remote shared MCP services in K8s or SaaS |
| **OAuth 2.1** | User-delegated access (GitHub, Google) without embedding long-lived secrets in prompts |

```python
# Remote MCP client (conceptual — check mcp SDK version for exact API)
from mcp import ClientSession
from mcp.client.sse import sse_client

async with sse_client("https://mcp.internal.corp/sse") as (read, write):
    async with ClientSession(read, write) as session:
        await session.initialize()
        tools = await session.list_tools()
```

**Security boundaries:** MCP servers run with least privilege — a `read_files` server should not also hold DB admin credentials. Treat each MCP server like a microservice with its own IAM scope.
""",
    "05_rag_architectures.md": """## 5.10 Advanced retrieval topics (2026 supplement)

**Tutor's framing:** Production RAG teams layer these on top of the basics in §5.2–5.9.

### Contextual retrieval (Anthropic-style)

Embed chunks **with surrounding document context** prepended — reduces "lost context" when chunks are small.

```python
def contextualize_chunk(doc_title: str, section: str, chunk: str, llm) -> str:
    # Prepend generated context before embedding
    context = llm.invoke(f"Document: {doc_title}\\nSection: {section}\\nChunk: {chunk}\\n"
                         "Write 1-2 sentences situating this chunk in the document.")
    return f"{context.content}\\n\\n{chunk}"
```

### GraphRAG (when to use)

Use when answers require **relationships across many documents** (org charts, supply chains, legal citations). Pipeline: extract entities → build knowledge graph → community summaries → retrieve subgraph + text chunks. Tools: Microsoft GraphRAG, Neo4j + LLM extraction. Overkill for simple FAQ RAG.

### Embedding index versioning

Never mix embedding models in one index. On model change: (1) version index name (`docs_v2_3small`), (2) dual-write during migration, (3) A/B retrieval quality, (4) cutover and delete old index.
""",
    "06_ml_deep_learning.md": """## 6.9 GenAI build-vs-buy & alignment (2026 supplement)

**Tutor's framing:** Most AI engineers orchestrate API models — fine-tuning is for specific niches.

| Approach | When in 2026 |
|----------|--------------|
| **RAG + prompt** | Company knowledge, policies, docs — default |
| **API model (GPT-4o, Claude)** | General reasoning, fast iteration |
| **LoRA/QLoRA fine-tune** | Domain tone, classification, specialized jargon — when you have 1k+ quality examples |
| **DPO / preference tuning** | Align model to human feedback at scale — usually ML team territory |

**Evaluate fine-tune vs RAG baseline:** Before shipping a fine-tuned model, run the same golden eval set against RAG + base model. Fine-tuning must beat the baseline on your metrics to justify maintenance cost.
""",
    "07_model_evaluation.md": """## 7.7 CI eval gates & online monitoring (2026 supplement)

**Tutor's framing:** Evals belong in CI — not only in notebooks.

```yaml
# .github/workflows/rag-eval.yml (excerpt)
- name: RAGAS regression gate
  run: |
    pip install ragas datasets
    python scripts/run_rag_eval.py --min-faithfulness 0.85 --min-relevancy 0.80
  # Fails PR if scores drop below thresholds
```

**Online eval:** Sample 1–5% of production traces into LangSmith/Langfuse; run faithfulness checks async. Alert when weekly average drops >5% vs baseline.

**Extend evals to:** tool-call correctness (did the agent pick the right MCP tool?), multimodal inputs (PDF + question), and refusal quality (correct "I don't know" on out-of-scope queries).
""",
    "08_prompt_engineering.md": """## 8.7 Prompt lifecycle in production (2026 supplement)

**Tutor's framing:** Prompts are versioned artifacts — not strings in code.

| Tool | Purpose |
|------|---------|
| **Langfuse / PromptLayer** | Prompt registry, A/B versions, trace which prompt version produced each answer |
| **MLflow Prompt Registry** | Tie prompts to experiments and model deployments |
| **Git + CODEOWNERS** | Simple teams store prompts in `prompts/` with PR review |

**DSPy (mention):** Framework that optimizes prompts programmatically from examples — useful when manual CoT tuning plateaus.

**Multimodal & tool prompts:** When the model receives images or tool schemas, the system prompt must describe available tools explicitly and set vision-specific rules ("describe only what you see in the image").
""",
    "09_vector_databases.md": """## 9.7 Enterprise vector store patterns (2026 supplement)

**Tutor's framing:** At scale, isolation and migration matter as much as index type.

**Hybrid at scale:** OpenSearch and Elasticsearch now offer dense + BM25 hybrid in one cluster — popular when teams already run ELK.

**Multi-tenant isolation:** (1) separate index per tenant, (2) shared index + mandatory `tenant_id` metadata filter on every query, (3) separate collections in Qdrant/Pinecone namespaces. Option 2 is most common — never rely on app-layer filtering alone.

**Embedding dimension migration:** Create new collection with new dims → dual-write → backfill → compare recall → switch alias → delete old. Plan downtime-free migration; never in-place change vector dims.
""",
    "10_semantic_search.md": """## 10.9 Next-generation retrieval (2026 supplement)

**Tutor's framing:** BM25 + bi-encoder dense search is the baseline; these improve hard cases.

| Technique | What it solves |
|-----------|----------------|
| **ColBERT / late interaction** | Token-level matching — better for legal/medical exact phrases |
| **SPLADE (learned sparse)** | Neural sparse vectors — hybrid without separate BM25 index |
| **nDCG@k** | Ranking metric for reranker tuning — tie to Chapter 7 eval pipeline |

```python
# nDCG@k — measure reranker quality (higher = better ranking)
import numpy as np
from sklearn.metrics import ndcg_score

true_relevance = [[3, 2, 1, 0, 0]]   # Graded relevance per retrieved doc
predicted_scores = [[0.9, 0.7, 0.5, 0.3, 0.1]]  # Reranker scores
print(f"nDCG@3: {ndcg_score(true_relevance, predicted_scores, k=3):.3f}")
```
""",
    "11_data_processing.md": """## 11.7 Production ingestion pipeline (2026 supplement)

**Tutor's framing:** RAG quality is won or lost before embedding.

**Layout-aware PDF parsing:** Use Unstructured, Docling, or LlamaParse instead of raw `PyPDFLoader` for tables, multi-column layouts, and scanned docs.

```python
# Example: Unstructured partition (conceptual)
from unstructured.partition.auto import partition
elements = partition(filename="report.pdf")
texts = [el.text for el in elements if el.text.strip()]
```

**PII redaction before embedding:** Run Microsoft Presidio, AWS Comprehend, or regex + NER to redact SSN/email from chunks — especially for HR/legal corpora.

**Incremental ingestion:** Store `content_hash` + `source_updated_at` per document; on change, delete old chunk IDs and re-embed only changed docs (see Chapter 5 §5.9).
""",
    "12_ui_ux_patterns.md": """## 12.4 Production UX requirements (2026 supplement)

**Tutor's framing:** Enterprise and regulated buyers expect accessibility and audit-friendly UX — not just a chat bubble.

**Accessibility (WCAG):** Streamed text must live in an `aria-live="polite"` region; citation links need discernible names; keyboard navigation for suggested actions.

**Human escalation flow:** When confidence is low or user clicks "Talk to human," preserve conversation transcript + retrieved sources for the support agent — don't discard context.

**Complete streaming chat checklist:** loading state → token stream → citation cards per claim → thumbs up/down → "I don't know" empty state → error retry → copy/export transcript.
""",
    "13_containers_microservices.md": """## 13.5 GPU & secrets for AI workloads (2026 supplement)

**Tutor's framing:** GenAI microservices differ from typical APIs — GPU memory and API keys need special handling.

**Kubernetes GPU node pools:** Label nodes `nvidia.com/gpu=true`; request `resources.limits.nvidia.com/gpu: 1` for vLLM pods. Use separate pools for inference vs embedding workers.

**Secrets:** Never bake `OPENAI_API_KEY` into images — use K8s Secrets, AWS Secrets Manager, or External Secrets Operator. Rotate keys without redeploying app code.

**Health checks:** Liveness = process up; readiness = model loaded + vector DB reachable. Embedding workers should expose queue depth metrics.
""",
    "14_infrastructure_as_code.md": """## 14.6 IaC for AI-specific resources (2026 supplement)

**Tutor's framing:** Terraform modules for AI include more than VMs — vector DBs, GPU pools, and prompt artifact storage.

**Provision together:** vector DB (pgvector RDS / Qdrant cluster), object storage for raw docs, GPU autoscaling group for vLLM, API gateway with rate limits.

**Environment promotion:** Dev/staging/prod each get isolated indexes (`docs_dev`, `docs_prod`) — never point staging API at production vector index.

**FinOps tags:** Tag resources with `team`, `project`, `model` for cost allocation — CFOs ask for AI spend breakdowns in 2026.
""",
    "15_rest_web_apis.md": """## 15.7 Advanced API patterns (2026 supplement)

**Tutor's framing:** Production GenAI APIs mirror OpenAI's surface — even when backed by vLLM.

**OpenAI-compatible proxy:** vLLM and TGI expose `/v1/chat/completions` — your gateway can route `gpt-4o` label to self-hosted model transparently.

```python
# Client points at your gateway; gateway routes by model name
client = OpenAI(base_url="https://ai-gateway.corp/v1", api_key="...")
```

**Per-tenant rate limiting:** Use Redis sliding window keyed by `tenant_id` + `model` — prevents one customer from exhausting GPU budget.

**Webhook signatures:** Verify `X-Signature` HMAC on inbound webhooks (Stripe-style) when external systems trigger async AI jobs.
""",
    "16_cicd_pipelines.md": """## 16.6 Eval gates in CI (2026 supplement)

**Tutor's framing:** AI CI fails the build when eval scores regress — not only when unit tests fail.

```yaml
# GitHub Actions — block merge if RAG quality drops
- name: Run DeepEval golden set
  run: |
    deepeval test run tests/golden_rag_tests.py --exit-on-failure
  env:
    OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
```

**Version in pipeline artifacts:** `prompt_v3.yaml`, `embedding_model=text-embedding-3-small`, `index_version=2026-05-01` — deploy all three together.

**Canary deploy:** Route 5% traffic to new prompt/model; compare faithfulness and latency in observability stack before full rollout.
""",
    "17_observability.md": """## 17.9 LLM-native observability (2026 supplement)

**Tutor's framing:** Generic APM misses retrieval faithfulness — use LLM-aware tracing.

```python
# Langfuse — trace RAG pipeline (conceptual)
from langfuse.decorators import observe

@observe()
def rag_query(question: str):
    docs = retriever.invoke(question)  # Logged as span
    answer = llm.invoke(format_prompt(docs, question))
    return answer
```

**LLM-specific metrics to dashboard:** retrieval hit rate, avg similarity score, faithfulness score (sampled), tokens in/out per request, cost USD per tenant, p95 latency by model tier.

**Cost attribution:** Tag every trace with `tenant_id`, `feature`, `model` — finance teams require per-product AI cost reports.
""",
    "18_cloud_platforms.md": """## 18.5 Managed RAG & current SDKs (2026 supplement)

**Tutor's framing:** Cloud vendors bundle retrieval — know when managed RAG beats DIY LangChain.

| Platform | Managed RAG product |
|----------|----------------------|
| **AWS Bedrock** | Knowledge Bases for Amazon Bedrock |
| **GCP Vertex AI** | Vertex AI Search (formerly Enterprise Search) |
| **Azure** | Azure AI Search + Azure OpenAI on your data |

**SDK refresh:** Google recommends `google-genai` over legacy `vertexai.generative_models` for new projects. Always verify model IDs in provider console — e.g. `claude-sonnet-4-20250514`, `gemini-2.5-flash` (IDs change frequently).

**Enterprise IAM:** Use VPC-SC / private endpoints so document embeddings and queries never traverse public internet.
""",
    "19_llm_inferencing.md": """## 19.7 Inference server landscape (2026 supplement)

**Tutor's framing:** vLLM is the default but not the only option.

| Server | Strength |
|--------|----------|
| **vLLM** | Highest throughput, PagedAttention, OpenAI-compatible |
| **TGI (Hugging Face)** | Tight HF model integration, production-ready on AWS/GCP |
| **SGLang** | Strong multi-modal and structured generation throughput |

**Speculative decoding:** Draft model proposes tokens; target model verifies — ~1.5–2× speedup with compatible model pairs.

**Multi-LoRA serving:** vLLM can serve multiple LoRA adapters on one base model — route by `model` name in request header.
""",
    "20_adk_autogen_openai.md": """## 20.5 OpenAI Responses API & agents (2026 supplement)

**Tutor's framing:** The Assistants API (`client.beta.assistants`) is legacy — new projects use the **Responses API** and **Agents SDK**, with MCP for tools.

```python
# Responses API — stateful, tool-enabled (2026 pattern)
from openai import OpenAI

client = OpenAI()
response = client.responses.create(
    model="gpt-4o",
    input="What's the weather in Paris?",
    tools=[{"type": "mcp", "server_label": "weather", "server_url": "https://mcp.example.com/sse"}],
)
print(response.output_text)
```

**When to use what:**

| API | Status | Use |
|-----|--------|-----|
| `chat.completions` | Current | Stateless, full control, RAG you manage |
| `responses` | Current | Agentic loops, built-in tool orchestration |
| `beta.assistants` | Legacy | Existing apps only — migrate to Responses |

**Multi-agent observability:** Log every agent handoff with `trace_id`, input/output summary, and latency — debug multi-agent failures by replaying the trace (Langfuse, LangSmith).
""",
    "21_enterprise_usecases.md": """## 21.5 Enterprise decision framework (2026 supplement)

**Tutor's framing:** Senior engineers translate ambiguity into build/buy/comply decisions.

**Data residency:** EU data → EU region embedding + inference; some sectors require on-prem vector DB. Document decision in architecture review.

**Build vs buy copilot:** Buy (Microsoft Copilot, Glean) when standard workflows; build when proprietary data, custom tools (MCP), or strict eval/governance requirements.

**Adoption metrics:** Track active users, queries per week, thumbs-down rate, escalation to human — technology succeeds only if teams use it.
""",
    "22_responsible_ai.md": """## 22.8 Compliance & red-teaming (2026 supplement)

**Tutor's framing:** Regulated enterprises need checklists, not slide decks.

**EU AI Act / NIST AI RMF (operational):** Document model purpose, data sources, human oversight path, and incident response for harmful outputs. High-risk use cases require conformity assessments.

**Red-team automation:** Run scheduled prompt injection suites (garak, custom adversarial sets) in CI staging — block deploy on critical failures.

**Model cards:** For each deployed model/prompt version, publish: intended use, limitations, eval scores on golden set, last updated date.
""",
    "23_performance_cost.md": """## 23.4 Provider cost levers (2026 supplement)

**Tutor's framing:** Beyond semantic caching — use vendor features designed for cost.

**Prompt caching (OpenAI/Anthropic):** Repeated system prompts and RAG context prefixes cache at ~50–90% discount — structure prompts with static prefix first, variable user query last.

**Batch API:** Non-real-time workloads (nightly summarization, bulk embedding) use batch endpoints at ~50% lower cost with 24h SLA.

**KV-cache aware context:** Keep system prompt + retrieved docs stable across turns — changing prefix invalidates cache and increases cost.
""",
    "24_mlops.md": """## 24.5 LLMOps artifacts & rollback (2026 supplement)

**Tutor's framing:** LLMOps tracks three versioned artifacts together: **model**, **prompt**, **index**.

```python
# MLflow — log full RAG config per experiment
import mlflow
mlflow.log_params({
    "embedding_model": "text-embedding-3-small",
    "chunk_size": 1000,
    "prompt_version": "support_v4",
    "index_version": "2026-05-01",
    "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2",
})
```

**Drift detection:** Weekly job compares retrieval similarity distribution and faithfulness score vs baseline — alert on >10% shift.

**Rollback runbook:** (1) revert prompt registry tag, (2) swap index alias to previous version, (3) pin model version in gateway — test on canary before full rollback.
""",
    "25_security.md": """## 25.4 Extended security surface (2026 supplement)

**Tutor's framing:** OWASP LLM Top 10 (2025) adds supply-chain and agent risks.

**MCP / tool privilege escalation:** Each MCP server gets minimal scopes — a read-only docs server cannot invoke shell tools. Audit tool list exposed to the model.

**RAG-specific:** Malicious content in indexed docs can inject instructions — sanitize at ingest, filter at retrieval, validate at generation (defense in depth).

**Secrets in CI:** Scan notebooks, prompt files, and eval scripts for API keys with gitleaks/trufflehog in pre-commit and CI.
""",
    "26_agile_tdd_devops.md": """## 26.4 Eval-driven delivery (2026 supplement)

**Tutor's framing:** TDD for GenAI means golden datasets before prompt tuning.

**Golden-set workflow:** (1) collect 50–200 real user questions, (2) label ideal answers + source docs, (3) commit `eval/golden.jsonl` to git, (4) CI runs RAGAS/DeepEval on every PR touching prompts or retrieval.

**Story acceptance criteria template:**
```
Given the golden eval set,
When I deploy prompt version X,
Then faithfulness >= 0.85 AND answer_relevancy >= 0.80 AND no regression on safety cases.
```

**Incident response for model regressions:** Roll back prompt/index (see Ch 24), post-mortem with trace IDs, add failing case to golden set to prevent recurrence.
""",
}


def fix_prerequisites(content: str, new_prereq: str) -> str:
    return re.sub(r"\*\*Prerequisites:\*\*[^\n]+\n?", new_prereq + "\n\n", content, count=1)


def insert_gap_section(content: str, gap: str, fname: str) -> str:
    if MARKER in content:
        return content
    wrapped = f"\n{MARKER}\n\n{gap.strip()}\n"
    # Insert before **Next:** or end of file
    if "**Next:**" in content:
        return content.replace("**Next:**", wrapped + "\n**Next:**", 1)
    if "## Interview Questions" in content:
        return content.replace("## Interview Questions", wrapped + "\n## Interview Questions", 1)
    return content.rstrip() + wrapped + "\n"


def main() -> None:
    for fname, prereq in PREREQ_FIXES.items():
        path = REPO / fname
        if path.exists():
            content = fix_prerequisites(path.read_text(encoding="utf-8"), prereq)
            path.write_text(content, encoding="utf-8")
            print(f"  prereq fixed: {fname}")

    for fname, gap in GAP_SECTIONS.items():
        path = REPO / fname
        if not path.exists():
            continue
        content = path.read_text(encoding="utf-8")
        updated = insert_gap_section(content, gap, fname)
        if updated != content:
            path.write_text(updated, encoding="utf-8")
            print(f"  gap added: {fname}")


if __name__ == "__main__":
    main()
