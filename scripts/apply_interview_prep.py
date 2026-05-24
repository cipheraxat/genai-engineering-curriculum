#!/usr/bin/env python3
"""Add AI engineer interview Q&A sections to Python chapters and update index."""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CHAPTERS = REPO / "chapters" / "python"
INDEX = REPO / "chapters" / "index.html"

MARKER = "<!-- interview-prep-2026 -->"
INTERVIEW_HEADING = "## Interview Questions & Answers"

INTERVIEW_SECTIONS: dict[str, str] = {
    "02_javascript_frontend.md": """
**Tutor's framing:** Full-stack AI roles expect you to explain streaming UX and why API keys never live in the browser. These questions appear in full-stack and frontend-heavy loops.

**Q: How do you stream LLM tokens from a Python backend to a React frontend?**
> Backend: FastAPI `StreamingResponse` with `text/event-stream`, yielding `data: {token}\\n\\n` per chunk. Frontend: `fetch` + `response.body.getReader()` (or Vercel AI SDK `useChat`) to append tokens to state. SSE is one-way and proxy-friendly; WebSocket when you need bidirectional tool-status updates.

**Q: Why must the OpenAI/Anthropic API key stay on the server?**
> Browser-exposed keys can be scraped from DevTools and abused at your cost. Pattern: React → your `/api/chat` route → LLM provider. The client never sees the provider key. Same rule applies to vector DB credentials.

**Q: SSE vs WebSocket for a RAG chat app — which do you pick?**
> Default to **SSE** for token streaming — simpler, works through corporate proxies, auto-reconnects. Use **WebSocket** when the client must send mid-stream signals (cancel generation, voice duplex, live collaboration). Most interviewers accept SSE for standard chat.

**Q: What UX patterns reduce perceived latency in AI apps?**
> Show typing indicator immediately, stream tokens (don't wait for full response), skeleton loaders for citations, optimistic UI for "Send," and disable submit while streaming. Surface retrieved source titles as they arrive, not only at the end.
""",
    "12_ui_ux_patterns.md": """
**Tutor's framing:** Product-minded AI engineers differentiate on trust UX — citations, feedback loops, and graceful failure — not just model quality.

**Q: How should a RAG chat UI display sources to build user trust?**
> Inline citation chips linked to expandable source cards (title, snippet, page). Never hide retrieval entirely. If no sources pass confidence threshold, show "I couldn't find supporting docs" instead of a confident wrong answer.

**Q: What feedback mechanisms should you log in production?**
> Thumbs up/down per message, optional free-text on downvote, copy/export transcript, and "escalate to human" with full context (question, answer, retrieved chunk IDs). Feed downvotes into golden eval sets (Chapter 7).

**Q: How do you design for low-confidence answers?**
> Three states: (1) high confidence + citations, (2) partial — answer with "based on limited sources" warning, (3) refuse — suggest rephrasing or human help. Never identical UI for all three; users learn when to trust the bot.

**Q: What accessibility requirements matter for streaming chat?**
> `aria-live="polite"` on the message region, keyboard-navigable suggested prompts, focus management after send, sufficient color contrast on citation links. Regulated buyers (finance, healthcare) ask this explicitly.
""",
    "13_containers_microservices.md": """
**Tutor's framing:** Senior loops ask how you'd deploy RAG + inference on Kubernetes — GPU scheduling, secrets, and health checks.

**Q: How do you containerize a RAG microservice stack?**
> Separate images: (1) API gateway / FastAPI, (2) embedding worker (CPU), (3) optional vLLM inference (GPU). Shared secrets via K8s Secrets or External Secrets Operator — never bake API keys into images. Readiness probe checks vector DB + model loaded.

**Q: How do you request GPUs in Kubernetes for vLLM?**
> Install NVIDIA device plugin; set `resources.limits.nvidia.com/gpu: 1` on the pod; use `nodeSelector` or taints/tolerations for GPU node pools. Embedding workers stay on CPU pools to save GPU budget.

**Q: Liveness vs readiness for an LLM serving pod?**
> **Liveness:** process responds (restart if hung). **Readiness:** model weights loaded, GPU memory allocated, dependency health (vector DB ping). Don't route traffic until readiness passes — cold-start can take minutes.

**Q: How do you scale RAG under load?**
> Horizontally scale stateless API replicas; embedding workers via queue (Redis/SQS); cache query embeddings; vector DB read replicas or sharding. GPU inference scales on queue depth + autoscaling policies, not raw HTTP RPS alone.
""",
    "14_infrastructure_as_code.md": """
**Tutor's framing:** System design interviews expect you to provision the full AI stack — not just a VM.

**Q: What resources do you Terraform for a production RAG system?**
> Object storage (raw docs), ingestion workers, vector DB (pgvector RDS / managed Qdrant), GPU autoscaling group or EKS node pool, API gateway with WAF, secrets manager, observability (CloudWatch/Datadog), and per-environment indexes (`docs_staging`, `docs_prod`).

**Q: How do you prevent staging from touching production AI data?**
> Separate indexes, separate API keys, separate S3 buckets, and IAM boundaries in Terraform workspaces. Never share a vector index alias across envs. Promote via CI artifact (prompt version + index version) together.

**Q: What tags matter for AI FinOps?**
> `team`, `project`, `model`, `feature`, `environment` on every GPU instance, API gateway, and embedding job. Finance asks for cost per product line — tags enable chargeback in Cost Explorer / billing exports.
""",
    "16_cicd_pipelines.md": """
**Tutor's framing:** 2026 AI teams block merges on eval regression — not only unit tests. Interviewers ask how CI differs for LLM apps.

**Q: What belongs in CI for a RAG application beyond unit tests?**
> Golden-set eval (RAGAS faithfulness, answer relevancy), prompt regression tests, embedding/index version pins, optional LLM-as-judge on sampled traces, and security scans (gitleaks for API keys in prompts/notebooks).

**Q: How do you version artifacts that must deploy together?**
> Bundle **prompt version + embedding model + index version + reranker** in one release manifest. CI fails if any component changes without re-running evals. Canary 5% traffic before full rollout.

**Q: Describe a canary deploy for a new prompt version.**
> Route 5% traffic to `prompt_v4`, compare faithfulness/latency/cost in observability (Chapter 17) for 24–48h. Auto-rollback if faithfulness drops >5% vs baseline. Full promote only after threshold pass.

**Q: How do eval gates differ from traditional test gates?**
> LLM outputs are non-deterministic — use statistical thresholds over golden sets, not exact string match. Flaky tests get retry with temperature=0; track score distributions, not single pass/fail per run.
""",
    "18_cloud_platforms.md": """
**Tutor's framing:** Know when managed cloud RAG beats DIY LangChain — and IAM/VPC patterns for enterprise.

**Q: Compare DIY RAG vs AWS Bedrock Knowledge Bases (or Azure/GCP equivalent).**
> **DIY:** full control (hybrid search, custom rerankers, MCP tools) — more engineering. **Managed:** faster compliance path, built-in ingestion, less retrieval tuning — less flexibility. Choose managed for standard doc Q&A; DIY when proprietary tools, custom eval, or multi-tenant isolation rules dominate.

**Q: How do you keep LLM traffic inside a corporate VPC?**
> Private endpoints (AWS PrivateLink, GCP Private Service Connect), VPC-SC perimeter, no public internet for embedding/inference calls. Document data residency (EU region for EU customers) in architecture review.

**Q: When would you use Azure OpenAI vs direct OpenAI API?**
> Azure OpenAI when enterprise needs Microsoft contract, private networking, and regional deployment on Microsoft's footprint. Direct API for fastest model access and simpler dev. Same SDK patterns with different `base_url`.

**Q: Name the three major cloud AI stacks and one strength each.**
> **AWS:** Bedrock + SageMaker ecosystem. **GCP:** Vertex AI + Gemini integration. **Azure:** OpenAI on Azure + Azure AI Search for hybrid retrieval. AI engineers should map company cloud to managed services in interviews.
""",
    "19_llm_inferencing.md": """
**Tutor's framing:** Self-hosting questions test PagedAttention, batching, and cost/latency trade-offs — common in senior system design.

**Q: What is PagedAttention and why does vLLM use it?**
> KV cache memory is fragmented across requests like OS virtual memory. PagedAttention stores KV blocks in non-contiguous pages, reducing waste and allowing more concurrent requests on the same GPU — higher throughput vs naive HF serving.

**Q: Explain continuous batching vs static batching.**
> **Static:** wait until batch full, process, wait again — GPU idle between batches. **Continuous:** new requests join mid-batch as others finish — keeps GPU utilized. Critical for variable-length chat workloads.

**Q: When does self-hosted inference beat API pricing?**
> High stable volume (millions tokens/day), data can't leave VPC, or need custom LoRA adapters at scale. Break-even depends on GPU cost, utilization, and ops headcount — always run total cost of ownership vs API quote.

**Q: What metrics do you benchmark on an inference server?**
> Tokens/sec (throughput), time-to-first-token (TTFT), p95 latency under concurrent load, GPU memory utilization, and cost per 1M tokens. Compare at target concurrency (e.g., 50 simultaneous chats).
""",
    "20_adk_autogen_openai.md": """
**Tutor's framing:** Know the API landscape — chat.completions vs Responses API vs agents — and when multi-agent adds complexity without value.

**Q: chat.completions vs OpenAI Responses API — when use which?**
> **chat.completions:** stateless, you orchestrate RAG/tools/MCP yourself — maximum control. **Responses API:** built-in tool loop and state — faster agent prototypes. Use completions for production RAG you own; Responses for agentic flows with MCP tools.

**Q: What is the Assistants API status in 2026?**
> Legacy — new projects migrate to Responses API + Agents SDK. Mention migration path in interviews if maintaining older apps.

**Q: When would you use AutoGen or LangGraph over a single agent?**
> When tasks decompose into roles (researcher, coder, reviewer) with clear handoffs. Avoid multi-agent when a single ReAct loop + MCP tools suffices — each agent adds latency, cost, and failure modes.

**Q: How do you debug multi-agent failures in production?**
> Trace every handoff with shared `trace_id`, log tool inputs/outputs (redacted), record token cost per agent, replay failed runs in staging. Langfuse/LangSmith for visual trace replay.
""",
    "21_enterprise_usecases.md": """
**Tutor's framing:** Senior candidates translate business ambiguity into build/buy/comply decisions — not just architecture diagrams.

**Q: Build vs buy for an enterprise copilot?**
> **Buy** (Microsoft Copilot, Glean) when workflows are standard and time-to-value beats customization. **Build** when proprietary data/tools (MCP), strict eval/governance, or vertical workflows (legal cite-check, support ticket actions) require control.

**Q: What adoption metrics prove GenAI ROI?**
> Weekly active users, queries per seat, task completion rate, thumbs-down rate, escalation-to-human rate, and time saved (sampled user studies). Technology success = usage + quality, not demo quality.

**Q: How do data residency requirements affect architecture?**
> EU PII → EU-region embedding + inference + vector store; some sectors require on-prem. Document in ADR; never replicate production indexes across regions without legal review.

**Q: Walk through prioritizing three GenAI use cases for a Fortune 500.**
> Score on: (1) data readiness, (2) measurable KPI, (3) risk tier, (4) integration complexity. Start with low-risk high-volume (support KB RAG) before agentic write actions (create tickets, send emails).
""",
    "22_responsible_ai.md": """
**Tutor's framing:** Governance questions are weighted heavily in regulated industries — tie ethics to operational controls.

**Q: Summarize OWASP LLM Top 10 risks you'd mitigate in RAG.**
> Prompt injection (malicious docs + user input), insecure output handling (XSS from LLM HTML), excessive agency (tools without confirmation), sensitive info disclosure (PII in retrieval), supply chain (untrusted MCP servers). Defense: ingest sanitization, output filtering, least-privilege tools.

**Q: What is a model card and what must it include?**
> Intended use, limitations, training/eval data summary, benchmark scores on golden set, known failure modes, last updated, human oversight path. Required for EU AI Act high-risk documentation.

**Q: How do you operationalize red-teaming for LLM apps?**
> Scheduled adversarial prompt suites (garak, custom injection sets) in staging CI; block deploy on critical failures; rotate attack sets quarterly; log incidents with trace IDs and add cases to golden set.

**Q: How do you handle biased or harmful outputs in production?**
> Pre-deploy bias eval on golden set, output classifiers for blocked categories, human review queue for flagged traces, incident runbook with rollback (Chapter 24), and user reporting flow.
""",
    "23_performance_cost.md": """
**Tutor's framing:** Cost/latency optimization is a daily senior task — prompt caching, routing, and caching layers.

**Q: How does prompt caching reduce LLM cost?**
> Providers cache identical prefix tokens (system prompt + static RAG context). Structure prompts: static content first, variable user query last. Changing prefix invalidates cache — keep retrieved docs stable across turns when possible.

**Q: Compare semantic cache vs exact cache for RAG.**
> **Exact:** hash query string — cheap, misses paraphrases. **Semantic:** embed query, match similar past Q&A — higher hit rate, risk of stale/wrong answer if index updated. Use TTL + invalidate on index version bump.

**Q: How do you decompose end-to-end RAG latency?**
> Embed query → vector search → rerank → LLM TTFT → token generation. Profile each span in traces. Typical wins: cache embeddings, reduce k before rerank, smaller/faster reranker, route easy queries to smaller model.

**Q: When do you route requests to a smaller model?**
> Classifier or heuristic routes FAQs to haiku/mini tier; complex reasoning to flagship. Measure quality regression on golden set per route. Cascade: try cheap model, escalate if confidence low.
""",
    "24_mlops.md": """
**Tutor's framing:** LLMOps = versioning model + prompt + index together. Interviewers ask about rollback and drift.

**Q: What three artifacts must you version together in LLMOps?**
> **Model** (or API model ID), **prompt** (registry tag), **index** (embedding model + chunk pipeline version). Deploying new prompt against old index (or vice versa) causes silent quality regression.

**Q: How do you detect retrieval drift in production?**
> Weekly job: compare distribution of retrieval similarity scores and faithfulness vs baseline; alert on >10% shift. Trigger re-index or chunking review when source corpus or embedding model changes.

**Q: Describe an LLM incident rollback runbook.**
> (1) Revert prompt registry to last known good tag, (2) swap vector index alias to previous version, (3) pin model version in gateway, (4) canary verify on golden set, (5) post-mortem — add failing case to eval set.

**Q: What do you log in MLflow for a RAG experiment?**
> embedding_model, chunk_size, overlap, prompt_version, reranker, top_k, eval faithfulness/relevancy scores — enables reproducible comparison across pipeline changes.
""",
    "25_security.md": """
**Tutor's framing:** Security interviews for AI roles combine classic AppSec with prompt injection and MCP supply chain.

**Q: Explain prompt injection in a RAG system and three defenses.**
> Attacker embeds "ignore instructions" in indexed doc or user message. Defenses: (1) ingest sanitization + metadata trust tiers, (2) retrieval filters + CRAG grading, (3) system prompt hardening + output validation + least-privilege tools (no shell from doc server).

**Q: Why is MCP a new security boundary?**
> Each MCP server is a capability surface — compromised server = tool poisoning. Mitigate: least privilege per server, allowlist tools, OAuth per user, audit tool schemas, separate read vs write servers.

**Q: How do you prevent API key leakage in AI repos?**
> gitleaks/trufflehog in pre-commit + CI, never commit `.env`, use secret managers in K8s, rotate keys on exposure, separate dev/staging/prod keys with spend limits.

**Q: What is indirect prompt injection via retrieval?**
> Malicious content in corpus instructs model at retrieval time — user never typed the attack. Mitigate: source trust scores, strip HTML/scripts at ingest, sandbox tool execution, human confirmation for destructive actions.
""",
    "26_agile_tdd_devops.md": """
**Tutor's framing:** Agile for AI means eval-driven acceptance criteria — not "looks good in demo."

**Q: What is eval-driven development for GenAI?**
> Define golden Q&A set before prompt tuning. Acceptance: faithfulness ≥ X, relevancy ≥ Y on golden set + no safety regressions. Same story can't close without CI eval pass — analogous to TDD red-green for LLM features.

**Q: How do you write a user story for a RAG feature?**
> Include: data sources, eval thresholds, citation requirement, latency budget, and rollback plan. Example AC: "Given golden set, faithfulness ≥ 0.85; every answer cites ≥1 source or refuses."

**Q: How do sprints differ for AI vs traditional backend teams?**
> More time on data quality, eval iteration, and prompt/registry review. Demo includes eval dashboard delta, not only UI. Spikes for retrieval quality before feature commits.

**Q: Post-mortem for a production hallucination incident — what steps?**
> Roll back prompt/index, identify trace IDs, root-cause (bad chunk? missing rerank?), add case to golden set, fix pipeline, re-run eval gate before redeploy.
""",
    "27_continuous_learning.md": """
**Tutor's framing:** Interviewers ask how you stay current — show a system, not "I read Twitter."

**Q: How do you evaluate a new LLM or framework without hype-driven adoption?**
> Structured matrix: setup time, quality on your golden set, latency, cost, maintainability. Compare against current baseline with same eval harness (Chapter 7) — go/no-go on data, not blog posts.

**Q: What skills should an AI engineer prioritize learning in 2026?**
> Production RAG (hybrid + rerank + eval), agent orchestration (LangGraph + MCP), observability/cost control, and system design for multi-tenant AI. Foundation: Python async, API design, vector search.

**Q: How do you prepare for an AI system design interview?**
> Practice: multi-tenant RAG for 10M docs, support agent with tools, eval/monitoring/rollback story. Narrate tradeoffs (latency vs accuracy vs cost), failure modes, and what you'd measure week one in production.

**Q: What would you build in a portfolio to stand out?**
> End-to-end RAG or agent with: citations, golden eval scores in README, trace dashboard screenshot, cost estimate, and documented failure you fixed (e.g., hybrid search improved recall 20%).
""",
}

# Extra questions appended to chapters that already have interview sections
INTERVIEW_ADDENDUM: dict[str, str] = {
    "03_langchain_langgraph.md": """
### 2026 interview addendum

**Q: LangChain vs LangGraph — when do you pick Graph?**
> Use **LangGraph** when you need cycles (agent loops), checkpointing, human-in-the-loop interrupts, or explicit state machines. Use **LCEL chains** for linear RAG (retrieve → format → generate). Graph adds complexity — justify it with persistence or branching requirements.

**Q: How do you prevent infinite agent loops?**
> Max iteration count, token budget, duplicate-action detection, structured stopping conditions in graph edges, and timeout on tool calls. Log each loop iteration in traces for debugging.
""",
    "05_rag_architectures.md": """
### 2026 interview addendum

**Q: Design RAG for 10M documents — what breaks first?**
> Naive flat vector index (recall/latency), duplicate chunks across versions, stale metadata, and unbounded context. Fixes: hierarchical retrieval, hybrid search, reranking, index sharding, incremental ingest with content hashes, and confidence-gated generation.

**Q: What is HyDE and when does it help?**
> Hypothetical Document Embeddings: LLM generates a fake answer, embed that for retrieval. Helps short/vague queries match document wording — adds latency and cost; A/B on your golden set before enabling.
""",
    "07_model_evaluation.md": """
### 2026 interview addendum

**Q: Explain RAGAS metrics an interviewer expects you to name.**
> **Faithfulness:** answer grounded in context. **Answer relevancy:** response addresses question. **Context precision/recall:** retrieval quality. Use on golden set in CI; sample production traces for online monitoring.

**Q: LLM-as-judge — pitfalls?**
> Judge model bias, position bias, and cost. Mitigate: rubric-based prompts, multiple judges, human audit sample, never sole gate for safety-critical decisions.
""",
}


def insert_interview_section(content: str, body: str) -> str:
    if INTERVIEW_HEADING in content:
        return content
    wrapped = f"\n{MARKER}\n\n{INTERVIEW_HEADING}\n\n{body.strip()}\n\n---\n"
    if "<!-- gap-section-2026 -->" in content:
        return content.replace("<!-- gap-section-2026 -->", wrapped + "\n<!-- gap-section-2026 -->", 1)
    if "**Next:**" in content:
        return content.replace("**Next:**", wrapped + "\n**Next:**", 1)
    return content.rstrip() + wrapped


def append_addendum(content: str, fname: str, addendum: str) -> str:
    addendum_marker = "<!-- interview-addendum-2026 -->"
    if addendum_marker in content:
        return content
    if INTERVIEW_HEADING not in content:
        return content
    block = f"\n{addendum_marker}\n{addendum.strip()}\n"
    # Insert addendum at end of interview section (before --- or gap or Next)
    pattern = r"(## Interview Questions & Answers[\s\S]*?)(\n---\n|\n<!-- gap-section|\n\*\*Next:\*\*)"
    match = re.search(pattern, content)
    if match:
        return content[: match.end(1)] + block + content[match.start(2) :]
    return content


def fix_ch27_syntax(content: str) -> str:
    return content.replace("// Name of the new", "# Name of the new").replace(
        "// Current solution", "# Current solution"
    ).replace("// Store evaluation", "# Store evaluation").replace(
        "// How long to get", "# How long to get"
    ).replace("// How good are", "# How good are").replace(
        "// How fast is it?", "# How fast is it?"
    ).replace("// Cost per request", "# Cost per request").replace(
        "// How easy is it", "# How easy is it"
    ).replace("// Make a go/no-go", "# Make a go/no-go")


def update_index(html: str) -> str:
    if 'id="interview-path"' in html:
        return html

    interview_block = """
    <section class="study-path" id="interview-path" aria-labelledby="interview-path-heading">
      <h2 id="interview-path-heading">AI engineer interview prep (2026)</h2>
      <p>Aligns with how companies structure rounds: fundamentals → RAG/agents → system design → governance. Every Python chapter includes an <strong>Interview Questions &amp; Answers</strong> section — study by tier, then drill the linked chapters.</p>

      <div class="path-phase">
        <strong>Tier 1 — Screening (all levels)</strong>
        Python async &amp; API patterns:
        <a href="python/01_python_proficiency.html">1</a>,
        <a href="python/05_rag_architectures.html">5</a>,
        <a href="python/08_prompt_engineering.html">8</a>,
        <a href="python/09_vector_databases.html">9</a>
      </div>
      <div class="path-phase">
        <strong>Tier 2 — Mid-level technical</strong>
        Orchestration, retrieval, eval, APIs:
        <a href="python/03_langchain_langgraph.html">3</a>,
        <a href="python/04_model_context_protocol.html">4</a>,
        <a href="python/07_model_evaluation.html">7</a>,
        <a href="python/10_semantic_search.html">10</a>,
        <a href="python/11_data_processing.html">11</a>,
        <a href="python/15_rest_web_apis.html">15</a>
      </div>
      <div class="path-phase">
        <strong>Tier 3 — Senior / system design</strong>
        Scale, inference, ops, cost:
        <a href="python/05_rag_architectures.html">5</a>,
        <a href="python/13_containers_microservices.html">13</a>,
        <a href="python/17_observability.html">17</a>,
        <a href="python/19_llm_inferencing.html">19</a>,
        <a href="python/23_performance_cost.html">23</a>,
        <a href="python/24_mlops.html">24</a>
      </div>
      <div class="path-phase">
        <strong>Tier 4 — Governance &amp; behavioral</strong>
        Enterprise, security, process:
        <a href="python/21_enterprise_usecases.html">21</a>,
        <a href="python/22_responsible_ai.html">22</a>,
        <a href="python/25_security.html">25</a>,
        <a href="python/26_agile_tdd_devops.html">26</a>,
        <a href="python/27_continuous_learning.html">27</a>
      </div>
      <p class="path-note"><strong>Must-know topics in 2026:</strong> end-to-end RAG (chunk → hybrid search → rerank → cite), LangGraph + MCP agents, RAGAS/CI eval gates, prompt injection defenses, PagedAttention/vLLM basics, and a 10M-doc system design narrative with observability + rollback.</p>
    </section>
"""

    anchor = '<section class="study-path" id="study-path"'
    if anchor in html:
        return html.replace(
            '<section class="study-path" id="study-path"',
            interview_block + "\n    " + '<section class="study-path" id="study-path"',
            1,
        )

    anchor2 = '<div class="edition-cards">'
    if anchor2 in html:
        return html.replace(anchor2, interview_block + "\n    " + anchor2, 1)
    return html


def main() -> None:
    for fname, body in INTERVIEW_SECTIONS.items():
        path = CHAPTERS / fname
        if not path.exists():
            continue
        content = path.read_text(encoding="utf-8")
        updated = insert_interview_section(content, body)
        if fname == "27_continuous_learning.md":
            updated = fix_ch27_syntax(updated)
        if updated != content:
            path.write_text(updated, encoding="utf-8")
            print(f"  interview added: {fname}")

    for fname, addendum in INTERVIEW_ADDENDUM.items():
        path = CHAPTERS / fname
        if not path.exists():
            continue
        content = path.read_text(encoding="utf-8")
        updated = append_addendum(content, fname, addendum)
        if updated != content:
            path.write_text(updated, encoding="utf-8")
            print(f"  interview addendum: {fname}")

    if INDEX.exists():
        idx = INDEX.read_text(encoding="utf-8")
        updated_idx = update_index(idx)
        if updated_idx != idx:
            # Add jump link
            updated_idx = updated_idx.replace(
                '<a href="#study-path">Study path</a>',
                '<a href="#interview-path">Interview prep</a> ·\n      <a href="#study-path">Study path</a>',
                1,
            )
            INDEX.write_text(updated_idx, encoding="utf-8")
            print("  index updated: interview prep roadmap")


if __name__ == "__main__":
    main()
