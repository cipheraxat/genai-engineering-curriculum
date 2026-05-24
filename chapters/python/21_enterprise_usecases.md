# Chapter 21: Enterprise GenAI Use Cases

> **Your tutor's note:** Enterprise AI is not a chatbot demo — it's gateways, governance, POC methodology, and translating vague requirements into shippable systems.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §21.1 | Common Enterprise Patterns | Common patterns: internal copilots, customer support bots, document Q&A, and code assistants. |
| §21.2 | Enterprise Architecture Pattern | Reference architecture: gateway → orchestration → retrieval → LLM → guardrails → observability. |
| §21.3 | AI Gateway Implementation | AI Gateway: route models, enforce budgets, cache responses, and centralize API keys. |
| §21.4 | Problem Solving with Ambiguous Requirements | Problem-solving with ambiguous requirements — the skill that separates senior AI engineers from coders. |

**Prerequisites:** Chapters 5, 15, and 25 (RAG, APIs, security). Read Chapter 22 (Responsible AI) after this chapter for governance depth.





**In production today:** Fortune 500 deployments use AI gateways for rate limiting and model routing, RAG over SharePoint/Salesforce, and strict eval gates before any pilot goes live. Ambiguity is the norm — structure it.

**Checkpoint:** Sketch an enterprise AI architecture with gateway, RAG, eval layer, and observability — label each component.

---

## 21.1 Common Enterprise Patterns

**Tutor's framing:** Common patterns: internal copilots, customer support bots, document Q&A, and code assistants.

| Use Case | Description | Key Tech |
|---|---|---|
| **Knowledge Base Q&A** | Answer employee questions from internal docs | RAG + Vector DB |
| **Document Processing** | Extract data from invoices, contracts, reports | Vision LLM + Structured Output |
| **Code Assistant** | Help developers write/review/debug code | Fine-tuned Code LLM |
| **Customer Support** | Auto-resolve tier-1 tickets | Agent + RAG + CRM integration |
| **Content Generation** | Marketing copy, emails, reports | LLM + Brand guidelines prompt |
| **Data Analysis** | Natural language queries on business data | Text-to-SQL + Visualization |
| **Workflow Automation** | Multi-step business processes | Multi-agent + Tool use |

---

## 21.2 Enterprise Architecture Pattern

**Tutor's framing:** Reference architecture: gateway → orchestration → retrieval → LLM → guardrails → observability.

```
┌─────────────────────────────────────────────────────────┐
│                    AI Gateway Layer                       │
│  (Rate limiting, auth, logging, cost tracking, routing)  │
├────────────┬────────────┬────────────┬──────────────────┤
│ OpenAI API │ Azure AI   │ Self-hosted│  Fallback Chain  │
│ (GPT-4o)   │ (GPT-4o)   │ (Llama)   │  Primary→Backup  │
├────────────┴────────────┴────────────┴──────────────────┤
│                    Application Layer                      │
│  ┌──────────┐  ┌───────────┐  ┌──────────────────────┐  │
│  │ RAG Svc  │  │ Agent Svc │  │ Document Processing  │  │
│  └──────────┘  └───────────┘  └──────────────────────┘  │
├─────────────────────────────────────────────────────────┤
│                    Data Layer                             │
│  ┌──────────┐  ┌───────────┐  ┌───────────┐            │
│  │Vector DB │  │ Cache(Redis)│ │PostgreSQL │            │
│  └──────────┘  └───────────┘  └───────────┘            │
└─────────────────────────────────────────────────────────┘
```

---

## 21.3 AI Gateway Implementation

**Tutor's framing:** AI Gateway: route models, enforce budgets, cache responses, and centralize API keys.

```python
from fastapi import FastAPI, HTTPException
from datetime import datetime
import redis, json

app = FastAPI()
# Redis: in-memory key-value store used for rate limiting, caching, and counters
cache = redis.Redis()

class AIGateway:
    """Centralized LLM access with cost control, caching, and automatic fallback."""

    def __init__(self):
        # Multiple LLM providers — try primary first, fall back to backup on failure
        self.providers = {
            "primary": OpenAI(),        # Primary: OpenAI's GPT-4o
            "fallback": AzureOpenAI(...) # Backup: Azure-hosted GPT-4o (in case OpenAI is down)
        }
        self.monthly_budget = 10_000  # USD — hard cap on monthly LLM spending

    async def generate(self, messages, model="gpt-4o", user_id=None):
        # ── Step 1: Rate Limiting ────────────────────────────────────────────
        # Prevent any single user from overwhelming the system
        if not self._check_rate_limit(user_id):
            raise HTTPException(429, "Rate limit exceeded")
            # HTTP 429 = Too Many Requests — standard rate limit response

        # ── Step 2: Cache Check ──────────────────────────────────────────────
        # If someone already asked the exact same question, return cached answer
        # Saves money and reduces latency to < 1ms (vs 2-3s for an LLM call)
        cache_key = self._hash_request(messages, model)
        cached = cache.get(cache_key)
        if cached:
            return json.loads(cached)   # Deserialize cached JSON → Python dict

        # ── Step 3: Budget Check ─────────────────────────────────────────────
        # If we've exceeded the monthly budget, reject all new requests
        if self._get_monthly_spend() > self.monthly_budget:
            raise HTTPException(402, "Monthly budget exceeded")
            # HTTP 402 = Payment Required

        # ── Step 4: Try providers in order (primary → fallback) ──────────────
        for provider_name in ["primary", "fallback"]:
            try:
                response = self.providers[provider_name].chat.completions.create(
                    model=model, messages=messages
                )
                # ── Step 5: Log usage for cost tracking ──────────────────────
                self._log_usage(user_id, model, response.usage)

                # ── Step 6: Cache the response ───────────────────────────────
                # setex: SET with EXpiry — auto-deletes after TTL
                # 3600 seconds = 1 hour cache (same question within 1 hour = cache hit)
                cache.setex(cache_key, 3600, json.dumps(response.model_dump()))
                return response
            except Exception as e:
                # If primary fails (network error, rate limit, outage), try fallback
                # Only raise the exception if we're already on the last provider
                if provider_name == "fallback":
                    raise  # Both providers failed — nothing left to try

    def _check_rate_limit(self, user_id):
        """Sliding window rate limit: max N requests per minute per user."""
        # Key format: "ratelimit:user123:42" (user + current minute)
        key = f"ratelimit:{user_id}:{datetime.now().minute}"
        # incr: atomically increment the counter — returns the new value
        # If the key doesn't exist, Redis creates it with value 0, then increments to 1
        count = cache.incr(key)
        # expire: set a TTL so the key auto-deletes after 60 seconds (next minute)
        cache.expire(key, 60)
        return count <= 20  # Allow max 20 requests per minute per user

```

---

## 21.4 Problem Solving with Ambiguous Requirements

**Tutor's framing:** Problem-solving with ambiguous requirements — the skill that separates senior AI engineers from coders.

Enterprise GenAI projects often start with vague asks. Here's a structured approach:

### Step 1: Clarify → POC → Iterate

```
Vague request: "We want AI to help our sales team"
                        ↓
Discovery questions:
  • What do salespeople spend the most time on?
  • What data/systems do they use?
  • What does "help" look like — faster? more accurate? less manual?
                        ↓
Concrete scope: "Auto-generate personalized follow-up emails
                 using CRM data and past conversation context"
                        ↓
POC (2 weeks):
  • Hardcoded prompt + CRM API → generate 100 sample emails
  • Sales team rates quality (1-5 scale)
  • Measure: time saved per email, acceptance rate
                        ↓
Pilot (4 weeks):
  • RAG over CRM notes + product catalog
  • A/B test: AI-generated vs. manual emails
  • Track: response rate, deal conversion
```

### Step 2: POC/Pilot Code Pattern

```python
class GenAIPOC:
    """Minimal viable GenAI solution for rapid validation.
    The goal is NOT perfect code — it's fast feedback from stakeholders.
    """

    def __init__(self, use_case: str):
        self.use_case = use_case
        self.results = []  # Store results from each test case

    async def run_experiment(self, test_cases: list[dict]) -> dict:
        """Run POC against test cases, collect metrics for stakeholders."""
        for case in test_cases:
            start = time.time()
            result = await self.generate(case["input"])  # Run the GenAI system
            elapsed = time.time() - start  # Measure latency

            # Record everything needed for evaluation
            self.results.append({
                "input": case["input"],  # What was asked
                "output": result,  # What the AI produced
                "expected": case.get("expected"),  # Ground truth (if available)
                "latency": elapsed,  # How long it took
                "tokens": result.usage.total_tokens,  # Token consumption
                "cost": self._calculate_cost(result.usage)  # Estimated dollar cost
            })

        # Return aggregate metrics for the POC report
        return {
            "total_cases": len(test_cases),
            "avg_latency": sum(r["latency"] for r in self.results) / len(self.results),
            "total_cost": sum(r["cost"] for r in self.results),
            # Extrapolate: "if this runs 1000x/day for a month, it costs $X"
            "projected_monthly_cost": self._project_monthly(test_cases)
        }

    def generate_report(self) -> str:
        """Generate a stakeholder-friendly POC report.
        Executives care about: Does it work? How fast? How much will it cost?
        """
        return f"""
        ## POC Results: {self.use_case}
        - Test cases: {len(self.results)}
        - Avg latency: {self.results_summary['avg_latency']:.1f}s
        - Est. monthly cost: ${self.results_summary['projected_monthly_cost']:.0f}
        - Recommendation: {'PROCEED' if self.meets_threshold() else 'ITERATE'}
        """

```

---



<!-- interview-prep-2026 -->

## Interview Questions & Answers

**Tutor's framing:** Senior candidates translate business ambiguity into build/buy/comply decisions — not just architecture diagrams.

**Q: Build vs buy for an enterprise copilot?**
> **Buy** (Microsoft Copilot, Glean) when workflows are standard and time-to-value beats customization. **Build** when proprietary data/tools (MCP), strict eval/governance, or vertical workflows (legal cite-check, support ticket actions) require control.

**Q: What adoption metrics prove GenAI ROI?**
> Weekly active users, queries per seat, task completion rate, thumbs-down rate, escalation-to-human rate, and time saved (sampled user studies). Technology success = usage + quality, not demo quality.

**Q: How do data residency requirements affect architecture?**
> EU PII → EU-region embedding + inference + vector store; some sectors require on-prem. Document in ADR; never replicate production indexes across regions without legal review.

**Q: Walk through prioritizing three GenAI use cases for a Fortune 500.**
> Score on: (1) data readiness, (2) measurable KPI, (3) risk tier, (4) integration complexity. Start with low-risk high-volume (support KB RAG) before agentic write actions (create tickets, send emails).

---

<!-- gap-section-2026 -->

## 21.5 Enterprise decision framework (2026 supplement)

**Tutor's framing:** Senior engineers translate ambiguity into build/buy/comply decisions.

**Data residency:** EU data → EU region embedding + inference; some sectors require on-prem vector DB. Document decision in architecture review.

**Build vs buy copilot:** Buy (Microsoft Copilot, Glean) when standard workflows; build when proprietary data, custom tools (MCP), or strict eval/governance requirements.

**Adoption metrics:** Track active users, queries per week, thumbs-down rate, escalation to human — technology succeeds only if teams use it.

---

## 21.6 System design capstone: multi-tenant RAG at 10M documents

**Tutor's framing:** This is the narrative senior interviews expect — use it as a 35-minute whiteboard script. Tie each step to course chapters.

### Requirements (clarify first)

- 10M documents, ~50 KB avg, multi-tenant SaaS (1000+ customers)
- P95 latency < 8s end-to-end; faithfulness ≥ 0.85 on golden set
- EU tenants: data never leaves `eu-west-1`
- Zero cross-tenant retrieval (hard requirement)

### Architecture (numbered flow)

```
Ingest → Normalize → Chunk+metadata → Embed → Index (per-tenant filter)
  → Query embed → Hybrid retrieve (k=20) → Cross-encoder rerank (k=5)
  → CRAG grade → Generate w/ citations → Log trace → Feedback loop
```

| Layer | Decision | Tradeoff | Chapter |
|-------|----------|----------|---------|
| **Ingest** | Unstructured/Docling, content_hash incremental | Quality vs speed | 11 |
| **Chunk** | 800 tokens, 150 overlap, contextual headers | Recall vs context size | 5 |
| **Index** | Qdrant/OpenSearch hybrid, HNSW, `tenant_id` mandatory filter | Cost vs ops | 9, 10 |
| **Retrieve** | BM25 + dense, RRF fusion | Latency +20ms, recall +15% | 10 |
| **Rerank** | cross-encoder top-5 from top-20 | +200ms, precision ↑ | 10 |
| **Generate** | GPT-4o-mini default, cite or refuse | Cost vs quality | 8, 15 |
| **Eval** | RAGAS in CI, 200 golden Q/A per tenant tier | Blocks bad deploys | 7, 16 |
| **Ops** | Langfuse traces, index alias rollback | MTTR < 15 min | 17, 24 |

### Scaling 10M docs

- **Shard** by `tenant_id` + document hash prefix — avoid single 10M-vector flat index
- **Async ingest queue** — SQS + embedding workers; never block API on re-index
- **Cache** query embeddings (Redis, 1h TTL) + prompt prefix caching for static system prompt
- **Read path SLA:** embed 50ms + retrieve 100ms + rerank 200ms + LLM 3–5s

### Failure modes (say these aloud in interviews)

| Failure | Symptom | Fix |
|---------|---------|-----|
| Stale index | Wrong policy answers | Incremental upsert on `content_hash` change |
| Bad chunks | Right doc, wrong paragraph | Layout-aware PDF parse, smaller chunks |
| Cross-tenant leak | Customer A sees B's doc | Metadata filter in vector DB query, integration test per tenant |
| Hallucination | Confident wrong cite | CRAG + require citation span in context |
| Cost spike | One tenant exhausts budget | Per-tenant token budget + model routing (Ch. 23) |

### Rollback runbook (30 seconds in interview)

1. Revert prompt registry tag → `support_v3`
2. Swap index alias `docs_prod` → previous version
3. Canary 5% traffic, compare faithfulness on golden set
4. Post-mortem: add failing query to eval set

> **Portfolio tip:** Build a scaled-down version (10k docs, 3 tenants) with README eval scores and a trace screenshot — stronger than slides alone.

**Next:** [Chapter 22 — Responsible AI & Ethics →](22_responsible_ai.md)