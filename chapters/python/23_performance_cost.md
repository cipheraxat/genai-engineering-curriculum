# Chapter 23: Optimizing AI for Performance & Cost

> **Your tutor's note:** AI at scale is a cost problem. Model tiering, caching, and token compression can cut bills 50–80% without killing quality — if you measure first.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §23.1 | Cost Optimization Strategies | Cost strategies: model routing, semantic cache, batch API, and embedding model tiering. |
| §23.2 | Latency Optimization | Latency optimization: parallel retrieval, streaming, and edge caching for repeat queries. |
| §23.3 | Token Optimization | Token optimization: summarization, compression, and smarter context assembly. |
| §23.5 | Worked cost model & latency budget | Monthly TCO math and p95 latency decomposition — senior interview must-haves. |

**Prerequisites:** Chapters 5 and 19. Optimize retrieval and inference after you understand both layers.




**In production today:** CFOs now review AI spend. Semantic caching, routing simple queries to small models, and prompt compression are standard cost controls in 2026 production systems.

**Checkpoint:** Estimate monthly cost for 1M requests at two model tiers and propose one caching strategy to cut it.

---

## 23.1 Cost Optimization Strategies

**Tutor's framing:** Cost strategies: model routing, semantic cache, batch API, and embedding model tiering.

| Strategy | Savings | Trade-off |
|---|---|---|
| **Model Tiering** | 80%+ | Use GPT-4o-mini for easy tasks, GPT-4o for hard ones |
| **Caching** | 50-90% | Stale responses for identical queries |
| **Prompt Compression** | 30-50% | Slight quality reduction |
| **Batch API** | 50% | Higher latency (async) |
| **Self-hosted (vLLM)** | Variable | Infrastructure management |

### Model Tiering

```python
def route_to_model(query: str) -> str:
    """Use a cheap classifier to decide which model tier to use.
    The idea: most queries are simple and don't need GPT-4o's full power.
    Route simple ones to the cheaper model, save GPT-4o for complex reasoning.
    """
    # Use a cheap model (gpt-4o-mini) as a "router" — costs pennies per call
    classification = client.chat.completions.create(
        model="gpt-4o-mini",  # Cheap classifier — ~10x cheaper than GPT-4o
        messages=[{
            "role": "system",
            "content": "Classify as SIMPLE or COMPLEX. SIMPLE=factual/short, COMPLEX=reasoning/analysis."
            # The system prompt defines what counts as simple vs complex
        }, {
            "role": "user",
            "content": query  # The actual user query to classify
        }],
        max_tokens=10  # Only need 1 word ("SIMPLE" or "COMPLEX") — keep it cheap
    )
    tier = classification.choices[0].message.content.strip()
    # Route: simple questions → cheap model, complex → expensive model
    return "gpt-4o-mini" if tier == "SIMPLE" else "gpt-4o"

# Usage pattern:
# model = route_to_model(user_query)
# response = client.chat.completions.create(model=model, ...)

```

### Semantic Cache

```python
class SemanticCache:
    """Cache LLM responses based on SEMANTIC similarity (not exact match).
    Traditional cache: "What is 2+2?" ≠ "What's two plus two?" → cache miss
    Semantic cache: these queries have similar meaning → cache HIT → save money
    """
    def __init__(self, vectorstore, threshold=0.95):
        self.vectorstore = vectorstore  # Where cached query embeddings are stored
        self.threshold = threshold  # How similar must queries be to be a cache hit
        # 0.95 = very strict (almost identical meaning); 0.85 = more lenient

    def get(self, query: str):
        """Check if a semantically similar query exists in the cache."""
        # similarity_search_with_score: returns (document, similarity_score) pairs
        results = self.vectorstore.similarity_search_with_score(query, k=1)
        # results[0] = most similar cached query
        # results[0][1] = similarity score (0-1, where 1 = identical meaning)
        if results and results[0][1] >= self.threshold:
            # Cache HIT: the new query is similar enough to a cached one
            # Return the previously generated response instead of calling the LLM
            return results[0][0].metadata["response"]
        return None  # Cache MISS: need to call the LLM

    def set(self, query: str, response: str):
        """Store a new query-response pair in the cache."""
        # Store the query TEXT in the vectorstore (auto-embedded)
        # The response is stored as metadata (not embedded, just stored alongside)
        self.vectorstore.add_texts(
            [query], metadatas=[{"response": response}]
        )
        # Future queries semantically similar to `query` will match this entry

```

---

## 23.2 Latency Optimization

**Tutor's framing:** Latency optimization: parallel retrieval, streaming, and edge caching for repeat queries.

```python
import asyncio

async def parallel_rag(query: str):
    """Run independent tasks in parallel to reduce total latency.
    
    Naive RAG (sequential):
        1. Retrieve documents (500ms) → THEN
        2. Classify intent (200ms) → THEN
        3. Generate response (1000ms) = 1700ms total
    
    Parallel RAG:
        1. Retrieve docs (500ms) ──┐
        2. Classify intent (200ms) ─┘ → Both run simultaneously = 500ms
        3. Generate response (1000ms) = 1500ms total (200ms saved)
    """
    # asyncio.create_task(): schedule both operations to run concurrently
    # Both tasks start immediately — neither waits for the other
    retrieval_task = asyncio.create_task(retrieve_docs(query))
    classify_task = asyncio.create_task(classify_intent(query))

    # asyncio.gather(): wait for BOTH tasks to complete
    # Returns results in the same order as the input tasks
    docs, intent = await asyncio.gather(retrieval_task, classify_task)

    # Now we have BOTH the documents AND the intent classification
    # Pass both to generate_response for a better, more targeted answer
    return await generate_response(query, docs, intent)

# ── Streaming: reduce perceived latency ─────────────────────────────────────
# Streaming sends tokens to the user as they're generated:
# - First token arrives in ~200ms (TTFT = Time To First Token)
# - Full response takes ~3s, but user sees text appearing immediately
# Psychology: 200ms + streaming feels MUCH faster than waiting 3s for the full response
# This is why ChatGPT streams tokens instead of waiting for the full answer

```

---

## 23.3 Token Optimization

**Tutor's framing:** Token optimization: summarization, compression, and smarter context assembly.

```python
from llmlingua import PromptCompressor

# PromptCompressor: removes unnecessary words from your prompt while preserving meaning
# Developed by Microsoft — reduces token count by 30-50% with minimal quality loss
compressor = PromptCompressor(
    # The compression model — a small BERT model trained to identify important tokens
    model_name="microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
)

compressed = compressor.compress_prompt(
    original_prompt,  # Your full prompt (system prompt + context + question)
    rate=0.5,  # Compress to 50% of the original token count
    # force_tokens: words/phrases that MUST NOT be removed under any circumstances
    force_tokens=["important", "critical"]  # Protect domain-specific key terms
)
# Example result: "You are a helpful assistant" → "You are helpful assistant"
# The compressor removes filler words, articles, and redundant phrases
# 2000 tokens → 1000 tokens = 50% cost savings on the input tokens

```

---



<!-- interview-prep-2026 -->

## Interview Questions & Answers

**Tutor's framing:** Cost/latency optimization is a daily senior task — prompt caching, routing, and caching layers.

**Q: How does prompt caching reduce LLM cost?**
> Providers cache identical prefix tokens (system prompt + static RAG context). Structure prompts: static content first, variable user query last. Changing prefix invalidates cache — keep retrieved docs stable across turns when possible.

**Q: Compare semantic cache vs exact cache for RAG.**
> **Exact:** hash query string — cheap, misses paraphrases. **Semantic:** embed query, match similar past Q&A — higher hit rate, risk of stale/wrong answer if index updated. Use TTL + invalidate on index version bump.

**Q: How do you decompose end-to-end RAG latency?**
> Embed query → vector search → rerank → LLM TTFT → token generation. Profile each span in traces. Typical wins: cache embeddings, reduce k before rerank, smaller/faster reranker, route easy queries to smaller model.

**Q: When do you route requests to a smaller model?**
> Classifier or heuristic routes FAQs to haiku/mini tier; complex reasoning to flagship. Measure quality regression on golden set per route. Cascade: try cheap model, escalate if confidence low.

---

<!-- gap-section-2026 -->

## 23.4 Provider cost levers (2026 supplement)

**Tutor's framing:** Beyond semantic caching — use vendor features designed for cost.

**Prompt caching (OpenAI/Anthropic):** Repeated system prompts and RAG context prefixes cache at ~50–90% discount — structure prompts with static prefix first, variable user query last.

**Batch API:** Non-real-time workloads (nightly summarization, bulk embedding) use batch endpoints at ~50% lower cost with 24h SLA.

**KV-cache aware context:** Keep system prompt + retrieved docs stable across turns — changing prefix invalidates cache and increases cost.

---

## 23.5 Worked cost model & latency budget (2026 supplement)

**Tutor's framing:** Senior interviews want numbers, not slogans. Use this template in system design rounds.

### Monthly cost estimate (1M RAG requests)

Assume per request: 2,000 input tokens (system + 5 chunks), 400 output tokens, `gpt-4o-mini` pricing ~$0.15/1M input and ~$0.60/1M output (verify current provider pricing).

```python
REQUESTS_PER_MONTH = 1_000_000
INPUT_TOKENS = 2_000
OUTPUT_TOKENS = 400
PRICE_INPUT_PER_1M = 0.15
PRICE_OUTPUT_PER_1M = 0.60

llm_monthly = REQUESTS_PER_MONTH * (
    (INPUT_TOKENS / 1_000_000) * PRICE_INPUT_PER_1M
    + (OUTPUT_TOKENS / 1_000_000) * PRICE_OUTPUT_PER_1M
)
# ≈ $300 + $240 = $540/mo LLM only

embedding_monthly = REQUESTS_PER_MONTH * (500 / 1_000_000) * 0.02  # query embed only
# Add reranker API, vector DB hosting, GPU if self-hosted — often 2–3× LLM line item

print(f"LLM API (mini): ${llm_monthly:,.0f}/mo")
```

**Cost levers to narrate in interviews:** model routing (−40–60% on easy queries), prompt caching on static prefix (−30–50% on repeated system+RAG context), semantic cache on FAQs (−20–40% hit rate dependent), batch API for offline jobs (−50%), smaller embedding model for query-only paths.

### End-to-end latency budget (p95 target: 8s)

| Stage | Typical p95 | Optimization |
|-------|-------------|----------------|
| Query embedding | 30–80 ms | Cache embedding by query hash |
| Hybrid retrieve k=20 | 80–150 ms | HNSW tuning, shard by tenant |
| Cross-encoder rerank | 150–300 ms | Rerank top-20 → top-5 only |
| LLM TTFT | 200–500 ms | Smaller model route, vLLM batching |
| Token generation (400 tok) | 2–4 s | Streaming (perceived latency ↓) |
| **Total** | **~3–5 s** | Parallel embed + classify where possible |

```python
# Interview must-say: "I'd trace each span in Langfuse/Datadog before optimizing generation."
LATENCY_BUDGET_MS = {
    "embed_query": 50,
    "retrieve": 120,
    "rerank": 200,
    "llm_ttft": 400,
    "generation": 3000,
}
assert sum(LATENCY_BUDGET_MS.values()) < 8000, "Fits 8s p95 with network margin"
```

<!-- interview-addendum-2026 -->
### 2026 interview addendum

**Q: Walk through cutting a $50k/month AI bill by half without killing quality.**
> (1) Measure: cost per tenant/feature/model in traces. (2) Route 60% of traffic to mini tier with golden-set regression check. (3) Prompt-cache static system+RAG prefix. (4) Semantic cache top FAQs with TTL + index version invalidation. (5) Right-size retrieval k and reranker. (6) Batch nightly jobs off real-time path.

**Next:** [Chapter 24 — MLOps for LLM Applications →](24_mlops.md)