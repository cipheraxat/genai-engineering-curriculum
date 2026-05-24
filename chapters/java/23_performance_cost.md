# Chapter 23: Optimizing AI for Performance & Cost (Java Edition)

> LLM API calls are expensive. Smart engineering can cut costs 80%+ without sacrificing quality.

---

## 23.1 Cost Optimization Strategies

| Strategy | Savings | Trade-off |
|---|---|---|
| **Model Tiering** | 80%+ | Use GPT-4o-mini for easy tasks, GPT-4o for hard ones |
| **Caching** | 50-90% | Stale responses for identical queries |
| **Prompt Compression** | 30-50% | Slight quality reduction |
| **Batch API** | 50% | Higher latency (async) |
| **Self-hosted (vLLM)** | Variable | Infrastructure management |

### Model Tiering

```java
// Performance & Cost: Optimize latency and token economics
// Model Tiering Router: intelligently route queries to appropriate model tier
// BENEFIT: Save 80%+ on API costs by using cheaper model for simple queries
// STRATEGY: Classify query complexity → route to cheap (gpt-4o-mini) or powerful (gpt-4o) model
// COST BREAKDOWN: gpt-4o-mini ≈ $0.15/1M input tokens vs gpt-4o ≈ $5/1M input tokens (33x cheaper)
import dev.langchain4j.model.chat.ChatLanguageModel;  // LLM interface
import dev.langchain4j.model.openai.OpenAiChatModel;  // OpenAI implementation
import dev.langchain4j.service.AiServices;  // Build AI services from interfaces
import dev.langchain4j.service.SystemMessage;  // System prompt annotation

// Classifier interface: routes queries to model tier
// @SystemMessage: instructs classifier on categorization criteria
// AiServices.create() generates implementation via reflection
interface QueryClassifier {
    // Classify query as SIMPLE (factual, short) or COMPLEX (reasoning, analysis)
    // Simple examples: "What is 2+2?", "Tell me the capital of France"
    // Complex examples: "How should we architect a scalable system?", "Compare approaches"
    @SystemMessage("Classify as SIMPLE or COMPLEX. SIMPLE=factual/short, COMPLEX=reasoning/analysis.")
    String classify(String query);  // Returns "SIMPLE" or "COMPLEX"
}

// Model tiering router: routes to cheap or powerful model based on query complexity
public class ModelTieringRouter {

    private final QueryClassifier classifier;  // Classifies query difficulty
    private final ChatLanguageModel cheapModel;  // gpt-4o-mini for simple queries
    private final ChatLanguageModel powerfulModel;  // gpt-4o for complex queries

    // Constructor: initialize classifier and model tier endpoints
    public ModelTieringRouter() {
        // Initialize classifier: uses gpt-4o-mini (cheap) to classify query complexity
        // maxTokens=10: classifier only needs to output "SIMPLE" or "COMPLEX" (very short)
        // INSIGHT: Keep classifier tiny to minimize overhead
        ChatLanguageModel classifierModel = OpenAiChatModel.builder()
            .apiKey(System.getenv("OPENAI_API_KEY"))
            .modelName("gpt-4o-mini") // cheap classifier
            .maxTokens(10)  // Limit output to 10 tokens (classifier needs only ~3 for classification)
            .build();

        // Create classifier proxy via AiServices
        // AiServices.create() generates implementation that:
        // 1. Formats system message + user message
        // 2. Calls LLM (classifierModel)
        // 3. Returns LLM response as String
        this.classifier = AiServices.create(QueryClassifier.class, classifierModel);

        // Initialize cheap model tier: gpt-4o-mini
        // Cost: ~$0.15/1M input tokens (15x cheaper than gpt-4o)
        // Use for: factual queries, simple questions, lookup tasks
        this.cheapModel = OpenAiChatModel.builder()
            .apiKey(System.getenv("OPENAI_API_KEY"))
            .modelName("gpt-4o-mini")  // Fast, cheap tier
            .build();

        // Initialize powerful model tier: gpt-4o
        // Cost: ~$5/1M input tokens (full price, best quality)
        // Use for: reasoning, analysis, complex decision-making
        this.powerfulModel = OpenAiChatModel.builder()
            .apiKey(System.getenv("OPENAI_API_KEY"))
            .modelName("gpt-4o")  // Fully capable model (slower, expensive)
            .build();
    }

    // Route query to appropriate model tier
    // FLOW: Classify query → select model tier → generate response
    // @param query: user question/request
    // @return: LLM response
    public String route(String query) {
        // Step 1: Classify query complexity (SIMPLE or COMPLEX)
        String tier = classifier.classify(query).strip();  // Call classifier, trim whitespace
        
        // Step 2: Select model based on complexity
        // SIMPLE → cheapModel (gpt-4o-mini), COMPLEX → powerfulModel (gpt-4o)
        ChatLanguageModel model = "SIMPLE".equals(tier) ? cheapModel : powerfulModel;
        
        // Step 3: Generate response using selected model
        return model.generate(query);
    }
}
```

### Semantic Cache

```java
// Performance & Cost: Optimize latency and token economics
// Semantic Cache: cache responses by semantic similarity (not just exact string match)
// PURPOSE: Reuse cached responses for semantically identical/similar queries
// BENEFIT: Save 50-90% of API costs for repeated/similar queries
// EXAMPLE: "What's the capital of France?" and "Tell me the capital of France" get same cached response
import dev.langchain4j.data.embedding.Embedding;  // Vector representation
import dev.langchain4j.data.segment.TextSegment;  // Text + metadata wrapper
import dev.langchain4j.model.embedding.EmbeddingModel;  // Converts text to vectors
import dev.langchain4j.store.embedding.EmbeddingMatch;  // Query result (text + similarity score)
import dev.langchain4j.store.embedding.EmbeddingStore;  // Vector database
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;  // In-memory vector store

import java.util.List;  // List interface
import java.util.Optional;  // Optional for nullable values

public class SemanticCache {

    private final EmbeddingStore<TextSegment> store;  // Stores cached query→response pairs
    private final EmbeddingModel embeddingModel;  // Converts text to embeddings
    private final double threshold;  // Minimum similarity score (0.0-1.0) for cache hit

    // Constructor: initialize semantic cache
    // @param embeddingModel: EmbeddingModel for query embedding
    // @param threshold: similarity threshold (0.95 = 95% similar to cached query required for hit)
    public SemanticCache(EmbeddingModel embeddingModel, double threshold) {
        this.store = new InMemoryEmbeddingStore<>();  // In-memory vector database
        this.embeddingModel = embeddingModel;  // Use same model for consistency
        this.threshold = threshold; // e.g., 0.95 (very similar queries only)
    }

    // Look up semantically similar cached query (cache.get operation)
    // FLOW: Embed query → search vector store → check similarity score
    // @param query: user's question/prompt
    // @return: Optional containing cached response if similar query exists in cache
    public Optional<String> get(String query) {
        // Step 1: Embed query using same model as when caching
        Embedding queryEmbedding = embeddingModel.embed(query).content();
        
        // Step 2: Search cache for most similar stored queries (top-1 result)
        // findRelevant(embedding, k=1) returns closest match
        List<EmbeddingMatch<TextSegment>> matches = store.findRelevant(queryEmbedding, 1);

        // Step 3: Check if best match exceeds similarity threshold
        if (!matches.isEmpty() && matches.getFirst().score() >= threshold) {
            // Cache hit: return cached response from metadata
            // Response stored in segment's metadata under key "response"
            return Optional.of(matches.getFirst().embedded().metadata().getString("response"));
        }
        
        // Cache miss: no similar query in cache
        return Optional.empty();
    }

    // Cache a query-response pair (cache.put operation)
    // @param query: user's question (will be embedded and stored)
    // @param response: LLM response (cached for future similar queries)
    public void put(String query, String response) {
        // Step 1: Create TextSegment with query + response metadata
        // TextSegment: query text + metadata contains cached response
        TextSegment segment = TextSegment.from(query,
            dev.langchain4j.data.document.Metadata.from("response", response));
        
        // Step 2: Embed query (same model as querying for consistency)
        Embedding embedding = embeddingModel.embed(query).content();
        
        // Step 3: Add to cache (store embedding + segment)
        store.add(embedding, segment);
    }
}

// Usage: Semantic cache for LLM responses
var cache = new SemanticCache(embeddingModel, 0.95);  // 95% similarity threshold

// Check cache for similar query
Optional<String> cached = cache.get(userQuery);
if (cached.isPresent()) {
    return cached.get(); // cache hit — no LLM call needed (save API cost!)
}

// Cache miss: call LLM normally
String response = model.generate(userQuery);

// Store result for future similar queries
cache.put(userQuery, response);
return response;
```

---

## 23.2 Latency Optimization

```java
// Performance & Cost: Optimize latency and token economics
// Parallel RAG: run retrieval and classification concurrently (not sequentially)
// PURPOSE: Reduce perceived latency by executing independent tasks in parallel
// BENEFIT: 2x speed improvement when retrieval + classification take similar time
// TECHNIQUE: CompletableFuture and virtual threads for async execution
import java.util.concurrent.CompletableFuture;  // Async programming (promises/futures)
import java.util.List;

// RAG context record: documents + user intent
record RAGContext(List<String> docs, String intent) {}

// Parallel RAG executor: run retrieval and classification together
public class ParallelRAG {

    // Run retrieval and query classification in parallel using CompletableFutures
    // TRADITIONAL (sequential): retrieve() → 1 sec, then classify() → 0.5 sec = 1.5 sec total
    // PARALLEL: retrieve() and classify() run simultaneously = max(1, 0.5) = 1 sec total
    // SAVINGS: 33% latency reduction
    // @param query: user question/prompt
    // @return: RAGContext with docs + intent combined
    public RAGContext parallelRag(String query) {
        // Step 1: Start retrieval asynchronously
        // CompletableFuture.supplyAsync() runs lambda on background thread
        // Returns immediately (doesn't wait for retrieval to complete)
        CompletableFuture<List<String>> retrievalFuture =
            CompletableFuture.supplyAsync(() -> retrieveDocs(query));

        // Step 2: Start classification asynchronously (in parallel with retrieval)
        // Both retrieval and classification execute simultaneously
        CompletableFuture<String> classifyFuture =
            CompletableFuture.supplyAsync(() -> classifyIntent(query));

        // Step 3: Wait for both to complete, then combine results
        // thenCombine(): when both futures complete, call RAGContext constructor with both results
        // join(): block until combined result is ready (synchronous wait)
        return retrievalFuture.thenCombine(classifyFuture, RAGContext::new).join();
    }

    // Generate response using parallel RAG context
    // @param query: user question
    // @return: LLM response
    public String generateResponse(String query) {
        // Retrieve docs + classify intent in parallel
        RAGContext ctx = parallelRag(query);
        
        // Generate response with both context and intent info
        // Intent helps model understand if query is factual lookup, analysis request, etc.
        return generate(query, ctx.docs(), ctx.intent());
    }

    // Placeholder methods: implement actual retrieval/classification/generation
    private List<String> retrieveDocs(String query) { /* vector search */ return List.of(); }
    private String classifyIntent(String query)       { /* LLM classify */ return "general"; }
    private String generate(String q, List<String> d, String i) { /* LLM generate */ return ""; }
}

// Streaming reduces perceived latency
// First token in 200ms vs. full response in 3s = much better UX
// Use StreamingChatLanguageModel + Flux<String> for Spring WebFlux SSE
```

---

## 23.3 Token Optimization

```java
// Performance & Cost: Optimize latency and token economics
// Prompt Compressor: reduce token count while preserving critical information
// PURPOSE: Save 30-50% on token costs by compressing context before sending to LLM
// TRADE-OFF: Potential quality reduction if compression loses important details
// STRATEGY: Summarization (preserve meaning) vs truncation (simple trimming)
import dev.langchain4j.model.chat.ChatLanguageModel;  // LLM interface

import java.util.List;  // List interface

/**
 * Simple prompt compressor — reduces token count while preserving key information.
 * Advanced approach: Use LLMLingua service or RAG-based summarization for better compression.
 */
public class PromptCompressor {

    private final List<String> forceTokens;  // Terms that MUST be preserved in compression

    // Constructor: initialize with protected terms
    // @param forceTokens: list of keywords to never remove during compression
    // EXAMPLE: ["Patient ID", "medication", "dosage"] must stay in medical context
    public PromptCompressor(List<String> forceTokens) {
        this.forceTokens = forceTokens; // Store protected terms
    }

    // Compress by summarization: use cheap LLM to summarize while preserving key terms
    // METHODOLOGY: Call cheap model (gpt-4o-mini) to summarize; keep cost low
    // BENEFIT: Preserves semantic meaning better than truncation
    // COST: Small: running cheap model on 1-2K input tokens ≈ $0.0003
    // INPUT: 2000 tokens → OUTPUT: ~500-1000 tokens (50-75% reduction)
    // @param context: long text to compress (may be many KB)
    // @param cheapModel: lightweight model for summarization (gpt-4o-mini)
    // @return: compressed summary preserving key terms
    public String compressBySummarization(String context, ChatLanguageModel cheapModel) {
        // Construct summarization prompt
        // Instructions: summarize + preserve key terms + stay concise
        String prompt = """
            Summarize the following context concisely, preserving all key facts.
            Keep these terms exactly: %s
            
            Context:
            %s
            """.formatted(String.join(", ", forceTokens), context);
        
        // Call cheap model to generate summary
        // Model summarizes context while keeping protected terms intact
        return cheapModel.generate(prompt);
    }

    // Simple truncation with sentence boundaries
    // METHODOLOGY: Trim to max tokens, back up to sentence boundary (avoid cutting mid-thought)
    // ADVANTAGE: Fast (no LLM call), predictable output size
    // DISADVANTAGE: May lose important details if they appear later in text
    // @param text: text to truncate
    // @param maxTokens: maximum tokens allowed (rough limit)
    // @return: truncated text (attempt to end at sentence boundary)
    public String truncate(String text, int maxTokens) {
        // Approximate conversion: 1 token ≈ 4 characters (rough estimate)
        // More accurate: use actual tokenizer; this is quick approximation
        int maxChars = maxTokens * 4;
        
        // If text is already short, return as-is
        if (text.length() <= maxChars) return text;

        // Truncate to max character count
        String truncated = text.substring(0, maxChars);
        
        // Back up to nearest sentence boundary (period)
        // REASON: Avoid awkward mid-sentence cuts; end on complete thought
        int lastSentence = truncated.lastIndexOf('.');
        
        // If found sentence boundary, use it; otherwise return truncated as-is
        return lastSentence > 0 ? truncated.substring(0, lastSentence + 1) : truncated;
    }
}

// Example: Compress 2000 tokens → 1000 tokens using summarization
// Cost comparison:
// - Without compression: 2000 input tokens to main LLM ($0.03/1K = $0.06)
// - With compression: 2000 tokens to cheap model ($0.15/1M ≈ $0.0003) + 1000 tokens to main ($0.03) = $0.0303
// Result: ~50% cost savings on compressed queries
```

---

## 23.5 Worked cost model & latency budget (2026 supplement)

**Tutor's framing:** Senior interviews want numbers, not slogans. Use this template in system design rounds.

### Monthly cost estimate (1M RAG requests)

Assume per request: 2,000 input tokens (system + 5 chunks), 400 output tokens, `gpt-4o-mini` pricing ~$0.15/1M input and ~$0.60/1M output (verify current provider pricing).

```java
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

```java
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

```java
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

```java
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

```java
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

```java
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

---


**Next:** [Chapter 24 — MLOps for LLM Applications →](24_mlops.md)
