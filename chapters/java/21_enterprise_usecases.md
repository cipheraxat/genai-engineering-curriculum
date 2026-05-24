# Chapter 21: Enterprise GenAI Use Cases (Java Edition)

> Patterns for deploying GenAI in production enterprise environments — not toy demos, but real architectures.

---

## 21.1 Common Enterprise Patterns

| Use Case | Description | Key Tech |
|---|---|---|
| **Knowledge Base Q&A** | Answer employee questions from internal docs | RAG + Vector DB (LangChain4j) |
| **Document Processing** | Extract data from invoices, contracts, reports | Vision LLM + Structured Output (records) |
| **Code Assistant** | Help developers write/review/debug code | Fine-tuned Code LLM |
| **Customer Support** | Auto-resolve tier-1 tickets | Agent + RAG + CRM integration |
| **Content Generation** | Marketing copy, emails, reports | LLM + Brand guidelines prompt |
| **Data Analysis** | Natural language queries on business data | Text-to-SQL + Visualization |
| **Workflow Automation** | Multi-step business processes | Multi-agent + Tool use |

---

## 21.2 Enterprise Architecture Pattern

```
┌─────────────────────────────────────────────────────────┐
│                    AI Gateway Layer                       │
│  (Rate limiting, auth, logging, cost tracking, routing)  │
├────────────┬────────────┬────────────┬──────────────────┤
│ OpenAI API │ Azure AI   │ Self-hosted│  Fallback Chain  │
│ (GPT-4o)   │ (GPT-4o)   │ (Llama)   │  Primary→Backup  │
├────────────┴────────────┴────────────┴──────────────────┤
│                  Application Layer (Spring Boot)          │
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

```java
// Enterprise Use Cases: Apply GenAI to business problems
// AI Gateway: Centralized controller for all LLM requests in organization
// PURPOSE: Single point of control for routing, caching, cost tracking, fallback
import org.springframework.web.bind.annotation.*;  // REST controller annotations
import org.springframework.http.HttpStatus;  // HTTP status codes
import org.springframework.web.server.ResponseStatusException;  // Spring exceptions
import org.springframework.data.redis.core.StringRedisTemplate;  // Redis client
import com.fasterxml.jackson.databind.ObjectMapper;  // JSON serialization
import dev.langchain4j.model.chat.ChatLanguageModel;  // LLM interface
import dev.langchain4j.model.openai.OpenAiChatModel;  // OpenAI implementation

import java.nio.charset.StandardCharsets;  // UTF-8 charset
import java.security.MessageDigest;  // SHA-256 hashing
import java.time.Duration;  // Time duration
import java.time.LocalDateTime;  // Current date/time
import java.util.HexFormat;  // Hex string formatting
import java.util.List;  // List interface
import java.util.Map;  // Map interface

// REST controller: expose gateway via HTTP endpoint
// All AI requests route through /api/gateway/generate (single entry point)
@RestController
@RequestMapping("/api/gateway")  // Base path: /api/gateway
public class AIGatewayController {

    private final AIGateway gateway;  // Injected gateway service

    // Constructor: Spring injects AIGateway dependency
    public AIGatewayController(AIGateway gateway) {
        this.gateway = gateway;
    }

    // POST /api/gateway/generate: Submit request to gateway
    // @RequestBody: deserialize JSON into GenerateRequest
    // @return: GenerateResponse (content + token count)
    @PostMapping("/generate")
    public GenerateResponse generate(@RequestBody GenerateRequest request) {
        // Delegate to gateway service
        // gateway.generate() handles: rate limiting, caching, provider selection, budget checking
        return gateway.generate(request.messages(), request.model(), request.userId());
    }
}

// Immutable request record: messages (chat history) + model choice + user identifier
// FIELDS:
// - messages: list of chat messages (role="user"/"assistant", content=text)
// - model: which LLM to use ("gpt-4o", "claude-opus", etc.)
// - userId: user making request (for rate limiting and cost allocation)
record GenerateRequest(List<Map<String, String>> messages, String model, String userId) {}

// Immutable response record: LLM output + token count
// FIELDS:
// - content: generated text response
// - totalTokens: token count (for billing)
record GenerateResponse(String content, int totalTokens) {}

/**
 * Centralized LLM access with cost control and fallback.
 * FEATURES:
 * 1. Rate limiting (per user)
 * 2. Request caching (Redis, 1-hour TTL)
 * 3. Monthly budget enforcement
 * 4. Fallback chain (primary → backup provider)
 * 5. Usage logging (audit trail + cost tracking)
 */
public class AIGateway {

    private final Map<String, ChatLanguageModel> providers;  // Provider map: "primary" → OpenAI, "fallback" → Azure
    private final StringRedisTemplate redis;  // Redis for caching, rate limits, spend tracking
    private final ObjectMapper objectMapper;  // JSON (de)serialization
    private final double monthlyBudget;  // Monthly spend cap (USD)

    // Constructor: initialize gateway with Redis and mapper
    // @param redis: Redis client for distributed caching and state
    // @param objectMapper: Jackson ObjectMapper for JSON
    public AIGateway(StringRedisTemplate redis, ObjectMapper objectMapper) {
        this.redis = redis;
        this.objectMapper = objectMapper;
        this.monthlyBudget = 10_000.0; // USD (configurable per organization)
        
        // Initialize provider map: primary and fallback LLM endpoints
        this.providers = Map.of(
            "primary", OpenAiChatModel.builder()  // Primary: OpenAI GPT-4o
                .apiKey(System.getenv("OPENAI_API_KEY"))  // Load from env (never hardcode)
                .modelName("gpt-4o")  // GPT-4 Omni model
                .build(),
            "fallback", OpenAiChatModel.builder()  // Fallback: Azure OpenAI GPT-4o
                .apiKey(System.getenv("AZURE_OPENAI_KEY"))  // Azure API key
                .baseUrl(System.getenv("AZURE_OPENAI_ENDPOINT"))  // Azure endpoint URL
                .modelName("gpt-4o")  // Same model for consistency
                .build()
        );
    }

    // Main gateway method: orchestrate request with guards and fallback
    // SEQUENCE: Rate limit check → Cache check → Budget check → Provider chain → Cache response → Log usage
    // @param messages: chat conversation history
    // @param model: requested model identifier
    // @param userId: user making request
    // @return: GenerateResponse (content + tokens)
    public GenerateResponse generate(List<Map<String, String>> messages, String model, String userId) {
        // 1. Check rate limit: 20 requests per minute per user
        // Prevents abusive clients from overwhelming backend
        if (!checkRateLimit(userId)) {
            throw new ResponseStatusException(HttpStatus.TOO_MANY_REQUESTS, "Rate limit exceeded");
        }

        // 2. Check cache: look for identical request (same messages + model)
        // BENEFIT: Avoids redundant LLM calls for duplicate queries
        // Cache key: SHA-256 hash of (model + messages JSON)
        String cacheKey = hashRequest(messages, model);
        String cached = redis.opsForValue().get("llm_cache:" + cacheKey);  // Redis key: "llm_cache:HASH"
        if (cached != null) {
            try {
                // Cache hit: deserialize cached response and return
                return objectMapper.readValue(cached, GenerateResponse.class);
            } catch (Exception ignored) {}  // Cache corruption; fall through to fresh call
        }

        // 3. Check budget: enforce monthly spend cap
        // If monthly spending exceeds limit, reject request (prevent runaway costs)
        if (getMonthlySpend() > monthlyBudget) {
            throw new ResponseStatusException(HttpStatus.PAYMENT_REQUIRED, "Monthly budget exceeded");
        }

        // 4. Try primary, fallback on failure
        // STRATEGY: Primary provider handles 95% of requests; fallback handles failures
        // If primary fails (API down, rate limited), automatically retry with fallback
        for (String providerName : List.of("primary", "fallback")) {
            try {
                // Get provider from map (OpenAIClient or Azure client)
                ChatLanguageModel provider = providers.get(providerName);
                
                // Reconstruct prompt from message list
                // Each message: "role: content" (simplistic; production uses message objects)
                String prompt = messages.stream()
                    .map(m -> m.get("role") + ": " + m.get("content"))
                    .reduce("", (a, b) -> a + "\n" + b);

                // Call LLM (this makes HTTP request to provider, waits for response)
                String response = provider.generate(prompt);

                // Construct response: content + approximate token count
                // Token approximation: ~4 chars per token (rough heuristic; use tokenizer for accuracy)
                var result = new GenerateResponse(response, response.length() / 4);

                // 5. Cache response: store in Redis with 1-hour TTL
                // TTL: 1 hour (configurable; balance between freshness and cache hit rate)
                try {
                    redis.opsForValue().set(
                        "llm_cache:" + cacheKey,
                        objectMapper.writeValueAsString(result),  // Serialize GenerateResponse to JSON
                        Duration.ofHours(1)  // Cache for 1 hour
                    );
                } catch (Exception ignored) {}  // Cache write failure (non-critical)

                // 6. Log usage: track tokens and cost for billing
                logUsage(userId, model, result.totalTokens());
                return result;  // Success; return to caller

            } catch (Exception e) {
                // Provider failed; check if we have fallback
                if ("fallback".equals(providerName)) {
                    // Both primary and fallback failed; give up
                    throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE,
                        "All providers failed: " + e.getMessage());
                }
                // Continue to next provider (fallback)
            }
        }
        throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE, "No providers available");
    }

    // Check rate limit: 20 requests per minute per user
    // Uses Redis with per-minute windows (key changes every minute)
    // @param userId: user identifier
    // @return: true if under limit, false if exceeded
    private boolean checkRateLimit(String userId) {
        // Redis key: "ratelimit:userId:CURRENT_MINUTE" (resets every minute)
        String key = "ratelimit:" + userId + ":" + LocalDateTime.now().getMinute();
        Long count = redis.opsForValue().increment(key);  // Atomic increment
        redis.expire(key, Duration.ofSeconds(60));  // Auto-delete after 60 seconds (1 minute)
        return count != null && count <= 20;  // Allow up to 20 requests per minute
    }

    // Hash request: compute SHA-256 of (model + messages) for caching
    // BENEFIT: Identical requests have identical hashes; cache hit detection
    // @param messages: chat messages
    // @param model: model name
    // @return: hex-encoded SHA-256 hash
    private String hashRequest(List<Map<String, String>> messages, String model) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            // Content = model name + JSON of messages (deterministic)
            String content = model + ":" + objectMapper.writeValueAsString(messages);
            byte[] hash = md.digest(content.getBytes(StandardCharsets.UTF_8));
            return HexFormat.of().formatHex(hash);  // Convert bytes to hex string
        } catch (Exception e) {
            return String.valueOf(messages.hashCode());  // Fallback (less reliable)
        }
    }

    // Get current monthly spend in USD
    // Reads from Redis "monthly_spend" counter
    // @return: total spend this month (USD)
    private double getMonthlySpend() {
        // Read from Redis or database
        String spend = redis.opsForValue().get("monthly_spend");
        return spend != null ? Double.parseDouble(spend) : 0.0;
    }

    // Log usage: record tokens used for billing
    // @param userId: user identifier
    // @param model: model used
    // @param tokens: tokens consumed
    private void logUsage(String userId, String model, int tokens) {
        // Increment Redis counter "monthly_spend"
        // Cost calculation: tokens * ~$0.00001 per token (approximation; varies by model)
        redis.opsForValue().increment("monthly_spend",
            tokens * 0.00001); // approximate cost per token (GPT-4o ~$0.015/1K input tokens)
    }
}
```

---

## 21.4 Problem Solving with Ambiguous Requirements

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

```java
// Enterprise Use Cases: Apply GenAI to business problems
// POC (Proof of Concept) evaluation framework for new GenAI use cases
// PURPOSE: Systematically test whether GenAI can solve a business problem before full investment
// METRICS: Latency, cost, quality → determines GO/NO-GO decision
import dev.langchain4j.model.chat.ChatLanguageModel;  // LLM interface
import java.time.Duration;  // Time duration
import java.time.Instant;  // Point in time
import java.util.*;  // List, ArrayList, etc.

public class GenAIPOC {

    // Record: single test case (input + expected output)
    // FIELDS:
    // - input: user query or scenario
    // - expected: ground truth or acceptable output
    record TestCase(String input, String expected) {}
    
    // Record: single POC result (everything we learned from running one test)
    // FIELDS:
    // - input: test input
    // - output: LLM's response
    // - expected: ground truth
    // - latencyMs: milliseconds to generate response
    // - tokens: token count (for cost)
    // - cost: USD cost of this request
    record POCResult(String input, String output, String expected,
                     double latencyMs, int tokens, double cost) {}
    
    // Record: aggregated POC summary (go/no-go recommendation)
    // FIELDS:
    // - totalCases: number of test cases run
    // - avgLatencyMs: average latency across all tests (milliseconds)
    // - totalCost: total USD spent on all tests
    // - projectedMonthlyCost: estimated monthly cost at production scale
    // - recommendation: "PROCEED" or "ITERATE"
    record POCSummary(int totalCases, double avgLatencyMs,
                      double totalCost, double projectedMonthlyCost,
                      String recommendation) {}

    private final String useCase;  // Name of GenAI use case (e.g., "Email Generation", "Q&A Chatbot")
    private final ChatLanguageModel model;  // Model being tested (e.g., GPT-4o)
    private final List<POCResult> results = new ArrayList<>();  // Collected results

    // Constructor: initialize POC framework
    // @param useCase: name/description of use case
    // @param model: ChatLanguageModel to test (OpenAI, Claude, etc.)
    public GenAIPOC(String useCase, ChatLanguageModel model) {
        this.useCase = useCase;
        this.model = model;
    }

    // Run POC: test model against all test cases, collect performance data
    // PROCESS: For each test case: measure latency, tokens, cost → aggregate → recommend
    // @param testCases: list of {input, expected} pairs
    // @return: POCSummary with metrics and recommendation
    public POCSummary runExperiment(List<TestCase> testCases) {
        // Execute each test case
        for (TestCase tc : testCases) {
            // Measure latency: start → LLM call → end
            Instant start = Instant.now();
            String response = model.generate(tc.input());  // Call LLM
            double latencyMs = Duration.between(start, Instant.now()).toMillis();  // Milliseconds

            // Estimate token count: (input_chars + output_chars) / 4
            // ~4 characters per token (rough approximation; accurate tokenizers needed for precision)
            int approxTokens = (tc.input().length() + response.length()) / 4;
            
            // Estimate cost: tokens * price_per_token
            // GPT-4o ~$0.01 per 1K tokens = $0.00001 per token (approximation)
            double cost = approxTokens * 0.00001;

            // Store result: input, output, expected, latency, tokens, cost
            results.add(new POCResult(
                tc.input(), response, tc.expected(),
                latencyMs, approxTokens, cost
            ));
        }

        // Aggregate metrics across all test cases
        // Calculate average latency (sum / count)
        double avgLatency = results.stream()
            .mapToDouble(POCResult::latencyMs).average().orElse(0);
        
        // Calculate total cost spent on all tests
        double totalCost = results.stream()
            .mapToDouble(POCResult::cost).sum();
        
        // Project monthly cost at production scale (assume 10k queries/month)
        // Formula: (test_cost / test_count) * 10k_queries
        // Example: $0.10 on 10 tests = $0.01 per query → $100/month for 10k queries
        double monthlyCost = totalCost / testCases.size() * 10_000;

        // Determine recommendation: GO if meets threshold, NO-GO otherwise
        // THRESHOLDS:
        // - Latency: < 3 seconds (acceptable for user-facing apps)
        // - Cost: < $1 for test run (~$1000/month at scale)
        // Adjust thresholds based on use case (real-time APIs stricter than batch jobs)
        boolean meetsThreshold = avgLatency < 3000 && totalCost < 1.0;

        // Return summary with recommendation
        return new POCSummary(
            testCases.size(), avgLatency, totalCost, monthlyCost,
            meetsThreshold ? "PROCEED" : "ITERATE"
        );
    }

    // Generate stakeholder-friendly POC report
    // FORMAT: Markdown-style report for executive summary, requirements gathering
    // AUDIENCE: Product managers, business stakeholders (non-technical)
    // @param summary: POCSummary with metrics
    // @return: formatted report string
    public String generateReport(POCSummary summary) {
        return """
            ## POC Results: %s
            - Test cases: %d
            - Avg latency: %.1f ms
            - Est. monthly cost: $%.0f
            - Recommendation: %s
            """.formatted(useCase, summary.totalCases(),
                summary.avgLatencyMs(), summary.projectedMonthlyCost(),
                summary.recommendation());
    }
}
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
