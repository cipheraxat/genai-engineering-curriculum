# Chapter 17: Observability & Monitoring (Prometheus, Grafana, ELK, Datadog, ServiceNow)

> You can't improve what you can't measure. For GenAI systems, monitor **latency, token usage, error rates, and answer quality** alongside traditional infra metrics.

---

## 17.1 Prometheus + Micrometer (Metrics Collection)

Prometheus **scrapes** HTTP endpoints that expose metrics. Spring Boot uses **Micrometer** as its metrics facade.

```java
// Observability: Monitor logs, metrics, and traces in production systems
// Micrometer abstracts metrics collection for Prometheus, Grafana, Datadog, etc.
// Track: requests (count), latency (time), tokens (usage), errors (failure rate)
// BENEFIT: Single instrumentation code works with any backend by changing config
import io.micrometer.core.instrument.*;  // Counter, Timer, Gauge abstractions (vendor-agnostic)
import org.springframework.web.bind.annotation.*;  // REST controller annotations

@RestController  // REST endpoint that exposes Chat API
@RequestMapping("/api/v1")  // Base path for all endpoints in this controller
public class ChatController {

    // METRICS DEFINITIONS: Counters (increasing totals), Timers (durations), Gauges (current values)
    private final Counter requestCounter;  // Total requests served (monotonic increasing)
    private final Timer responseLatency;   // Response time distribution (stores histogram of durations)
    private final Counter tokensUsed;      // Total tokens consumed (for billing cost tracking)
    private final AtomicInteger activeRequests;  // Currently processing requests (goes up and down)

    // Constructor: Initialize all metrics during Spring bean creation
    // Metrics are registered with MeterRegistry (auto-wired by Spring)
    // MeterRegistry is the global registry for all metrics; Micrometer shares one per application
    // METRICS SCOPE: Once registered, metrics are exposed for scraping (Prometheus, etc.)
    public ChatController(MeterRegistry registry) {
        // Counter: tracks total number of requests (cumulative, only increases)
        // tag("endpoint", "chat") allows filtering metrics by endpoint in Grafana dashboards
        // EXAMPLE QUERY: sum(genai_requests_total{endpoint="chat"}) = total requests to chat endpoint
        this.requestCounter = Counter.builder("genai.requests.total")
            .description("Total requests to GenAI API")  // Description for metric documentation
            .tag("endpoint", "chat")  // Tag for filtering/grouping in dashboards (dimension for data analysis)
            .register(registry);  // Register with global registry (makes metric available to scrapers)

        // Timer: measures response time in seconds with percentiles
        // publishPercentiles: track P50 (median), P95, P99 latencies for performance analysis
        // sla: service level agreements - track how many requests meet specific latency targets
        // INSIGHT: P95 latency > 10s = 5% of requests exceed 10 seconds (user-visible slowdown)
        this.responseLatency = Timer.builder("genai.response.seconds")
            .description("Response time in seconds")  // Clear description for monitoring team
            .publishPercentiles(0.5, 0.95, 0.99)  // Percentiles: P50 (median), P95, P99 (tail latencies)
            .sla(Duration.ofMillis(100), Duration.ofMillis(500),
                 Duration.ofSeconds(1), Duration.ofSeconds(5))  // SLA objectives: track achievement of targets
            .register(registry);  // Register with MeterRegistry

        // Counter: total tokens consumed across all requests
        // Used for cost tracking: tokens * price_per_token = total cost (essential for LLM economics)
        // BILLING: OpenAI charges per token; this metric enables cost allocation per endpoint/user
        this.tokensUsed = Counter.builder("genai.tokens.total")
            .description("Total tokens consumed")  // Metric documentation
            .register(registry);  // Register counter

        // Gauge: current active requests (goes up and down, measures current state)
        // Unlike counter (only increases), gauge tracks current state of a system
        // AtomicInteger: thread-safe counter used by gauge for concurrent environments
        // USE CASE: Detect stuck requests; if active count keeps increasing without decreasing = memory leak
        this.activeRequests = registry.gauge("genai.active.requests",
            new AtomicInteger(0));  // Initial value: 0 (no active requests at startup)
    }

    // POST endpoint for chat requests (/api/v1/chat)
    // This method demonstrates instrumentation: metrics collection within business logic
    // PATTERN: Increment on entry, record latency, decrement on exit (finally block)
    @PostMapping("/chat")
    public ChatResponse chat(@RequestBody ChatRequest request) {
        // Increment active requests counter (entered endpoint)
        // Gauge increases; shows how many requests in-flight (for load tracking)
        activeRequests.incrementAndGet();
        
        // Use Timer.record() to measure execution time automatically
        // If any exception occurs, timer still records time before throwing (finally semantics)
        // INTERNALS: Timer records duration (in nanoseconds), converts to seconds, updates histogram
        return responseLatency.record(() -> {  // Start measuring time (creates named lambda context)
            try {
                // Call LLM service (this is where actual processing happens and latency accrues)
                // llmService.generate() orchestrates: tokenization → model inference → response
                var result = llmService.generate(request.message());

                // Record metrics for successful response
                requestCounter.increment();  // Increment total requests (cumulative counter)
                // Track token consumption: OpenAI charges per token; needed for cost analysis
                tokensUsed.increment(result.usage().totalTokens());  // Add tokens from this request to total

                // Build and return response (ChatResponse record with text + sources)
                return new ChatResponse(result.text(), result.sources());
            } catch (Exception e) {
                // Track errors separately by model (helps identify model-specific issues)
                // INSIGHT: If gpt-4o errors > gpt-4, investigate gpt-4o reliability
                Counter.builder("genai.requests.errors")
                    .tag("model", request.model())  // Tag error by which model failed (dimension for analysis)
                    .register(registry).increment();  // Increment error counter for this model
                throw e;  // Re-throw exception for caller to handle (don't swallow errors)
            } finally {
                // Decrement active requests counter (regardless of success/failure)
                // Ensures activeRequests gauge is always accurate (paired increment/decrement)
                // CRITICAL: Finally ensures decrement happens even if exception thrown
                activeRequests.decrementAndGet();
            }
        });
    }
}
```

```yaml
# application.yml — expose /actuator/prometheus endpoint
management:
  endpoints:
    web:
      exposure:
        include: prometheus, health, info
  metrics:
    tags:
      application: genai-api
```

### Prometheus Configuration

```yaml
# prometheus.yml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: "genai-api"
    metrics_path: /actuator/prometheus
    static_configs:
      - targets: ["genai-api:8080"]

  - job_name: "node-exporter"
    static_configs:
      - targets: ["node-exporter:9100"]
```

```yaml
# alerts.yml
groups:
  - name: genai_alerts
    rules:
      - alert: HighLatency
        expr: histogram_quantile(0.95, rate(genai_response_seconds_bucket[5m])) > 10
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "P95 latency > 10s for {{ $labels.endpoint }}"

      - alert: HighErrorRate
        expr: rate(genai_requests_errors_total[5m]) / rate(genai_requests_total[5m]) > 0.05
        for: 2m
        labels:
          severity: critical
        annotations:
          summary: "Error rate > 5%"
```

---

## 17.2 Grafana (Dashboards & Visualization)

```json
{
  "panels": [
    {
      "title": "Request Rate (rpm)",
      "query": "sum(rate(genai_requests_total[5m])) * 60"
    },
    {
      "title": "P50 / P95 / P99 Latency",
      "queries": [
        "histogram_quantile(0.50, rate(genai_response_seconds_bucket[5m]))",
        "histogram_quantile(0.95, rate(genai_response_seconds_bucket[5m]))",
        "histogram_quantile(0.99, rate(genai_response_seconds_bucket[5m]))"
      ]
    },
    {
      "title": "Token Consumption (per minute)",
      "query": "sum(rate(genai_tokens_total[5m])) by (model) * 60"
    },
    {
      "title": "Error Rate %",
      "query": "sum(rate(genai_requests_errors_total[5m])) / sum(rate(genai_requests_total[5m])) * 100"
    }
  ]
}
```

---

## 17.3 Structured Logging (SLF4J + Logstash Encoder)

```java
// Observability: Monitor logs, metrics, and traces
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import net.logstash.logback.argument.StructuredArguments;
import static net.logstash.logback.argument.StructuredArguments.*;

@RestController
public class ChatController {
    private static final Logger log = LoggerFactory.getLogger(ChatController.class);

    @PostMapping("/api/v1/chat")
    public ChatResponse chat(@RequestBody ChatRequest request) {
        log.info("chat_request_received",
            kv("request_id", requestId),
            kv("model", request.model()),
            kv("message_length", request.message().length()));

        var result = llmService.generate(request.message());

        log.info("chat_response_generated",
            kv("request_id", requestId),
            kv("tokens_prompt", result.usage().promptTokens()),
            kv("tokens_completion", result.usage().completionTokens()),
            kv("latency_ms", elapsedMs),
            kv("sources_count", result.sources().size()));

        return new ChatResponse(result.text(), result.sources());
    }
}
```

```xml
<!-- logback-spring.xml — JSON structured logging -->
<configuration>
  <appender name="STDOUT" class="ch.qos.logback.core.ConsoleAppender">
    <encoder class="net.logstash.logback.encoder.LogstashEncoder"/>
  </appender>
  <root level="INFO">
    <appender-ref ref="STDOUT"/>
  </root>
</configuration>
```

### ELK / Kibana Queries (KQL)

```
# Find slow requests
latency_ms > 5000 AND message: "chat_response_generated"

# Find errors for a specific model
level: "ERROR" AND model: "gpt-4o"

# Token-heavy requests
tokens_prompt > 10000
```

---

## 17.4 Datadog (SaaS Observability)

```java
// Observability: Monitor logs, metrics, and traces
import com.timgroup.statsd.NonBlockingStatsDClientBuilder;
import com.timgroup.statsd.StatsDClient;

StatsDClient statsd = new NonBlockingStatsDClientBuilder()
    .hostname("localhost").port(8125).build();

// Custom metrics
statsd.incrementCounter("genai.requests", "model:gpt-4o", "endpoint:chat");
statsd.recordHistogramValue("genai.latency", elapsedMs, "model:gpt-4o");
statsd.recordGaugeValue("genai.active_requests", activeCount);

// APM tracing with dd-java-agent (auto-instrumentation)
// java -javaagent:dd-java-agent.jar -Ddd.service=genai-api -jar app.jar
```

---

## 17.5 ServiceNow Integration (Incident Management)

```java
// Observability: Monitor logs, metrics, and traces
import java.net.http.*;
import com.fasterxml.jackson.databind.ObjectMapper;

public class ServiceNowClient {
    private final HttpClient http = HttpClient.newHttpClient();
    private final ObjectMapper mapper = new ObjectMapper();

    public String createIncident(Map<String, Object> alert) throws Exception {
        var body = mapper.writeValueAsString(Map.of(
            "short_description", "GenAI Alert: " + alert.get("summary"),
            "description", "Severity: %s\nSource: %s"
                .formatted(alert.get("severity"), alert.get("source")),
            "category", "AI/ML",
            "urgency", "critical".equals(alert.get("severity")) ? "1" : "2",
            "assignment_group", "GenAI Platform Team"
        ));

        var request = HttpRequest.newBuilder()
            .uri(URI.create("https://company.service-now.com/api/now/table/incident"))
            .header("Content-Type", "application/json")
            .header("Authorization", "Basic " + Base64.getEncoder()
                .encodeToString((snUser + ":" + snPassword).getBytes()))
            .POST(HttpRequest.BodyPublishers.ofString(body))
            .build();

        var response = http.send(request, HttpResponse.BodyHandlers.ofString());
        return mapper.readTree(response.body()).at("/result/number").asText();
    }
}
```

---

## 17.6 Observability Stack Comparison

| Tool | Type | Strength | Best For |
|---|---|---|---|
| **Prometheus + Micrometer** | Metrics | Time-series, alerting | Spring Boot app & infra metrics |
| **Grafana** | Dashboards | Visualize any data source | Unified dashboards |
| **ELK** | Logs | Full-text search, analytics | Log aggregation |
| **Datadog** | All-in-one SaaS | APM + logs + metrics | Teams wanting managed solution |
| **ServiceNow** | ITSM | Incident workflow | Enterprise ticket management |

---

## Interview Questions & Answers

**Tutor's framing:** Connect these answers to 2026 production reality — compound AI systems, eval gates, and observability — not just textbook definitions.

**Q: What's the difference between metrics, logs, and traces?**
> **Metrics** are aggregated numbers over time — request rate, error %, P99 latency. They tell you *that* something is wrong ("error rate is 15%"). **Logs** are timestamped records of individual events — they tell you *what happened* ("request from user X failed with ConnectionError at 14:32:01"). **Traces** follow a request across multiple services — they tell you *where the bottleneck is* ("the request spent 120ms in retrieval, 330ms waiting for the LLM, 50ms in post-processing"). You need all three: metrics for alerting, logs for diagnosis, traces for root-cause analysis.

**Q: How would you set up monitoring for a RAG system specifically?**
> Beyond standard API monitoring, add GenAI-specific metrics: (1) **Token usage by model/endpoint** — tracks cost. (2) **RAG quality scores** (faithfulness, relevancy) — run async evaluation on sampled requests. (3) **Retrieval metrics**: number of docs retrieved, average similarity score of retrieved docs. (4) **User feedback**: thumbs up/down rate. (5) **Context window usage**: what % of context window is typically used. Track these in Prometheus, visualize in Grafana, alert when quality drops below threshold.

**Q: What is cardinality and why does it matter for Prometheus labels?**
> Cardinality is the number of unique label value combinations. A label like `model` might have 5 values (low cardinality, fine). A label like `user_id` could have 1 million values — that would create 1M separate time series, consuming enormous memory in Prometheus. **Rule of thumb**: never use unbounded values (user IDs, request IDs, full URLs) as Prometheus labels. Keep cardinality under ~10,000 per metric. If you need per-user analysis, use logs (which are event-based, not aggregated by label).

**Q: How do you trace a request across multiple microservices?**
> Use distributed tracing with a correlation ID. (1) The API gateway generates a `trace-id` (UUID) for each request and adds it to headers. (2) Each service passes this header to downstream calls. (3) Each service creates a "span" — a timed segment of work — and reports it with the trace ID to a collector (Jaeger, Zipkin, Datadog). (4) The collector assembles the full trace: you see the entire call tree with timing for each service/operation. OpenTelemetry is the standard SDK for this — use it so you can swap between Jaeger, Datadog, etc. without changing your code.

---

<!-- interview-addendum-2026 -->
### 2026 interview addendum

**Interview must-say:** "I'd split the trace into embed → retrieve → rerank → generate spans and fix the slowest segment first — most RAG regressions are retrieval, not the LLM."

**Q: RAG latency is high — how do you decompose it in a system design answer?**
> Report p50/p95 per stage: query embedding, vector search, rerank, LLM time-to-first-token, total generation. Optimize the dominant segment (often too many chunks sent to the model or missing query embedding cache).

**Q: What GenAI metrics belong on a production dashboard?**
> Faithfulness/relevancy (sampled), retrieval hit rate, avg similarity score, tokens in/out, cost per tenant, p95 end-to-end latency, and thumbs-up/down rate — alert on eval regression, not only HTTP 5xx.

---

<!-- gap-section-2026 -->

## 17.9 LLM-native observability (2026 supplement)

**Tutor's framing:** Generic APM misses retrieval faithfulness — use LLM-aware tracing.

```java
# Langfuse — trace RAG pipeline (conceptual)
Langfuse4j / Micrometer tracing

@Observed / custom span
def rag_query(question: str):
    docs = retriever.invoke(question)  # Logged as span
    answer = llm.invoke(format_prompt(docs, question))
    return answer

```

**LLM-specific metrics to dashboard:** retrieval hit rate, avg similarity score, faithfulness score (sampled), tokens in/out per request, cost USD per tenant, p95 latency by model tier.

**Cost attribution:** Tag every trace with `tenant_id`, `feature`, `model` — finance teams require per-product AI cost reports.

**Next:** [Chapter 18 — Cloud AI Platforms →](18_cloud_platforms.md)

---

<!-- interview-addendum-2026 -->
### 2026 interview addendum

**Interview must-say:** "I'd split the trace into embed → retrieve → rerank → generate spans and fix the slowest segment first — most RAG regressions are retrieval, not the LLM."

**Q: RAG latency is high — how do you decompose it in a system design answer?**
> Report p50/p95 per stage: query embedding, vector search, rerank, LLM time-to-first-token, total generation. Optimize the dominant segment (often too many chunks sent to the model or missing query embedding cache).

**Q: What GenAI metrics belong on a production dashboard?**
> Faithfulness/relevancy (sampled), retrieval hit rate, avg similarity score, tokens in/out, cost per tenant, p95 end-to-end latency, and thumbs-up/down rate — alert on eval regression, not only HTTP 5xx.

---

<!-- gap-section-2026 -->

## 17.9 LLM-native observability (2026 supplement)

**Tutor's framing:** Generic APM misses retrieval faithfulness — use LLM-aware tracing.

```java
# Langfuse — trace RAG pipeline (conceptual)
Langfuse4j / Micrometer tracing

@Observed / custom span
def rag_query(question: str):
    docs = retriever.invoke(question)  # Logged as span
    answer = llm.invoke(format_prompt(docs, question))
    return answer

```

**LLM-specific metrics to dashboard:** retrieval hit rate, avg similarity score, faithfulness score (sampled), tokens in/out per request, cost USD per tenant, p95 latency by model tier.

**Cost attribution:** Tag every trace with `tenant_id`, `feature`, `model` — finance teams require per-product AI cost reports.

**Next:** [Chapter 18 — Cloud AI Platforms →](18_cloud_platforms.md)

---


**Next:** [Chapter 18 — Cloud AI Platforms →](18_cloud_platforms.md)
