# Chapter 24: MLOps for LLM Applications (Java Edition)

> Traditional MLOps + LLM-specific concerns: prompt versioning, evaluation pipelines, drift detection, and experiment tracking.

---

## 24.1 LLMOps Lifecycle

```
┌─────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│  Data    │───►│  Train/  │───►│ Evaluate │───►│  Deploy  │
│  Prep    │    │ Fine-tune│    │  & Test  │    │          │
└─────────┘    └──────────┘    └──────────┘    └──────┬───┘
     ▲                                                │
     │          ┌──────────┐    ┌──────────┐         │
     └──────────│ Retrain  │◄───│ Monitor  │◄────────┘
                └──────────┘    └──────────┘
```

---

## 24.2 Experiment Tracking (MLflow via REST API)

MLflow provides a REST API that Java applications can use directly, or use the MLflow Java client.

```java
// MLOps: Lifecycle management of ML models in production
// MLflow experiment tracker: record model configs, hyperparameters, and evaluation metrics
// PURPOSE: Track all model experiments; compare performance across versions; reproducibility
import java.net.URI;  // URI for HTTP requests
import java.net.http.HttpClient;  // Native Java HTTP client
import java.net.http.HttpRequest;  // HTTP request builder
import java.net.http.HttpResponse;  // HTTP response handler
import com.fasterxml.jackson.databind.ObjectMapper;  // JSON (de)serialization

import java.util.Map;  // Map for key-value data

/**
 * MLflow experiment tracker using the REST API from Java.
 * ARCHITECTURE: Java app → HTTP → MLflow server → database (stores experiments)
 * WHY: Track all RAG/LLM experiments; compare approaches; find best configuration
 * 
 * MLflow terms:
 * - Experiment: logical grouping of runs (e.g., "rag-optimization")
 * - Run: single execution (config + metrics); each experiment has multiple runs
 * - Parameter: hyperparameter (chunk_size, model_name, etc.); logged once per run
 * - Metric: evaluation result (faithfulness, latency, cost); logged with timestamp
 */
public class MLflowExperimentTracker {

    private final HttpClient httpClient;  // Reusable HTTP client for requests
    private final ObjectMapper objectMapper;  // JSON serialization/deserialization
    private final String mlflowBaseUrl;  // MLflow server URL (e.g., "http://localhost:5000")

    // Constructor: initialize tracker with MLflow server URL
    // @param mlflowBaseUrl: MLflow server endpoint (local or remote)
    public MLflowExperimentTracker(String mlflowBaseUrl) {
        this.httpClient = HttpClient.newHttpClient();  // New reusable HTTP client
        this.objectMapper = new ObjectMapper();  // Jackson ObjectMapper for JSON
        this.mlflowBaseUrl = mlflowBaseUrl;  // Store base URL
    }

    // Create or get experiment by name (idempotent)
    // FUNCTION: Experiment groups related runs; multiple runs per experiment
    // @param name: experiment identifier (e.g., "rag-pipeline-optimization")
    // @return: experiment ID (UUID or integer); used in subsequent calls
    public String getOrCreateExperiment(String name) throws Exception {
        // Construct request body: {"name": "rag-pipeline-optimization"}
        String body = objectMapper.writeValueAsString(Map.of("name", name));
        
        // Build HTTP POST request to MLflow experiments endpoint
        HttpRequest request = HttpRequest.newBuilder()
            .uri(URI.create(mlflowBaseUrl + "/api/2.0/mlflow/experiments/create"))  // MLflow API endpoint
            .header("Content-Type", "application/json")  // JSON payload
            .POST(HttpRequest.BodyPublishers.ofString(body))  // Request body
            .build();

        // Send request and get response
        HttpResponse<String> response = httpClient.send(request,
            HttpResponse.BodyHandlers.ofString());

        // Parse response JSON: {"experiment_id": "123"}
        var result = objectMapper.readTree(response.body());
        return result.get("experiment_id").asText();  // Extract experiment ID
    }

    // Start a new run (recording session) within an experiment
    // FUNCTION: Create a new run to track one model experiment
    // @param experimentId: ID of parent experiment (from getOrCreateExperiment)
    // @param runName: descriptive name for this run (e.g., "hybrid-search-v2")
    // @return: run ID; used for logging params/metrics
    public String startRun(String experimentId, String runName) throws Exception {
        // Construct request body with experiment ID and run name
        String body = objectMapper.writeValueAsString(Map.of(
            "experiment_id", experimentId,
            "run_name", runName
        ));
        
        // Build HTTP POST request to MLflow runs endpoint
        HttpRequest request = HttpRequest.newBuilder()
            .uri(URI.create(mlflowBaseUrl + "/api/2.0/mlflow/runs/create"))  // Create run endpoint
            .header("Content-Type", "application/json")
            .POST(HttpRequest.BodyPublishers.ofString(body))
            .build();

        // Send request and parse response
        HttpResponse<String> response = httpClient.send(request,
            HttpResponse.BodyHandlers.ofString());

        // Extract run ID from nested response: {"run": {"info": {"run_id": "abc123"}}}
        return objectMapper.readTree(response.body())
            .get("run").get("info").get("run_id").asText();
    }

    // Log hyperparameters for a run (one-time recording)
    // FUNCTION: Record configuration choices (chunk_size, model name, etc.)
    // @param runId: run identifier (from startRun)
    // @param params: key-value pairs (e.g., {"embedding_model": "text-embedding-3-small"})
    public void logParams(String runId, Map<String, String> params) throws Exception {
        // Log each parameter individually
        for (var entry : params.entrySet()) {
            // Construct request body for each parameter
            String body = objectMapper.writeValueAsString(Map.of(
                "run_id", runId,
                "key", entry.getKey(),  // Parameter name
                "value", entry.getValue()  // Parameter value
            ));
            
            // Build HTTP POST request to log-parameter endpoint
            HttpRequest request = HttpRequest.newBuilder()
                .uri(URI.create(mlflowBaseUrl + "/api/2.0/mlflow/runs/log-parameter"))  // Log parameter endpoint
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(body))
                .build();
            
            // Send request (fire-and-forget; log all params)
            httpClient.send(request, HttpResponse.BodyHandlers.ofString());
        }
    }

    // Log metrics for a run (timestamped measurements)
    // FUNCTION: Record evaluation results (faithfulness score, latency, cost, etc.)
    // @param runId: run identifier
    // @param metrics: key-value pairs of metric name → value (e.g., {"faithfulness": 0.95})
    public void logMetrics(String runId, Map<String, Double> metrics) throws Exception {
        // Log each metric individually
        for (var entry : metrics.entrySet()) {
            // Construct request body with timestamp
            String body = objectMapper.writeValueAsString(Map.of(
                "run_id", runId,
                "key", entry.getKey(),  // Metric name
                "value", entry.getValue(),  // Metric value
                "timestamp", System.currentTimeMillis()  // Current time (milliseconds since epoch)
            ));
            
            // Build HTTP POST request to log-metric endpoint
            HttpRequest request = HttpRequest.newBuilder()
                .uri(URI.create(mlflowBaseUrl + "/api/2.0/mlflow/runs/log-metric"))  // Log metric endpoint
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(body))
                .build();
            
            // Send request
            httpClient.send(request, HttpResponse.BodyHandlers.ofString());
        }
    }
}

// Usage: Track RAG pipeline optimization experiment
// WORKFLOW: Create experiment → start run → log configs → evaluate → log results
var tracker = new MLflowExperimentTracker("http://localhost:5000");  // Connect to MLflow server

// Step 1: Create/get experiment for RAG optimization
String expId = tracker.getOrCreateExperiment("rag-pipeline-optimization");

// Step 2: Start a new run for hybrid search variant
String runId = tracker.startRun(expId, "hybrid-search-v2");

// Step 3: Log hyperparameters (configuration choices for this run)
// These remain static throughout the run; captured once
tracker.logParams(runId, Map.of(
    "embedding_model", "text-embedding-3-small",  // Which embedding model
    "chunk_size", "1000",  // Document chunk size (characters)
    "chunk_overlap", "200",  // Overlap between chunks
    "retriever_k", "5",  // Top-K results to retrieve
    "reranker", "cross-encoder/ms-marco-MiniLM-L-6-v2",  // Reranking model
    "llm_model", "gpt-4o",  // Which LLM for generation
    "temperature", "0"  // Deterministic generation
));

// Step 4: Evaluate RAG pipeline on test dataset
// evaluateRagPipeline() runs tests, collects metrics (faithfulness, latency, cost, etc.)
Map<String, Double> evalResults = evaluateRagPipeline(testDataset);

// Step 5: Log evaluation results (metrics)
// MLflow timestamps these; multiple log calls create metric history (tracking improvement over time)
tracker.logMetrics(runId, Map.of(
    "faithfulness", evalResults.get("faithfulness"),  // Fraction of claims supported by context
    "answer_relevancy", evalResults.get("answer_relevancy"),  // Answer relevance to question
    "context_precision", evalResults.get("context_precision"),  // Precision of retrieved context
    "avg_latency_ms", evalResults.get("avg_latency_ms"),  // Average response time
    "avg_cost_per_query", evalResults.get("avg_cost_per_query")  // Cost per query
));
```

---

## 24.3 Monitoring in Production

Using **Micrometer** (Spring Boot Actuator) — the Java equivalent of `prometheus_client`.

```java
// MLOps: Lifecycle management of ML models in production
// Micrometer metrics: Monitor LLM performance in production (distributed system observability)
// PURPOSE: Export metrics to Prometheus/Grafana for real-time dashboards and alerting
import io.micrometer.core.instrument.*;  // Micrometer abstractions (Counter, Timer, Gauge, DistributionSummary)
import io.micrometer.prometheusmetrics.PrometheusMeterRegistry;  // Prometheus registry
import org.springframework.stereotype.Service;  // Spring service annotation

// Spring-managed service: monitors all LLM calls
// MeterRegistry injected automatically by Spring; collects metrics
@Service
public class LLMMonitoringService {

    private final Counter llmRequests;  // Total requests (cumulative counter)
    private final Timer llmLatency;  // Response time distribution with percentiles
    private final Counter llmTokens;  // Total tokens consumed (for billing)
    private final DistributionSummary hallucinationScore;  // Hallucination detection scores

    // Constructor: initialize metrics (called by Spring once)
    // MeterRegistry injected by Spring; persistence handled automatically
    // @param registry: global MeterRegistry (auto-wired by Spring)
    public LLMMonitoringService(MeterRegistry registry) {
        // Counter: total LLM requests (incremental only)
        // Tags allow filtering in Grafana: filter by model, status (success/error)
        this.llmRequests = Counter.builder("llm.requests.total")
            .description("Total LLM requests")  // Metric documentation
            .tag("model", "unknown")  // Tag dimension: model name
            .tag("status", "unknown")  // Tag dimension: success/failure status
            .register(registry);  // Register with MeterRegistry

        // Timer: response latency distribution
        // Automatically records: duration, count, min, max, P50, P95, P99
        // Used for SLA monitoring (e.g., "P95 latency < 5 seconds")
        this.llmLatency = Timer.builder("llm.latency")
            .description("LLM response latency")  // Metric documentation
            .register(registry);  // Register with MeterRegistry

        // Counter: total tokens (for cost tracking)
        // Tags distinguish prompt tokens (input) vs completion tokens (output)
        this.llmTokens = Counter.builder("llm.tokens.total")
            .description("Total tokens used")  // Metric documentation
            .register(registry);  // Register with MeterRegistry

        // DistributionSummary: hallucination detection scores
        // Tracks: average, min, max, percentiles of hallucination scores across all requests
        this.hallucinationScore = DistributionSummary.builder("llm.hallucination.score")
            .description("Hallucination detection score")  // Metric documentation
            .register(registry);  // Register with MeterRegistry
    }

    // Monitored LLM call: wraps LLM invocation with performance metrics
    // PATTERN: measure latency, track tokens, record success/failure
    // @param model: ChatLanguageModel instance (OpenAI, Claude, etc.)
    // @param prompt: input prompt text
    // @param modelName: model identifier (e.g., "gpt-4o", "claude-opus") for tagging
    // @return: LLM response text
    public String monitoredLlmCall(ChatLanguageModel model, String prompt, String modelName) {
        // Timer.record(): executes lambda, measures wall-clock time, records in histogram
        // If exception thrown, timer still records time before propagating
        return llmLatency.record(() -> {
            try {
                // Call LLM (this is where latency accrues: network, inference, etc.)
                String response = model.generate(prompt);

                // Success path: increment success counter
                // Tags: model name + status=success
                Counter.builder("llm.requests.total")
                    .tag("model", modelName).tag("status", "success")
                    .register(Metrics.globalRegistry).increment();  // Increment counter

                // Track prompt tokens (input)
                // Approximation: 4 characters ≈ 1 token (rough heuristic)
                Counter.builder("llm.tokens.total")
                    .tag("model", modelName).tag("type", "prompt")  // Distinguish input vs output
                    .register(Metrics.globalRegistry).increment(prompt.length() / 4.0);

                // Track completion tokens (output)
                Counter.builder("llm.tokens.total")
                    .tag("model", modelName).tag("type", "completion")
                    .register(Metrics.globalRegistry).increment(response.length() / 4.0);

                return response;  // Return LLM response to caller

            } catch (Exception e) {
                // Error path: increment error counter
                // Tags: model name + status=error
                // INSIGHT: Error spikes → potential LLM provider issues
                Counter.builder("llm.requests.total")
                    .tag("model", modelName).tag("status", "error")
                    .register(Metrics.globalRegistry).increment();  // Increment error counter
                throw e;  // Re-throw exception (don't swallow)
            }
        });
    }
}
```

**Spring Boot Actuator config** (`application.yml`):

```yaml
management:
  endpoints:
    web:
      exposure:
        include: prometheus, health, metrics
  metrics:
    export:
      prometheus:
        enabled: true
```

Prometheus scrapes `/actuator/prometheus` automatically.

---

## 24.4 A/B Testing LLM Versions

```java
// MLOps: Lifecycle management of ML models in production
// A/B Testing for LLM versions: route users to different models/prompts, measure outcomes
// PURPOSE: Compare model versions in production (e.g., GPT-4o vs GPT-4o-mini, v1 vs v2 prompt)
// BENEFIT: Data-driven decisions on which version to promote to 100%
import dev.langchain4j.model.chat.ChatLanguageModel;  // LLM interface
import dev.langchain4j.model.openai.OpenAiChatModel;  // OpenAI implementation

import java.util.Map;  // Map interface

public class LLMABTest {

    // Record: configuration for one experiment variant (A or B)
    // FIELDS:
    // - model: LLM model identifier (e.g., "gpt-4o", "gpt-4o-mini")
    // - promptVersion: prompt template version (e.g., "v1", "v2") for testing improvements
    // - weight: traffic split (0.5 = 50% of users get this variant)
    record ExperimentConfig(String model, String promptVersion, double weight) {}

    private final Map<String, ExperimentConfig> experiments;  // Variant configs: "control" → config, "treatment" → config
    private final Map<String, ChatLanguageModel> models;  // Initialized LLM clients per variant

    /**
     * Initialize A/B test with experiment configurations.
     * @param experiments: map of variant name → config
     * EXAMPLE:
     * {
     *   "control":   { model: "gpt-4o-mini", promptVersion: "v1", weight: 0.5 },
     *   "treatment": { model: "gpt-4o",      promptVersion: "v2", weight: 0.5 }
     * }
     * Traffic split: 50% control, 50% treatment
     */
    public LLMABTest(Map<String, ExperimentConfig> experiments) {
        this.experiments = experiments;
        this.models = new java.util.HashMap<>();
        
        // Initialize LLM client for each variant
        for (var entry : experiments.entrySet()) {
            // Key: variant name (e.g., "control", "treatment")
            // Value: ExperimentConfig with model name and prompt version
            models.put(entry.getKey(), OpenAiChatModel.builder()
                .apiKey(System.getenv("OPENAI_API_KEY"))  // Load API key from env
                .modelName(entry.getValue().model())  // Use specified model (e.g., gpt-4o-mini or gpt-4o)
                .build());
        }
    }

    // Deterministically assign user to variant based on user ID
    // LOGIC: Hash user ID → assign to variant based on weight proportions
    // BENEFIT: Same user always gets same variant (consistent experience)
    // METHODOLOGY: Hash to 0-99, use cumulative weights to map to variant
    // EXAMPLE: control=0.5 (0-49), treatment=0.5 (50-99) → hash % 100 determines assignment
    // @param userId: unique user identifier (email, UUID, etc.)
    // @return: variant name (e.g., "control" or "treatment")
    public String getVariant(String userId) {
        // Hash user ID to 0-99 range (deterministic bucketing)
        // Math.abs(): ensure non-negative; % 100: buckete into 0-99 range
        int hashVal = Math.abs(userId.hashCode()) % 100;
        
        // Cumulate weights to determine bucket boundaries
        double cumulative = 0;
        for (var entry : experiments.entrySet()) {
            // Add variant weight to cumulative: control (0.5) → 50, then treatment (0.5) → 100
            cumulative += entry.getValue().weight() * 100;
            
            // If hashVal falls in this bucket, return variant name
            if (hashVal < cumulative) {
                return entry.getKey();  // Return variant (e.g., "control")
            }
        }
        
        // Fallback (should not happen if weights sum to 1.0)
        return experiments.keySet().stream().reduce((a, b) -> b).orElseThrow();
    }

    // Run A/B test: get variant for user, call LLM, log experiment
    // @param userId: user identifier (determines A/B assignment)
    // @param prompt: user query/prompt
    // @return: LLM response
    public String run(String userId, String prompt) {
        // Step 1: Determine which variant this user gets
        String variant = getVariant(userId);  // "control" or "treatment" (deterministic)
        
        // Step 2: Get variant configuration
        ExperimentConfig config = experiments.get(variant);
        
        // Step 3: Get LLM client for this variant
        ChatLanguageModel model = models.get(variant);

        // Step 4: Call LLM with selected model
        String response = model.generate(prompt);

        // Step 5: Log experiment (for analytics dashboard)
        logExperiment(userId, variant, config, response);
        
        return response;
    }

    // Log experiment: record which variant user received and response
    // DATA: Used for analytics (measuring impact of variant on user satisfaction, cost, latency)
    // @param userId: user identifier
    // @param variant: which variant ("control" or "treatment")
    // @param config: variant configuration (model, prompt version)
    // @param response: LLM response (text)
    private void logExperiment(String userId, String variant,
                                ExperimentConfig config, String response) {
        // Structured log: userId | variant (which version) | model used | prompt version | response length
        // ANALYSIS: Can compute per-variant metrics (latency, cost, user satisfaction) from logs
        System.out.printf("A/B Test | user=%s variant=%s model=%s prompt=%s response_len=%d%n",
            userId, variant, config.model(), config.promptVersion(), response.length());
    }
}

// Usage: A/B test GPT-4o-mini (cheaper) vs GPT-4o (better quality)
// QUESTION: Can we save money with cheaper model without hurting quality?
// EXPERIMENT: 50/50 split for 1 week; measure user satisfaction, latency, cost
var abTest = new LLMABTest(Map.of(
    "control",   new LLMABTest.ExperimentConfig("gpt-4o-mini", "v1", 0.5),  // Cheap baseline
    "treatment", new LLMABTest.ExperimentConfig("gpt-4o", "v2", 0.5)  // Better quality variant
));

// Route user through A/B test: determines variant → calls LLM → logs result
String response = abTest.run("user-12345", "Explain quantum computing");
```

---

<!-- interview-prep-2026 -->

## Interview Questions & Answers

**Tutor's framing:** LLMOps = versioning model + prompt + index together. Interviewers ask about rollback and drift.

**Q: What three artifacts must you version together in LLMOps?**
> **Model** (or API model ID), **prompt** (registry tag), **index** (embedding model + chunk pipeline version). Deploying new prompt against old index (or vice versa) causes silent quality regression.

**Q: How do you detect retrieval drift in production?**
> Weekly job: compare distribution of retrieval similarity scores and faithfulness vs baseline; alert on >10% shift. Trigger re-index or chunking review when source corpus or embedding model changes.

**Q: Describe an LLM incident rollback runbook.**
> (1) Revert prompt registry to last known good tag, (2) swap vector index alias to previous version, (3) pin model version in gateway, (4) canary verify on golden set, (5) post-mortem — add failing case to eval set.

**Q: What do you log in MLflow for a RAG experiment?**
> embedding_model, chunk_size, overlap, prompt_version, reranker, top_k, eval faithfulness/relevancy scores — enables reproducible comparison across pipeline changes.

---

<!-- gap-section-2026 -->

## 24.5 LLMOps artifacts & rollback (2026 supplement)

**Tutor's framing:** LLMOps tracks three versioned artifacts together: **model**, **prompt**, **index**.

```java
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

**Next:** [Chapter 25 — Security Best Practices →](25_security.md)

---

<!-- gap-section-2026 -->

## 24.5 LLMOps artifacts & rollback (2026 supplement)

**Tutor's framing:** LLMOps tracks three versioned artifacts together: **model**, **prompt**, **index**.

```java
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

**Next:** [Chapter 25 — Security Best Practices →](25_security.md)

---


**Next:** [Chapter 25 — Security Best Practices →](25_security.md)
