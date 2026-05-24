# Chapter 17: Observability & Monitoring (Prometheus, Grafana, ELK, Datadog, ServiceNow)

> **Your tutor's note:** You cannot debug a black box. Observability — metrics, logs, traces — lets you answer 'why did this RAG query fail?' at 3 a.m.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §17.1 | The Three Pillars of Observability | Metrics, logs, and traces — the three pillars applied to GenAI: token usage, retrieval scores, and end-to-end latency. |
| §17.2 | Prometheus (Metrics Collection) | Prometheus collects time-series metrics — scrape your AI API for request rate, errors, and latency histograms. |
| §17.3 | Grafana (Dashboards & Visualization) | Grafana dashboards visualize AI health — p95 latency, cost per hour, and eval score trends. |
| §17.4 | Structured Logging (ELK Stack) | Structured logging (ELK) captures query, retrieved docs, and response for post-incident analysis. |
| §17.5 | Datadog (SaaS Observability — All-in-One) | Datadog SaaS observability — unified metrics, logs, and APM for teams that want managed tooling. |
| §17.6 | ServiceNow Integration (Incident Management) | ServiceNow integration routes AI incidents through enterprise ITSM workflows. |
| §17.7 | OpenTelemetry — Unified Tracing | OpenTelemetry provides vendor-neutral tracing across retrieval, LLM, and tool calls. |
| §17.8 | Observability Stack Comparison | Stack comparison: when to use Prometheus+Grafana vs Datadog vs LangSmith for AI-specific observability. |

**Prerequisites:** Chapter 16 (CI/CD). Observability closes the loop — metrics feed back into pipeline decisions.




**In production today:** LangSmith, Langfuse, Datadog, and OpenTelemetry are how teams trace LLM calls, retrieval quality, latency, and cost in production. Incident response for AI needs the same rigor as any critical service.

**Checkpoint:** Instrument one LLM call with structured logging and one custom Prometheus metric (latency or token count).

---

## 17.1 The Three Pillars of Observability

**Tutor's framing:** Metrics, logs, and traces — the three pillars applied to GenAI: token usage, retrieval scores, and end-to-end latency.

```
1. METRICS   — Numbers over time (request rate, error %, P99 latency)
              "Something is wrong"

2. LOGS      — Timestamped events (structured JSON logs)
              "What happened"

3. TRACES    — Request journey across services (distributed tracing)
              "Where the bottleneck is"

GenAI adds a 4th:
4. QUALITY   — LLM-specific metrics (hallucination rate, faithfulness, token cost)
              "Is the AI actually helpful?"
```

---

## 17.2 Prometheus (Metrics Collection)

**Tutor's framing:** Prometheus collects time-series metrics — scrape your AI API for request rate, errors, and latency histograms.

Prometheus **scrapes** HTTP endpoints that expose metrics in a specific format. It stores time-series data.

### Instrumenting a FastAPI GenAI service

```python
from prometheus_client import Counter, Histogram, Gauge, Summary, generate_latest, CONTENT_TYPE_LATEST
from fastapi import FastAPI, Response, Request
import time

app = FastAPI()

# === Define your metrics ===

# Counter: monotonically increasing count (never decreases)
REQUEST_COUNT = Counter(
    "genai_requests_total",
    "Total requests to GenAI API",
    ["endpoint", "model", "status"]  # Labels — slice by these dimensions
)

# Histogram: distribution of values (great for latency percentiles)
RESPONSE_LATENCY = Histogram(
    "genai_response_seconds",
    "Response time in seconds",
    ["endpoint", "model"],
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]  # Define latency buckets
)

# Counter for token usage (helps you predict monthly costs)
TOKENS_USED = Counter(
    "genai_tokens_total",
    "Total tokens consumed",
    ["model", "type"]  # type = "prompt" or "completion"
)

# Gauge: current value (can go up or down)
ACTIVE_REQUESTS = Gauge(
    "genai_active_requests",
    "Currently processing requests"
)

# Summary: quantiles (alternative to histogram, less flexible)
QUALITY_SCORE = Summary(
    "genai_quality_score",
    "Answer quality score from evaluator",
    ["model"]
)

# === Instrument your endpoint ===

@app.post("/api/v1/chat")
async def chat(request: ChatRequest):
    # Gauge: increment before processing, decrement after — tracks concurrent load
    ACTIVE_REQUESTS.inc()
    # time.perf_counter(): highest-resolution timer available — ideal for latency measurement
    start = time.perf_counter()

    try:
        result = await llm.generate(request.message, model=request.model)

        # .labels() selects the specific time series to update based on tag values
        # Each unique label combination creates a SEPARATE time series in Prometheus
        REQUEST_COUNT.labels(
            endpoint="/chat",
            model=request.model,
            status="success"
        ).inc()   # Increment by 1 (equivalent to .inc(1))

        # Track token usage for cost monitoring — separate counters for input vs output
        TOKENS_USED.labels(model=request.model, type="prompt").inc(result.usage.prompt_tokens)
        TOKENS_USED.labels(model=request.model, type="completion").inc(result.usage.completion_tokens)

        return result

    except Exception as e:
        # Separate counter for errors — lets you compute error rate as:
        #   error_rate = requests{status="error"} / requests{status="success"} + {status="error"}
        REQUEST_COUNT.labels(
            endpoint="/chat",
            model=request.model,
            status="error"
        ).inc()
        raise   # Re-raise the exception so FastAPI returns the error to the client

    finally:
        # 'finally' ALWAYS executes: success, exception, or even if return was called
        elapsed = time.perf_counter() - start
        # Histogram .observe() records a value — Prometheus automatically computes P50/P95/P99
        RESPONSE_LATENCY.labels(endpoint="/chat", model=request.model).observe(elapsed)
        # Decrement gauge: one fewer concurrent request
        ACTIVE_REQUESTS.dec()

# === Expose /metrics for Prometheus to scrape ===
@app.get("/metrics")
async def metrics():
    """Prometheus scrapes this endpoint every 15 seconds (configured in prometheus.yml)."""
    # generate_latest(): converts all registered metrics to Prometheus text format
    # Prometheus expects this exact format — it won't work with JSON
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST  # "text/plain; version=0.0.4; charset=utf-8"
    )

```

### Middleware-based instrumentation (auto-instrument all endpoints)

```python
from starlette.middleware.base import BaseHTTPMiddleware
import time

class PrometheusMiddleware(BaseHTTPMiddleware):
    """Automatically tracks request count and latency for ALL endpoints.
    This wraps every incoming HTTP request without needing per-endpoint code.
    """

    async def dispatch(self, request: Request, call_next):
        # dispatch() is called for every HTTP request that hits the app
        # call_next() passes the request down to the actual route handler
        start = time.perf_counter()

        # Track how many requests are being processed RIGHT NOW
        ACTIVE_REQUESTS.inc()

        # Process the request — this runs the actual endpoint handler
        response = await call_next(request)

        elapsed = time.perf_counter() - start
        # HTTP status codes: < 400 = success, >= 400 = client/server error
        status = "success" if response.status_code < 400 else "error"

        # Record one more request with labels identifying which endpoint was called
        REQUEST_COUNT.labels(
            endpoint=request.url.path,      # e.g., "/api/v1/chat"
            model="N/A",                    # We don't know the model at middleware level
            status=status
        ).inc()

        # Record how long this request took in the latency histogram
        RESPONSE_LATENCY.labels(
            endpoint=request.url.path,
            model="N/A"
        ).observe(elapsed)

        # One fewer active request now that we're sending the response
        ACTIVE_REQUESTS.dec()

        # Add a unique request ID to every response — critical for tracing errors in logs
        # If a user reports an error, they can give us this ID to find the exact log entry
        response.headers["X-Request-ID"] = str(uuid.uuid4())
        return response

# Register the middleware — it wraps ALL endpoints automatically
app.add_middleware(PrometheusMiddleware)

```

### Prometheus Configuration

```yaml
# prometheus.yml
global:
  scrape_interval: 15s      # How often to scrape each target
  evaluation_interval: 15s  # How often to evaluate alert rules

scrape_configs:
  - job_name: "genai-api"
    static_configs:
      - targets: ["genai-api:8000"]   # Your FastAPI service
    metrics_path: /metrics

  - job_name: "node-exporter"          # Host-level metrics (CPU, RAM, disk)
    static_configs:
      - targets: ["node-exporter:9100"]

  - job_name: "gpu-metrics"            # GPU utilization/memory
    static_configs:
      - targets: ["dcgm-exporter:9400"]

# Alert rules
rule_files:
  - "alerts.yml"

alerting:
  alertmanagers:
    - static_configs:
        - targets: ["alertmanager:9093"]
```

```yaml
# alerts.yml — Define alert conditions
groups:
  - name: genai_alerts
    rules:
      # Alert when P95 latency > 10 seconds
      - alert: HighLatency
        expr: histogram_quantile(0.95, rate(genai_response_seconds_bucket[5m])) > 10
        for: 5m                    # Must be true for 5 minutes before firing
        labels:
          severity: warning
        annotations:
          summary: "P95 latency > 10s on {{ $labels.endpoint }}"
          runbook: "https://wiki/runbooks/high-latency"

      # Alert when error rate > 5%
      - alert: HighErrorRate
        expr: |
          rate(genai_requests_total{status="error"}[5m]) / 
          rate(genai_requests_total[5m]) > 0.05
        for: 2m
        labels:
          severity: critical
        annotations:
          summary: "Error rate {{ $value | humanizePercentage }} on GenAI API"

      # Alert when GPU memory > 95%
      - alert: GPUMemoryHigh
        expr: DCGM_FI_DEV_FB_USED / DCGM_FI_DEV_FB_TOTAL > 0.95
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "GPU {{ $labels.gpu }} memory critically high"
      
      # Alert when token cost is spiking
      - alert: TokenCostSpike
        expr: rate(genai_tokens_total[5m]) * 60 > 10000  # > 10K tokens/minute
        for: 3m
        labels:
          severity: warning
        annotations:
          summary: "Unusual token consumption rate detected"
```

---

## 17.3 Grafana (Dashboards & Visualization)

**Tutor's framing:** Grafana dashboards visualize AI health — p95 latency, cost per hour, and eval score trends.

Grafana queries Prometheus and visualizes metrics as dashboards. Key PromQL queries for GenAI:

```promql
# Request rate (requests per minute)
sum(rate(genai_requests_total[5m])) * 60

# P50, P95, P99 Latency
histogram_quantile(0.50, rate(genai_response_seconds_bucket[5m]))
histogram_quantile(0.95, rate(genai_response_seconds_bucket[5m]))
histogram_quantile(0.99, rate(genai_response_seconds_bucket[5m]))

# Error rate percentage
sum(rate(genai_requests_total{status="error"}[5m])) 
/ sum(rate(genai_requests_total[5m])) * 100

# Token consumption per model (per minute)
sum by (model) (rate(genai_tokens_total[5m])) * 60

# Estimated hourly cost (GPT-4o pricing)
(
  sum(rate(genai_tokens_total{type="prompt", model="gpt-4o"}[1h])) * 0.000005 +
  sum(rate(genai_tokens_total{type="completion", model="gpt-4o"}[1h])) * 0.000015
) * 3600

# Active requests (current load)
genai_active_requests
```

```yaml
# docker-compose for full observability stack
version: '3.8'
services:
  prometheus:
    image: prom/prometheus:latest
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml
      - ./alerts.yml:/etc/prometheus/alerts.yml
      - prometheus_data:/prometheus
    ports: ["9090:9090"]
    command:
      - '--config.file=/etc/prometheus/prometheus.yml'
      - '--storage.tsdb.retention.time=30d'  # Keep 30 days of metrics

  grafana:
    image: grafana/grafana:latest
    ports: ["3000:3000"]
    environment:
      GF_SECURITY_ADMIN_PASSWORD: admin
      GF_AUTH_ANONYMOUS_ENABLED: "false"
    volumes:
      - grafana_data:/var/lib/grafana
      - ./grafana/dashboards:/etc/grafana/provisioning/dashboards

  alertmanager:
    image: prom/alertmanager:latest
    ports: ["9093:9093"]
    volumes:
      - ./alertmanager.yml:/etc/alertmanager/alertmanager.yml

volumes:
  prometheus_data:
  grafana_data:
```

---

## 17.4 Structured Logging (ELK Stack)

**Tutor's framing:** Structured logging (ELK) captures query, retrieved docs, and response for post-incident analysis.

### Why structured logging matters

```python
# ❌ BAD: Unstructured log — hard to query, no context
# Cannot be searched by fields, no correlation ID, not parseable by ELK
print(f"Request failed after 2.3 seconds")
logger.error("Chat request failed: connection timeout")

# ✅ GOOD: Structured JSON — searchable, filterable, correlated
import structlog
import uuid

logger = structlog.get_logger()

# structlog.configure() sets up the processing pipeline for ALL log calls
# Each processor transforms the log event before output
structlog.configure(
    processors=[
        # Adds an ISO-format timestamp to every log entry
        structlog.processors.TimeStamper(fmt="iso"),
        # Adds the log level (INFO, ERROR, WARNING) to the event
        structlog.stdlib.add_log_level,
        # Includes stack trace info if the log event has an exception
        structlog.processors.StackInfoRenderer(),
        # Final processor: renders the entire event as a JSON object
        # Output: {"timestamp": "2024-01-01T00:00:00Z", "level": "info", ...}
        structlog.processors.JSONRenderer()  # → JSON output
    ]
)

```

### Logging middleware for FastAPI

```python
# HTTP middleware: wraps EVERY request to add structured logging
@app.middleware("http")
async def logging_middleware(request: Request, call_next):
    """Log every request with structured context (method, path, latency, etc.)."""
    # Generate a unique ID for this request — appears in ALL log entries for this request
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id  # Store for use in endpoint handlers
    start = time.perf_counter()

    # logger.bind() creates a child logger with pre-attached context
    # EVERY log from this logger will automatically include these fields
    req_logger = logger.bind(
        request_id=request_id,     # Correlates all logs for this request
        method=request.method,     # GET, POST, DELETE, etc.
        path=request.url.path,     # /api/v1/chat, /api/v1/documents, etc.
        client_ip=request.client.host  # Source IP address
    )

    req_logger.info("request_received")  # Log: "incoming request" event

    # call_next() runs the actual endpoint handler — this is where the work happens
    response = await call_next(request)

    elapsed_ms = (time.perf_counter() - start) * 1000  # seconds → milliseconds

    # Log the completion event with all the useful context fields
    # In ELK/Kibana, you can filter by: latency_ms > 5000 to find slow requests
    req_logger.info(
        "request_completed",
        status_code=response.status_code,   # 200, 404, 500, etc.
        latency_ms=round(elapsed_ms, 2),     # How long the request took
        response_size=response.headers.get("content-length", "unknown")
    )

    return response

# ── Inside the endpoint: add endpoint-specific context to the logger ──
async def chat(request: ChatRequest):
    # logger.bind() adds fields specific to THIS endpoint
    # The inherited fields (request_id, method, path, client_ip) come from the middleware
    log = logger.bind(
        request_id=request_id,       # Same ID as middleware — ties all logs together
        model=request.model,         # Which LLM model was used (gpt-4o, claude, etc.)
        user_id=current_user["sub"]  # Who made the request (for audit/debugging)
    )
    log.info("chat_request", message_length=len(request.message))

    try:
        result = await llm.generate(request.message)

        # Log key details about the successful response
        # prompt_tokens + completion_tokens = total tokens consumed (for cost tracking)
        log.info(
            "chat_completed",
            prompt_tokens=result.usage.prompt_tokens,     # Tokens sent to the model
            completion_tokens=result.usage.completion_tokens,  # Tokens generated by the model
            latency_ms=elapsed_ms,
            sources_count=len(result.sources)     # How many RAG sources were used
        )
        return result

    except Exception as e:
        log.error(
            "chat_failed",
            error=str(e),               # Human-readable error message
            error_type=type(e).__name__ # e.g., "TimeoutError", "ConnectionError" — filterable!
        )
        raise

```

### Logstash Pipeline (ELK)

```ruby
# logstash.conf
input {
  beats { port => 5044 }              # From Filebeat (reading log files)
  tcp   { port => 5000, codec => json_lines }  # Direct structured JSON logs
}

filter {
  # Parse the JSON log line
  json { source => "message" }
  
  # Add processing for GenAI-specific events
  if [event] == "chat_completed" {
    mutate {
      convert => {
        "prompt_tokens"     => "integer"
        "completion_tokens" => "integer"
        "latency_ms"        => "float"
      }
    }
    
    # Calculate cost per request
    ruby {
      code => "
        prompt = event.get('prompt_tokens').to_f
        completion = event.get('completion_tokens').to_f
        cost = (prompt * 0.000005) + (completion * 0.000015)
        event.set('estimated_cost_usd', cost.round(6))
      "
    }
  }
  
  # Tag slow requests
  if [latency_ms] and [latency_ms] > 5000 {
    mutate { add_tag => ["slow_request"] }
  }
}

output {
  elasticsearch {
    hosts => ["elasticsearch:9200"]
    index => "genai-logs-%{+YYYY.MM.dd}"  # Daily index rotation
    template_name => "genai-logs"
  }
  
  # Also write to stdout for debugging
  stdout { codec => rubydebug }
}
```

### Kibana Queries (KQL)

```
# Find all slow requests (> 5 seconds)
event: "chat_completed" AND latency_ms > 5000

# Find errors for a specific model
event: "chat_failed" AND model: "gpt-4o"

# High token usage requests
prompt_tokens > 10000

# Find requests from a specific user
user_id: "user-alice-123"

# Errors in the last hour (use Kibana time picker)
event: "chat_failed"

# Expensive requests (cost > $0.01)
estimated_cost_usd > 0.01

# Kibana Dashboard ideas:
# - Requests per minute over time (line chart)
# - Error rate % (gauge)
# - Average latency by model (bar chart)
# - Token usage by user (pie chart)
# - Cost per day (area chart)
```

---

## 17.5 Datadog (SaaS Observability — All-in-One)

**Tutor's framing:** Datadog SaaS observability — unified metrics, logs, and APM for teams that want managed tooling.

```python
# StatsD: protocol for sending metrics from apps to monitoring systems
# initialize() connects to the local StatsD agent (e.g., Datadog Agent running on port 8125)
initialize(
    statsd_host="localhost",        # StatsD agent address
    statsd_port=8125,               # Default StatsD port
    api_key=os.getenv("DATADOG_API_KEY")  # API key for authentication
)

# ── APM (Application Performance Monitoring) ────────────────────────────────
# TraceMiddleware auto-instruments FastAPI: creates spans for every request
# This gives you distributed traces without manual code changes
app = FastAPI()
app.add_middleware(TraceMiddleware)

# ── Custom metrics via StatsD ────────────────────────────────────────────────
@app.post("/api/v1/chat")
async def chat(request: ChatRequest):
    # statsd.increment(): increment a counter metric
    # tags are key:value pairs — Datadog indexes them for filtering
    # In Datadog: you can view "genai.requests" and filter by tag model:gpt-4o
    statsd.increment("genai.requests", tags=[
        f"model:{request.model}",
        f"endpoint:chat"
    ])

    start = time.perf_counter()

    try:
        result = await llm.generate(request.message)

        # statsd.histogram(): tracks a distribution of values (like Prometheus Histogram)
        elapsed = (time.perf_counter() - start) * 1000
        statsd.histogram("genai.latency_ms", elapsed, tags=[f"model:{request.model}"])

        # statsd.count(): increment a counter by a specific amount
        # Track token usage: prompt vs. completion separately
        statsd.count("genai.tokens", result.usage.prompt_tokens, tags=["type:prompt", f"model:{request.model}"])
        statsd.count("genai.tokens", result.usage.completion_tokens, tags=["type:completion", f"model:{request.model}"])

        return result

    except Exception as e:
        # Increment error counter with model and error type tags
        statsd.increment("genai.errors", tags=[f"model:{request.model}", f"error:{type(e).__name__}"])
        raise

# ── Distributed tracing with ddtrace ─────────────────────────────────────────
# @tracer.wrap: automatically creates a span for this function call
# service="genai-api": the service name in Datadog (how this service appears)
# resource="chat": the operation/endpoint name
@tracer.wrap(service="genai-api", resource="chat")
async def generate_with_trace(request: ChatRequest):
    span = tracer.current_span()   # Get the span created by @tracer.wrap

    # span.set_tag(): add custom metadata to the trace (visible in Datadog UI)
    span.set_tag("model", request.model)
    span.set_tag("user_id", current_user["sub"])
    span.set_tag("message_length", len(request.message))

    result = await llm.generate(request.message)

    span.set_tag("tokens.prompt", result.usage.prompt_tokens)
    span.set_tag("tokens.completion", result.usage.completion_tokens)
    span.set_tag("sources_count", len(result.sources))

    return result

```

---

## 17.6 ServiceNow Integration (Incident Management)

**Tutor's framing:** ServiceNow integration routes AI incidents through enterprise ITSM workflows.

```python
# AlertManager webhook → auto-create ServiceNow incident
# This endpoint is called by Prometheus AlertManager when an alert fires or resolves
@app.post("/webhook/alertmanager")
async def handle_alert(request: Request):
    """Receives alert payload from Prometheus AlertManager → creates ServiceNow ticket."""
    payload = await request.json()

    # payload["alerts"] is a list of individual alert objects
    for alert in payload.get("alerts", []):
        # "firing" = alert is active (condition is true); "resolved" = condition is now false
        if alert["status"] == "firing":
            await create_servicenow_incident(alert)

async def create_servicenow_incident(alert: dict) -> str:
    """Create a ServiceNow incident ticket when a critical alert fires."""
    severity = alert["labels"].get("severity", "warning")  # Extract severity from Prometheus labels

    # Map Prometheus severity labels to ServiceNow urgency codes (1-4 scale)
    # 1=critical, 2=high, 3=medium, 4=low — lower number = higher priority
    urgency_map = {"critical": "1", "warning": "2", "info": "3"}
    urgency = urgency_map.get(severity, "2")  # Default to "2" (high) if unknown severity

    async with httpx.AsyncClient() as client:
        response = await client.post(
            # ServiceNow Table API endpoint for creating incident records
            "https://company.service-now.com/api/now/table/incident",
            # Basic auth (username + password) for ServiceNow API access
            auth=(SN_USER, SN_PASSWORD),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            json={
                # Short description shown in ticket lists and notifications
                "short_description": f"GenAI Alert: {alert['annotations']['summary']}",
                # Full details: include alert name, severity, source, timestamps
                "description": (
                    f"Alert: {alert['labels']['alertname']}\n"
                    f"Severity: {severity}\n"
                    f"Source: {alert['labels'].get('endpoint', 'unknown')}\n"
                    f"Start time: {alert['startsAt']}\n"
                    f"Runbook: {alert['annotations'].get('runbook', 'N/A')}\n"
                    f"Prometheus URL: {alert.get('generatorURL', '')}"
                ),
                "category": "AI/ML Platform",
                "subcategory": "GenAI Service",
                "urgency": urgency,
                "impact": urgency,  # Impact = same as urgency for automated alerts
                "assignment_group": "GenAI Platform Team",  # Auto-assign to the right team
                # Set the "caller" to a bot account — distinguishes automated tickets from human reports
                "caller_id": "genai-monitoring-bot",
                "u_environment": os.getenv("ENVIRONMENT", "production")
            }
        )

        # ServiceNow returns the incident number (e.g., "INC0012345")
        incident_number = response.json()["result"]["number"]
        logger.info(f"Created ServiceNow incident: {incident_number}")
        return incident_number

# Resolve incident when alert clears
@app.post("/webhook/alertmanager")
async def handle_alert(request: Request):
    payload = await request.json()
    for alert in payload.get("alerts", []):
        if alert["status"] == "resolved":
            # Alert condition is no longer true → close the ServiceNow ticket
            # Find and resolve the corresponding ServiceNow incident
            await resolve_servicenow_incident(
                alert_name=alert["labels"]["alertname"]
            )

```

### Complete Alert → Incident Flow

```
Prometheus Alert → AlertManager → Webhook (your service) → ServiceNow API
        ↓                                                         ↓
    Grafana Dashboard                                    INC ticket created
        ↓                                                         ↓
    PagerDuty / Slack notification                   Auto-assigned to team
```

---

## 17.7 OpenTelemetry — Unified Tracing

**Tutor's framing:** OpenTelemetry provides vendor-neutral tracing across retrieval, LLM, and tool calls.

```python
# OpenTelemetry: vendor-agnostic observability standard
# Unlike Datadog/Prometheus SDKs, OpenTelemetry lets you swap backends (Jaeger, Grafana Tempo, etc.)
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

# TracerProvider: the central registry for all traces in this application
provider = TracerProvider()

# BatchSpanProcessor: buffers spans locally and exports them in batches (more efficient)
# OTLPSpanExporter: sends spans over gRPC to an OpenTelemetry Collector
# The Collector then routes spans to your chosen backend (Jaeger, Datadog, Grafana Tempo, etc.)
provider.add_span_processor(
    BatchSpanProcessor(
        OTLPSpanExporter(endpoint="http://otel-collector:4317")  # gRPC port of OTel Collector
    )
)
# Set the global tracer provider — makes trace.get_tracer() use this provider
trace.set_tracer_provider(provider)

# ── Auto-instrumentation ─────────────────────────────────────────────────────
# FastAPIInstrumentor: automatically creates a span for every HTTP request/response
# No code changes needed — adds trace context headers (traceparent) to responses
FastAPIInstrumentor.instrument_app(app)
# HTTPXClientInstrumentor: automatically traces ALL outbound HTTP calls made by httpx
# This connects spans: your FastAPI endpoint → downstream service call → response
HTTPXClientInstrumentor().instrument()

# Get a tracer — __name__ = "observability" (your module name becomes the service name)
tracer = trace.get_tracer(__name__)

async def rag_pipeline(question: str) -> str:
    """Traced RAG pipeline — every step is visible in Jaeger/Grafana Tempo."""

    # start_as_current_span: creates a span AND makes it the "current" span
    # Any child spans created inside the with block are automatically nested under this parent
    with tracer.start_as_current_span("rag_pipeline") as span:
        # set_attribute: attach metadata to the span (visible in tracing UI)
        span.set_attribute("question.length", len(question))

        # Nested span: "retrieval" is a child of "rag_pipeline"
        with tracer.start_as_current_span("retrieval"):
            docs = await retrieve_documents(question)
            span.set_attribute("docs.count", len(docs))

        # Another child span: "llm_generation" runs after "retrieval"
        with tracer.start_as_current_span("llm_generation") as gen_span:
            answer = await generate_answer(question, docs)
            gen_span.set_attribute("tokens.used", answer.usage.total_tokens)

        return answer.text

# Visual trace in Jaeger/Grafana Tempo:
# rag_pipeline (450ms)
#   ├── retrieval (120ms)     ← easy to see where time is spent
#   └── llm_generation (330ms) ← the bottleneck

```

---

## 17.8 Observability Stack Comparison

**Tutor's framing:** Stack comparison: when to use Prometheus+Grafana vs Datadog vs LangSmith for AI-specific observability.

| Tool | Type | Strength | Best For |
|---|---|---|---|
| **Prometheus** | Metrics | Time-series, alerting, self-hosted | Custom infra & app metrics |
| **Grafana** | Dashboards | Visualize any data source | Unified dashboards across all tools |
| **ELK** | Logs | Full-text search, analytics | Log aggregation and analysis |
| **Datadog** | All-in-one SaaS | APM + logs + metrics + traces | Teams wanting managed, zero-ops solution |
| **OpenTelemetry** | Standard | Vendor-agnostic tracing | Multi-service distributed tracing |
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

**Next:** [Chapter 18 — Cloud AI Platforms →](18_cloud_platforms.md)