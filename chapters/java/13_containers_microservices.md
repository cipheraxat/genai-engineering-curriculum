# Chapter 13: Containerization & Microservices Architecture

> **Microservices** decompose a monolithic AI app into independently deployable services. **Containers** (Docker) make each service portable and reproducible.

---

## 13.1 Docker for AI Services

```dockerfile
# Dockerfile for a Spring Boot LLM API service
FROM eclipse-temurin:21-jre-alpine

WORKDIR /app
COPY target/llm-api.jar app.jar

# Don't run as root (security best practice)
RUN addgroup -S appgroup && adduser -S appuser -G appgroup
USER appuser

EXPOSE 8080
ENTRYPOINT ["java", "-jar", "app.jar"]
```

### Docker Compose — Full AI Stack

```yaml
version: '3.8'
services:
  api:
    build: ./api
    ports: ["8080:8080"]
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - SPRING_DATA_REDIS_HOST=redis
      - QDRANT_URL=http://qdrant:6333
    depends_on: [redis, qdrant]

  frontend:
    build: ./frontend
    ports: ["3000:3000"]

  redis:
    image: redis:7-alpine
    ports: ["6379:6379"]

  qdrant:
    image: qdrant/qdrant:latest
    ports: ["6333:6333"]
    volumes: [qdrant_data:/qdrant/storage]

volumes:
  qdrant_data:
```

---

## 13.2 Microservice Architecture for GenAI

```
┌─────────┐   ┌──────────────┐   ┌───────────────┐   ┌─────────────┐
│ Frontend │──►│ API Gateway  │──►│ Chat Service  │──►│ LLM Service │
│ (React)  │   │(Spring Cloud)│   │ (Spring Boot) │   │ (vLLM)      │
└─────────┘   └──────┬───────┘   └──────┬────────┘   └─────────────┘
                     │                   │
              ┌──────▼───────┐    ┌──────▼───────┐
              │ Auth Service │    │ RAG Service  │──► Vector DB
              └──────────────┘    └──────────────┘
```

### Spring Boot Microservice

```java
// Microservices: Deploy and scale via containers and orchestration
// Spring Boot REST microservice: orchestrates RAG + LLM services
// ARCHITECTURE: ChatController → RagService (retrieval) → LlmService (generation) → Response
import org.springframework.web.bind.annotation.*;  // REST annotations
import jakarta.validation.Valid;  // Validation annotations
import jakarta.validation.constraints.*;  // Constraint annotations (NotBlank, Size)

// Request record: validated chat input
// VALIDATION: NotBlank (required, non-empty) + Size (max 4000 chars prevents DOS)
record ChatRequest(
    @NotBlank @Size(max = 4000) String message,  // User question (required, max 4000 chars)
    String sessionId  // Optional session ID tracking conversation
) {}

// Response record: source document with metadata
// FIELDS: document name, page number, relevance score
record Source(String document, int page, double relevance) {}

// Response record: LLM answer + source documents
// FIELDS: reply (LLM-generated text), sources (retrieved documents)
record ChatResponse(String reply, List<Source> sources) {}

// REST controller: entry point for chat requests
// @RestController: auto-serializes responses to JSON
// @RequestMapping("/api/v1"): all endpoints under /api/v1/
@RestController
@RequestMapping("/api/v1")  // Base path: /api/v1/
public class ChatController {

    private final RagService ragService;  // Injected service for doc retrieval
    private final LlmService llmService;  // Injected service for LLM generation

    // Constructor: Spring injects dependencies
    // @param ragService: retrieval-augmented generation (vector search)
    // @param llmService: LLM inference (generate, fallback on failure)
    public ChatController(RagService ragService, LlmService llmService) {
        this.ragService = ragService;
        this.llmService = llmService;
    }

    // POST /api/v1/chat: handle chat requests
    // @Valid: activate bean validation (checks ChatRequest constraints: @NotBlank, @Size)
    // @RequestBody: deserialize JSON into ChatRequest record
    // FLOW: Retrieve context → Generate answer → Extract sources → Return response
    @PostMapping("/chat")
    public ChatResponse chat(@Valid @RequestBody ChatRequest request) {
        // Step 1: Retrieve relevant documents from vector database
        // ragService.retrieve() performs semantic search; returns list of DocMatch objects
        var docs = ragService.retrieve(request.message());

        // Step 2: Generate answer using LLM with retrieved context
        // llmService.generate() calls LLM with: question, context (docs), session ID
        // LlmService internally handles: fallback on failure, circuit breaker, retries
        var reply = llmService.generate(request.message(), docs, request.sessionId());

        // Step 3: Convert retrieved docs to Source records (metadata for client)
        // Extract: document name, page number, relevance score from each doc
        var sources = docs.stream()
            .map(d -> new Source(d.source(), d.page(), d.relevance()))  // Transform to Source
            .toList();  // Collect into immutable list

        // Step 4: Return response with answer + sources
        // ChatResponse auto-serialized to JSON: {"reply": "...", "sources": [...]}
        return new ChatResponse(reply, sources);
    }
}
```

---

## 13.3 Kubernetes for AI Workloads

```yaml
# GPU-enabled LLM deployment
apiVersion: apps/v1
kind: Deployment
metadata:
  name: llm-service
spec:
  replicas: 2
  selector:
    matchLabels:
      app: llm-service
  template:
    spec:
      containers:
      - name: vllm
        image: vllm/vllm-openai:latest
        resources:
          limits:
            nvidia.com/gpu: 1
            memory: "32Gi"
        ports:
        - containerPort: 8000
---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: llm-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: llm-service
  minReplicas: 1
  maxReplicas: 10
  metrics:
  - type: Pods
    pods:
      metric:
        name: gpu_utilization
      target:
        type: AverageValue
        averageValue: "70"
```

---

## 13.4 Distributed Architecture Deep Dive

### Service Communication Patterns

| Pattern | When | Example |
|---|---|---|
| **Sync (REST/gRPC)** | Need immediate response | Chat API → LLM service |
| **Async (Message Queue)** | Fire-and-forget, long processing | Document ingestion → Kafka → Embedding service |
| **Event-Driven** | React to state changes | New doc uploaded → trigger re-indexing |

### Service Mesh (Istio/Linkerd)

```yaml
# Retry policy for flaky LLM service
apiVersion: networking.istio.io/v1alpha3
kind: VirtualService
metadata:
  name: llm-service
spec:
  hosts: [llm-service]
  http:
  - route:
    - destination:
        host: llm-service
    retries:
      attempts: 3
      perTryTimeout: 30s
      retryOn: 5xx,reset,connect-failure
    timeout: 90s
```

### Circuit Breaker Pattern (Resilience4j)

```java
// Microservices: Deploy and scale via containers and orchestration
// LLM Service with Circuit Breaker: resilient remote calls with fallback
// PATTERN: Circuit breaker prevents cascading failures in distributed systems
// BEHAVIOR: After N failures, stop calling service temporarily; retry after cooldown
// BENEFIT: Prevents thundering herd; gives remote service time to recover
import io.github.resilience4j.circuitbreaker.annotation.CircuitBreaker;  // @CircuitBreaker annotation
import org.springframework.stereotype.Service;  // Spring service annotation
import org.springframework.web.reactive.function.client.WebClient;  // Reactive HTTP client

import java.util.Map;

@Service  // Spring-managed service; auto-injected into other components
public class LlmService {

    private final WebClient webClient;  // HTTP client for calling remote LLM service

    // Constructor: initialize WebClient pointing to vLLM/LLM service
    // @param builder: WebClient.Builder injected by Spring
    // baseUrl: "http://llm-service:8000" (Kubernetes DNS name + port inside cluster)
    public LlmService(WebClient.Builder builder) {
        // Configure HTTP client with base URL
        // Inside Kubernetes: "llm-service" resolves to LLM pod via DNS
        // Outside Kubernetes: would be "http://localhost:8000" or external IP
        this.webClient = builder.baseUrl("http://llm-service:8000").build();
    }

    // Generate LLM response with circuit breaker fault tolerance
    // @CircuitBreaker: Resilience4j annotation for fault tolerance
    // - name="llm": circuit breaker configuration ("llm" section in application.yml)
    // - fallbackMethod="fallback": method to call if circuit is OPEN or call fails
    // STATES:
    // - CLOSED: normal; calls go through
    // - OPEN: failure threshold exceeded; calls blocked, fallback used (wait 30s before retry)
    // - HALF_OPEN: timeout expired; try 1 test call; if succeeds → CLOSED, if fails → OPEN
    // @param prompt: input prompt for LLM
    // @return: LLM response or fallback message (graceful degradation)
    @CircuitBreaker(name = "llm", fallbackMethod = "fallback")
    public String generate(String prompt) {
        // Make HTTP POST request to LLM service
        return webClient.post()  // HTTP POST
            .uri("/generate")  // Endpoint: POST /generate
            .bodyValue(Map.of("prompt", prompt))  // Request body: {"prompt": "..."}
            .retrieve()  // Get response
            .bodyToMono(String.class)  // Convert response to String (async stream)
            .block();  // Block until response arrives (synchronous wait)
    }

    // Fallback method: called when circuit is OPEN or generate() fails
    // METHOD SIGNATURE MUST MATCH: same parameters + one extra Throwable parameter for exception
    // @param prompt: original prompt (for context in fallback message)
    // @param ex: exception that triggered fallback (not used in this example)
    // @return: fallback message instead of LLM response
    // GRACEFUL DEGRADATION: User sees meaningful message instead of 500 error
    public String fallback(String prompt, Throwable ex) {
        return "Service temporarily unavailable. Please try again shortly.";
    }
}
```

```yaml
# application.yml — Resilience4j config
resilience4j:
  circuitbreaker:
    instances:
      llm:
        failureRateThreshold: 50
        waitDurationInOpenState: 30s
        slidingWindowSize: 10
        minimumNumberOfCalls: 5
```

---

<!-- interview-prep-2026 -->

## Interview Questions & Answers

**Tutor's framing:** Senior loops ask how you'd deploy RAG + inference on Kubernetes — GPU scheduling, secrets, and health checks.

**Q: How do you containerize a RAG microservice stack?**
> Separate images: (1) API gateway / Spring Boot, (2) embedding worker (CPU), (3) optional vLLM inference (GPU). Shared secrets via K8s Secrets or External Secrets Operator — never bake API keys into images. Readiness probe checks vector DB + model loaded.

**Q: How do you request GPUs in Kubernetes for vLLM?**
> Install NVIDIA device plugin; set `resources.limits.nvidia.com/gpu: 1` on the pod; use `nodeSelector` or taints/tolerations for GPU node pools. Embedding workers stay on CPU pools to save GPU budget.

**Q: Liveness vs readiness for an LLM serving pod?**
> **Liveness:** process responds (restart if hung). **Readiness:** model weights loaded, GPU memory allocated, dependency health (vector DB ping). Don't route traffic until readiness passes — cold-start can take minutes.

**Q: How do you scale RAG under load?**
> Horizontally scale stateless API replicas; embedding workers via queue (Redis/SQS); cache query embeddings; vector DB read replicas or sharding. GPU inference scales on queue depth + autoscaling policies, not raw HTTP RPS alone.

---

<!-- gap-section-2026 -->

## 13.5 GPU & secrets for AI workloads (2026 supplement)

**Tutor's framing:** GenAI microservices differ from typical APIs — GPU memory and API keys need special handling.

**Kubernetes GPU node pools:** Label nodes `nvidia.com/gpu=true`; request `resources.limits.nvidia.com/gpu: 1` for vLLM pods. Use separate pools for inference vs embedding workers.

**Secrets:** Never bake `OPENAI_API_KEY` into images — use K8s Secrets, AWS Secrets Manager, or External Secrets Operator. Rotate keys without redeploying app code.

**Health checks:** Liveness = process up; readiness = model loaded + vector DB reachable. Embedding workers should expose queue depth metrics.

**Next:** [Chapter 14 — Infrastructure-as-Code & Cloud Platforms →](14_infrastructure_as_code.md)

---

<!-- gap-section-2026 -->

## 13.5 GPU & secrets for AI workloads (2026 supplement)

**Tutor's framing:** GenAI microservices differ from typical APIs — GPU memory and API keys need special handling.

**Kubernetes GPU node pools:** Label nodes `nvidia.com/gpu=true`; request `resources.limits.nvidia.com/gpu: 1` for vLLM pods. Use separate pools for inference vs embedding workers.

**Secrets:** Never bake `OPENAI_API_KEY` into images — use K8s Secrets, AWS Secrets Manager, or External Secrets Operator. Rotate keys without redeploying app code.

**Health checks:** Liveness = process up; readiness = model loaded + vector DB reachable. Embedding workers should expose queue depth metrics.

**Next:** [Chapter 14 — Infrastructure-as-Code & Cloud Platforms →](14_infrastructure_as_code.md)

---


**Next:** [Chapter 14 — Infrastructure-as-Code & Cloud Platforms →](14_infrastructure_as_code.md)
