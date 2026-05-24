# Chapter 15: REST & SOAP Web APIs

> APIs are how your GenAI services communicate with the world. **REST** dominates modern development; **SOAP** persists in enterprise/legacy systems.

---

## 15.1 REST Principles (Quick Refresher)

| Principle | Meaning | Example |
|---|---|---|
| **Stateless** | Each request contains all needed info | Auth token in every request header |
| **Resource-based** | URLs represent nouns, not verbs | `/api/documents/42` not `/getDocument?id=42` |
| **HTTP methods** | GET=read, POST=create, PUT=replace, PATCH=update, DELETE=remove | |
| **Status codes** | 200 OK, 201 Created, 400 Bad Request, 404 Not Found, 500 Server Error | |

### Building a GenAI REST API (Spring Boot)

```java
// REST/SOAP APIs: Build scalable web services
// This demonstrates a complete REST endpoint for AI chat with optional streaming
import org.springframework.web.bind.annotation.*;
import org.springframework.http.MediaType;
import jakarta.validation.Valid;
import jakarta.validation.constraints.*;
import reactor.core.publisher.Flux;

// ---- Request/Response Records ---- //
// Record for incoming API requests - immutable data carrier with validation
record ChatRequest(
    @NotBlank @Size(max = 4000) String message,  // User message (required, max 4000 chars)
    String conversationId,  // Optional session identifier for conversation context
    @Pattern(regexp = "gpt-4o|gpt-4o-mini") String model,  // Model selection validation
    @DecimalMin("0.0") @DecimalMax("2.0") Double temperature  // Temperature parameter bounds
) {
    // Compact constructor for defaults (like Pydantic __init__)
    ChatRequest {
        if (model == null) model = "gpt-4o";  // Default to GPT-4o if not specified
        if (temperature == null) temperature = 0.7;  // Default temperature if not specified
    }
}

// Record for individual source documents in RAG response
record Source(String document, int page, double relevance) {}

// Record for API response containing answer and metadata
record ChatResponse(String answer, List<Source> sources,
                    String conversationId, int tokensUsed) {}

@RestController  // Annotation marks this as REST endpoint (auto-serializes responses to JSON)
@RequestMapping("/api/v1")  // Base path for all endpoints in this controller
public class ChatController {

    private final VectorStore vectorStore;  // Dependency injection: database of embeddings
    private final LlmService llmService;    // Dependency injection: LLM service wrapper

    public ChatController(VectorStore vectorStore, LlmService llmService) {
        this.vectorStore = vectorStore;
        this.llmService = llmService;
    }

    // POST endpoint for simple (non-streaming) chat requests
    @PostMapping("/chat")
    public ChatResponse chat(@Valid @RequestBody ChatRequest request) {
        // Step 1: Retrieve similar documents from vector store (semantic search)
        // Uses embedding distance to find relevant context
        var docs = vectorStore.similaritySearch(request.message(), 5);

        // Step 2: Generate response using LLM with retrieved documents as context
        // This implements the RAG (Retrieval-Augmented Generation) pattern
        var answer = llmService.generate(request.message(), docs,
            request.model(), request.temperature());

        // Step 3: Transform results into response record
        // Maps retrieved documents to Source records with metadata
        return new ChatResponse(
            answer.text(),  // Generated response text
            docs.stream()  // Convert document list to stream
                .map(d -> new Source(d.metadata().get("file"),  // Extract file name
                    Integer.parseInt(d.metadata().get("page")),  // Extract page number
                    d.score()))  // Extract relevance score
                .toList(),  // Collect into list
            request.conversationId() != null ? request.conversationId() : generateId(),  // Use or generate ID
            answer.tokensUsed()  // Total tokens consumed for billing/monitoring
        );
    }

    // GET endpoint to retrieve individual documents by ID
    @GetMapping("/documents/{docId}")
    public Document getDocument(@PathVariable String docId) {
        // Fetch document by ID, return 404 if not found
        return documentRepository.findById(docId)
            .orElseThrow(() -> new ResponseStatusException(
                HttpStatus.NOT_FOUND, "Document not found"));
    }

    // ---- Streaming endpoint (SSE) ---- //
    // POST endpoint that streams response tokens in real-time
    // MediaType.TEXT_EVENT_STREAM_VALUE signals SSE to browser
    @PostMapping(value = "/chat/stream", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    public Flux<String> chatStream(@Valid @RequestBody ChatRequest request) {
        // Stream tokens from LLM service as they arrive
        // Each token is wrapped in SSE format for browser consumption
        return llmService.stream(request.message())  // Get streaming LLM response
            .map(chunk -> "data: " + chunk + "\n\n")  // Wrap chunk in SSE format
            .concatWithValues("data: [DONE]\n\n");  // Send completion signal at end
    }
}
```

---

## 15.2 API Authentication & Security

```java
// REST/SOAP APIs: Security configuration for protected endpoints
// Implements OAuth2 JWT + rate limiting for API protection
import org.springframework.security.config.annotation.web.builders.HttpSecurity;
import org.springframework.security.oauth2.jwt.JwtDecoder;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration  // Spring configuration class (singleton bean definitions)
public class SecurityConfig {

    // Bean definition for security filter chain
    @Bean
    public SecurityFilterChain filterChain(HttpSecurity http) throws Exception {
        return http
            // Configure authorization rules for endpoints
            .authorizeHttpRequests(auth -> auth
                .requestMatchers("/api/v1/health").permitAll()  // Public health check endpoint
                .requestMatchers("/api/v1/**").authenticated()  // All other /api/v1 endpoints require auth
            )
            // Enable OAuth2 JWT validation for token-based auth
            .oauth2ResourceServer(oauth2 -> oauth2.jwt(jwt -> {}))
            .build();
    }
}

// Rate limiting with Bucket4j + Spring Boot
// Implements token bucket algorithm for request rate limiting
import io.github.bucket4j.*;
import org.springframework.web.filter.OncePerRequestFilter;

public class RateLimitFilter extends OncePerRequestFilter {

    // Map to store rate limit bucket for each client IP
    private final Map<String, Bucket> buckets = new ConcurrentHashMap<>();

    // Create new rate limit bucket with 30 requests per minute
    private Bucket createBucket() {
        return Bucket.builder()
            // 30 requests allowed, refill every 60 seconds (classic rate limit)
            .addLimit(Bandwidth.classic(30, Refill.intervally(30, Duration.ofMinutes(1))))
            .build();
    }

    // Filter executes once per HTTP request
    @Override
    protected void doFilterInternal(HttpServletRequest request,
            HttpServletResponse response, FilterChain chain) throws Exception {
        // Extract client IP address from request
        String clientIp = request.getRemoteAddr();
        // Get or create rate limit bucket for this IP
        Bucket bucket = buckets.computeIfAbsent(clientIp, k -> createBucket());

        // Try to consume one token (request) from bucket
        if (bucket.tryConsume(1)) {
            // Token available - request is within rate limit
            chain.doFilter(request, response);  // Continue processing
        } else {
            // Token bucket empty - rate limit exceeded
            response.setStatus(429);  // HTTP 429: Too Many Requests
            response.getWriter().write("Rate limit exceeded");
        }
    }
}
```

---

## 15.3 SOAP APIs (Legacy Enterprise)

SOAP uses XML over HTTP with a strict contract (WSDL).

```xml
<!-- SOAP Request -->
<soapenv:Envelope xmlns:soapenv="http://schemas.xmlsoap.org/soap/envelope/"
                  xmlns:ai="http://enterprise.com/ai-service">
   <soapenv:Header>
      <ai:AuthToken>abc123</ai:AuthToken>
   </soapenv:Header>
   <soapenv:Body>
      <ai:AnalyzeDocument>
         <ai:DocumentId>DOC-42</ai:DocumentId>
         <ai:AnalysisType>SUMMARY</ai:AnalysisType>
      </ai:AnalyzeDocument>
   </soapenv:Body>
</soapenv:Envelope>
```

### Consuming SOAP in Java (JAX-WS)

```java
// REST/SOAP APIs: Build scalable web services
// Generate client stubs from WSDL
// $ wsimport -keep -p com.enterprise.ai https://enterprise.com/ai-service?wsdl

import com.enterprise.ai.*;

AiService service = new AiServiceService().getAiServicePort();
AnalyzeDocumentResponse result = service.analyzeDocument("DOC-42", "SUMMARY");
System.out.println(result.getSummary());

// Bridge: SOAP backend → REST frontend
@RestController
@RequestMapping("/api/v1")
public class SoapBridgeController {

    private final AiService soapClient;

    @PostMapping("/documents/{docId}/analyze")
    public Map<String, String> analyzeDocument(@PathVariable String docId) {
        var result = soapClient.analyzeDocument(docId, "SUMMARY");
        return Map.of("document_id", docId, "summary", result.getSummary());
    }
}
```

### REST vs SOAP Comparison

| Feature | REST | SOAP |
|---|---|---|
| **Format** | JSON (lightweight) | XML (verbose) |
| **Contract** | OpenAPI/Swagger (optional) | WSDL (mandatory) |
| **Transport** | HTTP only | HTTP, SMTP, TCP |
| **State** | Stateless | Can be stateful |
| **Error handling** | HTTP status codes | Fault elements in XML |
| **Security** | HTTPS + JWT/OAuth2 | WS-Security |
| **When to use** | New projects, web/mobile | Legacy integrations, banking |

---

## 15.4 API Versioning & Documentation

```java
// REST/SOAP APIs: Build scalable web services
import org.springframework.web.bind.annotation.*;

// Version via URL path (most common)
@RestController
@RequestMapping("/api/v1")
class ChatControllerV1 {
    @PostMapping("/chat")
    public Map<String, String> chat(@RequestBody ChatRequest request) {
        return Map.of("answer", "...");
    }
}

@RestController
@RequestMapping("/api/v2")
class ChatControllerV2 {
    @PostMapping("/chat")
    public Map<String, Object> chat(@RequestBody ChatRequest request) {
        return Map.of("answer", "...", "confidence", 0.92, "sources", List.of());
    }
}

// Spring Boot + springdoc-openapi auto-generates OpenAPI docs
// at /swagger-ui.html (Swagger UI) and /v3/api-docs (JSON)
// Just add: implementation 'org.springdoc:springdoc-openapi-starter-webmvc-ui:2.3.0'
```

---

## 15.5 API Integration Patterns for GenAI

```java
// REST/SOAP APIs: Build scalable web services
// Pattern 1: Webhook callback (async processing)
@PostMapping("/api/v1/analyze")
public Map<String, String> analyze(@RequestBody AnalyzeRequest request) {
    String jobId = UUID.randomUUID().toString();
    // Run analysis asynchronously
    CompletableFuture.runAsync(() -> {
        var result = expensiveLlmProcessing(jobId);
        webClient.post().uri(request.callbackUrl())
            .bodyValue(Map.of("job_id", jobId, "result", result))
            .retrieve().toBodilessEntity().block();
    });
    return Map.of("job_id", jobId, "status", "processing");
}

// Pattern 2: Retry with exponential backoff (Resilience4j)
import io.github.resilience4j.retry.annotation.Retry;

@Retry(name = "llmApi", fallbackMethod = "fallback")
public String callLlmApi(String prompt) {
    return webClient.post()
        .uri("https://api.openai.com/v1/chat/completions")
        .header("Authorization", "Bearer " + apiKey)
        .bodyValue(Map.of(
            "model", "gpt-4o",
            "messages", List.of(Map.of("role", "user", "content", prompt))))
        .retrieve()
        .bodyToMono(String.class)
        .block();
}
```

```yaml
# application.yml — Resilience4j retry config
resilience4j:
  retry:
    instances:
      llmApi:
        maxAttempts: 3
        waitDuration: 1s
        enableExponentialBackoff: true
        exponentialBackoffMultiplier: 2
```

---

**Next:** [Chapter 16 — CI/CD Pipelines →](16_cicd_pipelines.md)
