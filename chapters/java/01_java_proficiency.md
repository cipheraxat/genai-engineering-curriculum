ls# Chapter 1: Java Proficiency for GenAI

> **Why Java?** Enterprise-grade performance, type safety, Spring Boot ecosystem, and LangChain4j bring GenAI capabilities to Java with native concurrency (Virtual Threads), structured outputs (records), and production-ready deployments.

---

## 1.1 Async / Parallel LLM Calls

LLM API calls are **I/O-bound**. Java provides multiple concurrency models to fire calls in parallel.

### CompletableFuture (Java 8+)

```java
// CompletableFuture: Non-blocking async pattern for parallel LLM calls
// This pattern allows multiple LLM requests to execute concurrently without blocking,
// improving throughput when dealing with I/O-bound operations like API calls.
import java.util.List;
import java.util.concurrent.CompletableFuture;
import dev.langchain4j.model.openai.OpenAiChatModel;

public class ParallelLLM {
    // Initialize OpenAI model once (reuse for all calls)
    // Using the builder pattern for flexible configuration
    private final OpenAiChatModel model = OpenAiChatModel.builder()
        .apiKey(System.getenv("OPENAI_API_KEY"))  // Load API key from environment variable (never hardcode secrets)
        .modelName("gpt-4o")                       // Use GPT-4 Omni model for best quality
        .build();                                  // Create immutable model instance

    // Generate responses for multiple prompts in parallel
    // @param prompts - List of prompt strings to send to the model
    // @return List of generated responses in the same order as input prompts
    public List<String> generateParallel(List<String> prompts) {
        // Convert each prompt string into an async CompletableFuture that calls the model
        // supplyAsync() = execute concurrently without blocking the main thread
        // Uses the default ForkJoinPool for task execution
        List<CompletableFuture<String>> futures = prompts.stream()
            .map(prompt -> CompletableFuture.supplyAsync(() ->
                model.generate(prompt)))  // Each prompt runs in its own thread-pool task
            .toList();

        // Wait for ALL futures to complete and collect results into a List
        // join() = blocking call on each future (but all are executing in parallel)
        // This ensures all async operations finish before we return
        return futures.stream()
            .map(CompletableFuture::join)  // Join blocks until that future completes
            .toList();                       // Collect completed results into a new List
    }
}
```

### Virtual Threads (Java 21+) — Lightweight threads like Python coroutines

```java
// Virtual Threads: Ultra-lightweight concurrency (1M threads possible)
// Virtual threads are much cheaper than traditional threads, allowing massive parallelism
// without creating expensive OS-level threads. Each virtual thread can be suspended/resumed efficiently.
import java.util.concurrent.Executors;

// try-with-resources: auto-close executor when block exits (ensures resource cleanup)
// Creates a virtual thread executor that launches one thread per task (scalable to millions)
try (var executor = Executors.newVirtualThreadPerTaskExecutor()) {
    // Submit each prompt to executor; returns a Future for each
    // executor.submit() is non-blocking - returns immediately while task runs in background
    var futures = prompts.stream()
        .map(prompt -> executor.submit(() -> model.generate(prompt)))  // Non-blocking submit of async task
        .toList();

    // Wait for all futures to complete and extract their results
    // This transforms Future<String> objects into their actual String values
    var results = futures.stream()
        .map(f -> {
            try { 
                return f.get();  // Blocking: waits for this specific future to complete and returns its value
            }
            catch (Exception e) { 
                throw new RuntimeException(e);  // Wrap checked exception as unchecked
            }
        })
        .toList();  // Collect all responses into a List
}
```

**Key concurrency patterns:**
| Pattern | Use Case |
|---|---|
| `CompletableFuture.supplyAsync()` | Non-blocking single async call |
| `CompletableFuture.allOf()` | Wait for multiple futures |
| `Executors.newVirtualThreadPerTaskExecutor()` | Lightweight threads (Java 21+) |
| `Flux` (Reactor) | Reactive streams for SSE/WebSockets |

---

## 1.2 Streaming (Token-by-Token Output)

Java equivalent of Python generators with `yield` — use callbacks or reactive streams.

### StreamingResponseHandler (LangChain4j)

```java
// Streaming: Token-by-token response handler (like Python yield)
// This pattern allows real-time processing of tokens as they arrive from the LLM,
// enabling reactive UIs and efficient memory usage for long outputs.
import dev.langchain4j.model.openai.OpenAiStreamingChatModel;
import dev.langchain4j.model.StreamingResponseHandler;
import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.model.output.Response;

// Initialize streaming model (different from non-streaming ChatModel)
// Streaming models handle partial responses more efficiently
var streamingModel = OpenAiStreamingChatModel.builder()
    .apiKey(System.getenv("OPENAI_API_KEY"))  // Load API credentials from environment
    .modelName("gpt-4o")                       // GPT-4 Omni for high-quality streaming
    .build();

// Pass a callback handler that processes tokens as they arrive
// The handler implements three callback methods: onNext, onComplete, onError
streamingModel.generate("Write a haiku about AI", new StreamingResponseHandler<AiMessage>() {
    @Override
    public void onNext(String token) {
        // Called immediately when each token arrives from the API stream
        // Tokens are partial strings building up the full response
        System.out.print(token);  // Print token without newline for natural streaming effect
    }

    @Override
    public void onComplete(Response<AiMessage> response) {
        // Called once when all tokens have arrived and stream is closed
        // response object contains metadata like token usage statistics
        System.out.println("\n[Done — " + response.tokenUsage().totalTokenCount() + " tokens]");
    }

    @Override
    public void onError(Throwable error) {
        // Called if the API connection or stream encounters an error
        // Allows for graceful error handling and user feedback
        System.err.println("Error: " + error.getMessage());
    }
});
```

### Spring Boot SSE Streaming Endpoint

```java
// Server-Sent Events: Stream tokens directly to the browser
// SSE provides a simple one-way connection for pushing updates to clients,
// ideal for streaming LLM responses to web UIs without WebSocket complexity.
import org.springframework.web.bind.annotation.*;
import org.springframework.http.MediaType;
import reactor.core.publisher.Flux;  // Reactive stream publisher

@RestController  // Marks this class as a REST endpoint handler (auto-serializes responses)
@RequestMapping("/api/v1")  // Base path for all endpoints in this controller
public class ChatController {

    // POST /api/v1/stream with SSE response format
    // produces = MediaType.TEXT_EVENT_STREAM_VALUE sets the content type for streaming
    @PostMapping(value = "/stream", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    public Flux<String> streamChat(@RequestBody ChatRequest request) {
        // Flux<T> = async stream of T items over time (like Observable/Publisher in reactive libraries)
        // Flux lazily evaluates - doesn't execute until a subscriber connects
        return Flux.create(sink -> {  // sink = entry point to emit items to the stream
            // Call LLM streaming model with callback that feeds tokens to the Flux
            streamingModel.generate(request.getMessage(),
                new StreamingResponseHandler<AiMessage>() {
                    // As each token arrives, push it to the HTTP stream
                    @Override public void onNext(String token) { 
                        sink.next(token);  // Emit token to client via SSE (client receives in real-time)
                    }
                    // When all tokens received, close the stream
                    @Override public void onComplete(Response<AiMessage> r) { 
                        sink.complete();  // Signal stream end to browser
                    }
                    // If error occurs, propagate it to client
                    @Override public void onError(Throwable e) { 
                        sink.error(e);  // Signal error to client (browser handles appropriately)
                    }
                });
        });
    }
}
```

---

## 1.3 Structured Output (Records = Pydantic)

Java records are immutable data carriers — the equivalent of Python's Pydantic `BaseModel` for typed LLM responses.

```java
// Records: Immutable value objects for structured LLM output (Java 16+)
// Like Python Pydantic BaseModel but compile-time validated and type-safe
// Records automatically generate equals(), hashCode(), toString(), and field accessors
public record MovieReview(
    String title,              // Required field - movie title
    String sentiment,          // Expected values: "positive", "negative", "neutral"
    double score,              // Score from 0-10 (normalized relevance metric)
    List<String> keyThemes     // Extract key themes/topics from review
) {}

// Define interface that LLM will call to extract structured data
// LangChain4j will implement this interface to handle LLM calls with structured output
interface ReviewExtractor {
    // @UserMessage: Tell the model what to extract
    // {{review}} = template placeholder replaced at runtime with actual parameter value
    @UserMessage("Analyze this review and extract structured data: {{review}}")
    MovieReview extractReview(@V("review") String review);  // @V() binds parameter to template variable
}

// Build the extractor using AiServices (LangChain4j builder pattern)
// AiServices creates a proxy implementation that handles serialization/deserialization
ReviewExtractor extractor = AiServices.builder(ReviewExtractor.class)
    .chatLanguageModel(model)  // Use the initialized OpenAI model for LLM calls
    .build();  // AiServices generates the implementation automatically

// Call the LLM through the interface; LangChain4j handles serialization
// The LLM returns JSON which is automatically deserialized to MovieReview record
MovieReview review = extractor.extractReview("Inception was mind-bending...");
// LLM returns JSON string like: {"title":"Inception", "sentiment":"positive", "score":9.0, "keyThemes":["dreams","reality"]}
// AiServices deserializes directly to MovieReview record with type safety
System.out.println(review.sentiment());   // "positive" (type-safe - compiler verified)
System.out.println(review.score());       // 9.0 (validated as double - no string parsing needed)
System.out.println(review.keyThemes());   // ["dreams", "reality", "time"] (List<String>)
```

**Why Records matter in GenAI:**
- LLM outputs are unpredictable strings → Records + LangChain4j validates & enforces structure
- OpenAI's function calling returns JSON → Jackson deserializes to records safely
- LangChain4j uses records everywhere for tool definitions and output schemas

### Jackson Validation (equivalent to Pydantic Field validators)

```java
// Jackson Validation: Data validation similar to Pydantic validators
// These annotations automatically validate input at deserialization time
import com.fasterxml.jackson.annotation.JsonProperty;  // JSON serialization hint for field names
import jakarta.validation.constraints.*;  // Bean validation annotations (standard Java)

// Record with validation constraints on each field
// Constraints are checked when deserialized from JSON or parameters
public record LLMConfig(
    @NotBlank String model,  // Cannot be null or empty string (required field)
    @DecimalMin("0.0") @DecimalMax("2.0") double temperature,  // Range validation: 0.0 to 2.0
    @Min(1) @Max(128000) int maxTokens,  // Integer range validation: 1 to 128000 tokens
    @Nullable String systemPrompt  // Explicitly allow null values for this optional field
) {
    // Compact constructor: runs after field assignment, like __post_init__ in Pydantic
    // Used to initialize defaults or perform additional validation
    public LLMConfig {
        // Set default values if fields are not provided or are null
        if (model == null) model = "gpt-4o";  // Default model if not specified
        if (temperature == 0) temperature = 0.7;  // Default temperature (note: 0 is valid, should check != 0)
        if (maxTokens == 0) maxTokens = 1000;  // Default max tokens (note: 0 is valid, should check != 0)
    }
}
```

---

## 1.4 Retry / Resilience (Annotations = Decorators)

Java doesn't have decorators — use **annotations** + Spring AOP or Resilience4j:

```java
// Resilience4j: Retry + Circuit Breaker patterns (Python decorator equivalent)
// These patterns provide fault tolerance: automatically retry failed calls,
// and fail fast if service is experiencing issues (circuit breaker pattern).
import io.github.resilience4j.retry.annotation.Retry;  // Retry on failure
import io.github.resilience4j.circuitbreaker.annotation.CircuitBreaker;  // Fail-fast

@Service  // Spring service component (manages lifecycle and dependencies)
public class LLMService {

    // @Retry: Automatically retry up to 3 times on failure
    // fallbackMethod: Call this method if all retries fail (graceful degradation)
    @Retry(name = "llmRetry", fallbackMethod = "fallbackGenerate")
    // @CircuitBreaker: If too many failures, stop calling and return fast (prevents cascading failures)
    // name = "llmCircuitBreaker" references configuration in application.yml
    @CircuitBreaker(name = "llmCircuitBreaker")
    public String generate(String prompt) {
        // Call LLM model (may fail, will retry automatically if configured)
        // If retry exhaustion occurs, fallbackGenerate will be called instead
        return model.generate(prompt);
    }

    // Fallback method called when all retries fail (or circuit is open/half-open)
    // Method signature must match original: same params + Exception parameter
    // Provides degraded but safe response instead of throwing exception
    private String fallbackGenerate(String prompt, Exception e) {
        // Return degraded response instead of crashing the application
        // This maintains service availability at the cost of reduced functionality
        return "Service temporarily unavailable. Please try again.";
    }
}
```

```yaml
# application.yml — Resilience4j config
resilience4j:
  retry:
    instances:
      llmRetry:
        maxAttempts: 3
        waitDuration: 1s
        exponentialBackoffMultiplier: 2
        retryExceptions:
          - java.net.SocketTimeoutException
          - dev.langchain4j.exception.HttpException
```

---

## 1.5 Resource Management (try-with-resources = Context Managers)

```java
// try-with-resources: Auto-close resources (like Python context manager)
// Ensures cleanup happens automatically even if exceptions occur
// Timer that measures elapsed time and prints on close
public class LLMTimer implements AutoCloseable {  // Marks this as resource for try-with-resources
    private final String label;  // Display label for the timer (identifies which operation)
    private final long start;    // Starting timestamp in nanoseconds (precise timing)

    public LLMTimer(String label) {
        this.label = label;
        this.start = System.nanoTime();  // Record start time in nanoseconds
    }

    @Override
    public void close() {  // Called automatically when block exits (success or exception)
        long elapsed = (System.nanoTime() - start) / 1_000_000;  // Convert nanoseconds to milliseconds
        System.out.printf("%s: %dms%n", label, elapsed);  // Print label and elapsed time formatted
    }
}

// Usage: try-with-resources automatically calls close() at end of block
// Try block ensures cleanup regardless of normal completion or exception
try (var timer = new LLMTimer("LLM call")) {  // Timer starts here (resource acquired)
    String response = model.generate("Hello");  // LLM call happens (may take time)
}  // Timer.close() called automatically when exiting try block, prints elapsed time
// Output: "LLM call: 823ms"
```

---

## 1.6 Type Safety & Data Classes

Java has native static typing — no need for type hints like Python.

```java
// Type-safe record for storing LLM evaluation results
// Compile-time type checking prevents errors at runtime
import java.util.List;

// Immutable record with compile-time typed fields (no type hints needed like Python)
// Each field type is verified at compile time - no runtime type surprises
public record EvalResult(
    double latencyMs,      // Response time in milliseconds (timing metric)
    int tokenCount,        // Total tokens consumed (usage metric)
    double costUsd,        // Estimated cost in USD (billing metric)
    double qualityScore    // Evaluation score (0.0-1.0 normalized)
) {}

// Type-safe functional processing of evaluation results
// Return type is explicitly Map<String, Double> (checked at compile time)
// All operations are verified to produce correct types
Map<String, Double> processResults(List<EvalResult> results) {
    return Map.of(
        // Calculate average latency across all results
        "avg_latency", results.stream()
            .mapToDouble(EvalResult::latencyMs)  // Extract latency field from each result (method reference)
            .average()  // Compute average (returns OptionalDouble)
            .orElse(0),  // Default to 0 if no results (safe navigation)
        // Calculate total cost across all results
        "total_cost", results.stream()
            .mapToDouble(EvalResult::costUsd)  // Extract cost field from each result
            .sum()  // Sum all costs (more efficient than reduce for primitives)
    );
}
```

---

## 1.7 RAG in Java (LangChain4j)

```java
// RAG Pattern in LangChain4j: Retrieve documents, then augment LLM context
// This enables the LLM to reference specific documents for accurate, grounded responses
import dev.langchain4j.data.document.Document;  // Document wrapper with metadata
import dev.langchain4j.data.segment.TextSegment;  // Chunk of document text (for storage)
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;  // Vector store (in-memory)
import dev.langchain4j.model.embedding.AllMiniLmL6V2EmbeddingModel;  // Embedding model

// Create in-memory vector store (use external DB like Pinecone in production for scale)
// InMemoryEmbeddingStore stores vectors in RAM - fast but lost on restart
EmbeddingStore<TextSegment> store = new InMemoryEmbeddingStore<>();
// Initialize embedding model (encodes text to vectors for semantic search)
// Creates embeddings that capture semantic meaning (words with similar meanings cluster together)
EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();

// Step 1: Ingest documents into vector store
// Create document from raw text (can also load from files)
Document doc = Document.from("AI is transforming healthcare...");
// Build ingestion pipeline: converts text → embeddings → stores vectors
// This process makes documents searchable by meaning, not just keywords
EmbeddingStoreIngestor.builder()
    .embeddingModel(embeddingModel)  // Converts text to vectors (embedding step)
    .embeddingStore(store)  // Store the resulting vectors in our vector store
    .build()
    .ingest(doc);  // Execute ingestion (blocks until complete)

// Step 2: Define RAG-powered assistant interface
// LangChain4j uses reflection to implement this interface
interface RAGAssistant {
    String answer(String question);  // Interface for LangChain4j to implement with RAG
}

// Step 3: Build retriever (finds relevant documents for a question)
// Retriever performs semantic similarity search to find relevant context
var retriever = EmbeddingStoreContentRetriever.builder()
    .embeddingStore(store)  // Use our vector store
    .embeddingModel(embeddingModel)  // Same model as ingestion (must match!)
    .maxResults(5)  // Retrieve top 5 most relevant chunks (balance depth vs cost)
    .minScore(0.7)  // Filter by relevance threshold (0-1 scale, higher = more similar)
    .build();

// Step 4: Build RAG assistant (combines retriever + LLM)
// The assistant coordinates: retrieve relevant docs → augment prompt → call LLM
RAGAssistant assistant = AiServices.builder(RAGAssistant.class)
    .chatLanguageModel(model)  // Main LLM for generation (answers questions)
    .contentRetriever(retriever)  // Retrieve relevant docs first (context)
    .build();  // LangChain4j auto-implements RAGAssistant

// Step 5: Use the assistant (retrieves context, then generates answer)
// Flow: retrieve(question) → query LLM with "Answer based on: [documents]" → return answer
String answer = assistant.answer("How is AI used in healthcare?");
```

---

## 1.8 Python ↔ Java Quick Reference

| Concept | Python | Java |
|---|---|---|
| **Async parallel** | `asyncio.gather(*tasks)` | `CompletableFuture` / Virtual Threads |
| **Streaming** | `yield` / `async for` | `StreamingResponseHandler` / `Flux` |
| **Structured output** | `Pydantic BaseModel` | `record` + `AiServices` interface |
| **Validation** | `Field(ge=0, le=10)` | `@Min(0) @Max(10)` (Jakarta) |
| **Retry decorator** | `@retry_on_failure()` | `@Retry` (Resilience4j) |
| **Context manager** | `with` / `@contextmanager` | `try-with-resources` / `AutoCloseable` |
| **Type hints** | `def f(x: str) -> int:` | Native static typing |
| **Data class** | `@dataclass` | `record` (Java 16+) |
| **LLM framework** | LangChain | LangChain4j |
| **Web framework** | FastAPI | Spring Boot (WebFlux) |
| **Package manager** | pip / poetry | Maven / Gradle |

---

## Interview Questions & Answers

**Q: How has AI engineering changed from 2023 to 2026?**
> Early LLM apps were single-prompt demos. Today, production systems are **compound AI**: RAG for fresh knowledge, agents with MCP tools for actions, structured outputs for reliability, and eval/observability for trust. The engineer's job shifted from prompt writing to system design — orchestration, retrieval, validation, and cost control.

**Q: Why is Python the default language for GenAI engineering?**
> Python has first-class SDKs (OpenAI, Anthropic, Google), the dominant orchestration frameworks (LangChain4j, LangGraph4j), ML libraries (PyTorch, Transformers), and the fastest iteration cycle for prototypes that become production. Async Python maps directly to I/O-bound LLM workloads.

**Q: What is the GIL and does it affect async Python?**
> The Global Interpreter Lock (GIL) prevents true multi-threading for CPU-bound tasks. However, async/await is about **concurrency** (not parallelism) — while one coroutine awaits I/O, Python runs another. The GIL is released during I/O waits, so async works perfectly for LLM API calls.

**Q: When would you use `async def` vs. regular `def` for an LLM call?**
> Use `async def` when: the function makes network calls (LLM APIs), DB queries, or file I/O, and you want other code to run concurrently. Use regular `def` for CPU-bound work. Mixing them requires `asyncio.to_thread()` to run sync code without blocking the event loop.

**Q: How would you handle a scenario where you need to process 1000 documents with embeddings but don't want to hit rate limits?**

```java
import asyncio
from asyncio import Semaphore

async def embed_with_rate_limit(texts: list[str], max_concurrent: int = 10) -> list[list[float]]:
    """Process texts in parallel but cap at max_concurrent requests."""
    # Semaphore = a counter-based lock that allows up to N concurrent accesses
    # Semaphore(10) means: at most 10 tasks can hold the semaphore simultaneously
    # When the 11th task tries to acquire it, it BLOCKS until one of the 10 releases
    semaphore = Semaphore(max_concurrent)

    async def embed_one(text: str) -> list[float]:
        # 'async with semaphore' acquires the semaphore (decrements counter)
        # If counter = 0 (10 requests in flight), this PAUSES until one finishes
        # When this function returns, semaphore is released (counter incremented)
        async with semaphore:
            response = await async_client.embeddings.create(
                model="text-embedding-3-small", input=[text]
            )
            return response.data[0].embedding   # The 1536-dimensional embedding vector

    # Create ALL tasks at once — but semaphore ensures only 10 run simultaneously
    # Without the semaphore, all 1000 tasks would launch at once → rate limit error (429)
    tasks = [embed_one(text) for text in texts]

    # gather starts all tasks; semaphore controls how many actually run at any moment
    # Results are returned in the SAME ORDER as tasks (even though they may finish out of order)
    return await asyncio.gather(*tasks)

```

**Q: What's the difference between a generator and an iterator?**
> All generators are iterators, but not all iterators are generators. An iterator is any object implementing `__iter__` and `__next__`. A generator is a function using `yield` — Python auto-creates the iterator object. Generators are simpler to write; iterators give more control (e.g., stateful class with `__next__`).

---

<!-- gap-section-2026 -->

## 1.10 Java Virtual Threads / CompletableFuture patterns for production (2026 supplement)

**Tutor's framing:** Interviewers ask about structured concurrency and connection pooling — not just `asyncio.gather`.

### `asyncio.TaskGroup` (Python 3.11+)

```java
import asyncio

async def fetch_all(prompts: list[str]) -> list[str]:
    results: list[str] = []

    async def one(p: str) -> None:
        r = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": p}],
        )
        results.append(r.choices[0].message.content)

    async with asyncio.TaskGroup() as tg:
        for p in prompts:
            tg.create_task(one(p))
    return results
# TaskGroup cancels siblings on first exception — safer than bare gather for production

```

### httpx connection pooling (Spring Boot + OpenAI)

```java
import httpx
from openai import AsyncOpenAI

# Reuse TCP connections — avoids handshake per request
http_client = httpx.AsyncClient(limits=httpx.Limits(max_connections=100))
client = AsyncOpenAI(http_client=http_client)

```

### Interview must-say phrases

- **`gather`** — parallel I/O when all tasks must complete; order preserved
- **`TaskGroup`** — same, but fail-fast with automatic cancellation
- **`Semaphore(10)`** — cap concurrent API calls to respect rate limits
- **Never block the event loop** — CPU work via `asyncio.to_thread()`

---

**Next:** [Chapter 2 — JavaScript, AJAX & React for AI Apps →](02_javascript_frontend.md)

---


**Next:** [Chapter 2 — JavaScript, AJAX, jQuery & Angular/React →](02_javascript_frontend.md)
