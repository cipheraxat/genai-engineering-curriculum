# Chapter 20: Google ADK, A2A, AutoGen & OpenAI APIs

> Multi-agent frameworks and API integrations — the building blocks for orchestrating complex GenAI workflows.

---

## 20.1 Google ADK — Java Equivalent with LangChain4j

Google ADK is Python-first. In Java, use **LangChain4j AiServices** for equivalent agent orchestration:

```java
// AutoGen/OpenAI: Build autonomous agents with tool calling
// Simulates Google ADK pattern: agents with tools that can autonomously solve problems
// Agents decide which tools to use based on problem requirements
import dev.langchain4j.service.*;  // AiServices for building AI-powered services
import dev.langchain4j.agent.tool.Tool;  // @Tool decorator for exposing methods to LLM
import java.util.concurrent.CompletableFuture;  // For parallel agent execution

// Define an agent class with tools — LLM can call these methods to solve tasks
// The @Tool annotation exposes methods as capabilities the agent can discover and use
public class SearchTools {
    // @Tool exposes method to LLM: LLM can decide to call this when it needs current information
    // Tool description helps LLM understand when to use this capability
    @Tool("Search the web for current information on a topic")
    String googleSearch(String query) {
        // Implementation: integrate with Google Custom Search API or SerpAPI
        // This returns live search results that augment LLM's knowledge
        // Returns search results that LLM uses to augment its response with current data
        return callSearchApi(query);
    }
}

// Define AI service interface for research agent
// LangChain4j will auto-implement this interface with tool discovery
interface ResearchAgent {
    // System message: sets agent role and capabilities/constraints
    // Defines the persona and guardrails for how the agent should behave
    @SystemMessage("You are a research assistant. Search the web for current information.")
    // User message: the task/question for the agent to research
    // This parameter is filled with the actual research query
    String research(@UserMessage String query);
}

// Create research agent with tools: LLM can decide to call SearchTools methods
// AiServices discovers all @Tool methods in SearchTools and makes them available to LLM
var researchAgent = AiServices.builder(ResearchAgent.class)
    .chatLanguageModel(chatModel)  // Use gpt-4o or equivalent LLM for decision-making
    .tools(new SearchTools())  // Attach tool class (LLM discovers @Tool methods via reflection)
    .build();  // Generate proxy implementation

// Execute research: agent decides whether to use web search based on query
// LLM reasons: "Do I need current information? Yes → call googleSearch()"
String result = researchAgent.research("Latest developments in quantum computing?");

// Sequential pipeline: chain multiple agents where each uses output from previous agent
// Pattern: research → analyze → summarize (output of each feeds into next)
interface AnalysisAgent {
    // Specialized agent for analyzing findings and identifying patterns
    @SystemMessage("You analyze research findings and identify key insights.")
    String analyze(@UserMessage String findings);  // Takes research output as input
}

interface SummaryAgent {
    // Specialized agent for creating concise summaries
    @SystemMessage("You summarize analysis into concise executive summaries.")
    String summarize(@UserMessage String analysis);  // Takes analysis output as input
}

// Chain agents: research → analyze → summarize
// Each agent processes output from previous agent, adding value at each step
String research = researchAgent.research(query);  // Step 1: Gather information
String analysis = analysisAgent.analyze(research);  // Step 2: Analyze findings (takes research as input)
String summary = summaryAgent.summarize(analysis);  // Step 3: Summarize insights (takes analysis as input)

// Parallel execution: run multiple independent research tasks simultaneously
// Useful for gathering data from different perspectives before consolidation
// Each future runs independently in a thread pool
var techFuture = CompletableFuture.supplyAsync(() -> techAgent.research(query));  // Tech perspective async
var marketFuture = CompletableFuture.supplyAsync(() -> marketAgent.research(query));  // Market perspective async
var competitorFuture = CompletableFuture.supplyAsync(() -> competitorAgent.research(query));  // Competitor perspective async

// Wait for all tasks to complete before proceeding
// Blocks until all three agents finish their research
CompletableFuture.allOf(techFuture, marketFuture, competitorFuture).join();
// After join(), all three futures are complete and results can be extracted
```

---

## 20.2 A2A (Agent-to-Agent) Protocol

Google's open protocol for agents to **discover and communicate** with each other — across organizations and frameworks.

**Key Concepts:**
- **Agent Card** — JSON metadata describing what an agent can do (like an API spec)
- **Task** — A unit of work sent between agents
- **Message** — Communication within a task
- **Artifact** — Files/data produced by a task

```json
// Agent Card (published at /.well-known/agent.json)
{
  "name": "Invoice Processor",
  "description": "Extracts data from invoices and enters into ERP",
  "url": "https://invoices.example.com",
  "capabilities": {
    "streaming": true,
    "pushNotifications": true
  },
  "skills": [
    {
      "id": "process_invoice",
      "name": "Process Invoice",
      "description": "Extract fields from an invoice PDF"
    }
  ]
}
```

### A2A Client in Java

```java
// AutoGen/OpenAI: Build autonomous agents with tool calling
// A2A Client implements Google's Agent-to-Agent protocol for inter-agent communication
import java.net.http.*;  // Native Java HTTP client for REST calls
import com.fasterxml.jackson.databind.ObjectMapper;  // JSON serialization/deserialization

public class A2AClient {
    private final HttpClient http = HttpClient.newHttpClient();  // Reusable HTTP client
    private final ObjectMapper mapper = new ObjectMapper();  // JSON mapper

    // Send a task to a remote agent via HTTP, wait for result
    public Map<String, Object> sendTask(String agentUrl, String taskMessage) throws Exception {
        // Step 1: Discover what capabilities the agent exposes
        // Agent publishes /.well-known/agent.json with metadata about skills and capabilities
        var cardReq = HttpRequest.newBuilder()
            .uri(URI.create(agentUrl + "/.well-known/agent.json"))  // Standard A2A discovery endpoint
            .GET().build();
        var cardResponse = http.send(cardReq, HttpResponse.BodyHandlers.ofString());
        var agentCard = mapper.readTree(cardResponse.body());  // Parse agent metadata

        // Step 2: Build task request payload
        // Task structure: unique ID, message with role and text parts (standard A2A format)
        var taskBody = mapper.writeValueAsString(Map.of(
            "id", "task-" + UUID.randomUUID(),  // Generate unique task ID for tracking
            "message", Map.of(
                "role", "user",  // Sender role: user sending task to agent
                "parts", List.of(Map.of("text", taskMessage))  // Message parts: text content
            )
        ));

        // Step 3: Send task to agent's /tasks endpoint
        var taskReq = HttpRequest.newBuilder()
            .uri(URI.create(agentUrl + "/tasks"))  // Agent's task submission endpoint
            .header("Content-Type", "application/json")  // Declare request format
            .POST(HttpRequest.BodyPublishers.ofString(taskBody))  // Send serialized task
            .build();

        // Execute request and get response
        var response = http.send(taskReq, HttpResponse.BodyHandlers.ofString());
        
        // Parse and return result as Map: agent returns task status, results, artifacts
        return mapper.readValue(response.body(), Map.class);
    }
}
```

---

## 20.3 Multi-Agent Collaboration (AutoGen Pattern in Java)

AutoGen (Python) enables multi-agent conversations. Implement the same pattern in Java:

```java
// AutoGen/OpenAI: Build autonomous agents with tool calling
// Multi-agent collaboration: specialized agents work together to solve complex problems
import dev.langchain4j.service.*;  // AI service builder and annotations
import dev.langchain4j.memory.chat.MessageWindowChatMemory;  // Maintains conversation history

// Define specialized agent: Coder writes Java code with quality standards
interface Coder {
    // System message defines role and output constraints
    @SystemMessage("You write Java code. Always include type annotations and Javadoc.")
    String writeCode(@UserMessage String task);  // Returns generated Java code
}

// Define specialized agent: Reviewer examines code for quality/security issues
interface Reviewer {
    @SystemMessage("""
        You review code for bugs, security issues, and best practices.
        Reply with APPROVED if code is production-ready, or list issues to fix.
        """)
    String reviewCode(@UserMessage String code);  // Returns review verdict or issues
}

// Define specialized agent: Tester creates test suite for code
interface Tester {
    @SystemMessage("You write comprehensive JUnit 5 tests for the given code.")
    String writeTests(@UserMessage String code);  // Returns JUnit test code
}

// Create agent instances (each backed by same LLM but different system prompts)
var coder = AiServices.create(Coder.class, chatModel);
var reviewer = AiServices.create(Reviewer.class, chatModel);
var tester = AiServices.create(Tester.class, chatModel);

// Multi-agent collaboration loop: iteratively improve code through review and feedback
public String collaborativeCodeGeneration(String task, int maxRounds) {
    // Step 1: Initial code generation
    String code = coder.writeCode(task);

    // Step 2: Iterative improvement loop: code → review → fix → repeat
    for (int round = 0; round < maxRounds; round++) {
        // Get code review from reviewer agent
        String review = reviewer.reviewCode(code);
        System.out.printf("Round %d review: %s%n", round + 1, review);

        // Check if code is approved (contains APPROVED keyword)
        if (review.toUpperCase().contains("APPROVED")) {
            break;  // Exit loop: code is ready for testing
        }
        
        // Code not approved: ask coder to fix issues based on review feedback
        // Provide both the review issues and original code for context
        code = coder.writeCode(
            "Fix the following issues:\n" + review + "\n\nOriginal code:\n" + code);
    }

    // Step 3: After approval, generate comprehensive tests
    String tests = tester.writeTests(code);
    
    // Return final result: both approved code and its test suite
    return "// === Code ===\n" + code + "\n\n// === Tests ===\n" + tests;
}
```

---

## 20.4 OpenAI APIs (Java SDK)

### Chat Completions

```java
// AutoGen/OpenAI: Build autonomous agents with tool calling
// Direct OpenAI API usage via Java SDK for fine-grained control
import com.openai.client.OpenAIClient;  // Main client for OpenAI API
import com.openai.client.okhttp.OpenAIOkHttpClient;  // HTTP client implementation (OkHttp)
import com.openai.models.*;  // OpenAI model/request/response classes

// Initialize OpenAI client from environment variables (OPENAI_API_KEY required)
OpenAIClient client = OpenAIOkHttpClient.builder().fromEnv().build();

// Build chat completion request with standard structure
var response = client.chat().completions().create(ChatCompletionCreateParams.builder()
    .model(ChatModel.GPT_4O)  // Use gpt-4o model (or gpt-4-turbo for cost savings)
    .addMessage(ChatCompletionMessageParam.ofSystem("You are a helpful assistant."))  // System role: sets behavior
    .addMessage(ChatCompletionMessageParam.ofUser("Explain REST vs GraphQL"))  // User message: the task
    .temperature(0.7)  // Randomness: 0=deterministic, 1=creative; 0.7=balanced
    .maxTokens(500)  // Limit response length to 500 tokens
    .build());

// Extract and print the generated response text
System.out.println(response.choices().getFirst().message().content().orElse(""));
```

### Function Calling (Tool Use)

```java
// AutoGen/OpenAI: Build autonomous agents with tool calling
// Function calling (Tool Use): let LLM decide to call external tools/functions and use results
import com.openai.models.*;  // Chat and function definition models
import com.fasterxml.jackson.databind.JsonNode;

// Build request with tool definitions: tells LLM what tools it can call
var params = ChatCompletionCreateParams.builder()
    .model(ChatModel.GPT_4O)
    .addMessage(ChatCompletionMessageParam.ofUser("What's the weather in Paris?"))  // User task
    .addTool(ChatCompletionTool.builder()  // Define a tool the LLM can use
        .function(FunctionDefinition.builder()
            .name("get_weather")  // Function name LLM can invoke
            .description("Get weather for a city")  // Helps LLM decide when to call
            .parameters(FunctionParameters.builder()
                .putAdditionalProperty("type", JsonValue.from("object"))
                .putAdditionalProperty("properties", JsonValue.from(Map.of(
                    "city", Map.of("type", "string", "description", "City name"))))  // Parameter schema
                .putAdditionalProperty("required", JsonValue.from(List.of("city")))  // Required params
                .build())
            .build())
        .build())
    .build();

// Step 1: LLM decides to use the tool and generates a tool call request
var response = client.chat().completions().create(params);
// Check if LLM chose to call a tool
var toolCall = response.choices().getFirst().message().toolCalls().get().getFirst();
// toolCall.function().name() → "get_weather"
// toolCall.function().arguments() → "{\"city\":\"Paris\"}"

// Step 2: Application executes the requested tool with LLM-provided arguments
String weatherResult = getWeather("Paris");  // Call actual implementation with extracted city

// Step 3: Send tool result back to LLM in a follow-up request
var followUp = ChatCompletionCreateParams.builder()
    .model(ChatModel.GPT_4O)
    .addMessage(ChatCompletionMessageParam.ofAssistant(
        response.choices().getFirst().message()))  // LLM's tool request
    .addMessage(ChatCompletionMessageParam.ofTool(toolCall.id(), weatherResult))  // Tool result
    .build();

// Step 4: LLM generates final answer using the tool result
var finalResponse = client.chat().completions().create(followUp);
// Output: "The weather in Paris is..."
```

### Embeddings

```java
// AutoGen/OpenAI: Build autonomous agents with tool calling
// Embeddings API: convert text to dense vectors for semantic search or clustering
import com.openai.models.*;

// Create embedding request for multiple text inputs
var embResponse = client.embeddings().create(EmbeddingCreateParams.builder()
    .model(EmbeddingModel.TEXT_EMBEDDING_3_SMALL)  // Embedding model: 1536 dims, fast, cost-effective
    .addInput("Hello world")  // First text to embed
    .addInput("Bonjour le monde")  // Second text (French, similar meaning to first)
    .build());

// Extract embedding vectors from response
// Returns vector list for each input, ordered same as input order
List<Double> embedding = embResponse.data().getFirst().embedding();
// embedding → [0.0123, -0.0456, 0.0789, ...]  (1536 values)
// Result: both texts produce similar vectors due to semantic equivalence
```

### Vision

```java
// AutoGen/OpenAI: Build autonomous agents with tool calling
// Vision API: analyze images with gpt-4o (multimodal model)
import com.openai.models.*;  // Chat models, content parts

// Create chat completion request with image content
var visResponse = client.chat().completions().create(ChatCompletionCreateParams.builder()
    .model(ChatModel.GPT_4O)  // gpt-4o supports vision (see image, analyze, describe)
    .addMessage(ChatCompletionMessageParam.ofUser(List.of(
        ContentPart.ofText("What's in this image?"),  // Text question about image
        ContentPart.ofImageUrl("https://example.com/photo.jpg")  // Image URL to analyze
    )))
    .build());

// Extract and print the vision model's response describing the image content
System.out.println(visResponse.choices().getFirst().message().content().orElse(""));
// Returns: description of what's in the image (object detection, scene analysis, etc)
```

---

<!-- interview-prep-2026 -->

## Interview Questions & Answers

**Tutor's framing:** Know the API landscape — chat.completions vs Responses API vs agents — and when multi-agent adds complexity without value.

**Q: chat.completions vs OpenAI Responses API — when use which?**
> **chat.completions:** stateless, you orchestrate RAG/tools/MCP yourself — maximum control. **Responses API:** built-in tool loop and state — faster agent prototypes. Use completions for production RAG you own; Responses for agentic flows with MCP tools.

**Q: What is the Assistants API status in 2026?**
> Legacy — new projects migrate to Responses API + Agents SDK. Mention migration path in interviews if maintaining older apps.

**Q: When would you use AutoGen or LangGraph4j over a single agent?**
> When tasks decompose into roles (researcher, coder, reviewer) with clear handoffs. Avoid multi-agent when a single ReAct loop + MCP tools suffices — each agent adds latency, cost, and failure modes.

**Q: How do you debug multi-agent failures in production?**
> Trace every handoff with shared `trace_id`, log tool inputs/outputs (redacted), record token cost per agent, replay failed runs in staging. Langfuse/LangSmith for visual trace replay.

---

<!-- gap-section-2026 -->

## 20.5 OpenAI Responses API & agents (2026 supplement)

**Tutor's framing:** The Assistants API (`client.beta.assistants`) is legacy — new projects use the **Responses API** and **Agents SDK**, with MCP for tools.

```java
# Responses API — stateful, tool-enabled (2026 pattern)
from openai import OpenAI

client = OpenAI()
response = client.responses.create(
    model="gpt-4o",
    input="What's the weather in Paris?",
    tools=[{"type": "mcp", "server_label": "weather", "server_url": "https://mcp.example.com/sse"}],
)
print(response.output_text)

```

**When to use what:**

| API | Status | Use |
|-----|--------|-----|
| `chat.completions` | Current | Stateless, full control, RAG you manage |
| `responses` | Current | Agentic loops, built-in tool orchestration |
| `beta.assistants` | Legacy | Existing apps only — migrate to Responses |

**Multi-agent observability:** Log every agent handoff with `trace_id`, input/output summary, and latency — debug multi-agent failures by replaying the trace (Langfuse, LangSmith).

**Next:** [Chapter 21 — Enterprise GenAI Use Cases →](21_enterprise_usecases.md)

---

<!-- gap-section-2026 -->

## 20.5 OpenAI Responses API & agents (2026 supplement)

**Tutor's framing:** The Assistants API (`client.beta.assistants`) is legacy — new projects use the **Responses API** and **Agents SDK**, with MCP for tools.

```java
# Responses API — stateful, tool-enabled (2026 pattern)
from openai import OpenAI

client = OpenAI()
response = client.responses.create(
    model="gpt-4o",
    input="What's the weather in Paris?",
    tools=[{"type": "mcp", "server_label": "weather", "server_url": "https://mcp.example.com/sse"}],
)
print(response.output_text)

```

**When to use what:**

| API | Status | Use |
|-----|--------|-----|
| `chat.completions` | Current | Stateless, full control, RAG you manage |
| `responses` | Current | Agentic loops, built-in tool orchestration |
| `beta.assistants` | Legacy | Existing apps only — migrate to Responses |

**Multi-agent observability:** Log every agent handoff with `trace_id`, input/output summary, and latency — debug multi-agent failures by replaying the trace (Langfuse, LangSmith).

**Next:** [Chapter 21 — Enterprise GenAI Use Cases →](21_enterprise_usecases.md)

---


**Next:** [Chapter 21 — Enterprise GenAI Use Cases →](21_enterprise_usecases.md)
