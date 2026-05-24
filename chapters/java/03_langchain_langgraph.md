# Chapter 3: LLM Orchestration — LangChain4j & Stateful Agents

> **What is orchestration?** Connecting LLMs to tools, data, and each other in multi-step workflows. LangChain4j provides the building blocks; custom state machines add stateful graphs.

---

## 3.1 LangChain4j Core Concepts

**The 5 Key Abstractions:**
| Abstraction | Purpose | Example |
|---|---|---|
| **Models** | LLM wrappers | `OpenAiChatModel.builder()...build()` |
| **AiServices** | Declarative agent interface | `AiServices.create(Assistant.class, model)` |
| **Tools** | External capabilities | `@Tool` annotated methods |
| **Memory** | Chat history | `MessageWindowChatMemory.withMaxMessages(20)` |
| **RAG** | Document retrieval | `EmbeddingStoreContentRetriever` |

---

## 3.2 AiServices — Declarative LLM Interfaces

```java
// AiServices: Declarative pattern (interface → LangChain4j auto-implements)
// This pattern leverages annotations to define LLM behavior declaratively
import dev.langchain4j.model.openai.OpenAiChatModel;  // OpenAI model wrapper
import dev.langchain4j.service.*;  // Imports: @SystemMessage, @UserMessage, @V annotation

// Step 1: Define interface with message annotations
// LangChain4j will auto-implement this interface using reflection and dynamic proxies
public interface PhysicsExpert {
    // @SystemMessage: Sets system-level context for all calls (role instructions)
    // {{role}} = template placeholder, replaced at runtime with actual value
    @SystemMessage("You are a {{role}}. Be concise.")
    // Method signature: parameters are bound by annotations
    // @V("role") binds the role parameter to the {{role}} template variable
    String answer(@V("role") String role, @UserMessage String question);
}

// Step 2: Initialize the OpenAI chat model instance
// Used for all LLM calls (singleton pattern for efficiency)
var model = OpenAiChatModel.builder()
    .apiKey(System.getenv("OPENAI_API_KEY"))  // Load API key securely from environment
    .modelName("gpt-4o")  // Use GPT-4 Omni model for best quality
    .temperature(0.0)  // Deterministic output (0.0=always same, 1.0=random/creative)
    .build();  // Create immutable model instance (thread-safe)

// Step 3: Create implementation of PhysicsExpert interface
// AiServices uses reflection to generate an implementation at runtime
// The implementation: format prompts → call model → return response
PhysicsExpert expert = AiServices.create(PhysicsExpert.class, model);

// Step 4: Use the expert (calls LLM with system message + question)
// Parameters are substituted into templates before sending to LLM
String result = expert.answer("physicist", "What is entropy?");
// Sends to LLM: "You are a physicist. Be concise." + "What is entropy?"
// LLM processes full prompt and returns answer
```

**Parallel branches (equivalent to RunnableParallel):**
```java
// CompletableFuture: Run multiple LLM operations in parallel
// Enables concurrent execution of independent tasks for better throughput
import java.util.concurrent.CompletableFuture;  // Non-blocking async API

// Create two independent async tasks (both run at same time)
// summaryFuture: Call summarizer in ThreadPool, returns immediately (non-blocking)
// The lambda captures 'text' and executes asynchronously
var summaryFuture = CompletableFuture.supplyAsync(
    () -> summarizer.summarize(text)  // Executed async in thread pool (doesn't block)
);

// keywordFuture: Call extractor in ThreadPool, returns immediately  
// Both tasks now run concurrently without waiting for each other
var keywordFuture = CompletableFuture.supplyAsync(
    () -> extractor.extractKeywords(text)  // Executed async independently
);

// Wait for BOTH futures to complete (blocking operation)
// allOf() waits until all specified futures complete (or any fails)
// join() blocks the current thread until operation is done
CompletableFuture.allOf(summaryFuture, keywordFuture).join();

// Extract results from completed futures
// Both summarize and extractKeywords should be done by now
var result = Map.of(
    "summary", summaryFuture.join(),  // Get summary result (blocks if still computing, usually done)
    "keywords", keywordFuture.join()  // Get keywords result (blocks if still computing, usually done)
);
```

---

## 3.3 Tools & Agents

```java
// Tools & Agents: Define tools, let LLM decide which to call
// This pattern implements the ReAct (Reasoning + Acting) loop
import dev.langchain4j.agent.tool.Tool;  // Tool annotation marks methods as agent tools
import dev.langchain4j.service.AiServices;  // Agent builder

// Step 1: Define available tools as annotated methods
// The agent will inspect this class and discover available capabilities
public class MyTools {

    // @Tool: Exposes method as available tool for agent to call
    // Description helps LLM decide when/if to call this tool (used in model prompt)
    @Tool("Evaluate a math expression. Use standard math syntax.")
    String calculate(String expression) {
        // Use a safe expression evaluator in production (ScriptEngine has security risks)
        // This demonstrates tool functionality - returns result of expression evaluation
        return String.valueOf(new javax.script.ScriptEngineManager()
            .getEngineByName("js").eval(expression));  // Evaluate: "999 * 3" → 2997 (as String)
    }

    // @Tool: Second available tool for database queries
    // Clear description helps LLM understand when to use this tool
    @Tool("Search the product database by product name.")
    String searchDb(String query) {
        // Mock product database (in production, query actual database)
        var products = Map.of("laptop", "$999", "phone", "$699");
        // Return matched product price or "Not found" if query not in database
        return products.getOrDefault(query.toLowerCase(), "Not found");
    }
}

// Step 2: Define agent interface
// LangChain4j will auto-implement this interface
interface Agent {
    String chat(String userMessage);  // Agent receives user message and decides tool usage
}

// Step 3: Build agent with access to tools
// Agent has tools available and can call them based on LLM reasoning
// Agent DECIDES which tool(s) to call based on analyzing user message
Agent agent = AiServices.builder(Agent.class)
    .chatLanguageModel(model)  // Main LLM for reasoning and decision-making
    .tools(new MyTools())  // Available tools (agent discovers methods via reflection)
    .build();  // LangChain4j generates Agent implementation

// Step 4: Use the agent
String result = agent.chat("What's the price of a laptop times 3?");
// Agent reasoning flow:
// 1) Parses question → identifies needs (product price + calculation)
// 2) Decides to call searchDb("laptop") → "$999"
// 3) Decides to call calculate("999 * 3") → "2997"
// 4) Generates response: "The price of 3 laptops is $2,997"
```

---

## 3.4 Memory / Chat History

```java
// Chat Memory: Maintain conversation history across requests
import dev.langchain4j.memory.chat.MessageWindowChatMemory;  // Fixed-size message store
import dev.langchain4j.service.MemoryId;  // Session ID annotation

// Define chatbot interface with memory
interface ChatBot {
    // @MemoryId: Associate conversation with unique session
    String chat(@MemoryId String sessionId, @UserMessage String message);
}

// Build chatbot with memory
ChatBot bot = AiServices.builder(ChatBot.class)
    .chatLanguageModel(model)  // Main LLM
    .chatMemoryProvider(sessionId ->
        MessageWindowChatMemory.withMaxMessages(20))  // Keep last 20 messages
    .build();

// First interaction: chatbot learns name
bot.chat("user-123", "My name is Alice");
// Memory stores: [("user-123", "My name is Alice")]

// Second interaction: chatbot recalls from memory
bot.chat("user-123", "What's my name?");
// LLM sees memory context, responds: "Your name is Alice"
// Each sessionId maintains separate memory
```

---

## 3.5 Stateful Multi-Step Agents (State Machine Pattern)

LangGraph (Python) models agents as state machines. In Java, implement the same pattern:

**Why state machines over plain chains?**
- **Cycles (loops)** — agent can retry or re-evaluate
- **Conditional branching** — different paths based on state
- **Human-in-the-loop** — pause for approval
- **Persistent state** — survive across requests

```java
// State Machine Pattern: Multi-step agent with conditional routing
// Like LangGraph in Python but implemented in Java
import java.util.*;
import java.util.function.Function;  // For state transformations
import java.util.function.UnaryOperator;  // State → State functions

// Step 1: Define the state that flows through the graph
// Immutable record holding all agent data
record AgentState(
    List<String> messages,  // Conversation history
    String nextStep  // Next node to execute: "analyze", "respond", etc.
) {
    // Helper: add messages to state, return new state
    AgentState withMessages(String... newMsgs) {
        var msgs = new ArrayList<>(messages);  // Copy existing messages
        msgs.addAll(List.of(newMsgs));  // Add new messages
        return new AgentState(msgs, nextStep);  // Return new state
    }
    // Helper: set next step
    AgentState withNextStep(String step) {
        return new AgentState(messages, step);
    }
}

// Step 2: Define nodes (state transformations)
// Each node takes state, processes it, returns updated state
UnaryOperator<AgentState> researchNode = state -> {
    String query = state.messages().getLast();  // Get last message
    // Simulate research: add result to messages, set next step to "analyze"
    return state.withMessages("Research results for: " + query).withNextStep("analyze");
};

// Analysis node: takes research output, produces analysis
UnaryOperator<AgentState> analyzeNode = state ->
    state.withMessages("Analysis complete").withNextStep("respond");

// Response node: generates final answer (no nextStep = END)
UnaryOperator<AgentState> respondNode = state ->
    state.withMessages("Here is your answer: ...");

// Step 3: Build graph with routing logic
public class StateGraph<S> {
    // nodes: name → transformation function
    private final Map<String, UnaryOperator<S>> nodes = new LinkedHashMap<>();
    // conditionalEdges: node → router function (decides next node)
    private final Map<String, Function<S, String>> conditionalEdges = new HashMap<>();
    // edges: simple routing (no conditions)
    private final Map<String, String> edges = new HashMap<>();
    private String startNode;  // Initial node

    // Register a node (state transformation)
    public void addNode(String name, UnaryOperator<S> fn) { nodes.put(name, fn); }
    
    // Set starting node
    public void setStart(String name) { startNode = name; }
    
    // Simple edge: always go from A to B
    public void addEdge(String from, String to) { edges.put(from, to); }
    
    // Conditional edge: b state -> next node name
    public void addConditionalEdge(String from, Function<S, String> router) {
        conditionalEdges.put(from, router);
    }

    // Execute graph: start → traverse nodes until END
    public S invoke(S state) {
        String current = startNode;  // Start at designated node
        while (current != null) {
            // Apply current node's transformation
            state = nodes.get(current).apply(state);
            
            // Determine next node
            if (conditionalEdges.containsKey(current)) {
                // Conditional: ask router which node to go to next
                current = conditionalEdges.get(current).apply(state);
            } else {
                // Simple edge or null (END)
                current = edges.get(current);  // null = END graph
            }
        }
        return state;
    }
}

// Step 4: Wire up the graph
var graph = new StateGraph<AgentState>();
graph.addNode("research", researchNode);  // Register nodes
graph.addNode("analyze", analyzeNode);
graph.addNode("respond", respondNode);

graph.setStart("research");  // Start with research node
// Conditional: research node outputs state.nextStep() to decide next node
graph.addConditionalEdge("research", s -> s.nextStep()); // "analyze" or "respond"
// Simple edge: always go from analyze to respond
graph.addEdge("analyze", "respond");
// respond has no edge = END

// Execute the graph
AgentState result = graph.invoke(
    new AgentState(List.of("What is LangGraph?"), ""));  // Initial state
// Flows: research → (conditional) analyze → respond → END
```
```

### Human-in-the-Loop

```java
// Human-in-the-Loop: Pause before sensitive operations for human approval
public class CheckpointGraph<S> extends StateGraph<S> {
    // Set of node names where execution should pause for human review
    private final Set<String> interruptBefore = new HashSet<>();
    // Saved state at checkpoint (for resuming after approval)
    private S checkpoint;

    // Register node as requiring human approval
    public void interruptBefore(String node) { interruptBefore.add(node); }

    @Override
    public S invoke(S state) {
        // Enhanced invoke: pause before certain nodes
        // Save state to database (Redis, DB, etc.) for resumption
        // After human approves: call resume() to continue
        
        // Implementation: before reaching "respond" node, pause
        // Store checkpoint state, return to user
        // User/admin reviews, approves, calls resume()
        // Then: continue from saved checkpoint
        
        return super.invoke(state);
    }

    // Resume execution from last checkpoint
    public S resume() { 
        // Continue graph from saved checkpoint state
        return super.invoke(checkpoint); 
    }
}
```

### State Machine Visual Flow:
```
START → [research] ──condition──→ [analyze] → [respond] → END
                         └────────────────→ [respond] → END
```

---

**Next:** [Chapter 4 — Model Context Protocol (MCP) →](04_model_context_protocol.md)
