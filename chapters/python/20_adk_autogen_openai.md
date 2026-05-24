# Chapter 20: Google ADK, A2A, AutoGen & OpenAI APIs

> **Your tutor's note:** Multi-agent systems are maturing — Google ADK, AutoGen, and OpenAI's agent APIs each offer different orchestration models. Know when agents help vs when a simple chain suffices.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §20.1 | Google Agent Development Kit (ADK) | Google Agent Development Kit (ADK): building agents on Gemini with built-in tool and session management. |
| §20.2 | A2A (Agent-to-Agent) Protocol | A2A (Agent-to-Agent) protocol: standardized messages between autonomous agents across services. |
| §20.3 | AutoGen (Microsoft) | AutoGen (Microsoft): conversational multi-agent patterns with human-in-the-loop. |
| §20.4 | OpenAI APIs | OpenAI APIs: assistants, tool use, structured outputs, and the evolving agent surface area. |

**Prerequisites:** Chapters 3, 4, and 5. Multi-agent systems compose orchestration, tools, and retrieval.




**In production today:** Agent frameworks in 2026 emphasize explicit roles, A2A protocols for agent communication, and tool use via MCP. Multi-agent is powerful but adds latency and debugging complexity — use deliberately.

**Checkpoint:** Compare one AutoGen multi-agent flow with one LangGraph workflow for the same task — note trade-offs.

---

## 20.1 Google Agent Development Kit (ADK)

**Tutor's framing:** Google Agent Development Kit (ADK): building agents on Gemini with built-in tool and session management.

Google ADK is a framework for building AI agents with built-in tool use, multi-agent orchestration, and deployment to Vertex AI.

```python
from google.adk.agents import Agent
from google.adk.tools import google_search, code_execution

# ── Define a single agent ───────────────────────────────────────────────────
# Agent: a self-contained AI entity with a specific role and tools
research_agent = Agent(
    name="researcher",            # Agent's identity (used in multi-agent logs)
    model="gemini-2.0-flash",     # LLM backing this agent
    instruction="You are a research assistant. Search the web for current information.",
    # instruction = system prompt — defines the agent's role and behavior
    tools=[google_search]         # Tools this agent can call (like function calling)
    # When the agent decides to search, ADK calls google_search behind the scenes
)

# .run(): execute the agent — it processes the input, optionally uses tools, returns a response
response = research_agent.run("What are the latest developments in quantum computing?")

# ── Multi-agent orchestration ────────────────────────────────────────────────
from google.adk.agents import SequentialAgent, ParallelAgent

# SequentialAgent: runs agents one after another, passing output to the next
# Pipeline: research → analyze → summarize (each agent builds on the previous one's work)
pipeline = SequentialAgent(
    name="research_pipeline",
    sub_agents=[research_agent, analysis_agent, summary_agent]
)
# The output of research_agent becomes input context for analysis_agent, and so on

# ParallelAgent: runs multiple agents simultaneously and combines their results
# Useful when agents work on independent tasks that don't depend on each other
parallel = ParallelAgent(
    name="multi_research",
    sub_agents=[tech_researcher, market_researcher, competitor_researcher]
)
# All three research agents run at the same time — results are merged at the end
# This is faster than SequentialAgent but agents can't share intermediate results

```

---

## 20.2 A2A (Agent-to-Agent) Protocol

**Tutor's framing:** A2A (Agent-to-Agent) protocol: standardized messages between autonomous agents across services.

Google's open protocol for agents to **discover and communicate** with each other — across organizations and frameworks.

**Key Concepts:**
- **Agent Card** — JSON metadata describing what an agent can do (like an API spec)
- **Task** — A unit of work sent between agents
- **Message** — Communication within a task
- **Artifact** — Files/data produced by a task

```json
// Agent Card (published at /.well-known/agent.json)
// This is the "business card" that lets other agents discover and understand this agent
{
  "name": "Invoice Processor",          // Human-readable agent name
  "description": "Extracts data from invoices and enters into ERP",
  "url": "https://invoices.example.com",  // Where this agent's A2A endpoint lives
  "capabilities": {
    "streaming": true,                    // Supports streaming responses
    "pushNotifications": true             // Can push updates (doesn't need polling)
  },
  "skills": [                             // List of things this agent can do
    {
      "id": "process_invoice",            // Unique skill identifier
      "name": "Process Invoice",
      "description": "Extract fields from an invoice PDF"
      // Other agents use this to decide whether to send this agent a task
    }
  ]
}
```

```python
import httpx

async def send_task_to_agent(agent_url: str, task: dict):
    """Send a task to a remote A2A agent and receive the result."""
    async with httpx.AsyncClient() as client:
        # Step 1: Discover the agent's capabilities by fetching its Agent Card
        # This is like reading an API's OpenAPI spec before calling it
        card = await client.get(f"{agent_url}/.well-known/agent.json")
        # card.json() tells you what skills this agent supports

        # Step 2: Send a task — a unit of work with a message
        # /tasks endpoint: create a new task for the agent to process
        response = await client.post(f"{agent_url}/tasks", json={
            "id": "task-123",  # Unique task identifier
            "message": {
                "role": "user",  # Sender's role (user, agent, system)
                "parts": [{"text": "Process this invoice"}]  # The actual work request
                # "parts" can contain text, files, or structured data
            }
        })
        return response.json()  # Returns task status, progress, and eventually results

```

---

## 20.3 AutoGen (Microsoft)

**Tutor's framing:** AutoGen (Microsoft): conversational multi-agent patterns with human-in-the-loop.

AutoGen enables **multi-agent conversations** where agents debate and collaborate.

```python
from autogen import AssistantAgent, UserProxyAgent, GroupChat, GroupChatManager

# ── Define individual agents ─────────────────────────────────────────────────
# Each agent has its own system message (role) and shares the same LLM backend
coder = AssistantAgent(
    name="Coder",
    llm_config={"model": "gpt-4o"},
    system_message="You write Python code. Always include type hints."
    # This agent's only job: write code based on the task description
)

reviewer = AssistantAgent(
    name="Reviewer",
    llm_config={"model": "gpt-4o"},
    system_message="You review code for bugs, security issues, and best practices."
    # This agent reviews code written by the Coder — provides feedback
)

tester = AssistantAgent(
    name="Tester",
    llm_config={"model": "gpt-4o"},
    system_message="You write comprehensive unit tests for the given code."
    # This agent writes tests to verify the Coder's code works correctly
)

# UserProxyAgent: represents the human user — can execute code on their behalf
user_proxy = UserProxyAgent(
    name="User",
    human_input_mode="NEVER",       # Auto-pilot mode — no human interaction needed
    # "ALWAYS" = human approves every step; "TERMINATE" = human only asked for decisions
    code_execution_config={"work_dir": "output"}  # Where to save/run generated code files
    # The UserProxyAgent can actually execute code — unlike AssistantAgents which only chat
)

# ── Group Chat: agents collaborate in a conversation ─────────────────────────
# GroupChat manages the conversation flow: who speaks next, message history
group_chat = GroupChat(
    agents=[user_proxy, coder, reviewer, tester],  # Participants in the conversation
    messages=[],  # Start with empty history
    max_round=10  # Maximum conversation rounds (prevents infinite loops)
    # Each "round" = one agent speaks → then the next agent responds → etc.
)

# GroupChatManager: the orchestrator that decides which agent speaks next
# It uses an LLM to select the most appropriate next speaker based on the conversation
manager = GroupChatManager(groupchat=group_chat, llm_config={"model": "gpt-4o"})

# ── Start the collaboration ─────────────────────────────────────────────────
user_proxy.initiate_chat(
    manager,
    message="Build a function that validates email addresses with regex"
)
# Conversation flow (automated, no human needed):
# 1. User sends task to Manager
# 2. Manager selects Coder to speak next
# 3. Coder writes Python code → output goes to the conversation
# 4. Manager selects Reviewer → reviews the code, finds issues
# 5. Coder fixes issues → Reviewer approves
# 6. Manager selects Tester → writes unit tests
# 7. Tester runs tests → if they pass, conversation terminates
# 8. If tests fail, cycle repeats: Tester reports failures → Coder fixes → re-test

```

---

## 20.4 OpenAI APIs

**Tutor's framing:** OpenAI APIs: assistants, tool use, structured outputs, and the evolving agent surface area.

### Chat Completions

```python
from openai import OpenAI
client = OpenAI()

# chat.completions.create: the core API — send messages, get a response
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        # "system" message: sets the AI's behavior/persona — applies to the whole conversation
        {"role": "system", "content": "You are a helpful assistant."},
        # "user" message: the actual question or instruction
        {"role": "user", "content": "Explain REST vs GraphQL"}
    ],
    temperature=0.7,  # Controls creativity — 0=deterministic, 2=maximum randomness
    max_tokens=500  # Hard limit on response length (prevents runaway generation)
)
# response.choices[0].message.content contains the model's text response

```

### Function Calling

```python
# Function calling lets the model decide to call YOUR Python functions
# instead of generating text directly
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",  # Function name the model will use
        "description": "Get weather for a city",  # Description tells the model WHEN to call this
        "parameters": {  # JSON Schema defining the function's arguments
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"}
                # The model fills this from the user's request
            },
            "required": ["city"]  # "city" must always be provided
        }
    }
}]

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "What's the weather in Paris?"}],
    tools=tools,  # Tell the model about available tools
    tool_choice="auto"  # "auto": model decides whether to call a tool or respond normally
    # "required": forces the model to ALWAYS call a tool
)

# ── Check if the model decided to call a function ──────────────────────────
# If the model wants to use a tool, it returns a tool_calls list (not text content)
if response.choices[0].message.tool_calls:
    tool_call = response.choices[0].message.tool_calls[0]
    # tool_call.function.name = "get_weather" (the function to call)
    # tool_call.function.arguments = '{"city": "Paris"}' (JSON string of arguments)
    # Your code must then: call get_weather("Paris") and send the result back to the model

```

### Assistants API (Legacy — prefer Responses API)

> **2026 update:** `client.beta.assistants` is **legacy**. New projects should use the **Responses API** and **Agents SDK** (see §20.5 supplement below) with MCP for tools. Keep this section to maintain existing Assistants-based apps only.

```python
# ── Assistants API: OpenAI's managed conversation + tool execution service ──
# Unlike chat.completions (stateless), Assistants API manages:
# - Conversation history (threads)
# - File uploads and processing
# - Tool execution (code interpreter, retrieval, custom functions)

# Create an assistant with a specific role and tools
assistant = client.beta.assistants.create(
    name="Data Analyst",
    instructions="Analyze data and create visualizations.",  # System prompt
    model="gpt-4o",
    tools=[{"type": "code_interpreter"}]  # Built-in tool: runs Python code in a sandbox
)

# Create a thread — a persistent conversation container
thread = client.beta.threads.create()

# Add a message to the thread (like adding a chat message)
client.beta.threads.messages.create(
    thread_id=thread.id,
    role="user",
    content="Analyze this CSV and find trends",
    # attachments: link files to the message — code_interpreter can access these files
    attachments=[{"file_id": "file-abc123", "tools": [{"type": "code_interpreter"}]}]
    # file-abc123 must be uploaded first via client.files.create()
)

# Create a run — this tells the assistant to process the thread and respond
run = client.beta.threads.runs.create(
    thread_id=thread.id, assistant_id=assistant.id
)
# The assistant will: read the message → access the CSV file via code_interpreter
# → write Python analysis code → execute it → return results
# Poll run.status to check if it's "completed", "in_progress", or "failed"

```

### Embeddings & Vision

```python
# ── Embeddings: convert text to vectors ─────────────────────────────────────
response = client.embeddings.create(
    model="text-embedding-3-small",
    # Batch: send multiple texts in one API call (more efficient than individual calls)
    input=["Hello world", "Bonjour le monde"]
)
# response.data[0].embedding → [0.0123, -0.0456, ...]  // 1536-dimensional vector
# These two sentences will have HIGH cosine similarity (same meaning, different language)

# ── Vision: send images to the model ────────────────────────────────────────
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{
        "role": "user",
        # Multi-modal content: mix text and images in one message
        "content": [
            {"type": "text", "text": "What's in this image?"},  # Text instruction
            # image_url: can be a public URL or base64-encoded image data
            {"type": "image_url", "image_url": {"url": "https://example.com/photo.jpg"}}
        ]
    }]
)
# GPT-4o analyzes the image and responds to the text question about it

```

---



<!-- interview-prep-2026 -->

## Interview Questions & Answers

**Tutor's framing:** Know the API landscape — chat.completions vs Responses API vs agents — and when multi-agent adds complexity without value.

**Q: chat.completions vs OpenAI Responses API — when use which?**
> **chat.completions:** stateless, you orchestrate RAG/tools/MCP yourself — maximum control. **Responses API:** built-in tool loop and state — faster agent prototypes. Use completions for production RAG you own; Responses for agentic flows with MCP tools.

**Q: What is the Assistants API status in 2026?**
> Legacy — new projects migrate to Responses API + Agents SDK. Mention migration path in interviews if maintaining older apps.

**Q: When would you use AutoGen or LangGraph over a single agent?**
> When tasks decompose into roles (researcher, coder, reviewer) with clear handoffs. Avoid multi-agent when a single ReAct loop + MCP tools suffices — each agent adds latency, cost, and failure modes.

**Q: How do you debug multi-agent failures in production?**
> Trace every handoff with shared `trace_id`, log tool inputs/outputs (redacted), record token cost per agent, replay failed runs in staging. Langfuse/LangSmith for visual trace replay.

---

<!-- gap-section-2026 -->

## 20.5 OpenAI Responses API & agents (2026 supplement)

**Tutor's framing:** The Assistants API (`client.beta.assistants`) is legacy — new projects use the **Responses API** and **Agents SDK**, with MCP for tools.

```python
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