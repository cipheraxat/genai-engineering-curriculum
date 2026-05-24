# Chapter 3: LLM Orchestration — LangChain & LangGraph

> **Your tutor's note:** LangChain is the duct tape of GenAI — models, prompts, retrievers, and chains. LangGraph adds stateful agent loops. This is where single LLM calls become workflows.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §3.1 | LangChain Core Concepts | Five abstractions — Models, Prompts, Chains, Retrievers, Tools — appear in every LangChain codebase. |
| §3.2 | LCEL (LangChain Expression Language) — The Pipe Syntax | LCEL pipe syntax (`prompt | llm | parser`) is how modern LangChain composes pipelines. |
| §3.3 | Tools & Agents | Tools turn LLMs into actors. |
| §3.4 | Memory / Chat History | Chat memory (buffer, summary, entity) keeps multi-turn conversations coherent without blowing the context window. |
| §3.5 | Output Parsers | Output parsers convert messy LLM text into typed Python objects — the bridge to Pydantic from Chapter 1. |
| §3.6 | LangGraph — Stateful Multi-Step Agents | LangGraph models agents as graphs with state, cycles, and human-in-the-loop — the 2026 pattern for reliable autonomous workflows. |
| §3.7 | Callbacks & Observability | Callbacks and tracers hook into every step — essential for debugging and the observability you'll ship in Chapter 17. |

**Prerequisites:** Chapter 1 (Python, Pydantic). You'll use LCEL in every RAG and agent chapter after this.




**In production today:** Production AI in 2026 is orchestration: route queries, call tools, maintain memory, and loop until done. LangChain/LangGraph are the most common Python frameworks for this — used in RAG apps, agents, and multi-step pipelines.

**Checkpoint:** Build an LCEL chain that retrieves docs, calls an LLM, and parses structured output — then extend it to a LangGraph agent with a tool.

---

## 3.1 LangChain Core Concepts

**Tutor's framing:** Five abstractions — Models, Prompts, Chains, Retrievers, Tools — appear in every LangChain codebase. Learn the vocabulary first.

**The 5 Key Abstractions:**
| Abstraction | Purpose | Example |
|---|---|---|
| **Models** | LLM wrappers | `ChatOpenAI(model="gpt-4o")` |
| **Prompts** | Template management | `ChatPromptTemplate.from_messages(...)` |
| **Chains** | Sequential pipelines | `prompt \| llm \| parser` |
| **Retrievers** | Fetch relevant docs | `vectorstore.as_retriever()` |
| **Tools** | External capabilities | `TavilySearchResults()` |

### Why LangChain over plain OpenAI SDK?

```python
# Without LangChain — hard-coded, provider-specific, hard to test
from openai import OpenAI
client = OpenAI()

def answer_question(question, context_docs):
    context = "\n".join(d["content"] for d in context_docs)
    # Directly calls OpenAI — to switch to Anthropic you'd rewrite everything
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "Answer based on context only."},
            {"role": "user", "content": f"Context: {context}\nQuestion: {question}"}
        ]
    )
    return response.choices[0].message.content

# With LangChain — composable, swappable, and observable
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ChatPromptTemplate: a reusable template with {variable} placeholders
# from_messages: takes a list of (role, template) tuples
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer based on context only."),
    ("human", "Context: {context}\nQuestion: {question}")
])

# The | (pipe) operator chains components: prompt feeds into llm feeds into parser
# prompt output → ChatOpenAI input → StrOutputParser input
chain = prompt | ChatOpenAI(model="gpt-4o") | StrOutputParser()
# To switch to Anthropic: just replace ChatOpenAI with ChatAnthropic (one word change!)
# chain = prompt | ChatAnthropic(model="claude-3-5-sonnet") | StrOutputParser()

```

---

## 3.2 LCEL (LangChain Expression Language) — The Pipe Syntax

**Tutor's framing:** LCEL pipe syntax (`prompt | llm | parser`) is how modern LangChain composes pipelines. Readable, testable, and parallelizable.

The `|` operator chains components — output of one feeds into input of next.

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Build a chain: prompt → LLM → string output
# {role} and {question} are template variables — filled in at invoke time
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {role}. Be concise."),
    ("human", "{question}")
])
# temperature=0: deterministic output (same input → same output, good for testing)
llm = ChatOpenAI(model="gpt-4o", temperature=0)
# StrOutputParser: extracts the text string from the LLM's response object
parser = StrOutputParser()

# The | operator creates a Runnable chain (LCEL)
# Data flows left→right: prompt formats → llm generates → parser extracts string
chain = prompt | llm | parser

# invoke(): synchronous call — waits for the full response before returning
# Input must be a dict matching the template's variable names
result = chain.invoke({"role": "physicist", "question": "What is entropy?"})

# stream(): yields tokens as they arrive (same as invoke but progressive)
# Useful for chat UIs where you want to show text appearing in real time
for chunk in chain.stream({"role": "chef", "question": "How do I make pasta?"}):
    print(chunk, end="", flush=True)  # Print each token immediately without newline

# batch(): runs multiple inputs concurrently (LangChain handles the parallelism)
# Much faster than calling chain.invoke() in a loop
results = chain.batch([
    {"role": "lawyer", "question": "What is habeas corpus?"},
    {"role": "doctor", "question": "What is a myocardial infarction?"},
])
# results is a list of strings, one per input, in the same order as the input list

```

### LCEL building blocks

```python
from langchain_core.runnables import RunnablePassthrough, RunnableParallel, RunnableLambda

# RunnablePassthrough — lets input pass through unchanged (no transformation)
# RunnableParallel — runs multiple chains SIMULTANEOUSLY and merges results into a dict
# RunnableLambda — wraps any regular Python function so it can be used in a chain

# --- Parallel branches: run 3 LLM calls at the same time --- #
parallel_chain = RunnableParallel(
    # Each key in RunnableParallel is a separate chain branch run concurrently
    # The keys become keys in the output dict
    summary=summary_prompt | llm | parser,      # Branch 1: summarize
    keywords=keywords_prompt | llm | parser,    # Branch 2: extract keywords
    sentiment=sentiment_prompt | llm | parser,  # Branch 3: classify sentiment
)
result = parallel_chain.invoke({"text": "Quarterly earnings report..."})
# All 3 LLM calls run SIMULTANEOUSLY — total time ≈ max(t1, t2, t3), not t1+t2+t3
# result = {"summary": "Revenue grew 12%...", "keywords": "Q4, revenue...", "sentiment": "positive"}

# --- Custom Python function in a chain --- #
def format_docs(docs: list) -> str:
    # Join multiple retrieved documents with a separator
    # This creates readable context for the LLM
    return "\n\n---\n\n".join(d.page_content for d in docs)

rag_chain = (
    {
        # Dict syntax creates a RunnableParallel — both keys are computed in parallel
        # "context": takes the question, runs through retriever, then formats docs
        "context": retriever | RunnableLambda(format_docs),  # retriever → format
        # "question": passes the original question through unchanged to the prompt
        "question": RunnablePassthrough()  # Input flows through without modification
    }
    | prompt   # Now prompt receives {"context": "...", "question": "..."}
    | llm
    | parser
)
answer = rag_chain.invoke("What is RAG?")  # The question goes to both branches above

# --- Branching with RunnableBranch: route to different chains based on content --- #
from langchain_core.runnables import RunnableBranch

# RunnableBranch: list of (condition, chain) pairs — first matching condition wins
router = RunnableBranch(
    # Each tuple: (condition_lambda, chain_to_use_if_true)
    (lambda x: "sql" in x["question"].lower(), sql_chain),   # If "sql" in question → sql_chain
    (lambda x: "code" in x["question"].lower(), code_chain), # If "code" in question → code_chain
    default_chain  # If no condition matches, use this (must be last, no condition)
)

```

### Configurable chains (runtime overrides)

```python
from langchain_core.runnables import ConfigurableField

# .configurable_fields() marks certain parameters as overridable at runtime
# ConfigurableField(id=...) gives each configurable field a name used in 'config'
llm = ChatOpenAI(model="gpt-4o", temperature=0.7).configurable_fields(
    temperature=ConfigurableField(id="temperature"),   # Can override via config["configurable"]["temperature"]
    model=ConfigurableField(id="model_name")           # Can override via config["configurable"]["model_name"]
)

chain = prompt | llm | parser  # Build chain once; configuration changes at call time

# Override temperature for creative tasks — without rebuilding the chain
# config is passed as a second argument to invoke()/stream()/batch()
creative_result = chain.invoke(
    {"role": "poet", "question": "Write a verse"},
    config={"configurable": {"temperature": 1.0}}  # More creative output
)
# Override BOTH model and temperature for cost/latency optimization
fast_result = chain.invoke(
    {"role": "analyst", "question": "Summarize this"},
    config={"configurable": {"model_name": "gpt-4o-mini", "temperature": 0}}
    # Uses cheaper, faster model for deterministic summarization tasks
)

```

---

## 3.3 Tools & Agents

**Tutor's framing:** Tools turn LLMs into actors. The model decides *when* to search, calculate, or call an API — this is the foundation of agents.

Agents use LLMs to **decide** which tools to call and in what order.

### Creating tools with the `@tool` decorator

```python
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
import json

# @tool decorator: converts a Python function into a LangChain Tool
# The LLM reads the function name + docstring to understand WHEN and HOW to call it
# Type hints are turned into a JSON schema so the LLM knows what arguments to provide
@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression. Use Python syntax (e.g., '2 + 2', '100 * 1.08').

    Args:
        expression: A valid Python math expression as a string.
    """
    # eval() executes Python code — DANGEROUS in production (arbitrary code execution)
    # {"__builtins__": {}} removes all built-in functions to limit damage (not fully safe!)
    # In production: use numexpr, sympy, or a dedicated math API
    try:
        result = eval(expression, {"__builtins__": {}})
        return str(result)           # Tools must return strings (LLM reads text, not Python objects)
    except Exception as e:
        return f"Error: {e}"         # Return error as string so LLM can react to it

@tool
def search_products(query: str) -> str:
    """Search the product catalog by name, category, or description.
    Returns product name, SKU, price, and availability.

    Args:
        query: Search term (product name or category)
    """
    # In production, this would query a real database
    products = {
        "laptop": {"name": "ProBook 15", "price": 999, "sku": "LAP-001", "stock": 15},
        "phone": {"name": "SmartPhone X", "price": 699, "sku": "PHN-002", "stock": 42},
    }
    for key, product in products.items():
        if key in query.lower():                  # Case-insensitive search
            return json.dumps(product)            # Serialize dict → JSON string for the LLM
    return "No products found"

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city.

    Args:
        city: City name (e.g., 'London', 'New York')
    """
    # In production, call a real weather API (OpenWeatherMap, WeatherAPI, etc.)
    return json.dumps({"city": city, "temp_c": 22, "condition": "Partly cloudy"})

llm = ChatOpenAI(model="gpt-4o")

# create_react_agent creates a ReAct (Reason + Act) agent:
# - It sees the list of tools and their descriptions
# - For each user message, it REASONS about which tool(s) to call
# - It calls tools, observes results, then reasons again (repeats until done)
agent = create_react_agent(llm, [calculate, search_products, get_weather])

# The input format: {"messages": [{"role": "...", "content": "..."}]}
# (Same as OpenAI chat format)
result = agent.invoke({
    "messages": [{"role": "user", "content": "What's the price of a laptop times 1.08 (with tax)?"}]
})
# Internal ReAct loop:
# 1) LLM thinks: "I need the laptop price first" → calls search_products("laptop")
# 2) Tool returns: {"price": 999, "name": "ProBook 15", ...}
# 3) LLM thinks: "Now I need to compute 999 * 1.08" → calls calculate("999 * 1.08")
# 4) Tool returns: "1078.92"
# 5) LLM responds: "The laptop with 8% tax costs $1,078.92"

```

### Custom tool with structured input

```python
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool

# Define the exact shape of arguments the tool accepts
# This becomes the JSON schema the LLM uses to construct valid tool calls
class DatabaseQueryInput(BaseModel):
    table: str = Field(description="Table to query: users, orders, or products")
    # description is shown to the LLM so it knows what format to use
    filters: dict = Field(description="Filter criteria as key-value pairs")
    # limit has a default — LLM doesn't have to provide it; tool uses 10 if omitted
    limit: int = Field(default=10, description="Maximum rows to return")

# BaseTool: use this when you need more control than @tool provides
# (e.g., async support, instance state, dependency injection)
class DatabaseQueryTool(BaseTool):
    name: str = "query_database"  # How the LLM identifies this tool
    description: str = "Query the business database for records. Use for data lookup tasks."
    # args_schema: Pydantic model defining the tool's expected input structure
    # LangChain uses this to validate arguments before calling _run
    args_schema: type[BaseModel] = DatabaseQueryInput

    def _run(self, table: str, filters: dict, limit: int = 10) -> str:
        # _run is called when the agent decides to use this tool (synchronous version)
        # Arguments are automatically validated against DatabaseQueryInput before arriving here
        return f"Found 3 {table} matching {filters}"  # Replace with real DB query

    async def _arun(self, table: str, filters: dict, limit: int = 10) -> str:
        # _arun is the async version — called when using async agents (preferred)
        # If you only implement _run, async agents will run it in a thread pool
        return await async_db_query(table, filters, limit)

```

---

## 3.4 Memory / Chat History

**Tutor's framing:** Chat memory (buffer, summary, entity) keeps multi-turn conversations coherent without blowing the context window.

LLMs are stateless — you must explicitly manage conversation history.

### In-memory session store (development)

```python
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import MessagesPlaceholder

# In-memory session store: maps session_id → ChatMessageHistory object
# In production: replace with RedisChatMessageHistory or a DB-backed store
store: dict[str, ChatMessageHistory] = {}

def get_session_history(session_id: str) -> ChatMessageHistory:
    """Return existing session or create a new one."""
    if session_id not in store:
        # Create a fresh empty history for this session
        store[session_id] = ChatMessageHistory()
    return store[session_id]  # Return the history object (existing or new)

# MessagesPlaceholder inserts the full conversation history at that position in the prompt
# This is what gives the LLM "memory" — it sees all previous turns
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Today's date: {date}."),
    MessagesPlaceholder(variable_name="history"),   # ← History is inserted here as a list of messages
    ("human", "{question}")                          # ← Current user message goes here
])

chain = prompt | ChatOpenAI(model="gpt-4o") | StrOutputParser()

# RunnableWithMessageHistory wraps the chain to:
# 1. Load history before each call (using get_session_history)
# 2. Append the new message + response to history after each call
chain_with_memory = RunnableWithMessageHistory(
    chain,
    get_session_history,          # Function that returns the history for a given session_id
    input_messages_key="question", # Which key in the input dict is the user's message
    history_messages_key="history" # Which variable in the prompt template gets the history
)

# session_id ties all messages to one conversation
# The same user_id always gets the same conversation history
config = {"configurable": {"session_id": "user-alice-123"}}

# First call: saves "My name is Alice" + response to the session
chain_with_memory.invoke({"question": "My name is Alice", "date": "Monday"}, config=config)

# Second call: history now contains the first turn — LLM sees "My name is Alice" in context
result = chain_with_memory.invoke({"question": "What's my name?", "date": "Monday"}, config=config)
# → "Your name is Alice."  (LLM remembered because history was injected via MessagesPlaceholder)

```

### Redis-backed memory (production)

```python
from langchain_community.chat_message_histories import RedisChatMessageHistory

def get_redis_session_history(session_id: str) -> RedisChatMessageHistory:
    return RedisChatMessageHistory(
        session_id=session_id,             # Unique key per user/conversation in Redis
        url="redis:// localhost:6379",      # Redis connection string
        ttl=3600   # Time-to-live: session is automatically deleted from Redis after 1 hour of inactivity
        # This prevents Redis from growing forever with old sessions
    )

# Drop-in replacement for the in-memory version — only the history function changes
chain_with_redis = RunnableWithMessageHistory(
    chain,
    get_redis_session_history,   # Now reads/writes to Redis instead of a Python dict
    input_messages_key="question",
    history_messages_key="history"
)
# Benefits over in-memory:
# - Survives server restarts (conversations persist)
# - Works across multiple server instances (horizontal scaling)
# - TTL prevents memory bloat

```

### Conversation summarization (for long chats)

> **Production 2026:** Prefer **LangGraph checkpointer** (§3.6) for durable thread history. The pattern below is legacy LangChain memory — useful to read in older codebases.

```python
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.messages import trim_messages
from langchain_openai import ChatOpenAI

# Trim to token budget before each LLM call (modern alternative to summary memory)
llm = ChatOpenAI(model="gpt-4o-mini")
history = ChatMessageHistory()
history.add_user_message("What is RAG?")
history.add_ai_message("RAG retrieves documents then generates an answer.")

trimmed = trim_messages(
    history.messages,
    max_tokens=2000,
    strategy="last",
    token_counter=llm,
)
# Pass `trimmed` into your chain instead of full history — prevents context overflow
```

---

## 3.5 Output Parsers

**Tutor's framing:** Output parsers convert messy LLM text into typed Python objects — the bridge to Pydantic from Chapter 1.

Parse LLM output into usable Python objects.

```python
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser, PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field

# 1. StrOutputParser — extracts the text string from an LLM response
#    Input: AIMessage(content="Hello world")  →  Output: "Hello world"
chain = prompt | llm | StrOutputParser()  # Returns plain string

# 2. JsonOutputParser — parses the LLM's response as JSON
#    LLM must output valid JSON; parser converts it to a Python dict/list
json_chain = prompt | llm | JsonOutputParser()  # Returns dict or list

# 3. PydanticOutputParser — type-safe JSON parsing with validation
class SupportTicket(BaseModel):
    category: str = Field(description="Bug, Feature Request, or Question")
    priority: str = Field(description="Low, Medium, High, or Critical")
    summary: str = Field(description="One-sentence summary")
    suggested_action: str

# Create parser from your Pydantic class
parser = PydanticOutputParser(pydantic_object=SupportTicket)

# parser.get_format_instructions() returns text like:
# "Return a JSON object with fields: category (string), priority (string), ..."
# This is injected into the prompt so the LLM knows the exact output format expected

# PromptTemplate (not ChatPromptTemplate): single-string template (no roles)
prompt = PromptTemplate(
    template="Classify this support ticket:\n{ticket}\n\n{format_instructions}",
    input_variables=["ticket"],          # Variables the caller provides
    # partial_variables: pre-fill some variables at template CREATION time (not call time)
    # format_instructions is always the same, so we bake it in here
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

chain = prompt | llm | parser
# chain.invoke returns a SupportTicket Pydantic object (validated and typed)
ticket = chain.invoke({"ticket": "Login page keeps crashing on mobile, affecting 100+ users!"})
print(ticket.priority)  # "Critical" — proper attribute access, not dict["priority"]
print(ticket.category)  # "Bug"

```

---

## 3.6 LangGraph — Stateful Multi-Step Agents

**Tutor's framing:** LangGraph models agents as graphs with state, cycles, and human-in-the-loop — the 2026 pattern for reliable autonomous workflows.

LangGraph models agents as **state machines** (graphs with nodes and edges). Use it when you need loops, branching, or human approval.

**Why LangGraph over plain LangChain?**
- **Cycles (loops)** — agent can retry or re-evaluate
- **Conditional branching** — different paths based on state
- **Human-in-the-loop** — pause for approval
- **Persistent state** — survive across requests
- **Streaming** — observe every step as it happens

### Full working example: Research assistant

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from operator import add
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# ─── STEP 1: Define the STATE ─────────────────────────────────────────────────
# TypedDict defines the shape of state that flows through the graph
# Every node receives the current state dict and returns a PARTIAL update
class ResearchState(TypedDict):
    question: str                                     # The user's question (never changes)
    # Annotated[list[str], add]: when a node returns research_notes, they're APPENDED
    # to the existing list (not replaced). 'add' is the merge function for this field.
    research_notes: Annotated[list[str], add]
    answer: str                                       # Final answer (set by answer_node)
    needs_more_research: bool                         # Flag to loop back for more research

llm = ChatOpenAI(model="gpt-4o", temperature=0)

# ─── STEP 2: Define NODES (functions that transform state) ────────────────────
# Each node receives the FULL current state and returns a DICT of fields to update
# (Not the full state — only the fields that changed)
def research_node(state: ResearchState) -> dict:
    """Search for relevant information — returns partial state update."""
    # state["question"] is read from the current state
    notes = [
        f"Research finding: {state['question']} → relevant facts here",
        "Additional context: supporting information"
    ]
    # Only return the fields that changed — LangGraph merges this with existing state
    # research_notes uses 'add', so these notes are APPENDED to any existing notes
    return {
        "research_notes": notes,
        "needs_more_research": False   # Set flag to False → will go to analyze next
    }

def analyze_node(state: ResearchState) -> dict:
    """Analyze the research notes — adds analysis to notes."""
    notes_text = "\n".join(state["research_notes"])  # Combine all notes into one string
    response = llm.invoke([
        SystemMessage(content="Analyze the research notes and determine if they answer the question."),
        HumanMessage(content=f"Question: {state['question']}\n\nNotes:\n{notes_text}")
    ])
    # Returns a new note — 'add' will APPEND this to the existing research_notes list
    return {"research_notes": [f"Analysis: {response.content}"]}

def answer_node(state: ResearchState) -> dict:
    """Generate the final answer using all accumulated research."""
    notes_text = "\n".join(state["research_notes"])  # All notes from previous nodes
    response = llm.invoke([
        SystemMessage(content="Generate a comprehensive answer based on the research."),
        HumanMessage(content=f"Question: {state['question']}\n\nResearch:\n{notes_text}")
    ])
    return {"answer": response.content}   # Sets the final answer field in state

# ─── STEP 3: Define ROUTER (conditional edge function) ────────────────────────
# Router reads state and returns a STRING that names the next node
# LangGraph uses this return value to decide which edge to follow
def should_continue_research(state: ResearchState) -> str:
    """Conditional edge: return node name based on current state."""
    if state.get("needs_more_research"):
        return "research"   # Go BACK to research (creates a loop!)
    return "analyze"         # Move FORWARD to analysis

# ─── STEP 4: Build the GRAPH ──────────────────────────────────────────────────
graph = StateGraph(ResearchState)   # Graph holds the state type for type checking

# Register each node function with a name
graph.add_node("research", research_node)
graph.add_node("analyze", analyze_node)
graph.add_node("answer", answer_node)

# Add edges: START → research (always starts here)
graph.add_edge(START, "research")

# Conditional edge: after "research", call should_continue_research(state)
# Then use its return value to pick the next node from the dict
graph.add_conditional_edges(
    "research",                     # Source node
    should_continue_research,       # Function that decides the next step
    {"research": "research", "analyze": "analyze"}  # Maps return values → node names
    # If function returns "research" → go to "research" node (loop!)
    # If function returns "analyze" → go to "analyze" node (progress forward)
)
graph.add_edge("analyze", "answer")   # Always go from analyze → answer
graph.add_edge("answer", END)         # answer → END terminates the graph

# compile() validates the graph structure and returns a runnable application
app = graph.compile()

# Invoke: provide initial state — all TypedDict fields must be present
result = app.invoke({
    "question": "What are the main benefits of RAG?",
    "research_notes": [],   # Starts empty — nodes will add to this
    "answer": "",           # Starts empty — answer_node will fill this
    "needs_more_research": False
})
print(result["answer"])  # The final accumulated answer from answer_node

```

### Visualize the graph

```python
# Print ASCII representation
print(app.get_graph().draw_ascii())
# ┌───────────────────────┐
# │          __start__          │
# └──────────────┬────────────┘
#                │
#           ┌────▼─────┐
#           │  research │◄─┐
#           └────┬──────┘  │
#                │ (needs_more) ──┘
#                │ (analyze)
#           ┌────▼──────┐
#           │  analyze  │
#           └────┬──────┘
#                │
#           ┌────▼──────┐
#           │   answer  │
#           └────┬──────┘
#                │
#         ┌──────▼───────┐
#         │   __end__    │
#         └──────────────┘

```

### Human-in-the-Loop

```python
from langgraph.checkpoint.memory import MemorySaver

# MemorySaver: stores checkpoints in RAM (dev/testing only — lost on restart)
# For production use: PostgresSaver, RedisSaver — stores state persistently
checkpointer = MemorySaver()

# interrupt_before=["answer"] means: STOP execution right BEFORE the "answer" node runs
# This lets a human review the research notes before the answer is generated
app = graph.compile(
    checkpointer=checkpointer,     # Required for human-in-the-loop (saves state between calls)
    interrupt_before=["answer"]    # Which nodes to pause before
)

# thread_id uniquely identifies this "conversation thread"
# Same thread_id = same conversation — checkpointer restores state from this ID
config = {"configurable": {"thread_id": "session-42"}}

# First run: executes START → research → analyze → STOPS before "answer"
state = app.invoke(
    {"question": "Delete all inactive users from the database",
     "research_notes": [], "answer": "", "needs_more_research": False},
    config=config  # thread_id tells checkpointer where to save the paused state
)
# state is the CURRENT state (research and analysis done, answer NOT yet generated)
print("Research done. Awaiting human approval...")
print("Findings:", state["research_notes"])   # Human reviews what was found

# Human decision point: do we want to proceed?
user_approves = True
if user_approves:
    # Passing None as input means "resume from where we left off"
    # LangGraph loads the saved state from the checkpointer using thread_id
    # Then continues from the interrupt point (executes "answer" node → END)
    final_state = app.invoke(None, config=config)
    print("Final answer:", final_state["answer"])

```

### Streaming intermediate steps

```python
# app.stream() yields one dict per node execution as they complete
# Each yielded dict has ONE key (the node name) and its output as the value
# This lets you watch the agent work in real time (great for UIs and debugging)
for step in app.stream(initial_state, config=config):
    # step is a dict like: {"research": {"research_notes": [...]}}
    for node_name, node_output in step.items():
        print(f"\n=== {node_name} ===")   # Which node just ran
        print(node_output)                 # What state changes it made
# Output order shows exactly which nodes ran and in what sequence:
# === research ===
# {'research_notes': ['Research finding: ...']}
# === analyze ===
# {'research_notes': ['Analysis: ...']}
# === answer ===
# {'answer': 'The answer is...'}

```

### Multi-agent system with LangGraph

```python
# Supervisor pattern: a central "manager" agent decides which specialist to call
# This is a LOOP — specialists always report back to the supervisor until it says "FINISH"
def supervisor_node(state):
    """Reads the conversation and decides which specialist to dispatch next."""
    response = llm.invoke([
        SystemMessage(content="""You are a supervisor. Route to the appropriate specialist:
        - "researcher": for factual questions needing search
        - "coder": for programming tasks
        - "analyst": for data analysis tasks
        - "FINISH": when the task is complete
        """),
        # state["messages"][-1] is the LAST message — most recent context
        HumanMessage(content=str(state["messages"][-1]))
    ])
    # Store the routing decision in state — conditional edge reads this
    return {"next": response.content.strip()}  # e.g., "researcher" or "FINISH"

def researcher_node(state):
    """Specialist: executes the research task and appends result to messages."""
    result = research_agent.invoke(state)   # Run the researcher sub-agent
    # APPEND to messages (don't replace) — preserves conversation history
    # name="researcher" tags the message so supervisor knows who answered
    return {"messages": state["messages"] + [AIMessage(content=result["output"], name="researcher")]}

def coder_node(state):
    """Specialist: executes coding tasks and appends result to messages."""
    result = code_agent.invoke(state)
    return {"messages": state["messages"] + [AIMessage(content=result["output"], name="coder")]}

supervisor_graph = StateGraph(MultiAgentState)
supervisor_graph.add_node("supervisor", supervisor_node)
supervisor_graph.add_node("researcher", researcher_node)
supervisor_graph.add_node("coder", coder_node)

supervisor_graph.add_edge(START, "supervisor")  # Always start at supervisor

# Lambda reads state["next"] (set by supervisor_node) and routes accordingly
supervisor_graph.add_conditional_edges(
    "supervisor",
    lambda s: s["next"],   # Route based on supervisor's decision stored in state
    {"researcher": "researcher", "coder": "coder", "FINISH": END}
    # "FINISH" → END terminates the graph; otherwise loops to specialist
)
# After each specialist runs, control RETURNS to supervisor (creates the routing loop)
supervisor_graph.add_edge("researcher", "supervisor")
supervisor_graph.add_edge("coder", "supervisor")
# Loop continues until supervisor returns "FINISH"

```

### LangGraph Visual Flow:
```
START → [supervisor] ──"researcher"──→ [researcher] ──→ [supervisor]
              │                                               │
              ├──"coder"───────────→ [coder] ──────────→ [supervisor]
              │                                               │
              └──"FINISH"─────────────────────────────→ END
```

---

## 3.7 Callbacks & Observability

**Tutor's framing:** Callbacks and tracers hook into every step — essential for debugging and the observability you'll ship in Chapter 17.

```python
from langchain_core.callbacks import BaseCallbackHandler
import time

# BaseCallbackHandler lets you hook into LangChain's execution lifecycle
# Override event methods to get notified when chains, LLMs, tools start/end/error
class TokenCostCallback(BaseCallbackHandler):
    """Track token usage and cost for every LLM call in a chain."""

    def __init__(self):
        # Accumulators — start at 0 and grow with each LLM call
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    def on_llm_end(self, response, **kwargs):
        """Called automatically AFTER every LLM call completes."""
        if response.llm_output:
            # llm_output contains token usage data from the API response
            usage = response.llm_output.get("token_usage", {})
            # .get() with default 0 prevents KeyError if the field is missing
            self.total_prompt_tokens += usage.get("prompt_tokens", 0)
            self.total_completion_tokens += usage.get("completion_tokens", 0)

    @property
    def estimated_cost(self) -> float:
        """Compute estimated API cost based on current token counts."""
        # GPT-4o pricing: $5/1M input tokens, $15/1M output tokens (as of 2024)
        # Divide by 1M (1,000,000) = multiply by 0.000001
        return (self.total_prompt_tokens * 0.000005 +    # $5 / 1M = $0.000005 each
                self.total_completion_tokens * 0.000015)  # $15 / 1M = $0.000015 each

    def on_chain_error(self, error, **kwargs):
        """Called if any step in the chain raises an exception."""
        print(f"Chain error: {error}")

# Create an instance — it accumulates data across the entire chain.invoke() call
callback = TokenCostCallback()

# Pass callback via config — LangChain passes it to every component in the chain
chain.invoke(
    {"role": "analyst", "question": "Summarize Q3"},
    config={"callbacks": [callback]}  # Can pass multiple callbacks
)
# After invoke(): callback has counted tokens from ALL LLM calls in the chain
print(f"Cost: ${callback.estimated_cost:.4f}")

```

---

## Interview Questions & Answers

**Tutor's framing:** Connect these answers to 2026 production reality — compound AI systems, eval gates, and observability — not just textbook definitions.

**Q: What is LCEL and what problems does it solve?**
> LCEL (LangChain Expression Language) is a declarative way to compose chains using the pipe operator (`|`). It solves: (1) consistent async/sync interfaces so you don't write two versions of the same chain, (2) built-in streaming for all components, (3) parallel execution with `RunnableParallel`, (4) easy swapping of components (change LLM provider without rewriting the chain).

**Q: When would you choose LangGraph over a simple LangChain chain?**
> Use LangGraph when you need: (1) loops — the agent might need to retry or gather more info, (2) conditional branching based on state, (3) human-in-the-loop approval workflows, (4) persistent state across multiple API calls, (5) multi-agent systems where agents communicate. Simple Q&A or RAG chains don't need LangGraph.

**Q: How does LangGraph handle errors and retries?**
```python
from langgraph.graph import StateGraph

def flaky_node(state):
    """Node that might fail."""
    if some_condition:
        raise ValueError("External service failed")
    return {"result": "success"}

# Add retry logic in the node itself, or use error edges
graph.add_conditional_edges(
    "flaky_node",
    lambda s: "retry" if s.get("error") else "next_step"
)

```

**Q: How do you persist LangGraph state across server restarts?**
```python
from langgraph.checkpoint.postgres import PostgresSaver
import psycopg

# Production-grade persistence
conn = psycopg.connect("postgresql:// user:pass@host/db")
checkpointer = PostgresSaver(conn)
checkpointer.setup()  # Creates the checkpoint tables

app = graph.compile(checkpointer=checkpointer)
# State is stored in PostgreSQL — survives restarts, scales horizontally

```

**Q: How would you implement a tool that the agent can call to query your database?**
```python
from langchain_core.tools import tool
from sqlalchemy import create_engine, text

engine = create_engine("postgresql:// ...")

@tool
def query_orders(customer_id: str, status: str = "all") -> str:
    """Query orders for a customer. 
    Status can be: 'pending', 'shipped', 'delivered', or 'all'.
    """
    with engine.connect() as conn:
        if status == "all":
            result = conn.execute(
                text("SELECT * FROM orders WHERE customer_id = :cid LIMIT 10"),
                {"cid": customer_id}
            )
        else:
            result = conn.execute(
                text("SELECT * FROM orders WHERE customer_id = :cid AND status = :s LIMIT 10"),
                {"cid": customer_id, "s": status}
            )
        rows = [dict(row._mapping) for row in result]
        return str(rows) if rows else "No orders found"

```

<!-- interview-addendum-2026 -->
### 2026 interview addendum

**Q: LangChain vs LangGraph — when do you pick Graph?**
> Use **LangGraph** when you need cycles (agent loops), checkpointing, human-in-the-loop interrupts, or explicit state machines. Use **LCEL chains** for linear RAG (retrieve → format → generate). Graph adds complexity — justify it with persistence or branching requirements.

**Q: How do you prevent infinite agent loops?**
> Max iteration count, token budget, duplicate-action detection, structured stopping conditions in graph edges, and timeout on tool calls. Log each loop iteration in traces for debugging.

---


<!-- gap-section-2026 -->

## 3.8 Production patterns (2026 supplement)

**Tutor's framing:** LangGraph moved beyond `create_react_agent` — production agents need persistence, MCP tools, and structured outputs.

### MCP tools in LangChain

```python
# langchain-mcp-adapters: connect MCP servers as LangChain tools
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI

client = MultiServerMCPClient({
    "github": {"url": "http://localhost:8080/sse", "transport": "sse"},
})
tools = await client.get_tools()
agent = create_react_agent(ChatOpenAI(model="gpt-4o"), tools)

```

### Structured outputs (prefer over manual parsing)

```python
from pydantic import BaseModel
from openai import OpenAI

class Answer(BaseModel):
    text: str
    sources: list[str]

client = OpenAI()
completion = client.beta.chat.completions.parse(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Summarize the refund policy."}],
    response_format=Answer,
)
parsed = completion.choices[0].message.parsed

```

### LangGraph checkpointing (required for production agents)

```python
from langgraph.checkpoint.memory import MemorySaver

checkpointer = MemorySaver()  # Production: SqliteSaver or PostgresSaver
graph = builder.compile(checkpointer=checkpointer)
# Enables: resume after crash, human-in-the-loop interrupt, thread history
config = {"configurable": {"thread_id": "user-123"}}
graph.invoke({"messages": [("user", "Continue my research")]}, config)

```

> **Note:** `create_react_agent` remains valid for learning; add checkpointing and MCP adapters before shipping.

**Next:** [Chapter 4 — Model Context Protocol (MCP) →](04_model_context_protocol.md)