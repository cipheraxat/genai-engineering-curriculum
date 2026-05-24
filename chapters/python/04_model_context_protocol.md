# Chapter 4: Model Context Protocol (MCP)

> **Your tutor's note:** MCP is the USB-C standard for AI tools. Instead of every framework inventing its own connector format, MCP lets any LLM talk to any data source or API through a uniform protocol.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §4.1 | Architecture | MCP has three primitives — Tools, Resources, Prompts — and a client-server architecture. |
| §4.2 | Building an MCP Server | You'll implement MCP servers in Python using FastMCP. |
| §4.3 | Connecting to an MCP Server Programmatically | Programmatic clients let your orchestration code discover and invoke MCP tools dynamically — no hard-coded integrations. |
| §4.4 | Context Window Management | Context window management is engineering, not magic — summarize, trim, and prioritize what the model actually sees. |
| §4.5 | Map-Reduce for Large Documents | Map-Reduce splits huge documents into chunks the model can process, then synthesizes — essential for enterprise PDF libraries. |

**Prerequisites:** Chapter 3 (LangChain tools). MCP replaces ad-hoc tool wiring in modern agent stacks.




**In production today:** Anthropic's Model Context Protocol is rapidly becoming how agents connect to Slack, GitHub, databases, and internal services. Building MCP servers in Python is a high-value skill for 2026 AI engineering teams.

**Checkpoint:** Build a FastMCP server with one tool and one resource, then connect to it from a LangChain or Claude client.

---

## 4.1 Architecture

**Tutor's framing:** MCP has three primitives — Tools, Resources, Prompts — and a client-server architecture. Memorize this diagram for interviews.

```
┌─────────────┐     MCP      ┌─────────────┐     ┌──────────┐
│  LLM / Host │◄────────────►│  MCP Server  │────►│ Database │
│  (Client)   │  JSON-RPC    │  (Adapter)   │     │ API, FS  │
└─────────────┘              └─────────────┘     └──────────┘
```

**The 3 Primitives:**
| Primitive | Who Controls | Description | Example |
|---|---|---|---|
| **Tools** | Model-controlled | Functions the LLM can call | `query_db(sql)`, `search_web(query)` |
| **Resources** | Application-controlled | Data the app feeds to LLM | File contents, DB records |
| **Prompts** | User-controlled | Reusable prompt templates | "Analyze sales for {region}" |

**Why MCP vs. just OpenAI function calling?**
- MCP is **provider-agnostic**: same server works with Claude, GPT, Gemini
- MCP servers are **independent processes**: no tight coupling to your app
- MCP supports **streaming, pagination**, and **authentication** natively
- Claude Desktop, Cursor, and other IDEs have native MCP support

---

## 4.2 Building an MCP Server

**Tutor's framing:** You'll implement MCP servers in Python using FastMCP. This is how you expose company APIs to any MCP-compatible agent.

### Basic sales data server

```python
from mcp.server.fastmcp import FastMCP
import json
from datetime import datetime

# FastMCP is a high-level MCP server builder — like FastAPI but for AI tools
# The string "sales-data-server" is the server's name (shown in MCP client UIs)
mcp = FastMCP("sales-data-server")

# ─── TOOLS: Functions the LLM can call on demand ─────────────────────────────
# @mcp.tool() registers the function as an MCP tool
# The LLM reads the function name + docstring + type hints to understand what it does

@mcp.tool()
def query_sales(region: str, year: int) -> str:
    """Query sales data by region and year.

    Args:
        region: One of APAC, EMEA, AMERICAS
        year: Year as 4-digit integer (e.g., 2024)

    Returns:
        JSON string with revenue data
    """
    # Simulated data — in production this would query a real database
    data = {
        "APAC":     {"2023": "$4.8M", "2024": "$5.2M"},
        "EMEA":     {"2023": "$3.5M", "2024": "$3.8M"},
        "AMERICAS": {"2023": "$6.1M", "2024": "$7.2M"}
    }
    # .get(region, {}) — returns {} if region not found (avoids KeyError)
    # .get(str(year)) — year must be a string key since JSON keys are strings
    result = data.get(region, {}).get(str(year))
    if result:
        # Always return JSON strings from tools — LLM reads text, not Python objects
        return json.dumps({"region": region, "year": year, "revenue": result})
    return json.dumps({"error": f"No data for {region} in {year}"})

@mcp.tool()
def get_top_products(region: str, limit: int = 5) -> str:
    """Get top-selling products for a region.

    Args:
        region: Geographic region (APAC, EMEA, AMERICAS)
        limit: Number of products to return (default: 5)
    """
    # In production: query your actual database with: SELECT ... FROM products WHERE region=?
    products = [
        {"rank": 1, "name": "Enterprise Suite", "units": 450, "revenue": "$2.1M"},
        {"rank": 2, "name": "Basic Package",    "units": 1200, "revenue": "$1.4M"},
        {"rank": 3, "name": "Pro License",      "units": 890,  "revenue": "$0.9M"},
    ]
    # products[:limit] slices the list — returns first 'limit' items
    return json.dumps({"region": region, "top_products": products[:limit]})

# ─── RESOURCES: Data the APP proactively pushes into the LLM context ─────────
# Resources are different from tools: the APP decides to include them, not the LLM
# Use URI format "scheme://path" to identify each resource
@mcp.resource("config://app-settings")
def get_settings() -> str:
    """Expose app configuration as a resource."""
    # This is fetched automatically when the LLM client requests config://app-settings
    return json.dumps({
        "max_tokens": 4096,
        "temperature": 0.7,
        "supported_regions": ["APAC", "EMEA", "AMERICAS"],
        "fiscal_year_start": "January"
    })

@mcp.resource("data://current-quarter-summary")
def get_quarter_summary() -> str:
    """Current quarter performance snapshot."""
    # In production: fetch from live database or cache
    return json.dumps({
        "quarter": "Q4 2024",
        "total_revenue": "$16.2M",
        "vs_last_quarter": "+8%",
        "top_region": "AMERICAS"
    })

# ─── PROMPTS: Reusable prompt templates the USER can select ──────────────────
# Users pick a prompt template from the MCP client UI (e.g., Claude Desktop)
# The template is then used as the starting point for their conversation

@mcp.prompt()
def analyze_sales(region: str, time_period: str = "Q4 2024") -> str:
    """Reusable prompt for sales analysis."""
    # f-string creates a complete, ready-to-send prompt with the user's parameters
    return f"""Analyze sales trends for the {region} region in {time_period}.

Please include:
1. Revenue performance vs. prior period
2. Top-performing products
3. Growth opportunities
4. Risk factors

Be data-driven and concise. Highlight actionable insights."""

@mcp.prompt()
def executive_summary(data: str) -> str:
    """Convert raw data into an executive summary."""
    return f"""Convert this sales data into a 3-paragraph executive summary:

{data}

Format:
- Paragraph 1: Key achievements
- Paragraph 2: Challenges and risks
- Paragraph 3: Recommendations

Audience: C-suite executives. Tone: Professional, confident, data-driven."""

# Start the server using stdio transport (standard input/output)
# This is how Claude Desktop, Cursor, and other MCP clients launch the server as a subprocess
mcp.run(transport="stdio")

```

**Client config (e.g., Claude Desktop, Cursor):**
```json
{
  "mcpServers": {
    "sales-data": {
      "command": "python",
      "args": ["sales_mcp_server.py"],
      "env": {
        "DATABASE_URL": "postgresql://..."
      }
    }
  }
}
```

### MCP Server with database access

```python
from mcp.server.fastmcp import FastMCP
import asyncpg     # Async PostgreSQL driver
import json
import os          # os.environ to read environment variables (secrets never hardcoded)

mcp = FastMCP("database-server")

# Helper function — creates a new DB connection
# In production: use asyncpg.create_pool() for connection pooling (reuse connections)
async def get_db():
    # os.environ["DATABASE_URL"] reads from environment — e.g., "postgresql:// user:pass@host/db"
    # Raises KeyError if not set (fail-fast: better than silently using wrong DB)
    return await asyncpg.connect(os.environ["DATABASE_URL"])

# 'async def' + @mcp.tool() = async MCP tool
# The LLM can call this tool but won't wait synchronously — MCP handles the async execution
@mcp.tool()
async def run_sql_query(query: str) -> str:
    """Execute a read-only SQL query against the database.

    ONLY SELECT statements are allowed. No INSERT, UPDATE, DELETE.

    Args:
        query: SQL SELECT query

    Returns:
        JSON array of results (max 100 rows)
    """
    # SECURITY: reject any non-SELECT query to prevent data modification
    # .strip() removes leading whitespace (e.g., "  SELECT" → "SELECT")
    # .upper() makes the check case-insensitive
    if not query.strip().upper().startswith("SELECT"):
        return json.dumps({"error": "Only SELECT queries are allowed"})

    # SAFETY: cap results to avoid flooding the LLM's context window
    # A 10,000-row result would consume ~50K tokens — way too much
    if "LIMIT" not in query.upper():
        query = query.rstrip(";") + " LIMIT 100"   # Remove trailing semicolon first, then add limit

    try:
        db = await get_db()                  # Open connection
        rows = await db.fetch(query)         # Execute query — returns list of Record objects
        await db.close()                     # Always close the connection
        # dict(row) converts asyncpg Record → regular Python dict
        # default=str handles non-JSON-serializable types like datetime, Decimal
        return json.dumps([dict(row) for row in rows], default=str)
    except Exception as e:
        return json.dumps({"error": str(e)})  # Return error as JSON — LLM can read it

@mcp.tool()
async def get_schema() -> str:
    """Get the database schema — table names and column definitions.

    Returns:
        JSON with all tables and their columns/types
    """
    db = await get_db()
    # information_schema.columns is a standard PostgreSQL system view
    # It lists every column in every table with its data type
    rows = await db.fetch("""
        SELECT table_name, column_name, data_type
        FROM information_schema.columns
        WHERE table_schema = 'public'       -- Only user tables, not system tables
        ORDER BY table_name, ordinal_position  -- ordinal_position = column order in the table
    """)
    await db.close()

    # Transform flat list of rows → nested dict: {table_name: [{column, type}, ...]}
    schema = {}
    for row in rows:
        table = row["table_name"]
        if table not in schema:
            schema[table] = []  # Initialize empty list for this table
        # Append column info to the table's column list
        schema[table].append({"column": row["column_name"], "type": row["data_type"]})

    return json.dumps(schema)  # Return the complete schema as JSON

```

### MCP server over HTTP (SSE transport)

```python
# For remote servers, use SSE transport instead of stdio
mcp.run(transport="sse", host="0.0.0.0", port=8080)

# Client config for remote server:
# {
#   "mcpServers": {
#     "remote-tools": {
#       "url": "http://my-server:8080/sse"
#     }
#   }
# }

```

---

## 4.3 Connecting to an MCP Server Programmatically

**Tutor's framing:** Programmatic clients let your orchestration code discover and invoke MCP tools dynamically — no hard-coded integrations.

```python
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import json

async def use_mcp_tools():
    """Programmatically call an MCP server from your Python code."""
    # StdioServerParameters: tells the client HOW to launch the server as a subprocess
    # command="python" + args=["sales_mcp_server.py"] → runs: python sales_mcp_server.py
    server_params = StdioServerParameters(
        command="python",
        args=["sales_mcp_server.py"]
    )

    # stdio_client launches the server process and gives us (read, write) pipes
    # 'async with' ensures the subprocess is terminated when we're done
    async with stdio_client(server_params) as (read, write):
        # ClientSession wraps the read/write pipes with the MCP protocol
        # Handles serialization, request/response matching, and error handling
        async with ClientSession(read, write) as session:
            # initialize() performs the MCP handshake — must be called first
            # Exchanges capabilities and protocol version between client and server
            await session.initialize()

            # list_tools() asks the server for all registered @mcp.tool() functions
            tools_result = await session.list_tools()
            print("Available tools:")
            for tool in tools_result.tools:
                # tool.name and tool.description come from the function name + docstring
                print(f"  - {tool.name}: {tool.description}")

            # call_tool() invokes a specific tool with arguments
            # Arguments are validated against the tool's type hints on the server side
            result = await session.call_tool(
                "query_sales",                  # Tool name (must match @mcp.tool() function name)
                {"region": "APAC", "year": 2024}  # Arguments as a dict
            )
            # result.content is a list of content items; [0] is the first (usually only) result
            # .text is the raw string returned by the tool function
            print("Result:", result.content[0].text)

            # list_resources() discovers all @mcp.resource() endpoints
            resources = await session.list_resources()
            for resource in resources.resources:
                # read_resource() fetches the resource content by its URI
                content = await session.read_resource(resource.uri)
                # content.contents[0].text is the string returned by the resource function
                print(f"Resource {resource.uri}: {content.contents[0].text[:100]}...")

```

---

## 4.4 Context Window Management

**Tutor's framing:** Context window management is engineering, not magic — summarize, trim, and prioritize what the model actually sees.

**The Fundamental Constraint:** Every LLM has a fixed context window (e.g., GPT-4o = 128K tokens, Claude 3.5 = 200K tokens).

### Token counting

```python
import tiktoken

def count_tokens(text: str, model: str = "gpt-4o") -> int:
    """Count tokens for a text string."""
    # tiktoken is OpenAI's official tokenizer library
    # encoding_for_model returns the EXACT tokenizer used by that model
    # (Different models use different tokenizers — don't mix them up!)
    encoding = tiktoken.encoding_for_model(model)
    # encode() converts text → list of integer token IDs
    # len() counts how many tokens (NOT characters or words)
    # "hello world" → [15339, 1917] → 2 tokens
    return len(encoding.encode(text))

def count_message_tokens(messages: list[dict], model: str = "gpt-4o") -> int:
    """Count tokens for a complete messages array (includes formatting overhead)."""
    encoding = tiktoken.encoding_for_model(model)
    total = 0
    for message in messages:
        # OpenAI adds 4 tokens of overhead per message (for the role tag, separators, etc.)
        # This is documented in OpenAI's token counting guide
        total += 4
        for key, value in message.items():
            # Tokenize both the key ("role", "content") and the value ("user", "Hello...")
            total += len(encoding.encode(str(value)))
    total += 2  # 2 extra tokens for reply priming ("<|start|>assistant<|message|>")
    return total

# Best practice: always check token count BEFORE sending to avoid API errors
messages = build_messages(conversation_history, new_question)
tokens = count_message_tokens(messages)
print(f"Request will use ~{tokens} tokens (max: 128,000)")
if tokens > 120_000:
    # 120K threshold: leave 8K buffer for the model's response
    messages = trim_messages(messages)  # See sliding window below

```

### Sliding window — drop oldest messages

```python
def manage_context_window(
    messages: list[dict],
    max_tokens: int = 120_000,
    model: str = "gpt-4o"
) -> list[dict]:
    """Sliding window: drop oldest messages when context is full.
    Always preserves the system message (index 0) — never drops it.
    """
    if not messages:
        return messages

    # Separate the system message (always keep it — it defines the AI's behavior)
    # from the conversation history (can be trimmed)
    # If first message has role "system", it goes into [system]; otherwise system=[]
    system = [messages[0]] if messages[0]["role"] == "system" else []
    conversation = messages[len(system):]  # Everything after the system message

    total = count_message_tokens(messages, model)

    # Keep dropping the OLDEST conversation message until we fit in max_tokens
    # len(conversation) > 1 ensures we keep at LEAST the most recent message
    while total > max_tokens and len(conversation) > 1:
        # pop(0) removes AND returns the first element (oldest message)
        removed = conversation.pop(0)
        # Subtract the removed message's token count from our running total
        total -= count_tokens(removed["content"], model)

    # Reassemble: system prompt + trimmed conversation history
    return system + conversation

# Example: 20-turn conversation that exceeds context window
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is RAG?"},
    {"role": "assistant", "content": "RAG stands for..."},
    # ... many more messages ...
    {"role": "user", "content": "Now tell me about transformers."}
]
# safe_messages: system message always present + recent conversation that fits
safe_messages = manage_context_window(messages, max_tokens=120_000)

```

### Summarization — compress old context

```python
from openai import OpenAI

client = OpenAI()

def compress_history(
    messages: list[dict],
    keep_recent: int = 6,       # How many recent messages to keep verbatim
    model: str = "gpt-4o-mini"  # Use a cheaper model for compression (not gpt-4o)
) -> list[dict]:
    """Replace old messages with a summary, keep recent messages verbatim.
    Trade-off: loses some detail but maintains the most important context.
    """
    # If the conversation is short enough, no compression needed
    if len(messages) <= keep_recent:
        return messages

    # Separate system message (keep intact) from conversation turns
    system = [m for m in messages if m["role"] == "system"]
    conversation = [m for m in messages if m["role"] != "system"]

    # Partition conversation: old (to be summarized) vs recent (to be kept)
    # conversation[:-6] = everything except the last 6
    old_messages = conversation[:-keep_recent]
    # conversation[-6:] = the last 6 messages (negative index = from end)
    recent_messages = conversation[-keep_recent:]

    # Format old messages as readable text for the summarizer
    old_text = "\n".join(f"{m['role']}: {m['content']}" for m in old_messages)

    # Use a cheaper LLM to summarize old conversation (saves cost)
    summary = client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": f"Summarize this conversation in 3-5 sentences, preserving key facts:\n\n{old_text}"
        }]
    ).choices[0].message.content   # Extract the text

    # Inject summary as a SYSTEM message so it has high weight in the context
    # The LLM treats system messages as background knowledge
    summary_message = {
        "role": "system",
        "content": f"[CONVERSATION SUMMARY: {summary}]"
    }

    # Final order: original system prompt + summary of old chat + recent verbatim messages
    return system + [summary_message] + recent_messages

```

**Context management strategies:**
| Strategy | When to Use | Trade-off |
|---|---|---|
| **Sliding Window** | Chat apps — drop oldest messages | Simple; may lose context |
| **Summarization** | Long conversations — compress history | Costs extra tokens to summarize |
| **RAG** | Large knowledge bases — retrieve only relevant chunks | Best quality, more infra |
| **Map-Reduce** | Process documents too large for one call | Slow (multiple LLM calls) |

---

## 4.5 Map-Reduce for Large Documents

**Tutor's framing:** Map-Reduce splits huge documents into chunks the model can process, then synthesizes — essential for enterprise PDF libraries.

```python
from langchain_openai import ChatOpenAI
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.summarize import load_summarize_chain  # map-reduce helper; prefer LCEL in greenfield apps
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def summarize_large_document(text: str) -> str:
    """Summarize a document too large for one context window."""
    # Split into chunks that fit
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=10_000,  # tokens
        chunk_overlap=500
    )
    chunks = splitter.create_documents([text])
    
    # Map: summarize each chunk
    # Reduce: combine all summaries into one final summary
    chain = load_summarize_chain(
        llm,
        chain_type="map_reduce",
        map_prompt=ChatPromptTemplate.from_template(
            "Summarize the following section concisely:\n\n{text}"
        ),
        combine_prompt=ChatPromptTemplate.from_template(
            "Synthesize these section summaries into a comprehensive overview:\n\n{text}"
        )
    )
    
    return chain.invoke({"input_documents": chunks})["output_text"]

# Real use case: 500-page legal contract
long_contract = load_pdf("merger_agreement.pdf")  # 150K+ tokens
summary = summarize_large_document(long_contract)

```

---

## Interview Questions & Answers

**Tutor's framing:** Connect these answers to 2026 production reality — compound AI systems, eval gates, and observability — not just textbook definitions.

**Q: What is MCP and how does it differ from regular function calling?**
> MCP (Model Context Protocol) is a transport-level standard for connecting LLMs to external tools and data. Regular function/tool calling (OpenAI tools, LangChain tools) is model-specific and embedded in your code. MCP runs as a separate process, is provider-agnostic, and allows IDE tools like Claude Desktop to connect to your server without any code changes.

**Q: What are the 3 MCP primitives and who controls each?**
> (1) **Tools** — model-controlled; the LLM decides when to call them (e.g., search, query DB). (2) **Resources** — application-controlled; the host app decides what data to expose in the context (e.g., opened file, current document). (3) **Prompts** — user-controlled; reusable templates that users select (e.g., "analyze this in style X").

**Q: How do you handle context window limits in a production chatbot?**
> Use a combination of strategies: (1) sliding window — always keep the system prompt + last N messages, (2) periodic summarization — after N turns, compress old messages into a summary, (3) RAG — instead of putting all company docs in the context, only retrieve the relevant 3-5 chunks per question. Also use `tiktoken` to count tokens before sending to catch edge cases.

**Q: How would you make an MCP server that's accessible to multiple team members?**
```python
# Run with SSE transport (HTTP-based, shareable over network)
# mcp_server.py
mcp = FastMCP("company-tools")

# Add authentication
@mcp.middleware
async def auth_check(request, call_next):
    token = request.headers.get("X-API-Key")
    if not verify_api_key(token):
        raise PermissionError("Invalid API key")
    return await call_next(request)

mcp.run(transport="sse", host="0.0.0.0", port=8080)

# Run: python mcp_server.py
# Team members configure: {"url": "http://your-server:8080/sse"}

```

---

<!-- interview-addendum-2026 -->
### 2026 interview addendum

**Interview must-say:** MCP servers are isolated processes with their own IAM scope — never combine read-only file tools and write/admin DB tools on one server.

**Q: MCP vs OpenAI function calling — when do you choose MCP?**
> Function calling is in-process and vendor-specific. MCP is out-of-process, provider-agnostic, and reusable across Claude Desktop, Cursor, and your agent runtime. Choose MCP when multiple clients share tools, when you need network-deployable adapters, or when blast-radius isolation matters.

**Q: How do you secure a remote MCP server?**
> API keys or OAuth 2.1 on the transport, least-privilege tool scopes, no secrets in prompts, audit tool invocations, and separate servers per sensitivity tier (read vs write).

---

<!-- gap-section-2026 -->

## 4.6 Remote MCP & security (2026 supplement)

**Tutor's framing:** Stdio MCP suits local dev; production agents connect to remote servers over streamable HTTP with auth.

| Transport | Use case |
|-----------|----------|
| **stdio** | Local tools, Claude Desktop, dev servers |
| **SSE / streamable HTTP** | Remote shared MCP services in K8s or SaaS |
| **OAuth 2.1** | User-delegated access (GitHub, Google) without embedding long-lived secrets in prompts |

```python
# Remote MCP client (conceptual — check mcp SDK version for exact API)
from mcp import ClientSession
from mcp.client.sse import sse_client

async with sse_client("https://mcp.internal.corp/sse") as (read, write):
    async with ClientSession(read, write) as session:
        await session.initialize()
        tools = await session.list_tools()

```

**Security boundaries:** MCP servers run with least privilege — a `read_files` server should not also hold DB admin credentials. Treat each MCP server like a microservice with its own IAM scope.

**Next:** [Chapter 5 — RAG Architectures & Embedding Techniques →](05_rag_architectures.md)