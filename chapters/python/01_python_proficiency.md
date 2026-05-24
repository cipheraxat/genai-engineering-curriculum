# Chapter 1: Python Proficiency for GenAI

> **Your tutor's note:** Welcome to the first chapter. Before we touch LangChain, RAG, or agents, we build the Python foundation that every production AI system runs on. Think of this chapter as learning to drive before entering a race — the race is GenAI engineering; Python is the vehicle.

---

## What you'll learn in this chapter

By the end, you should be able to explain *why* each pattern exists in real AI systems, not just copy syntax:

| Section | Skill you gain | Where it shows up in production |
|---------|----------------|----------------------------------|
| §1.0 | Orient yourself in the 2025–2026 AI stack | Architecture discussions, interviews |
| §1.1 Async | Run 10 LLM calls without waiting 10× | Batch embedding, parallel tool calls |
| §1.2 Generators | Stream tokens to the UI | Chat apps, SSE endpoints |
| §1.3 Pydantic | Parse unreliable LLM JSON safely | Structured outputs, tool schemas |
| §1.4 Decorators | Wrap retry/cache/tool logic | LangChain `@tool`, FastAPI routes |
| §1.5 Context managers | Guarantee cleanup on failure | DB connections, model loading |
| §1.6–1.9 | Types, pipelines, error handling | Every service you'll ship |

**Prerequisites:** None — entry chapter for the Python track.

**Checkpoint:** If you can write an async FastAPI endpoint that streams an LLM response, validates the output with Pydantic, and retries on rate limits — you've absorbed the core of this chapter.

---

## 1.0 The AI Engineering Landscape (2025–2026)

If you learned AI in 2023, the world looked like this: call GPT-4, paste a prompt, hope for the best. That era is over. In 2025–2026, **AI engineering** means designing *systems* — not tuning a single prompt.

Here is what is actually happening in industry right now, and why this chapter matters.

### From "chat with a model" to compound AI systems

Production apps rarely call one LLM once. They chain retrieval, routing, tool use, validation, and logging. Researchers call these **compound AI systems**: an LLM at the center, surrounded by retrieval, memory, evaluators, and guardrails.

```
User request
  → [Router]           pick the right workflow or knowledge base
  → [Retrieve]         RAG: pull fresh docs from your data (not model memory)
  → [Reason / Act]     agent loop: plan → call tools → observe → repeat
  → [Validate]         structured output, faithfulness check, block bad answers
  → [Log & evaluate]   trace every step for debugging and compliance
```

Your Python skills — async for parallel steps, generators for streaming, Pydantic for validation — are what make each box in that diagram reliable.

### What's changed since the early LLM boom

**RAG is the default, not an experiment.** Enterprises ground answers in internal docs, wikis, and databases. Frozen model weights cannot know your Q4 refund policy; retrieval at query time can. Hybrid search (semantic + keyword) and reranking are standard in serious deployments.

**Agents are real, but they need engineering discipline.** Autonomous loops that call APIs, query databases, and send emails are shipping — but successful teams treat agents as **state machines** with explicit steps, timeouts, and human-in-the-loop fallbacks. Free-form "let the model figure it out" chains break in production.

**MCP (Model Context Protocol) is becoming the USB-C of tools.** Instead of every framework inventing its own tool format, MCP standardizes how LLMs connect to Slack, GitHub, databases, and internal APIs. You'll see it in Chapter 4; Python is how most MCP servers are built.

**Multimodal is production-normal.** Text-only chat was phase one. Vision (PDFs, screenshots, diagrams), speech, and video understanding are now first-class in major APIs. Python SDKs expose these through the same async patterns you'll learn in §1.1.

**Open-source models changed the build-vs-buy math.** Llama, Mistral, DeepSeek, and others deliver strong performance at a fraction of proprietary API cost. Many teams run a small open model for retrieval/routing and a larger model for final generation — Python orchestrates both.

**Evaluation and observability are non-negotiable.** "It looks good in the demo" is not a ship criterion. Teams log retrieval quality, latency, cost per request, and faithfulness scores (tools like RAGAS). You cannot improve what you do not measure.

**Governance moved from slide decks to code.** Access control on retrieved documents, PII redaction before embedding, audit trails for agent actions — these are engineering tasks, not policy PDFs.

### Why Python still wins for AI engineering

| Language | Role in AI today |
|----------|------------------|
| **Python** | LLM SDKs, LangChain/LangGraph, RAG pipelines, PyTorch, eval tooling — **primary language for AI engineers** |
| TypeScript | Frontend chat UIs, some edge/serverless AI (Vercel AI SDK) |
| Java/Kotlin | Enterprise backends integrating AI via LangChain4j, Spring (this course has a Java track too) |
| SQL | Vector extensions (pgvector), feature stores, analytics on AI logs |

Nearly every library you'll use in this course — OpenAI SDK, LangChain, Transformers, FastAPI — is **Python-first**. The patterns in this chapter (async I/O, streaming, typed data models) appear in every subsequent chapter.

### How this chapter fits the full course

```
Chapter 1 (you are here)  →  Python foundations
Chapter 3–4               →  LangChain, LangGraph, MCP
Chapter 5                 →  RAG architectures
Chapter 7+                →  Evaluation, deployment, MLOps
```

We start with Python because every layer above assumes you can read and write async services, stream responses, and validate structured data. Skip this chapter and the later ones feel like magic incantations instead of engineering.

### Your first mental model: the AI engineer's job

An AI engineer in 2026 is not "the person who writes prompts." You are the person who:

1. **Connects** models to company data (RAG, MCP tools, APIs)
2. **Orchestrates** multi-step workflows (agents, routers, fallbacks)
3. **Guarantees** reliability (retries, timeouts, structured outputs, evals)
4. **Ships** observable, cost-aware services (logging, caching, batching)

Everything below teaches the Python mechanics for those four responsibilities. Read the code, run it, break it, fix it — that's how you'll learn.

---

## 1.1 Async Programming — Critical for LLM Calls

**Tutor's framing:** Every LLM API call is a network round-trip. If you process 100 documents sequentially, you wait 100× the latency. Async lets Python fire many requests concurrently while waiting on I/O — the single biggest throughput win in AI backends.

LLM API calls are **I/O-bound** (waiting for network). Async lets you fire multiple calls concurrently instead of waiting one-by-one.

### Why sync is slow for LLM calls

```python
import time
from openai import OpenAI

# Create a synchronous OpenAI client (blocks on each call)
client = OpenAI()

# SLOW: Sequential — each call blocks until the previous one finishes
def sequential_calls():
    start = time.time()
    results = []
    # This loop waits ~2s for each API call before starting the next
    # Total time = 2s + 2s + 2s = ~6s (all wasted waiting for the network)
    for prompt in ["Explain gravity", "Explain photosynthesis", "Explain TCP/IP"]:
        r = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
            # .create() BLOCKS here — Python sits idle waiting for OpenAI's server
        )
        # .choices[0] → first completion choice (there's usually only one)
        # .message.content → the actual text the model generated
        results.append(r.choices[0].message.content)
    print(f"Sequential: {time.time() - start:.1f}s")  # ~6s (2s × 3)
    return results

```

### The async solution: `asyncio.gather`

```python
import asyncio
from openai import AsyncOpenAI

# AsyncOpenAI is the async version of the client — its methods return coroutines
# A coroutine is a function that can be paused and resumed (not blocking)
client = AsyncOpenAI()

async def generate_parallel():
    """Fire multiple LLM calls concurrently — 3x faster than sequential."""
    prompts = ["Explain gravity", "Explain photosynthesis", "Explain TCP/IP"]

    # Build a list of coroutines (NOT started yet — just scheduled)
    # Each item is a "task description" — like sending 3 letters before waiting for replies
    tasks = [
        client.chat.completions.create(      # Returns a coroutine, does NOT run yet
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": p}]
        )
        for p in prompts
    ]

    # asyncio.gather(*tasks):
    #   - Starts ALL 3 tasks simultaneously (all 3 network requests go out at once)
    #   - Waits until ALL of them complete
    #   - Returns a list of results in the same order as the input tasks
    # *tasks unpacks the list: gather(task1, task2, task3)
    results = await asyncio.gather(*tasks)   # Total time ≈ max(2s, 2s, 2s) = ~2s

    # List comprehension: extract the text content from each response object
    return [r.choices[0].message.content for r in results]

# asyncio.run() creates an event loop, runs the coroutine, then closes the loop
# This is the entry point — you must call this to actually execute async code
responses = asyncio.run(generate_parallel())

```

### Handling partial failures with `asyncio.gather`

```python
async def safe_parallel(prompts: list[str]) -> list[str | None]:
    """Return None for failed calls instead of crashing the entire batch."""
    tasks = [
        client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": p}]
        )
        for p in prompts
    ]

    # return_exceptions=True changes gather's behavior:
    #   Default (False): if ANY task raises, gather immediately raises too (crashing all)
    #   With True: exceptions are returned AS VALUES in the results list instead of raised
    # This lets us handle each failure individually without losing successful results
    results = await asyncio.gather(*tasks, return_exceptions=True)

    output = []
    for r in results:
        # isinstance checks if r is an exception object (any exception type)
        # This is how we detect which tasks failed vs. succeeded
        if isinstance(r, Exception):
            print(f"Failed: {r}")
            output.append(None)        # Use None as a sentinel for "this call failed"
        else:
            # r is a successful response object — extract the text
            output.append(r.choices[0].message.content)
    return output

```

### Background tasks with `asyncio.create_task`

```python
async def process_document(doc_id: str):
    """Kick off background embedding while continuing other work."""

    # asyncio.create_task() schedules embed_document to run concurrently
    # BUT we don't await it here — Python moves to the next line immediately
    # Think of it as: "start this in the background, I'll check results later"
    embedding_task = asyncio.create_task(embed_document(doc_id))

    # While embedding is running in the background (network request in flight),
    # we await fetch_metadata — another async call that runs concurrently
    # This is like starting two downloads at the same time
    metadata = await fetch_metadata(doc_id)

    # NOW we wait for the embedding to finish (it may already be done!)
    # If it finished while we were fetching metadata, this returns instantly
    embedding = await embedding_task
    return {"metadata": metadata, "embedding": embedding}

```

### Async iterators — consuming streams

```python
async def stream_with_accumulation(prompt: str) -> str:
    """Stream tokens and also return the full response."""
    full_response = []   # Accumulate all tokens here to build the final string

    # stream=True tells OpenAI to send tokens as they're generated (Server-Sent Events)
    # Instead of waiting for the full response, we get partial chunks immediately
    stream = await client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        stream=True       # Without this, the API waits for the full response before sending
    )

    # async for works like a regular for loop but yields control between iterations
    # Each 'chunk' is a small piece of the response (often 1-5 tokens)
    async for chunk in stream:
        # delta is the NEW content in this chunk (can be None at start/end)
        delta = chunk.choices[0].delta.content
        if delta:                             # Skip empty/None chunks
            full_response.append(delta)       # Save for return value
            print(delta, end="", flush=True)  # end="" prevents newline; flush forces immediate display

    print()  # Print a newline after all tokens are done (cursor was left at end of last token)
    return "".join(full_response)  # Combine all tokens into one complete string

```

**Key async patterns:**
| Pattern | Use Case |
|---|---|
| `await` | Wait for a single coroutine |
| `asyncio.gather()` | Run multiple coroutines in parallel |
| `asyncio.gather(return_exceptions=True)` | Parallel, tolerating partial failures |
| `asyncio.create_task()` | Fire-and-forget background work |
| `async for` | Iterate over async streams (SSE, websockets) |
| `asyncio.run()` | Entry point — runs the event loop |
| `asyncio.wait_for(coro, timeout=5)` | Timeout on a single coroutine |

> **Interview Q:** "What's the difference between `asyncio.gather` and `asyncio.create_task`?"
> - `gather` runs coroutines concurrently AND awaits all of them to complete before continuing
> - `create_task` schedules a coroutine to run but you can continue working; await it later (or not at all)

---

## 1.2 Generators & Streaming — Token-by-Token Output

**Tutor's framing:** Users expect ChatGPT-style typing indicators, not a 30-second blank screen. Generators let you **yield** tokens as the model produces them — the standard pattern behind every modern chat UI and SSE endpoint.

### Basic generator vs. regular function

```python
# Regular function — loads EVERYTHING into memory before returning
def get_all_chunks(text: str) -> list[str]:
    # split() creates the ENTIRE list at once before returning
    # For 1000 sentences = 1000 strings all in RAM simultaneously
    return text.split(". ")  # Builds the whole list in RAM

# Generator function — 'yield' makes this a generator (not a regular function)
# When called, it returns a generator OBJECT — no code runs yet
def stream_chunks(text: str):
    for sentence in text.split(". "):
        # 'yield' is like a pausable return:
        #   1. Sends the value to the caller
        #   2. Pauses execution here
        #   3. When caller asks for next value, resumes from this exact line
        yield sentence  # Pauses here, caller gets the value, then resumes

# The caller uses 'for' to pull values one at a time
# At any moment, only ONE sentence is in memory (not all 1000)
for chunk in stream_chunks(long_text):
    send_to_client(chunk)  # Process each chunk as it arrives, before getting the next

```

### Streaming LLM tokens

```python
from openai import OpenAI
client = OpenAI()

def stream_response(prompt: str):
    """Yield tokens as they arrive — crucial for chat UIs."""
    # stream=True: OpenAI sends chunks as the model generates them
    # Without this, API waits until generation is COMPLETE (slow for chat UI)
    stream = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        stream=True
    )
    # The stream object is itself iterable — each iteration gives one chunk
    for chunk in stream:
        # delta.content is the NEW text in this chunk
        # It can be None (first chunk, last chunk, or metadata-only chunks)
        delta = chunk.choices[0].delta.content
        if delta:
            # 'yield' makes this a GENERATOR function
            # The function pauses here and returns delta to the caller
            # When caller asks for the next token, execution resumes after this line
            yield delta

# Calling stream_response() returns a generator object (no code runs yet)
# The 'for' loop drives it: each iteration calls next() → resumes after yield
for token in stream_response("Write a haiku about AI"):
    # end="" prevents Python from adding a newline after each token
    # flush=True forces immediate output (otherwise terminal buffers and shows all at once)
    print(token, end="", flush=True)

```

### Generator pipelines (composable processing)

```python
def tokenize_stream(prompt: str):
    """Stage 1: Source — generate tokens from LLM and yield them one by one."""
    stream = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        stream=True
    )
    for chunk in stream:
        # Only yield non-empty delta content (skip None/metadata chunks)
        if chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content  # Produces tokens one at a time

def filter_pii(tokens):
    """Stage 2: Transformer — accepts a token stream, yields a cleaned token stream.
    Receives tokens from ANY generator (not tightly coupled to tokenize_stream).
    """
    import re
    buffer = ""
    for token in tokens:          # 'tokens' is any iterable — pulls from tokenize_stream
        buffer += token            # Accumulate token into buffer (email may span multiple tokens)
        # Replace any complete email address pattern with the placeholder [EMAIL]
        # re.sub returns the cleaned string (or original if no match)
        cleaned = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
                         '[EMAIL]', buffer)
        yield cleaned              # Pass the (possibly cleaned) token downstream
        buffer = ""                # Reset buffer for next token

def log_tokens(tokens, log_func):
    """Stage 3: Observer — passes tokens through unchanged but records metrics."""
    total = 0
    for token in tokens:          # Pull from filter_pii (which pulls from tokenize_stream)
        total += len(token)        # Count characters for analytics
        yield token                # Pass the token downstream unchanged
    # This runs AFTER all tokens are exhausted (the for loop ends)
    log_func(f"Total chars streamed: {total}")

# Build the pipeline by nesting generators:
#   tokenize_stream → filter_pii → log_tokens
# Nothing runs yet! This just sets up the chain of generators
pipeline = log_tokens(filter_pii(tokenize_stream("Tell me about the user")), print)

# NOW execution starts — each next() call ripples up the chain:
# send_to_frontend asks log_tokens for a token
# → log_tokens asks filter_pii for a token
# → filter_pii asks tokenize_stream for a token
# → tokenize_stream asks OpenAI for the next chunk
for token in pipeline:
    send_to_frontend(token)

```

### Async generator version (for FastAPI streaming)

```python
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI

app = FastAPI()
async_client = AsyncOpenAI()  # Async client — required inside async functions

async def stream_llm(prompt: str):
    """Async generator — yields SSE-formatted chunks.
    'async def' + 'yield' = async generator (can be iterated with 'async for')
    """
    # 'await' pauses here until OpenAI returns the stream object
    # stream=True: OpenAI sends data as it generates (Server-Sent Events protocol)
    stream = await async_client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        stream=True
    )
    # 'async for' is like 'for' but releases the event loop between iterations
    # This lets other requests be processed while waiting for the next chunk
    async for chunk in stream:
        if chunk.choices[0].delta.content:
            # SSE (Server-Sent Events) format requires this exact structure:
            # "data: <payload>\n\n" — the double newline signals end of one event
            # The browser's EventSource API parses this automatically
            yield f"data: {chunk.choices[0].delta.content}\n\n"

    # Signal to the client that the stream is complete
    # Many frontend libraries check for this sentinel value
    yield "data: [DONE]\n\n"

@app.post("/stream")
async def stream_endpoint(prompt: str):
    # StreamingResponse takes a generator and streams its output to the client
    # Instead of waiting for all tokens, each yielded chunk is sent immediately
    # media_type="text/event-stream" tells the browser this is an SSE stream
    return StreamingResponse(stream_llm(prompt), media_type="text/event-stream")

```

> **Interview Q:** "How do generators save memory compared to lists?"
> - A list like `[x**2 for x in range(1_000_000)]` allocates 1M integers upfront (~8MB)
> - `(x**2 for x in range(1_000_000))` is a generator — computes each value on demand, uses ~200 bytes
> - For streaming: you can't return a list of tokens (you don't have them yet), so generators are the only option

---

## 1.3 Pydantic — Structured LLM Output

**Tutor's framing:** LLMs return text. Your application needs JSON, typed objects, and validated fields. Pydantic is the bridge — it catches `"score": "nine"` before it crashes your billing pipeline. OpenAI's structured outputs and LangChain tool schemas both build on this.

### The problem without Pydantic

```python
# Without Pydantic — fragile and error-prone
import json
raw = '{"title": "Inception", "score": "nine"}'  # LLM returned "nine" not 9.0
data = json.loads(raw)   # json.loads: parse JSON string → Python dict
# No type checking! data["score"] is the string "nine", not a number
print(data["score"] + 1)  # TypeError: can only concatenate str (not "int") to str
# This crashes at runtime — the LLM's bad output propagates silently until it explodes

```

### Pydantic saves you

```python
from pydantic import BaseModel, Field, field_validator
from openai import OpenAI
import json

# BaseModel is Pydantic's base class — it adds validation, serialization, and type coercion
class MovieReview(BaseModel):
    title: str = Field(description="Movie title")   # description is used in JSON schema / OpenAI tool calls
    sentiment: str = Field(description="positive, negative, or neutral")
    # ge=0 means "greater than or equal to 0", le=10 means "less than or equal to 10"
    # Pydantic raises a ValidationError if the LLM returns 11 or -1
    score: float = Field(ge=0, le=10, description="Rating 0-10")
    key_themes: list[str]   # Pydantic will validate this is actually a list of strings

    # @field_validator runs AFTER the field is set, letting you add custom validation logic
    @field_validator('sentiment')
    @classmethod                   # Must be classmethod — Pydantic calls it on the class, not instance
    def normalize_sentiment(cls, v):
        v = v.lower().strip()      # Normalize: "POSITIVE" or " positive " → "positive"
        if v not in ("positive", "negative", "neutral"):
            raise ValueError(f"Invalid sentiment: {v}")  # Pydantic catches this and formats it nicely
        return v                   # Return the cleaned value to store in the model

client = OpenAI()
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Review: Inception was mind-bending..."}],
    response_format={"type": "json_object"}  # Forces the model to output valid JSON
)
try:
    # model_validate_json: parse JSON string + validate all fields at once
    # If score="nine", Pydantic tries to coerce "nine" → float → fails → ValidationError
    review = MovieReview.model_validate_json(response.choices[0].message.content)
    print(review.sentiment)  # "positive" — normalized by our validator
    print(review.score)      # 9.0 — Pydantic coerced "9" (string) → 9.0 (float) automatically
except ValueError as e:
    # If LLM returns something completely wrong, we handle it gracefully instead of crashing
    print(f"LLM returned bad data: {e}")

```

### Nested Pydantic models (real-world complexity)

```python
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime

# A nested model — Entity objects are used inside ExtractedDocument
class Entity(BaseModel):
    text: str
    type: str  # PERSON, ORG, LOCATION, DATE, etc.
    confidence: float = Field(ge=0, le=1)  # Must be a probability between 0 and 1

class ExtractedDocument(BaseModel):
    title: Optional[str] = None   # Optional = can be None (the LLM might not find a title)
    summary: str                  # Required — must be present in the JSON
    entities: list[Entity]        # Pydantic RECURSIVELY validates each Entity in the list
    language: str = "en"          # Has a default value — if missing from JSON, uses "en"
    word_count: int               # Required, must be an integer (Pydantic coerces "450" → 450)

    # default_factory=datetime.utcnow: called ONCE per instance creation (not shared between objects)
    # If you used default=datetime.utcnow(), that would evaluate at CLASS DEFINITION time (wrong!)
    processed_at: datetime = Field(default_factory=datetime.utcnow)

# Pydantic recursively validates the entire structure — including the list of Entity objects
raw_json = """
{
    "title": "Q3 Earnings Report",
    "summary": "Apple reported strong earnings...",
    "entities": [
        {"text": "Apple", "type": "ORG", "confidence": 0.98},
        {"text": "Tim Cook", "type": "PERSON", "confidence": 0.95}
    ],
    "word_count": 450
}
"""
# model_validate_json: parses JSON string AND validates all nested models in one step
doc = ExtractedDocument.model_validate_json(raw_json)
print(doc.entities[0].text)  # "Apple" — entities[0] is a proper Entity object, not a dict
print(doc.processed_at)       # Auto-filled with current UTC time (not in the JSON)

```

### OpenAI structured outputs (strict schema enforcement)

```python
from pydantic import BaseModel
from openai import OpenAI

class CalendarEvent(BaseModel):
    name: str                   # Event name/title
    date: str                   # Date as string (e.g., "Friday", "2024-12-20")
    participants: list[str]     # List of participant names

client = OpenAI()
# client.beta.chat.completions.parse is OpenAI's "Structured Outputs" feature
# It uses constrained decoding — the model is physically FORCED to output valid JSON
# matching your Pydantic schema (unlike json_object mode which just tries to)
completion = client.beta.chat.completions.parse(
    model="gpt-4o",
    messages=[{
        "role": "user",
        "content": "Alice and Bob are meeting on Friday to review the Q4 roadmap."
    }],
    # Passing the Pydantic CLASS (not an instance) tells OpenAI the required JSON structure
    # OpenAI generates a JSON schema from the Pydantic class automatically
    response_format=CalendarEvent,
)
# .parsed returns a fully instantiated Pydantic object (not a JSON string)
# This NEVER fails to parse because the model was constrained to produce valid JSON
event = completion.choices[0].message.parsed
print(event.participants)  # ['Alice', 'Bob'] — already a Python list, not a JSON array string
print(event.date)          # 'Friday' — extracted by the model from natural language

```

**Why Pydantic matters in GenAI:**
- LLM outputs are unpredictable strings → Pydantic validates & enforces structure
- OpenAI's function calling returns JSON → Pydantic parses it safely
- LangChain uses Pydantic everywhere for tool definitions and output schemas
- FastAPI uses Pydantic for request/response validation automatically

---

## 1.4 Decorators — Framework Glue You'll See Everywhere

**Tutor's framing:** LangChain's `@tool`, FastAPI's `@app.post`, retry wrappers — all decorators. Once you understand "a decorator replaces `func` with `wrapper(func)`," framework code stops looking like magic.

### Understanding what decorators actually do

```python
# This:
@my_decorator
def my_func():
    pass

# Is exactly equivalent to:
def my_func():
    pass
my_func = my_decorator(my_func)

```

### Retry decorator for flaky LLM APIs

```python
import functools, time
import logging

# This is a "decorator factory" — a function that RETURNS a decorator
# We need the extra layer because we want to accept parameters (max_retries, delay, exceptions)
def retry_on_failure(max_retries=3, delay=1, exceptions=(Exception,)):
    """Retry decorator with exponential backoff for flaky LLM API calls."""

    # This is the actual decorator — it receives the function to wrap
    def decorator(func):
        # @functools.wraps copies __name__, __doc__, __annotations__ from func to wrapper
        # Without this: decorated_func.__name__ == "wrapper" (breaks logging & debugging)
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # *args captures positional arguments, **kwargs captures keyword arguments
            # This makes the wrapper work for ANY function signature
            for attempt in range(max_retries):  # attempt = 0, 1, 2 (for max_retries=3)
                try:
                    return func(*args, **kwargs)  # Call the original function
                except exceptions as e:            # Only catch specified exception types
                    if attempt == max_retries - 1:
                        raise  # We've exhausted retries — re-raise the last exception
                    # Exponential backoff: 1*2^0=1s, 1*2^1=2s, 1*2^2=4s
                    # This avoids hammering a struggling API server
                    wait = delay * (2 ** attempt)
                    logging.warning(f"Attempt {attempt+1} failed: {e}. Retrying in {wait}s")
                    time.sleep(wait)    # Block for 'wait' seconds before retrying
        return wrapper  # Return the wrapped function (replaces the original)
    return decorator    # Return the decorator (called with the function to wrap)

# @retry_on_failure(...) is called first → returns 'decorator'
# Then 'decorator' is applied to 'call_llm'
# Result: call_llm = decorator(call_llm) = wrapper
@retry_on_failure(max_retries=3, exceptions=(ConnectionError, TimeoutError))
def call_llm(prompt):
    # If this raises ConnectionError or TimeoutError, the decorator retries up to 3 times
    return client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}]
    )

```

### Caching decorator — avoid re-embedding the same text

```python
import functools
import hashlib

def lru_cache_with_ttl(maxsize=128, ttl_seconds=3600):
    """Cache with time-to-live — useful for embedding expensive LLM calls."""
    cache = {}  # Shared dictionary persists across all calls to the wrapped function

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Create a deterministic cache key from the function arguments
            # If you call get_embedding("hello") twice, both produce the same key
            # hashlib.md5 creates a fixed-length hex string from any input
            key = hashlib.md5(str(args).encode() + str(kwargs).encode()).hexdigest()

            if key in cache:
                result, timestamp = cache[key]   # Unpack tuple: (result, time_stored)
                # Check if the cached value is still fresh (within TTL)
                if time.time() - timestamp < ttl_seconds:
                    return result  # Cache HIT — return stored result, skip API call
                # If TTL expired, fall through to re-compute

            # Cache MISS (or TTL expired) — call the real function
            result = func(*args, **kwargs)
            # Store result WITH the current timestamp as a tuple
            cache[key] = (result, time.time())
            return result
        return wrapper
    return decorator

# This function costs ~$0.00002 per call — if called 10,000 times with same text = $0.20 wasted
# With caching: first call pays; subsequent calls with same text are FREE
@lru_cache_with_ttl(maxsize=1000, ttl_seconds=3600)
def get_embedding(text: str) -> list[float]:
    """Expensive operation — cache results to save API costs."""
    response = client.embeddings.create(model="text-embedding-3-small", input=[text])
    return response.data[0].embedding  # A list of 1536 floats (the embedding vector)

```

### Real-world usage: LangChain `@tool` decorator

```python
from langchain_core.tools import tool

# @tool converts a regular Python function into a LangChain Tool object
# LangChain reads the function's name, docstring, and type hints to:
#   1. Tell the LLM what the tool does (from docstring)
#   2. Tell the LLM what arguments it expects (from type hints)
#   3. Let the LLM decide WHEN to call it (from the description)
@tool
def search_knowledge_base(query: str) -> str:
    """Search the company knowledge base for relevant information.

    Use this when the user asks about internal policies, products, or procedures.
    Returns the top 3 relevant document excerpts.
    """
    # The docstring is the most important part — it tells the LLM exactly when and how to use this tool
    # A vague docstring → LLM calls the tool at wrong times or not at all

    # k=3: retrieve the 3 most similar documents
    results = vectorstore.similarity_search(query, k=3)

    # Join all results with separators so the LLM gets all relevant context in one string
    return "\n\n".join(r.page_content for r in results)

# The @tool decorator wraps our function and adds these attributes:
print(search_knowledge_base.name)         # "search_knowledge_base" (from function name)
print(search_knowledge_base.description)  # The full docstring (LLM reads this to decide when to call)
# .args_schema is automatically generated from the type hints: {"query": {"type": "string"}}

```

> **Interview Q:** "Why use `@functools.wraps` inside a decorator?"
> - Without it, the wrapper function overwrites the original's `__name__` and `__doc__`
> - `decorated_func.__name__` would be `"wrapper"` instead of the original name
> - This breaks logging, debugging, and introspection tools

---

## 1.5 Context Managers — Safe Resource Cleanup

**Tutor's framing:** AI services hold expensive resources: DB connections, loaded models, vector store clients. Context managers (`with` / `async with`) guarantee cleanup even when an LLM call throws — preventing connection leaks that take down production at 2 a.m.

### The `with` statement guarantees cleanup

```python
# PROBLEM: Without context manager — resource leak if exception occurs
f = open("data.txt")
data = f.read()  # If THIS throws (e.g., permission error), f.close() is NEVER called
f.close()        # Unreachable if the line above raises an exception → file descriptor leak
# File descriptor leaks can cause "Too many open files" errors in production

# SOLUTION: Context manager — the 'with' statement guarantees cleanup
with open("data.txt") as f:
    data = f.read()      # Even if this raises, Python GUARANTEES f.close() is called
# f.__exit__() is called here automatically — which calls f.close()
# This is equivalent to a try/finally block:
#   try:
#       data = f.read()
#   finally:
#       f.close()  # Always runs regardless of success or failure

```

### Custom context manager for timing LLM calls

```python
import time
from contextlib import contextmanager
from typing import Generator

# @contextmanager turns a generator function into a context manager
# The function must have exactly ONE yield — code before yield = __enter__, after = __exit__
@contextmanager
def timer(label: str) -> Generator[dict, None, None]:
    """Measure execution time. The yielded dict is populated on exit."""
    stats = {}                      # This dict is shared with the caller via 'as stats'
    start = time.perf_counter()     # High-resolution timer (better than time.time())
    try:
        yield stats  # ← PAUSE: Code inside 'with' block runs here; stats is passed to 'as stats'
        # When the 'with' block exits (normally or via exception), execution resumes here
    finally:
        # 'finally' runs whether the 'with' block succeeded or raised an exception
        elapsed = (time.perf_counter() - start) * 1000   # Convert seconds → milliseconds
        stats["elapsed_ms"] = elapsed   # Mutate the dict — caller's reference sees this update
        print(f"{label}: {elapsed:.0f}ms")   # :.0f = round to 0 decimal places

# Usage
with timer("LLM call") as stats:
    # 'stats' is the dict yielded by the generator
    # Execution pauses at yield, runs this block, then resumes after yield
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}]
    )
# After the 'with' block: timer's finally block runs, populates stats
print(f"Captured stats: {stats}")   # stats is now {"elapsed_ms": 823.1}
# Output: "LLM call: 823ms"
# Output: "Captured stats: {'elapsed_ms': 823.1}"

```

### Database connection context manager

```python
from contextlib import asynccontextmanager
import asyncpg

# @asynccontextmanager is the async version of @contextmanager
# Use this when setup/cleanup involves awaiting (DB connections, file I/O, etc.)
@asynccontextmanager
async def get_db_connection(dsn: str):
    """Manages DB connection lifecycle — always closes on exit."""
    conn = await asyncpg.connect(dsn)   # Open DB connection (async network call)
    try:
        yield conn   # ← Caller's 'async with' block runs here; conn is passed as the value
    except Exception as e:
        # If the caller's code raises any exception, rollback the transaction
        await conn.execute("ROLLBACK")   # Undo any uncommitted changes
        raise   # Re-raise the exception so the caller still sees the error
    else:
        # 'else' clause runs ONLY if NO exception was raised (successful execution)
        await conn.execute("COMMIT")     # Commit the transaction to make changes permanent
    finally:
        # 'finally' runs in ALL cases: success, exception, or even ROLLBACK
        await conn.close()   # Always release the connection back to the pool

# Usage — clean, no manual commit/close/rollback needed
async def store_embedding(text: str, embedding: list[float]):
    # 'async with' works like 'with' but calls __aenter__ and __aexit__ (async versions)
    async with get_db_connection(DATABASE_URL) as conn:
        # $1, $2 are parameterized placeholders — prevents SQL injection
        await conn.execute(
            "INSERT INTO embeddings (text, vector) VALUES ($1, $2)",
            text, embedding
        )
    # After this line: COMMIT was called (or ROLLBACK if an exception was raised)
    # The connection is CLOSED in either case — no resource leak possible

```

### FastAPI lifespan — startup/shutdown context manager

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI

# lifespan is a context manager for the entire app's lifetime (not per-request)
# FastAPI replaced @app.on_event("startup") / @app.on_event("shutdown") with this
@asynccontextmanager
async def lifespan(app: FastAPI):
    # === STARTUP CODE (runs once before the server starts accepting requests) ===
    print("Loading model into memory...")
    # app.state is a simple namespace for storing app-wide objects
    # Accessible anywhere via request.app.state.model
    app.state.model = load_model("path/to/model")         # Load ML model into RAM
    app.state.vectorstore = initialize_vectorstore()       # Open DB connections, build index

    yield   # ← The server runs here, handling requests until shutdown is triggered

    # === SHUTDOWN CODE (runs once when server stops: Ctrl+C, SIGTERM, etc.) ===
    print("Cleaning up resources...")
    app.state.vectorstore.close()   # Close DB connections gracefully

# Pass the lifespan function to FastAPI — it will call it when starting/stopping
app = FastAPI(lifespan=lifespan)
# Now all requests can access app.state.model — loaded once, reused for every request
# (Much better than loading the model on every request!)

```

---

## 1.6 Type Hints & Dataclasses

**Tutor's framing:** AI codebases grow fast. Type hints document intent; dataclasses and Pydantic models keep configs and eval results consistent. Your future self (and your teammates) will thank you.

### Type hints in practice

```python
from typing import Optional, Union, Any
from collections.abc import Iterator, AsyncIterator

# Basic type hints
def count_tokens(text: str, model: str = "gpt-4o") -> int: ...

# Optional (can be None)
def get_system_prompt(role: Optional[str] = None) -> str: ...

# Union (multiple types)
def process_input(data: Union[str, list[str]]) -> list[str]: ...

# Modern Python 3.10+ syntax (preferred)
def process_input(data: str | list[str]) -> list[str]: ...

# Generic types
def batch_embed(texts: list[str]) -> list[list[float]]: ...

# Callable type hints
from collections.abc import Callable
def apply_transform(text: str, transform: Callable[[str], str]) -> str:
    return transform(text)

```

### Dataclasses for config and results

```python
from dataclasses import dataclass, field
from typing import Optional

# @dataclass auto-generates __init__, __repr__, __eq__ from the field definitions
# Without @dataclass, you'd need to write def __init__(self, model="gpt-4o", ...): self.model = model
@dataclass
class LLMConfig:
    model: str = "gpt-4o"           # Default value: used if not provided at creation
    temperature: float = 0.7         # How "creative" the model is (0=deterministic, 2=chaotic)
    max_tokens: int = 1000           # Maximum tokens in the response
    system_prompt: Optional[str] = None  # Optional = this field can be None

    # IMPORTANT: Never use `stop_sequences: list[str] = []` in a dataclass!
    # That would share ONE list object between ALL instances (Python bug trap).
    # field(default_factory=list) creates a NEW empty list for EACH instance.
    stop_sequences: list[str] = field(default_factory=list)

    def __post_init__(self):
        """Validation runs automatically after __init__ finishes."""
        # Temperature must be in [0.0, 2.0] per OpenAI's API spec
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError(f"Temperature {self.temperature} out of range [0, 2]")

@dataclass
class EvalResult:
    latency_ms: float        # How long the API call took in milliseconds
    token_count: int         # Number of tokens in the response
    cost_usd: float          # Estimated cost of this API call in USD
    quality_score: float     # Score from 0-1 from evaluator

    # @property creates a computed attribute — accessed like a field but runs code
    # result.cost_per_token triggers this function (no parentheses needed)
    @property
    def cost_per_token(self) -> float:
        # Guard against division by zero (empty responses have token_count=0)
        return self.cost_usd / self.token_count if self.token_count else 0

# Type hints: list[EvalResult] tells the IDE and reader what this function expects
# dict[str, float] tells us the return type — keys are strings, values are floats
def process_results(results: list[EvalResult]) -> dict[str, float]:
    if not results:
        return {"avg_latency": 0, "total_cost": 0}  # Avoid division by zero on empty list
    return {
        # Generator expressions inside sum() — memory-efficient for large lists
        "avg_latency": sum(r.latency_ms for r in results) / len(results),
        "total_cost": sum(r.cost_usd for r in results),
        "avg_quality": sum(r.quality_score for r in results) / len(results),
    }

```

### Dataclass vs Pydantic — when to use which

```python
# Dataclass: fast, lightweight, for internal data structures
@dataclass
class EmbeddingCache:
    text: str
    vector: list[float]
    created_at: float = field(default_factory=time.time)

# Pydantic: for API inputs/outputs, LLM responses — has validation
from pydantic import BaseModel

class EmbeddingRequest(BaseModel):
    text: str           # Validated: must be a string
    model: str = "text-embedding-3-small"
    dimensions: int = 1536
    
    model_config = {"str_strip_whitespace": True}  # Auto-strip whitespace

```

| Feature | `@dataclass` | `Pydantic BaseModel` |
|---|---|---|
| Validation | None (just types) | Full, with error messages |
| JSON serialization | Manual | Built-in `.model_dump_json()` |
| Speed | Faster | Slightly slower |
| Best for | Internal structs, configs | API models, LLM output parsing |

---

## 1.7 List Comprehensions, `map`, `filter`, and `functools`

**Tutor's framing:** RAG pipelines transform lists of documents constantly — filter low scores, map to context strings, cache embeddings. These idioms appear in every retrieval and eval script you'll write.

```python
# List comprehension: [expression for item in iterable]
# Equivalent to: result = []; for t in texts: result.append(t.strip().lower())
texts = ["  Hello  ", "World  ", "  AI"]
cleaned = [t.strip().lower() for t in texts]  # ['hello', 'world', 'ai']
# .strip() removes leading/trailing whitespace; .lower() converts to lowercase

# Conditional comprehension: [expression for item in iterable if condition]
# The 'if' acts as a FILTER — only items passing the condition are included
long_texts = [t for t in texts if len(t.strip()) > 3]  # Only keep texts > 3 chars

# Dict comprehension: {key: value for ...}
# zip() pairs up elements from two lists: [("doc1", emb1), ("doc2", emb2), ...]
doc_ids = ["doc1", "doc2", "doc3"]
embeddings = [get_embedding(id) for id in doc_ids]  # List of embedding vectors
embedding_map = {id: emb for id, emb in zip(doc_ids, embeddings)}
# Result: {"doc1": [0.1, 0.2, ...], "doc2": [0.3, 0.1, ...], "doc3": ...}

# Set comprehension: {expression for ...}
# Sets automatically deduplicate — if 3 docs have the same source, you get it once
sources = {doc.metadata["source"] for doc in retrieved_docs}
# Result: {"policy.pdf", "manual.pdf"} — no duplicates

# Generator expression: (expression for ...) — lazy evaluation
# UNLIKE list comprehension, does NOT build the whole list in memory
# Passes values to sum() one by one — memory stays low even for 1M texts
total_tokens = sum(count_tokens(text) for text in huge_corpus)  # Memory: O(1), not O(n)

```

### `map` and `filter` — functional style

```python
# map: apply function to every element
token_counts = list(map(count_tokens, documents))  # Same as list comprehension

# filter: keep elements that pass a test  
relevant_docs = list(filter(lambda d: d.score > 0.8, retrieved_docs))

# Real-world: process search results pipeline
from functools import reduce

def build_context(docs: list) -> str:
    """Pipeline: filter → deduplicate → format → join."""
    relevant = filter(lambda d: d.score > 0.7, docs)
    unique = {d.page_content: d for d in relevant}.values()  # Deduplicate by content
    formatted = map(lambda d: f"[Source: {d.metadata['source']}]\n{d.page_content}", unique)
    return "\n\n---\n\n".join(formatted)

```

### `functools` utilities

```python
import functools

from openai import OpenAI
client = OpenAI()

# functools.partial: "freeze" some arguments of a function, creating a new specialized version
# Useful when you call the same function repeatedly with the same arguments
gpt4_call = functools.partial(
    client.chat.completions.create,  # The original function
    model="gpt-4o",                  # Frozen argument — always "gpt-4o"
    temperature=0                    # Frozen argument — always deterministic
)
# gpt4_call is now a function that only needs 'messages' — model and temperature are pre-filled
response = gpt4_call(messages=[{"role": "user", "content": "Hello"}])
# Equivalent to: client.chat.completions.create(model="gpt-4o", temperature=0, messages=[...])

# functools.lru_cache: Least Recently Used cache — memoizes return values
# maxsize=1024: cache holds at most 1024 entries; oldest are evicted when full
@functools.lru_cache(maxsize=1024)
def get_cached_embedding(text: str) -> tuple[float, ...]:
    """LRU cache for embeddings — same text = same embedding, no re-compute.

    IMPORTANT: lru_cache requires hashable arguments AND return values.
    - str is hashable ✓ (can be used as cache key)
    - list is NOT hashable ✗ (can't be dict key)
    - tuple IS hashable ✓ — so we return tuple instead of list
    """
    response = client.embeddings.create(model="text-embedding-3-small", input=[text])
    return tuple(response.data[0].embedding)  # Convert list → tuple for hashability
# First call: hits the API. Next 1023 calls with same text: returns cached value instantly

# functools.reduce: applies a binary function cumulatively to reduce a list to one value
# reduce(f, [a, b, c, d], init) = f(f(f(f(init, a), b), c), d)
from functools import reduce
# lambda acc, r: acc + r.cost_usd
#   acc = accumulated total so far
#   r = current EvalResult object
#   0.0 = initial value (the accumulator starts at 0)
# This is equivalent to: sum(r.cost_usd for r in eval_results)
total_cost = reduce(lambda acc, r: acc + r.cost_usd, eval_results, 0.0)

```

---

## 1.8 Exception Handling — Production LLM Apps

**Tutor's framing:** LLM APIs fail — rate limits, timeouts, malformed requests. Production code distinguishes *retry* (429, timeout) from *don't retry* (400 bad prompt). This section is the error-handling template you'll reuse in every service.

```python
from openai import RateLimitError, APITimeoutError, BadRequestError
import logging

# __name__ is the module name — makes logs traceable to the exact file
logger = logging.getLogger(__name__)

# Custom exception: carries extra context beyond just a message
# This helps callers understand WHY the call failed and with WHAT input
class LLMCallFailed(Exception):
    """Custom exception with context."""
    def __init__(self, message: str, prompt: str, attempt: int):
        super().__init__(message)   # Sets the standard exception message
        self.prompt = prompt        # Store the prompt that caused failure (for debugging)
        self.attempt = attempt      # Which retry number it failed on

async def robust_llm_call(prompt: str, max_retries: int = 3) -> str:
    """Production-grade LLM call with targeted error handling."""
    for attempt in range(max_retries):  # attempt = 0, 1, 2
        try:
            response = await async_client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                timeout=30.0   # After 30s, raise APITimeoutError — never hang indefinitely
            )
            return response.choices[0].message.content  # SUCCESS: return immediately

        except RateLimitError as e:
            # HTTP 429: you've sent too many requests per minute
            # Strategy: wait with exponential backoff — give the server time to recover
            wait = (2 ** attempt) * 10   # attempt=0: 10s, attempt=1: 20s, attempt=2: 40s
            logger.warning(f"Rate limited. Waiting {wait}s (attempt {attempt+1})")
            await asyncio.sleep(wait)    # async sleep — doesn't block other requests

        except APITimeoutError:
            # The request took longer than timeout=30s — server is overloaded
            # Strategy: retry with backoff, but raise custom error on final attempt
            if attempt == max_retries - 1:
                raise LLMCallFailed("LLM timed out", prompt, attempt)
            await asyncio.sleep(2 ** attempt)  # 1s, 2s before retrying

        except BadRequestError as e:
            # HTTP 400: our request was malformed (context too long, invalid format, etc.)
            # Strategy: DON'T retry — retrying won't fix a bad request
            # We need to fix the prompt code, not retry the same broken request
            logger.error(f"Bad request: {e}. Prompt: {prompt[:100]}...")
            raise  # Re-raise the SAME exception (not wrapped) so caller sees the original error

        except Exception as e:
            # Catch-all for unexpected errors (network errors, library bugs, etc.)
            logger.error(f"Unexpected error on attempt {attempt+1}: {e}")
            if attempt == max_retries - 1:
                raise  # Re-raise on final attempt

    # This line is reached only if all retries were consumed without returning
    raise LLMCallFailed(f"Failed after {max_retries} retries", prompt, max_retries)

```

---

## 1.9 Common Patterns & Interview-Ready Snippets

**Tutor's framing:** Singleton clients, token budget management, and rate-limited batch embedding — these are the snippets interviewers ask for and production code actually uses. Memorize the patterns, not the line numbers.

### Singleton pattern — shared LLM client

```python
class LLMClientSingleton:
    # Class-level variable shared across ALL instances of LLMClientSingleton
    # None means "not created yet"; once set, all calls share the same object
    _instance = None

    # @classmethod receives the CLASS as first argument (cls), not an instance (self)
    # This lets us access _instance without creating an object first
    @classmethod
    def get_instance(cls) -> AsyncOpenAI:
        if cls._instance is None:
            # Only creates the client the FIRST time this is called
            # All subsequent calls skip this block and return the existing client
            cls._instance = AsyncOpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),  # Read from environment (not hardcoded)
                max_retries=3,    # Built-in retry logic from the SDK
                timeout=30.0      # Per-request timeout in seconds
            )
        return cls._instance  # Always returns the SAME client object

# Usage: no matter how many times you call this, you get the same client
# This avoids creating a new connection pool on every request (expensive!)
client = LLMClientSingleton.get_instance()

```

### Token budget management

```python
import tiktoken

def truncate_to_token_limit(text: str, max_tokens: int = 4000, model: str = "gpt-4o") -> str:
    """Truncate text to fit within token budget."""
    # tiktoken is OpenAI's tokenizer — it counts tokens exactly as the API does
    # Different models use different tokenizers; always match the model you're calling
    enc = tiktoken.encoding_for_model(model)

    # enc.encode(text) converts text → list of integer token IDs
    # e.g., "Hello world" → [9906, 1917] (two tokens)
    tokens = enc.encode(text)

    if len(tokens) <= max_tokens:
        return text   # Already within budget — no truncation needed

    # Slice to first max_tokens token IDs, then decode back to text
    # enc.decode() converts token IDs → text string
    return enc.decode(tokens[:max_tokens])

def fit_context_to_window(
    system: str,            # System prompt (always keep — it sets the AI's behavior)
    history: list[dict],    # Previous conversation turns
    new_message: str,       # The user's latest message
    max_tokens: int = 120_000  # GPT-4o has 128K limit; we leave 8K for the response
) -> list[dict]:
    """Keep sliding window of conversation that fits in context."""
    enc = tiktoken.encoding_for_model("gpt-4o")

    # Inner helper — closure captures 'enc' from outer scope
    def count(text: str) -> int:
        return len(enc.encode(text))  # Returns number of tokens in text

    system_tokens = count(system)      # How many tokens the system prompt uses
    new_tokens = count(new_message)    # How many tokens the new question uses
    # How many tokens are LEFT for conversation history
    # -500 is a safety buffer (avoids off-by-one errors in token counting)
    available = max_tokens - system_tokens - new_tokens - 500

    # Make a copy so we don't mutate the original history list
    trimmed_history = list(history)

    # Keep removing the OLDEST message (index 0) until history fits in available tokens
    # This is the "sliding window" — we always keep the most recent context
    while trimmed_history and sum(count(m["content"]) for m in trimmed_history) > available:
        trimmed_history.pop(0)   # pop(0) removes and returns the first element (oldest)

    # Build the final messages array: system first, then history, then new question
    # The \ at end of line is a line continuation (the list concatenation spans two lines)
    return [{"role": "system", "content": system}] + trimmed_history + \
           [{"role": "user", "content": new_message}]

```

---

## Interview Questions & Answers

**Q: How has AI engineering changed from 2023 to 2026?**
> Early LLM apps were single-prompt demos. Today, production systems are **compound AI**: RAG for fresh knowledge, agents with MCP tools for actions, structured outputs for reliability, and eval/observability for trust. The engineer's job shifted from prompt writing to system design — orchestration, retrieval, validation, and cost control.

**Q: Why is Python the default language for GenAI engineering?**
> Python has first-class SDKs (OpenAI, Anthropic, Google), the dominant orchestration frameworks (LangChain, LangGraph), ML libraries (PyTorch, Transformers), and the fastest iteration cycle for prototypes that become production. Async Python maps directly to I/O-bound LLM workloads.

**Q: What is the GIL and does it affect async Python?**
> The Global Interpreter Lock (GIL) prevents true multi-threading for CPU-bound tasks. However, async/await is about **concurrency** (not parallelism) — while one coroutine awaits I/O, Python runs another. The GIL is released during I/O waits, so async works perfectly for LLM API calls.

**Q: When would you use `async def` vs. regular `def` for an LLM call?**
> Use `async def` when: the function makes network calls (LLM APIs), DB queries, or file I/O, and you want other code to run concurrently. Use regular `def` for CPU-bound work. Mixing them requires `asyncio.to_thread()` to run sync code without blocking the event loop.

**Q: How would you handle a scenario where you need to process 1000 documents with embeddings but don't want to hit rate limits?**

```python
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

## 1.10 Python async patterns for production (2026 supplement)

**Tutor's framing:** Interviewers ask about structured concurrency and connection pooling — not just `asyncio.gather`.

### `asyncio.TaskGroup` (Python 3.11+)

```python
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

### httpx connection pooling (FastAPI + OpenAI)

```python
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
