# Chapter 15: REST Web APIs (FastAPI)

> **Your tutor's note:** Your LLM app exposes an API — FastAPI is the Python standard. Streaming, auth, versioning, and webhooks are how production AI integrates with the rest of the company.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §15.1 | REST Principles (Quick Refresher) | REST principles refresher — resources, verbs, status codes — applied to AI endpoints. |
| §15.2 | Building a GenAI REST API (FastAPI) | FastAPI GenAI API: request models, dependency injection, and async handlers for LLM calls. |
| §15.3 | Streaming Endpoints (SSE) | SSE streaming endpoints — the standard pattern connecting your Python backend to React frontends. |
| §15.4 | API Authentication & Security | Authentication (JWT, API keys), rate limiting, and input validation — secure every public AI endpoint. |
| §15.5 | API Versioning & Documentation | API versioning and OpenAPI docs — version your prompts and models through the API contract. |
| §15.6 | API Integration Patterns for GenAI | Webhooks, batch endpoints, and async job patterns for long-running AI tasks. |

**Prerequisites:** Chapters 1 and 3. FastAPI + async LLM calls are the backend every frontend chapter expects.




**In production today:** Every GenAI product is an API product. SSE streaming endpoints, API keys, rate limiting, and OpenAPI docs are table stakes for AI engineer interviews and production deployments.

**Checkpoint:** Build a FastAPI endpoint with JWT auth, SSE streaming, and OpenAPI documentation.

---

## 15.1 REST Principles (Quick Refresher)

**Tutor's framing:** REST principles refresher — resources, verbs, status codes — applied to AI endpoints.

| Principle | Meaning | Example |
|---|---|---|
| **Stateless** | Each request contains all needed info | Auth token in every request header |
| **Resource-based** | URLs represent nouns, not verbs | `/api/documents/42` not `/getDocument?id=42` |
| **HTTP methods** | GET=read, POST=create, PUT=replace, PATCH=update, DELETE=remove | |
| **Status codes** | 200 OK, 201 Created, 400 Bad Request, 401 Unauthorized, 403 Forbidden, 404 Not Found, 422 Validation Error, 429 Rate Limited, 500 Server Error | |
| **Uniform interface** | Consistent structure across all endpoints | |

### HTTP Method Semantics

```
GET    /api/documents          → List all documents
GET    /api/documents/{id}     → Get one document
POST   /api/documents          → Create a new document
PUT    /api/documents/{id}     → Replace entire document
PATCH  /api/documents/{id}     → Update specific fields
DELETE /api/documents/{id}     → Delete a document

GET is idempotent + safe (no side effects)
PUT/DELETE/PATCH are idempotent (repeat = same result)
POST is neither (creates a new resource each time)
```

---

## 15.2 Building a GenAI REST API (FastAPI)

**Tutor's framing:** FastAPI GenAI API: request models, dependency injection, and async handlers for LLM calls.

```python
from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from typing import Optional
import uuid
import uvicorn

# FastAPI app with OpenAPI metadata (shown in /docs and /redoc)
app = FastAPI(
    title="GenAI Service",
    description="RAG-powered chat and document analysis API",
    version="1.0.0",
    docs_url="/docs",      # Interactive Swagger UI: browse and test endpoints in browser
    redoc_url="/redoc"     # Alternative API documentation (read-only, nicer format)
)

# CORS (Cross-Origin Resource Sharing) middleware:
# Browsers block JS requests to a different domain by default
# This middleware adds the right headers to allow your frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "https://myapp.com"],  # Allowed domains
    allow_credentials=True,  # Allow cookies and auth headers
    allow_methods=["*"],     # Allow all HTTP methods (GET, POST, DELETE, etc.)
    allow_headers=["*"],     # Allow all headers (Content-Type, Authorization, etc.)
)

# ── Request/Response Pydantic Models ──────────────────────────────────────────
# FastAPI automatically validates incoming request bodies against these models
# And serializes response dicts/objects according to the response_model

class ChatRequest(BaseModel):
    # ... = "required" (no default); Field sets constraints and documentation
    message: str = Field(..., min_length=1, max_length=4000, description="User message")
    conversation_id: Optional[str] = Field(None, description="Existing conversation ID (optional)")
    model: str = Field(default="gpt-4o", description="LLM model to use")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)   # ge=0, le=2 enforce API limits

    @field_validator('message')
    @classmethod
    def message_not_whitespace(cls, v):
        # Custom validation: reject messages that are just spaces
        if not v.strip():
            raise ValueError("Message cannot be only whitespace")
        return v.strip()   # Auto-strip whitespace from valid messages

class Source(BaseModel):
    document: str
    page: Optional[int] = None      # Optional: some sources don't have page numbers
    relevance: float = Field(ge=0.0, le=1.0)  # Similarity score must be 0-1

class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    conversation_id: str
    tokens_used: int
    model: str

class DocumentUploadResponse(BaseModel):
    document_id: str
    chunks_created: int
    status: str = "indexed"   # Default value

class ErrorResponse(BaseModel):
    detail: str
    error_code: str

# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post(
    "/api/v1/chat",
    response_model=ChatResponse,        # FastAPI validates and serializes the return value
    status_code=status.HTTP_200_OK,     # 200 for successful operation
    summary="Chat with RAG",            # Shown in API docs
    responses={
        # Document possible error responses for the API docs
        400: {"model": ErrorResponse, "description": "Invalid request"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
        500: {"model": ErrorResponse, "description": "Server error"},
    }
)
async def chat(request: ChatRequest):
    """RAG-powered chat endpoint. Retrieves relevant context and generates an answer.
    The docstring becomes the endpoint's description in the auto-generated API docs.
    """
    try:
        # 1. Semantic search: embed the question and find relevant document chunks
        docs = await vector_store.similarity_search(request.message, k=5)

        # 2. Generate answer grounded in the retrieved context
        answer = await llm.generate(
            prompt=build_rag_prompt(request.message, docs),
            model=request.model,
            temperature=request.temperature
        )

        # Build response — FastAPI serializes this according to ChatResponse schema
        return ChatResponse(
            answer=answer.text,
            sources=[
                Source(
                    document=d.metadata["filename"],
                    page=d.metadata.get("page"),  # .get() → None if key doesn't exist
                    relevance=d.score
                )
                for d in docs   # List comprehension to build sources list
            ],
            # Use provided conversation_id OR generate a new UUID if this is a new conversation
            conversation_id=request.conversation_id or str(uuid.uuid4()),
            tokens_used=answer.usage.total_tokens,
            model=request.model
        )
    except Exception as e:
        # HTTPException: FastAPI converts this to the right HTTP error response
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

@app.get("/api/v1/documents/{doc_id}", response_model=dict)
async def get_document(doc_id: str):
    # {doc_id} in the path is a path parameter — extracted from the URL
    doc = await db.get(doc_id)
    if not doc:
        # 404 Not Found: standard HTTP code for "resource doesn't exist"
        raise HTTPException(
            status_code=404,
            detail=f"Document {doc_id} not found"
        )
    return doc

@app.delete("/api/v1/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(doc_id: str):
    success = await db.delete(doc_id)
    if not success:
        raise HTTPException(status_code=404, detail="Document not found")
    # 204 No Content: DELETE succeeded, nothing to return in the body
    # FastAPI automatically returns an empty response when status_code=204

@app.post("/api/v1/documents", response_model=DocumentUploadResponse, status_code=201)
async def upload_document(file: bytes, filename: str, background_tasks: BackgroundTasks):
    """Upload and index a document asynchronously.
    Returns immediately with job ID — indexing runs in the background.
    """
    doc_id = str(uuid.uuid4())  # Generate unique ID for this document
    # background_tasks.add_task: schedule work to run AFTER the response is sent
    # This prevents the client from waiting for potentially slow indexing (30+ seconds)
    background_tasks.add_task(index_document, doc_id, file, filename)
    # Return immediately — client gets the ID and can check status later
    return DocumentUploadResponse(document_id=doc_id, chunks_created=0, status="processing")

# ── Health Check ──────────────────────────────────────────────────────────────

@app.get("/health", include_in_schema=False)  # include_in_schema=False: hidden from API docs
async def health():
    """Kubernetes/load balancer health check.
    Returns 200 if the server is running. Called every few seconds by orchestrators.
    """
    return {"status": "healthy", "version": "1.0.0"}

```

---

## 15.3 Streaming Endpoints (SSE)

**Tutor's framing:** SSE streaming endpoints — the standard pattern connecting your Python backend to React frontends.

```python
from fastapi.responses import StreamingResponse
import json
import asyncio

# Server-Sent Events (SSE) — server pushes tokens to browser as they arrive
@app.post("/api/v1/chat/stream")
async def chat_stream(request: ChatRequest):
    """Streaming chat endpoint — returns tokens as they're generated."""
    
    async def event_generator():
        try:
            # Stream LLM tokens
            async for chunk in llm.stream(request.message):
                if chunk:
                    # SSE format: "data: {json}\n\n"
                    yield f"data: {json.dumps({'token': chunk, 'type': 'token'})}\n\n"
                    await asyncio.sleep(0)  # Yield control to event loop
            
            # Send completion event
            yield f"data: {json.dumps({'type': 'done', 'conversation_id': str(uuid.uuid4())})}\n\n"
        
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(e)})}\n\n"
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # Disable Nginx buffering
        }
    )

# Client-side consumption (JavaScript):
"""
const response = await fetch('/api/v1/chat/stream', {
    method: 'POST',
    body: JSON.stringify({ message: 'Hello' }),
    headers: { 'Content-Type': 'application/json' }
});

const reader = response.body.getReader();
const decoder = new TextDecoder();

while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    
    const lines = decoder.decode(value).split('\n');
    for (const line of lines) {
        if (line.startsWith('data: ')) {
            const data = JSON.parse(line.slice(6));
            if (data.type === 'token') appendToUI(data.token);
            if (data.type === 'done') setComplete();
        }
    }
}
"""

```

---

## 15.4 API Authentication & Security

**Tutor's framing:** Authentication (JWT, API keys), rate limiting, and input validation — secure every public AI endpoint.

### JWT Bearer Token Authentication

```python
from fastapi import Depends, Security, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import jwt
from datetime import datetime, timedelta

SECRET_KEY = "your-secret-key-from-env"  # In production: os.getenv("JWT_SECRET")
ALGORITHM = "HS256"   # HMAC-SHA256: the standard JWT signing algorithm

# HTTPBearer: FastAPI security scheme that extracts the Bearer token from the Authorization header
# Expects: "Authorization: Bearer <token>" in the request header
security = HTTPBearer()

def create_token(user_id: str, role: str = "user", expires_hours: int = 24) -> str:
    """Create a signed JWT access token."""
    payload = {
        "sub": user_id,     # Subject: who the token is for (standard JWT claim)
        "role": role,       # Custom claim: user's permission level
        "exp": datetime.utcnow() + timedelta(hours=expires_hours),  # Expiry time
        "iat": datetime.utcnow()   # Issued At: when the token was created
    }
    # jwt.encode: signs the payload with our secret key using HS256
    # Returns a string like "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...."
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

# FastAPI Dependency: a function that's called before the endpoint handler
# If it raises HTTPException, the endpoint never runs
async def get_current_user(
    # Security(security): instructs FastAPI to extract the Bearer token from the header
    credentials: HTTPAuthorizationCredentials = Security(security)
) -> dict:
    """Dependency: verify JWT token and return the decoded payload."""
    token = credentials.credentials   # The raw token string (without "Bearer ")
    try:
        # jwt.decode: verifies the signature AND checks the exp claim
        # If expired or signature invalid, raises an exception
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload   # Returns the dict: {"sub": "user123", "role": "user", ...}
    except jwt.ExpiredSignatureError:
        # WWW-Authenticate header tells the client it needs to re-authenticate
        raise HTTPException(
            status_code=401,
            detail="Token expired",
            headers={"WWW-Authenticate": "Bearer"}
        )
    except jwt.InvalidTokenError as e:
        raise HTTPException(
            status_code=401,
            detail=f"Invalid token: {str(e)}",
            headers={"WWW-Authenticate": "Bearer"}
        )

def require_role(required_role: str):
    """Factory function: returns a FastAPI dependency that checks for a specific role.
    Usage: Depends(require_role("admin")) — creates a dependency on-the-fly.
    """
    async def role_checker(user: dict = Depends(get_current_user)):
        # Depends(get_current_user): first verify the JWT token, then check the role
        if user.get("role") != required_role:
            raise HTTPException(status_code=403, detail="Insufficient permissions")
            # 403 Forbidden: authenticated, but not authorized for this action
        return user
    return role_checker  # Return the inner function as a FastAPI dependency

# Depends(get_current_user): FastAPI calls get_current_user before calling this endpoint
# If the token is invalid, get_current_user raises HTTPException → endpoint never runs
@app.post("/api/v1/chat")
async def chat(request: ChatRequest, user: dict = Depends(get_current_user)):
    print(f"Request from user: {user['sub']}")   # user['sub'] = user ID from token

@app.delete("/api/v1/documents/{doc_id}")
async def delete_doc(doc_id: str, admin: dict = Depends(require_role("admin"))):
    # This endpoint is only callable by users with role="admin" in their JWT token
    ...

```

### Rate Limiting

```python
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from fastapi import Request
from fastapi.responses import JSONResponse

# Limiter: tracks request counts per client
# key_func=get_remote_address: rate limit PER IP ADDRESS (use user ID for per-user limits)
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter   # Attach to app so slowapi middleware can find it

# exception_handler: called when a specific exception type is raised anywhere in the app
# This replaces the default 429 response with our custom JSON format
@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,    # 429 Too Many Requests
        content={
            "detail": "Too many requests",
            "retry_after": exc.retry_after   # How many seconds to wait before retrying
        },
        # Retry-After header: standard HTTP header telling clients when to retry
        headers={"Retry-After": str(exc.retry_after)}
    )

# @limiter.limit() decorator: apply a rate limit to this specific endpoint
# "30/minute": 30 requests per minute per IP address
# Formats: "30/minute", "1000/hour", "10/second", "5/day"
@app.post("/api/v1/chat")
@limiter.limit("30/minute")   # Strict: chat is expensive (LLM + retrieval)
async def chat(request: Request, body: ChatRequest):
    # Note: rate-limited endpoints need 'request: Request' as a parameter
    # slowapi uses it to extract the client's IP for rate tracking
    ...

@app.post("/api/v1/embeddings")
@limiter.limit("100/minute")  # More lenient: embeddings are cheaper than full chat
async def embed(request: Request, text: str):
    ...

```

### API Key Authentication (simpler than JWT for service-to-service)

```python
from fastapi.security import APIKeyHeader
import secrets
import hashlib

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

# In production: store hashed keys in database
API_KEYS = {
    hashlib.sha256("user-key-abc123".encode()).hexdigest(): {"user": "user1", "tier": "basic"},
    hashlib.sha256("admin-key-xyz789".encode()).hexdigest(): {"user": "admin", "tier": "premium"},
}

async def verify_api_key(api_key: str = Security(api_key_header)):
    if not api_key:
        raise HTTPException(status_code=403, detail="API key required")
    
    key_hash = hashlib.sha256(api_key.encode()).hexdigest()
    if key_hash not in API_KEYS:
        raise HTTPException(status_code=403, detail="Invalid API key")
    
    return API_KEYS[key_hash]

@app.post("/api/v1/chat")
async def chat(request: ChatRequest, client: dict = Depends(verify_api_key)):
    ...

```

---

## 15.5 API Versioning & Documentation

**Tutor's framing:** API versioning and OpenAPI docs — version your prompts and models through the API contract.

```python
from fastapi import APIRouter

# APIRouter: like a mini FastAPI app — groups related endpoints with a shared prefix
# All routes added to v1_router get "/api/v1" prepended automatically
# tags=["v1"]: groups these endpoints under a "v1" section in /docs

v1_router = APIRouter(prefix="/api/v1", tags=["v1"])
v2_router = APIRouter(prefix="/api/v2", tags=["v2"])

@v1_router.post("/chat")
async def chat_v1(request: ChatRequestV1):
    """Original: returns plain answer (DEPRECATED - use v2)"""
    # Old clients can continue using /api/v1/chat indefinitely
    return {"answer": generate_answer(request.message)}

@v2_router.post("/chat")
async def chat_v2(request: ChatRequestV2):
    """V2: enriched response with confidence scores, citations, conversation tracking"""
    # New clients use /api/v2/chat with the richer response format
    return {
        "answer": "...",
        "confidence": 0.92,        # New field: how confident the model is
        "sources": [...],           # New field: citation links
        "conversation_id": str(uuid.uuid4()),  # New field: for conversation threading
        "tokens_used": 234          # New field: for cost tracking
    }

# Register both routers with the app
# Requests to /api/v1/chat → chat_v1
# Requests to /api/v2/chat → chat_v2
app.include_router(v1_router)
app.include_router(v2_router)

# FastAPI auto-generates complete API documentation from your code:
# /docs → Swagger UI: interactive docs where you can call endpoints directly in the browser
# /redoc → ReDoc: cleaner read-only documentation, good for sharing with clients
# /openapi.json → Machine-readable JSON schema (useful for code generation)
# ALL of this is FREE — just run the server, no extra configuration needed

# Alternative versioning strategies:
# Strategy 2: Accept header (less common, more RESTful purists)
# Accept: application/vnd.api+json;version=2.0  ← client specifies version in header

# Strategy 3: Query parameter (easiest for testing, less elegant)
# GET /api/chat?version=2  ← version in URL query string

```

### API Documentation with OpenAPI

```python
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(
    title="GenAI Platform API",
    description="""
## GenAI Platform API

AI-powered document analysis and chat service.

### Authentication
All endpoints require Bearer token authentication:

```
Authorization: Bearer <your-jwt-token>
```

### Rate Limits
- Chat: 30 req/min
- Embeddings: 100 req/min

### Versioning
Current version: v1 (v2 in beta)
""",
    version="1.0.0",
    contact={
        "name": "Platform Team",
        "email": "platform@company.com"
    },
    license_info={
        "name": "MIT",
    }
)

class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        example="What is the refund policy for premium members?",
        description="The user's message or question"
    )
    model: str = Field(
        default="gpt-4o",
        example="gpt-4o",
        description="LLM model to use"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "message": "What is the refund policy for premium members?",
                "model": "gpt-4o",
                "temperature": 0.7
            }
        }
```

---

## 15.6 API Integration Patterns for GenAI

**Tutor's framing:** Webhooks, batch endpoints, and async job patterns for long-running AI tasks.

### Pattern 1: Webhook (async long-running jobs)

```python
from fastapi import BackgroundTasks
import httpx

@app.post("/api/v1/analyze")
async def analyze_document(
    request: AnalyzeRequest,
    background_tasks: BackgroundTasks   # FastAPI injects this automatically
):
    """Long-running analysis → responds immediately with job ID, processes async.

    WHY: AI document analysis can take 30+ seconds. Keeping the HTTP connection
    open that long is fragile (timeouts, load balancer limits). Instead:
    1. Accept the request immediately
    2. Start background processing
    3. Return job ID (client can poll or receive webhook)
    """
    job_id = str(uuid.uuid4())   # Unique identifier for this analysis job

    # Store initial status in DB/cache so clients can poll it
    await db.set(f"job:{job_id}", {"status": "pending"})

    # Schedule the actual work to run AFTER the response is sent
    # background_tasks.add_task: registers a function to run post-response
    # This is non-blocking: the current request handler returns immediately
    background_tasks.add_task(
        run_analysis_and_callback,   # Function to call
        job_id=job_id,               # Arguments passed to the function
        document_url=request.document_url,
        callback_url=request.callback_url
    )

    # Return immediately — client doesn't wait for analysis to complete
    return {
        "job_id": job_id,
        "status": "processing",
        "estimated_seconds": 30,
        "poll_url": f"/api/v1/jobs/{job_id}"   # Where to check status
    }

@app.get("/api/v1/jobs/{job_id}")
async def get_job_status(job_id: str):
    """Polling endpoint: client calls this periodically to check if job is done."""
    job = await db.get(f"job:{job_id}")
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job   # Returns {"status": "processing"} or {"status": "complete", "result": ...}

async def run_analysis_and_callback(job_id: str, document_url: str, callback_url: str):
    """Background task: process the document and notify the caller when done."""
    try:
        # This can take 10-60 seconds — completely fine in a background task
        result = await expensive_ai_analysis(document_url)

        # Update job status to "complete" with the result
        await db.set(f"job:{job_id}", {"status": "complete", "result": result})

        # Optional webhook callback: proactively notify the caller instead of making them poll
        if callback_url:
            # httpx.AsyncClient: async HTTP client (like requests but async)
            # 'async with': ensures the client is properly closed after the request
            async with httpx.AsyncClient() as client:
                await client.post(
                    callback_url,
                    json={"job_id": job_id, "status": "complete", "result": result},
                    timeout=10.0   # Don't wait more than 10s for the webhook receiver
                )
    except Exception as e:
        # Store failure — don't silently swallow errors
        await db.set(f"job:{job_id}", {"status": "failed", "error": str(e)})

```

### Pattern 2: Retry with exponential backoff

```python
import httpx
from tenacity import (
    retry,              # The decorator
    stop_after_attempt, # When to give up
    wait_exponential,   # How long to wait between retries
    retry_if_exception_type,  # Which exceptions trigger a retry
    before_sleep_log    # Log before each retry sleep
)
import logging

logger = logging.getLogger(__name__)

# @retry is from the tenacity library — production-grade retry logic
# Compose behaviors by combining multiple tenacity primitives:
@retry(
    stop=stop_after_attempt(4),              # Give up after 4 attempts (1 initial + 3 retries)
    wait=wait_exponential(multiplier=1, min=1, max=30),  # Wait 1s, 2s, 4s, 8s... (capped at 30s)
    # Only retry on these specific exception types (don't retry on authentication errors, etc.)
    retry=retry_if_exception_type((httpx.ConnectError, httpx.TimeoutException)),
    # before_sleep: log a WARNING before each retry sleep (so you know it's retrying)
    before_sleep=before_sleep_log(logger, logging.WARNING)
)
async def call_external_api(prompt: str) -> str:
    """Call external LLM API with automatic retry on transient network errors.

    Retries on: connection errors, timeouts
    Does NOT retry on: 400 Bad Request, 401 Unauthorized, 403 Forbidden (fix the code instead)
    """
    # httpx.AsyncClient: async HTTP client — must be used inside async functions
    # timeout=30.0: global request timeout — raises TimeoutException after 30 seconds
    # 'async with': ensures the client is closed and connections released after the block
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": prompt}]
            }
        )
        # raise_for_status(): checks the HTTP status code
        # If 4xx or 5xx → raises httpx.HTTPStatusError (does NOT trigger retry — only network errors do)
        # If 2xx → returns normally
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

```

### Pattern 3: Circuit breaker

```python
import circuitbreaker

@circuitbreaker.circuit(
    failure_threshold=5,    # Open circuit after 5 consecutive failures
    recovery_timeout=60,    # Wait 60s before trying again
    expected_exception=httpx.HTTPError
)
async def call_llm_service(prompt: str) -> str:
    """Circuit breaker prevents cascading failures.
    
    States:
    - CLOSED: normal operation
    - OPEN: all calls fail immediately (after threshold failures)
    - HALF-OPEN: one test request (if it succeeds, close; if fails, re-open)
    """
    response = await httpx.post("http://llm-service:8000/generate", json={"prompt": prompt})
    response.raise_for_status()
    return response.json()["text"]

```

---

## Interview Questions & Answers

**Tutor's framing:** Connect these answers to 2026 production reality — compound AI systems, eval gates, and observability — not just textbook definitions.

**Q: What's the difference between PUT and PATCH?**
> `PUT` replaces the **entire** resource with the new payload. If a field is missing from the PUT body, it gets deleted/reset. `PATCH` applies a **partial update** — only the fields in the payload are changed. Example: a user object with 10 fields. If you PATCH with `{"email": "new@email.com"}`, only the email changes. If you PUT with only `{"email": "new@email.com"}`, all other 9 fields get reset to null.

**Q: What HTTP status codes should a REST API return and when?**
> 200 OK (successful GET/PATCH/PUT), 201 Created (successful POST), 204 No Content (successful DELETE), 400 Bad Request (malformed syntax, invalid data — client's fault), 401 Unauthorized (not authenticated), 403 Forbidden (authenticated but not authorized), 404 Not Found, 409 Conflict (duplicate resource), 422 Unprocessable Entity (validation error — FastAPI default for Pydantic failures), 429 Too Many Requests (rate limit), 500 Internal Server Error, 502 Bad Gateway (upstream service failed), 503 Service Unavailable.

**Q: How would you design an API endpoint for a long-running LLM task (e.g., analyzing a 100-page document)?**
> Use the async job pattern: (1) POST `/analyze` → immediately returns `{"job_id": "abc123", "status": "processing"}`. (2) Store job state in Redis/DB. (3) Process in background (Celery, background task, queue). (4) GET `/jobs/abc123` → client polls for status. (5) Once complete, status changes to "done" with the result. (6) Optional: support webhook callbacks (the server notifies the client instead of polling). This is better than a long HTTP request (which times out, loses connection, blocks server threads).

**Q: How does your FastAPI app handle exceptions globally?**
```python
from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Return standardized error format for Pydantic validation failures."""
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Validation error",
            "errors": exc.errors(),
            "body": exc.body
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Catch-all: log and return 500 without leaking internal details."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "request_id": request.state.request_id}
    )

```

<!-- interview-addendum-2026 -->
### 2026 interview addendum

**Q: SSE vs WebSocket for streaming chat completions?**
> **SSE** for one-way token streams — simpler, proxy-friendly, auto-reconnect. **WebSocket** when client sends cancel mid-stream or bidirectional tool status. Most RAG APIs use SSE from FastAPI `StreamingResponse`.

**Q: How do you hide LLM API keys from the browser?**
> Browser calls your `/api/chat`; server holds provider key. Never expose keys in React env vars prefixed `NEXT_PUBLIC_` or bundled JS.

---


<!-- gap-section-2026 -->

## 15.7 Advanced API patterns (2026 supplement)

**Tutor's framing:** Production GenAI APIs mirror OpenAI's surface — even when backed by vLLM.

**OpenAI-compatible proxy:** vLLM and TGI expose `/v1/chat/completions` — your gateway can route `gpt-4o` label to self-hosted model transparently.

```python
# Client points at your gateway; gateway routes by model name
client = OpenAI(base_url="https://ai-gateway.corp/v1", api_key="...")

```

**Per-tenant rate limiting:** Use Redis sliding window keyed by `tenant_id` + `model` — prevents one customer from exhausting GPU budget.

**Webhook signatures:** Verify `X-Signature` HMAC on inbound webhooks (Stripe-style) when external systems trigger async AI jobs.

**Next:** [Chapter 16 — CI/CD Pipelines →](16_cicd_pipelines.md)