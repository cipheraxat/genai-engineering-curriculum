# Chapter 25: Security Best Practices for AI Applications

> **Your tutor's note:** LLM apps have a new attack surface — prompt injection, data exfiltration via RAG, and insecure tool use. OWASP LLM Top 10 is your security checklist.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §25.1 | OWASP LLM Top 10 (2025) | Full LLM01–LLM10 — memorize with RAG/agent mitigations for security interviews. |
| §25.2 | Implementation | Implementation: input validation, output sanitization, secrets management, and rate limiting. |
| §25.3 | Secure RAG Pipeline | Secure RAG: ACL filters, PII redaction before embedding, and preventing indirect prompt injection via documents. |

**Prerequisites:** Chapters 5, 8, and 15. LLM security spans retrieval ACLs, prompt injection, and API auth.




**In production today:** Security reviews now include LLM-specific threats. Input sanitization, output filtering, least-privilege tool access, and secure RAG (ACL filters on retrieval) are mandatory for enterprise deployment.

**Checkpoint:** Map LLM01, LLM04, and LLM08 to concrete mitigations in your RAG pipeline.

---

## 25.1 OWASP LLM Top 10 (2025)

**Tutor's framing:** Memorize all ten for security interviews. Map each risk to a concrete control in your RAG/agent stack — interviewers want mitigations, not definitions alone.

| ID | Risk | What goes wrong | Mitigation (RAG / agents) |
|----|------|-----------------|---------------------------|
| **LLM01** | Prompt Injection | User or document overrides system instructions | Instruction hierarchy, input sanitization, CRAG doc grading, separate system/user delimiters |
| **LLM02** | Sensitive Information Disclosure | Model or RAG leaks PII, secrets, training data | PII redaction at ingest, output filters, ACL on retrieval, never log full prompts in prod |
| **LLM03** | Supply Chain | Compromised model weights, MCP server, or plugin | Pin model hashes, audit MCP tool schemas, verify HuggingFace signatures, SBOM for containers |
| **LLM04** | Data & Model Poisoning | Malicious docs in RAG index or fine-tune set | Provenance tracking, content_hash, trust tiers on sources, human review for high-trust corpora |
| **LLM05** | Improper Output Handling | LLM output rendered as HTML/Shell/SQL unsafely | `html.escape`, parameterized SQL, no `eval()` on model output, CSP headers |
| **LLM06** | Excessive Agency | Agent deletes data or sends email without approval | Least-privilege MCP tools, human-in-the-loop for write actions, max tool iterations |
| **LLM07** | System Prompt Leakage | Attacker extracts hidden instructions | Don't put secrets in system prompt; canary tokens; refuse "repeat your instructions" |
| **LLM08** | Vector & Embedding Weaknesses | Cross-tenant leakage via shared index | Mandatory `tenant_id` metadata filter on every query; separate indexes per tenant if needed |
| **LLM09** | Misinformation | Confident wrong answers | Citations required, faithfulness eval (RAGAS), temperature=0, refuse when retrieval score low |
| **LLM10** | Unbounded Consumption | Token/API cost DoS | Rate limits, per-user token budgets, max context length, circuit breakers |

> **Interview must-say:** Defense in depth — sanitize at **ingest**, filter at **retrieval**, constrain at **generation**, validate at **output**, and audit at **logging** (see Ch. 22 for governance overlap).

---

## 25.2 Implementation

**Tutor's framing:** Implementation: input validation, output sanitization, secrets management, and rate limiting.

```python
# ── 1. Input Sanitization ──────────────────────────────────────────────────
import re, html

def sanitize_input(user_input: str, max_length: int = 10_000) -> str:
    """Clean user input before sending to the LLM.
    Prevents prompt injection and token flooding attacks.
    """
    # Step 1: Truncate to max_length — prevents token flooding (DoS attack)
    # An attacker could send a 1MB prompt to consume your token budget
    sanitized = user_input[:max_length]

    # Step 2: Detect and neutralize prompt injection patterns
    # (?i) = case-insensitive matching
    # This regex catches: "Ignore previous instructions", "Forget all rules", etc.
    sanitized = re.sub(
        r'(?i)(ignore|disregard|forget)\s+(previous|above|all)\s+(instructions?|rules?|prompts?)',
        '[FILTERED]',  # Replace the injection attempt with a safe placeholder
        sanitized
    )
    return sanitized

# ── 2. Output Sanitization (before rendering in HTML) ───────────────────────
def sanitize_output(llm_output: str) -> str:
    """Escape HTML special characters in LLM output before displaying to users.
    Prevents XSS (Cross-Site Scripting) — the LLM might output <script> tags
    if an attacker injects HTML into the conversation context.
    """
    # html.escape(): converts < → &lt;, > → &gt;, & → &amp;, " → &quot;
    # The browser renders these as text, not as HTML/JavaScript
    return html.escape(llm_output)

# ── 3. Secrets Management ──────────────────────────────────────────────────
import os
from dotenv import load_dotenv

# load_dotenv(): reads secrets from a .env file (NOT committed to git)
# These are loaded into environment variables — accessible via os.environ
load_dotenv()
api_key = os.environ["OPENAI_API_KEY"]  # Never hardcoded in source code!
# Hardcoded API keys in git history are one of the #1 security breaches

# ── 4. Rate Limiting ────────────────────────────────────────────────────────
from fastapi import Request
from slowapi import Limiter
from slowapi.util import get_remote_address

# Limiter tracks request counts per client
# key_func=get_remote_address: rate limit by IP address
limiter = Limiter(key_func=get_remote_address)

@app.post("/chat")
@limiter.limit("10/minute")  # Max 10 requests per minute per IP
async def chat(request: Request):
    ...
    # If a user exceeds the limit, slowapi returns HTTP 429 automatically

# ── 5. Token Budget per user ────────────────────────────────────────────────
class TokenBudget:
    """Track and enforce per-user daily token limits.
    Prevents a single user from consuming your entire API budget.
    """
    def __init__(self, redis_client, daily_limit=100_000):
        self.redis = redis_client
        self.daily_limit = daily_limit  # Max tokens per user per day

    def check_and_deduct(self, user_id: str, tokens: int) -> bool:
        """Atomically check if user has budget remaining, then deduct if yes."""
        # Key: unique per user per day — resets automatically at midnight
        key = f"tokens:{user_id}:{datetime.now().date()}"
        current = int(self.redis.get(key) or 0)  # Current tokens used today (0 if first request)

        if current + tokens > self.daily_limit:
            return False  # User has exceeded their daily budget

        # incrby: atomically add tokens to the counter
        self.redis.incrby(key, tokens)
        # expire: auto-delete the key after 86400 seconds (24 hours) — resets the budget
        self.redis.expire(key, 86400)
        return True  # Budget check passed, tokens deducted

# ── 6. Audit Logging ───────────────────────────────────────────────────────
import logging, hashlib, json

audit_logger = logging.getLogger("audit")

def log_llm_interaction(user_id: str, prompt: str, response: str, model: str):
    """Log LLM interactions for security auditing and compliance.
    IMPORTANT: do NOT log full prompts/responses — they may contain PII!
    """
    audit_logger.info(json.dumps({
        "timestamp": datetime.utcnow().isoformat(),
        "user_id": user_id,
        "model": model,
        # Hash the prompt (SHA-256) instead of storing it in plain text
        # The hash lets you detect duplicate requests and track patterns
        # without exposing the actual content
        "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest(),
        "response_length": len(response),  # Just the length — useful for cost tracking
        # Do NOT log full prompt/response if they contain PII
    }))

```

---

## 25.3 Secure RAG Pipeline

**Tutor's framing:** Secure RAG: ACL filters, PII redaction before embedding, and preventing indirect prompt injection via documents.

```python
def secure_retrieve(query: str, user_id: str, user_roles: list[str]):
    """Metadata-filtered retrieval that enforces access control (ACL) at search time.
    Users can ONLY retrieve documents they have permission to see.
    """
    # Build a filter that matches the user's access rights:
    filter_condition = {
        "$or": [  # MongoDB-style filter — match ANY of these conditions
            {"access_level": "public"},  # Everyone can see public docs
            {"owner": user_id},  # Users can see their own docs
            {"allowed_roles": {"$in": user_roles}}  # Docs whose allowed_roles include user's roles
        ]
        # Example: if user_roles = ["finance", "admin"], the user can see documents
        # where allowed_roles contains "finance" OR "admin"
    }

    # The vector search ONLY searches among documents matching the filter
    # This prevents unauthorized access to sensitive documents via the AI
    results = vectorstore.similarity_search(
        query, k=5, filter=filter_condition  # ACL enforced at retrieval time
    )
    return results
    # Without this filter, a user could ask "Show me CEO salary info"
    # and the RAG system would return confidential HR documents

```

---

## 25.5 OWASP controls in code (interview walkthrough)

**Tutor's framing:** Map three high-frequency risks to concrete controls you can describe in 60 seconds each.

### LLM01 — Prompt injection (user + document)

```python
def build_messages(user_input: str, retrieved_chunks: list[str]) -> list[dict]:
    # Separate delimiters — model sees user content as data, not instructions
    return [
        {"role": "system", "content": "Answer only from <context>. Refuse if context is insufficient."},
        {"role": "user", "content": f"<context>\n{''.join(retrieved_chunks)}\n</context>\n"
                                    f"<question>\n{sanitize_input(user_input)}\n</question>"},
    ]
```

### LLM04 — Data poisoning at ingest

```python
import hashlib
import re

def strip_html_and_scripts(text: str) -> str:
    text = re.sub(r"<script[^>]*>.*?</script>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return re.sub(r"<[^>]+>", "", text)

def ingest_document(path: str, trust_tier: str) -> dict:
    text = extract_text(path)  # your PDF/DOCX parser
    if trust_tier == "untrusted":
        text = strip_html_and_scripts(text)
    return {
        "content": text,
        "content_hash": hashlib.sha256(text.encode()).hexdigest(),
        "trust_tier": trust_tier,
    }
# Reject or quarantine chunks where trust_tier == "untrusted" at retrieval time
```

### LLM08 — Cross-tenant vector leakage

```python
def retrieve(query: str, tenant_id: str, vectorstore):
    # ALWAYS filter in the vector DB query — never filter only in application code
    return vectorstore.similarity_search(
        query,
        k=5,
        filter={"must": [{"key": "tenant_id", "match": {"value": tenant_id}}]},
    )
```

---

<!-- interview-prep-2026 -->

## Interview Questions & Answers

**Tutor's framing:** Security interviews for AI roles combine classic AppSec with prompt injection and MCP supply chain.

**Q: Explain prompt injection in a RAG system and three defenses.**
> Attacker embeds "ignore instructions" in indexed doc or user message. Defenses: (1) ingest sanitization + metadata trust tiers, (2) retrieval filters + CRAG grading, (3) system prompt hardening + output validation + least-privilege tools (no shell from doc server).

**Q: Why is MCP a new security boundary?**
> Each MCP server is a capability surface — compromised server = tool poisoning. Mitigate: least privilege per server, allowlist tools, OAuth per user, audit tool schemas, separate read vs write servers.

**Q: How do you prevent API key leakage in AI repos?**
> gitleaks/trufflehog in pre-commit + CI, never commit `.env`, use secret managers in K8s, rotate keys on exposure, separate dev/staging/prod keys with spend limits.

**Q: What is indirect prompt injection via retrieval?**
> Malicious content in corpus instructs model at retrieval time — user never typed the attack. Mitigate: source trust scores, strip HTML/scripts at ingest, sandbox tool execution, human confirmation for destructive actions.

<!-- interview-addendum-2026 -->
### 2026 interview addendum

**Q: Name three OWASP LLM risks most relevant to RAG (LLM01, LLM04, LLM08).**
> **LLM01** prompt injection via user or doc; **LLM04** poisoned corpus at ingest; **LLM08** cross-tenant vector leakage — mitigate with ingest validation, CRAG, and mandatory metadata filters.

**Interview must-say:** Defense in depth — ingest, retrieval, generation, output, logging — never rely on system prompt alone.

---

<!-- gap-section-2026 -->

## 25.4 Extended security surface (2026 supplement)

**Tutor's framing:** OWASP LLM Top 10 (2025) adds supply-chain and agent risks.

**MCP / tool privilege escalation:** Each MCP server gets minimal scopes — a read-only docs server cannot invoke shell tools. Audit tool list exposed to the model.

**RAG-specific:** Malicious content in indexed docs can inject instructions — sanitize at ingest, filter at retrieval, validate at generation (defense in depth).

**Secrets in CI:** Scan notebooks, prompt files, and eval scripts for API keys with gitleaks/trufflehog in pre-commit and CI.

**Next:** [Chapter 26 — Agile, TDD & DevOps →](26_agile_tdd_devops.md)