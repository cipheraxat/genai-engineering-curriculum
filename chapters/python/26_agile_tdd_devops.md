# Chapter 26: Agile, TDD & DevOps Culture

> **Your tutor's note:** AI projects fail from process, not just technology. Scrum adapted for experimentation, TDD for eval-driven development, and DevOps culture for shipping iteratively.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §26.1 | Scrum for AI Projects | Scrum for AI: longer spikes for RAG tuning, demo eval metrics in sprint review, retro on data quality. |
| §26.2 | Test-Driven Development (TDD) for GenAI | TDD for GenAI: golden datasets, eval-first development, and regression tests in CI. |
| §26.3 | DevOps Culture for AI Teams | DevOps culture: shared ownership of models, prompts, data, and infrastructure — not siloed 'AI team'. |

**Prerequisites:** Chapters 7, 16, and 24. Process chapters assume you know eval, CI/CD, and LLMOps.




**In production today:** AI sprints need room for eval iteration; TDD means writing eval tests before prompts; DevOps means AI services deploy through the same CI/CD gates as any production software.

**Checkpoint:** Write three eval test cases before writing a prompt — the TDD mindset for GenAI.

---

## 26.1 Scrum for AI Projects

**Tutor's framing:** Scrum for AI: longer spikes for RAG tuning, demo eval metrics in sprint review, retro on data quality.

| Ceremony | Duration | AI-Specific Considerations |
|---|---|---|
| **Sprint Planning** | 2-4 hrs | Account for experimentation time. AI tasks are harder to estimate. |
| **Daily Standup** | 15 min | Use async standups (Slack) across time zones. |
| **Sprint Review** | 1-2 hrs | Demo with live model outputs. Show eval metrics. |
| **Retrospective** | 1-1.5 hrs | Discuss model performance, data quality issues. |

### AI Story Templates

```
User Story:
"As a [customer support agent], I want [automatic ticket classification],
so that [tickets are routed to the right team faster]."

Acceptance Criteria:
- Classification accuracy ≥ 90% on test set
- Latency < 500ms per ticket
- Handles 10 categories
- Graceful fallback for ambiguous tickets → "unclassified"

Definition of Done:
✓ Model evaluated on held-out test set
✓ A/B test plan documented
✓ API deployed with monitoring
✓ Runbook for model degradation
```

### Distributed Team Best Practices

- **Overlap Hours**: Find 2-3 hours of daily overlap for critical meetings.
- **Async Communication**: Document decisions in writing. Record meetings.
- **Time Zone Rotation**: Rotate meeting times to share the burden.
- **Definition of Done**: Crystal clear — you can't tap someone on the shoulder.
- **Pair Programming**: Use VS Code Live Share across time zones.

---

## 26.2 Test-Driven Development (TDD) for GenAI

**Tutor's framing:** TDD for GenAI: golden datasets, eval-first development, and regression tests in CI.

TDD cycle: **Red → Green → Refactor**

1. **Red**: Write a failing test for the behavior you want
2. **Green**: Write the minimum code to make it pass
3. **Refactor**: Clean up without changing behavior

### TDD for a RAG Retrieval Function

```python
# ════ Step 1: RED — Write tests BEFORE the implementation ════
import pytest
from unittest.mock import AsyncMock, MagicMock

# test_retriever.py
class TestDocumentRetriever:
    """TDD: define expected behavior before writing implementation.
    Tests serve as living documentation — they show how the class is supposed to work.
    """

    @pytest.fixture
    def retriever(self):
        """Create a retriever with a mocked vectorstore for isolated testing."""
        # MagicMock: creates a fake object that records how it was called
        mock_vectorstore = MagicMock()
        # AsyncMock: MagicMock for async methods — returns awaitable results
        # Return value: list of (Document, score) tuples — simulating real search results
        mock_vectorstore.similarity_search_with_score = AsyncMock(return_value=[
            (MagicMock(page_content="Python is great", metadata={"source": "doc1.pdf"}), 0.92),
            (MagicMock(page_content="Java is typed", metadata={"source": "doc2.pdf"}), 0.85),
        ])
        # min_score=0.8: documents below this similarity score should be filtered out
        return DocumentRetriever(vectorstore=mock_vectorstore, min_score=0.8)

    @pytest.mark.asyncio  # Mark as async test — pytest-asyncio handles the event loop
    async def test_returns_documents_above_threshold(self, retriever):
        # Both mock docs have scores >= 0.8, so both should be returned
        results = await retriever.retrieve("programming languages")
        assert len(results) == 2
        assert all(r.score >= 0.8 for r in results)

    @pytest.mark.asyncio
    async def test_filters_low_score_documents(self, retriever):
        # Raise the threshold to 0.90 — only the 0.92 doc should pass
        retriever.min_score = 0.90
        results = await retriever.retrieve("programming languages")
        assert len(results) == 1  # Only the 0.92-scored doc

    @pytest.mark.asyncio
    async def test_returns_empty_for_no_match(self, retriever):
        # Simulate the vectorstore returning no results at all
        retriever.vectorstore.similarity_search_with_score = AsyncMock(return_value=[])
        results = await retriever.retrieve("quantum physics")
        assert results == []  # Should return empty list, not crash

    @pytest.mark.asyncio
    async def test_includes_source_metadata(self, retriever):
        results = await retriever.retrieve("programming")
        # Verify that source metadata from the vectorstore is preserved
        assert results[0].source == "doc1.pdf"

    def test_rejects_empty_query(self, retriever):
        # validate_query should raise ValueError for empty/whitespace-only queries
        # match= verifies the error message contains this substring
        with pytest.raises(ValueError, match="Query cannot be empty"):
            retriever.validate_query("")

```

```python
# ════ Step 2: GREEN — Write the MINIMAL implementation to make tests pass ════
from dataclasses import dataclass

@dataclass
class RetrievalResult:
    """Simple data container for retrieval results.
    @dataclass auto-generates __init__, __repr__, __eq__ from the fields.
    """
    content: str
    source: str
    score: float

class DocumentRetriever:
    def __init__(self, vectorstore, min_score: float = 0.7):
        self.vectorstore = vectorstore
        self.min_score = min_score  # Default threshold for result quality

    def validate_query(self, query: str):
        """Ensure the query is not empty or whitespace-only."""
        if not query.strip():
            raise ValueError("Query cannot be empty")

    async def retrieve(self, query: str) -> list[RetrievalResult]:
        # Step 1: Validate input (fail fast with clear error message)
        self.validate_query(query)

        # Step 2: Query the vectorstore (mocked in tests, real in production)
        raw_results = await self.vectorstore.similarity_search_with_score(query, k=5)

        # Step 3: Filter by score and transform to RetrievalResult objects
        return [
            RetrievalResult(
                content=doc.page_content,
                source=doc.metadata.get("source", "unknown"),  # Fallback if source missing
                score=score
            )
            for doc, score in raw_results
            if score >= self.min_score  # Filter: only include documents above threshold
        ]

```

```python
# ════ Step 3: REFACTOR — Improve code structure without changing behavior ════
# After refactoring, re-run ALL tests to verify nothing broke
# Examples of refactoring: add caching, improve error messages, extract helper methods
# The tests give you confidence to refactor without fear of silent breakages

```

### TDD for LLM Output Validation

```python
# Test the GUARDRAILS (validation logic), not the LLM itself
# The LLM is non-deterministic — you can't write a reliable test for its output
# But you CAN test your validation/sanitization code deterministically
class TestOutputValidator:
    def test_blocks_pii_in_response(self):
        validator = OutputValidator()
        response = "Contact John at john@email.com or 555-1234"
        cleaned = validator.sanitize(response)
        # Verify PII is removed/redacted
        assert "john@email.com" not in cleaned
        assert "555-1234" not in cleaned

    def test_blocks_harmful_content(self):
        validator = OutputValidator()
        # is_safe() should return False for potentially harmful content
        assert not validator.is_safe("Here's how to hack into...")

    def test_enforces_max_length(self):
        validator = OutputValidator(max_length=100)
        long_response = "x" * 200  # 200 characters — exceeds the 100 char limit
        result = validator.truncate(long_response)
        assert len(result) <= 100  # Should be truncated to max_length

    def test_preserves_safe_content(self):
        validator = OutputValidator()
        safe = "Python is a programming language created in 1991."
        # Safe content should pass through unchanged — no false positives
        assert validator.sanitize(safe) == safe

```

### Testing Pyramid for GenAI

```
        /\
       /  \   E2E Tests (few, expensive)
      /    \  Full RAG pipeline end-to-end
     /──────\
    /        \ Integration Tests (some)
   /          \ LLM API calls, vector DB queries
  /────────────\
 /              \ Unit Tests (many, fast)
/                \ Prompt formatting, parsing, validation
──────────────────
```

```python
# conftest.py — Shared fixtures across all test files
# Fixtures are reusable setup functions — pytest injects them into tests automatically

@pytest.fixture
def mock_llm():
    """Deterministic mock LLM for fast, free unit tests.
    Returns the same response every time — no network, no cost, no randomness.
    """
    mock = AsyncMock()
    mock.generate.return_value = "Mocked LLM response"
    return mock

@pytest.fixture
def live_llm():
    """Real LLM for integration tests — slow, costs money.
    Only used when explicitly running integration tests.
    """
    return OpenAI()

# How to run different test types:
# pytest                     → runs unit tests only (default)
# pytest -m integration      → runs integration tests (calls real APIs)
# pytest -m "not slow"       → skips expensive E2E tests
# pytest --cov=src/          → generates code coverage report

```

---

## 26.3 DevOps Culture for AI Teams

**Tutor's framing:** DevOps culture: shared ownership of models, prompts, data, and infrastructure — not siloed 'AI team'.

| Practice | Traditional | AI/GenAI Adaptation |
|---|---|---|
| **Version control** | Code in Git | Code + prompts + eval datasets in Git; models/data in DVC |
| **CI** | Build + unit tests | Build + unit tests + LLM evaluation |
| **CD** | Deploy on merge | Canary deploy + A/B test eval metrics |
| **Monitoring** | Uptime, latency | + token usage, hallucination rate, user satisfaction |
| **Incident response** | Rollback code | Rollback model version OR prompt version |

---



<!-- interview-prep-2026 -->

## Interview Questions & Answers

**Tutor's framing:** Agile for AI means eval-driven acceptance criteria — not "looks good in demo."

**Q: What is eval-driven development for GenAI?**
> Define golden Q&A set before prompt tuning. Acceptance: faithfulness ≥ X, relevancy ≥ Y on golden set + no safety regressions. Same story can't close without CI eval pass — analogous to TDD red-green for LLM features.

**Q: How do you write a user story for a RAG feature?**
> Include: data sources, eval thresholds, citation requirement, latency budget, and rollback plan. Example AC: "Given golden set, faithfulness ≥ 0.85; every answer cites ≥1 source or refuses."

**Q: How do sprints differ for AI vs traditional backend teams?**
> More time on data quality, eval iteration, and prompt/registry review. Demo includes eval dashboard delta, not only UI. Spikes for retrieval quality before feature commits.

**Q: Post-mortem for a production hallucination incident — what steps?**
> Roll back prompt/index, identify trace IDs, root-cause (bad chunk? missing rerank?), add case to golden set, fix pipeline, re-run eval gate before redeploy.

---

<!-- gap-section-2026 -->

## 26.4 Eval-driven delivery (2026 supplement)

**Tutor's framing:** TDD for GenAI means golden datasets before prompt tuning.

**Golden-set workflow:** (1) collect 50–200 real user questions, (2) label ideal answers + source docs, (3) commit `eval/golden.jsonl` to git, (4) CI runs RAGAS/DeepEval on every PR touching prompts or retrieval.

**Story acceptance criteria template:**
```
Given the golden eval set,
When I deploy prompt version X,
Then faithfulness >= 0.85 AND answer_relevancy >= 0.80 AND no regression on safety cases.
```

**Incident response for model regressions:** Roll back prompt/index (see Ch 24), post-mortem with trace IDs, add failing case to golden set to prevent recurrence.

**Next:** [Chapter 27 — Continuous Learning & Staying Current →](27_continuous_learning.md)