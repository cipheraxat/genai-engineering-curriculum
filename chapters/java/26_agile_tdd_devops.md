# Chapter 26: Agile, TDD & DevOps Culture (Java Edition)

> Agile methodology adapted for AI projects + Test-Driven Development for reliable GenAI systems.

---

## 26.1 Scrum for AI Projects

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
- **Pair Programming**: Use VS Code Live Share or IntelliJ Code With Me across time zones.

---

## 26.2 Test-Driven Development (TDD) for GenAI

TDD cycle: **Red → Green → Refactor**

1. **Red**: Write a failing test for the behavior you want
2. **Green**: Write the minimum code to make it pass
3. **Refactor**: Clean up without changing behavior

### TDD for a RAG Retrieval Function

```java
// Agile/TDD: Test-driven development for AI systems
// Step 1: RED — Write tests first (JUnit 5 + Mockito for testing retrieval)
// Testing the DocumentRetriever with mock VectorStore to verify filtering and error handling

import org.junit.jupiter.api.BeforeEach;  // Runs before each test method
import org.junit.jupiter.api.Test;  // Marks method as test case
import org.mockito.Mock;  // Creates mock objects for dependencies
import org.mockito.MockitoAnnotations;  // Enables Mockito annotations

import java.util.List;

import static org.assertj.core.api.Assertions.*;  // Fluent assertion library
import static org.mockito.Mockito.*;  // Mockito static methods for stubbing/verifying

class DocumentRetrieverTest {

    @Mock  // Mockito creates mock: VectorStore that doesn't call real database
    private VectorStore mockVectorStore;

    private DocumentRetriever retriever;  // Instance under test

    @BeforeEach  // Runs before each test method to set up fresh state
    void setUp() {
        MockitoAnnotations.openMocks(this);  // Initialize all @Mock annotations (creates mock instances)
        // Stub the mock: define what happens when mockVectorStore.searchWithScore is called
        // when(...).thenReturn(...) is Mockito's syntax for stubbing (replacing real behavior)
        when(mockVectorStore.searchWithScore("programming languages", 5)).thenReturn(List.of(
            new ScoredDocument("Python is great", "doc1.pdf", 0.92),  // Score: 92% relevance
            new ScoredDocument("Java is typed", "doc2.pdf", 0.85)    // Score: 85% relevance
        ));
        // Create retriever with mocked VectorStore and threshold 0.8 (80% minimum relevance score)
        // Threshold filters results: only keeps documents scoring 0.8 or higher
        retriever = new DocumentRetriever(mockVectorStore, 0.8);
    }

    @Test  // This test verifies retriever returns documents above score threshold
    void returnsDocumentsAboveThreshold() {
        // Act: retrieve documents for the query
        List<RetrievalResult> results = retriever.retrieve("programming languages");
        // Assert: verify retriever returns both documents (both are >= 0.8 threshold)
        assertThat(results).hasSize(2);  // Assertion: expect exactly 2 results
        // Verify ALL results meet or exceed the minimum score threshold requirement
        assertThat(results).allSatisfy(r ->
            assertThat(r.score()).isGreaterThanOrEqualTo(0.8));  // All scores >= 0.8
    }

    @Test
    void filtersLowScoreDocuments() {
        // Arrange: raise threshold to 0.90 (90%)
        retriever = new DocumentRetriever(mockVectorStore, 0.90);
        // Act: retrieve documents
        List<RetrievalResult> results = retriever.retrieve("programming languages");
        // Assert: only doc1 (0.92) should pass filter; doc2 (0.85) filtered out
        assertThat(results).hasSize(1);
    }

    @Test
    void returnsEmptyForNoMatch() {
        // Arrange: stub response for different query (no results in vector store)
        when(mockVectorStore.searchWithScore("quantum physics", 5)).thenReturn(List.of());
        // Act: retrieve documents for non-existent query
        List<RetrievalResult> results = retriever.retrieve("quantum physics");
        // Assert: should return empty list (graceful handling of no matches)
        assertThat(results).isEmpty();
    }

    @Test
    void includesSourceMetadata() {
        // Act: retrieve documents
        List<RetrievalResult> results = retriever.retrieve("programming languages");
        // Assert: source metadata preserved from original document
        assertThat(results.getFirst().source()).isEqualTo("doc1.pdf");
    }

    @Test
    void rejectsEmptyQuery() {
        // Assert: verify validation throws exception for empty query
        assertThatThrownBy(() -> retriever.validate(""))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessage("Query cannot be empty");  // Verify error message
    }
}
```

```java
// Agile/TDD: Test-driven development for AI systems
// Step 2: GREEN — Write minimal implementation to make tests pass
// Implementation focused on simplicity and correctness, not optimization

// Record: immutable data class for scored documents from vector store
// Automatically generates constructor, equals, hashCode, toString
record ScoredDocument(String content, String source, double score) {}

// Record: immutable result returned to caller
record RetrievalResult(String content, String source, double score) {}

// Interface: defines contract for vector store implementations
interface VectorStore {
    // Search for k most similar documents by query
    // Returns documents with similarity scores (0-1 range)
    List<ScoredDocument> searchWithScore(String query, int k);
}

// Main class: retrieves documents from vector store with score filtering
public class DocumentRetriever {

    private final VectorStore vectorStore;  // Injected dependency for searching
    private final double minScore;  // Minimum threshold score (0.0 - 1.0)

    // Constructor: sets up retriever with store and minimum score threshold
    public DocumentRetriever(VectorStore vectorStore, double minScore) {
        this.vectorStore = vectorStore;
        this.minScore = minScore;
    }

    // Validate query: ensure it's not empty or null
    // Throws IllegalArgumentException if invalid (fail-fast approach)
    public void validate(String query) {
        if (query == null || query.isBlank()) {  // isBlank: null, empty, or only whitespace
            throw new IllegalArgumentException("Query cannot be empty");
        }
    }

    // Main method: retrieve and filter documents
    // Returns only documents with score >= minScore threshold
    public List<RetrievalResult> retrieve(String query) {
        validate(query);  // Fail early if query is invalid
        
        // Call vector store: get top 5 most similar documents with scores
        List<ScoredDocument> rawResults = vectorStore.searchWithScore(query, 5);
        
        // Filter and transform results:
        // 1. Keep only docs >= threshold
        // 2. Transform from ScoredDocument to RetrievalResult
        // 3. Return immutable list
        return rawResults.stream()
            .filter(doc -> doc.score() >= minScore)  // Threshold filter
            .map(doc -> new RetrievalResult(doc.content(), doc.source(), doc.score()))  // Transform
            .toList();  // Immutable list
    }
}
```

```java
// Agile/TDD: Test-driven development for AI systems
// Step 3: REFACTOR — Improve without changing behavior
// (e.g., add caching, better error messages — re-run tests after each change)
```

### TDD for LLM Output Validation

```java
// Agile/TDD: Test-driven development for AI systems
// TDD for LLM output validation: ensure responses are safe, clean, and appropriately sized
import org.junit.jupiter.api.Test;
import static org.assertj.core.api.Assertions.*;

class OutputValidatorTest {

    @Test
    void blocksPiiInResponse() {
        // Arrange: validator that removes personally identifiable information
        var validator = new OutputValidator();
        // Input: LLM response containing email and phone (PII)
        String response = "Contact John at john@email.com or 555-1234";
        
        // Act: sanitize response to remove PII
        String cleaned = validator.sanitize(response);
        
        // Assert: verify PII removed from output
        assertThat(cleaned).doesNotContain("john@email.com");
        assertThat(cleaned).doesNotContain("555-1234");
    }

    @Test
    void blocksHarmfulContent() {
        // Arrange: validator with harmful content detection
        var validator = new OutputValidator();
        
        // Assert: verify LLM response flagged as unsafe (jailbreak attempt)
        assertThat(validator.isSafe("Here's how to hack into...")).isFalse();
    }

    @Test
    void enforcesMaxLength() {
        // Arrange: validator with 100 token max length limit
        var validator = new OutputValidator(100);
        // Create artificially long response (200 chars)
        String longResponse = "x".repeat(200);
        
        // Act: truncate response to maximum length
        String result = validator.truncate(longResponse);
        
        // Assert: result respects max length constraint
        assertThat(result.length()).isLessThanOrEqualTo(100);
    }

    @Test
    void preservesSafeContent() {
        // Arrange: validator
        var validator = new OutputValidator();
        // Safe content: factual information, no PII, no harmful content
        String safe = "Python is a programming language created in 1991.";
        
        // Assert: sanitization preserves safe, harmless content unchanged
        assertThat(validator.sanitize(safe)).isEqualTo(safe);
    }
}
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

```java
// Agile/TDD: Test-driven development for AI systems
// Shared test fixtures — src/test/java/TestFixtures.java
// Reusable helper methods for creating mock and real LLM instances

import dev.langchain4j.model.chat.ChatLanguageModel;  // Interface for chat models
import dev.langchain4j.model.openai.OpenAiChatModel;  // Real OpenAI implementation
import org.mockito.Mockito;  // Mocking framework

import static org.mockito.ArgumentMatchers.anyString;  // Argument matcher for any string
import static org.mockito.Mockito.when;  // Stubbing method calls

public class TestFixtures {

    /** 
     * Create deterministic mock LLM for fast unit tests
     * Returns same response regardless of input (no API calls, no randomness)
     * Use for unit tests where LLM behavior is not being tested
     */
    public static ChatLanguageModel mockLlm() {
        // Create mock that doesn't call real OpenAI API
        ChatLanguageModel mock = Mockito.mock(ChatLanguageModel.class);
        // Stub: any call to generate() returns this fixed response
        when(mock.generate(anyString())).thenReturn("Mocked LLM response");
        return mock;
    }

    /** 
     * Create real LLM instance for integration tests
     * Makes actual API calls to OpenAI (slow, costs money, but realistic)
     * Use for integration/E2E tests where LLM behavior IS being tested
     */
    public static ChatLanguageModel liveLlm() {
        return OpenAiChatModel.builder()
            .apiKey(System.getenv("OPENAI_API_KEY"))  // Load from environment (don't hardcode)
            .modelName("gpt-4o-mini")  // Use mini for lower cost in tests
            .build();
    }
}

// Usage: Use JUnit 5 tags to control which tests run
// mvn test                              → runs ONLY unit tests (uses mockLlm)
// mvn test -Dgroups=integration         → runs @Tag("integration") tests (uses liveLlm)
// mvn test -DexcludedGroups=slow        → skips @Tag("slow") E2E tests entirely
```

```java
// Agile/TDD: Test-driven development for AI systems
// Tag-based test filtering with JUnit 5: control test execution by category
import org.junit.jupiter.api.Tag;  // Annotation to categorize tests
import org.junit.jupiter.api.Test;  // Marks method as test case

// @Tag("integration") marks this test class as integration test
// Will ONLY run when explicitly requested via Maven command
@Tag("integration")
class RAGIntegrationTest {

    @Test
    void fullPipelineProducesRelevantAnswer() {
        // Use real LLM from TestFixtures (makes actual API calls)
        ChatLanguageModel llm = TestFixtures.liveLlm();
        
        // Execute full RAG pipeline: embedding → retrieval → generation
        // This test verifies entire system works end-to-end
        // Example: test query "What is RAG?" → retrieval → LLM answer
        
        // ... full pipeline test with real LLM calls and vector database
    }
}

// Maven command execution control:
// mvn test                      → Only runs tests WITHOUT @Tag (unit tests)
// mvn test -Dgroups=integration → ONLY runs tests WITH @Tag("integration")
// mvn test -DexcludedGroups=slow → Skips tests WITH @Tag("slow")
```

---

## 26.3 DevOps Culture for AI Teams

| Practice | Traditional | AI/GenAI Adaptation |
|---|---|---|
| **Version control** | Code in Git | Code + prompts + eval datasets in Git; models/data in DVC |
| **CI** | Build + unit tests | Build + unit tests + LLM evaluation (Maven/Gradle) |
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

---


**Next:** [Chapter 27 — Continuous Learning & Staying Current →](27_continuous_learning.md)
