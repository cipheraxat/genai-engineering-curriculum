# Chapter 7: Model Evaluation Frameworks & LLM Metrics

> **Why evaluation matters:** LLMs can hallucinate, go off-topic, or leak private data. Without rigorous evaluation, you're shipping a black box.

---

## 7.1 Key Metrics

| Metric | What It Measures | Range |
|---|---|---|
| **Faithfulness** | Does the answer stay true to the context? | 0–1 |
| **Answer Relevancy** | Does the answer address the question? | 0–1 |
| **Context Precision** | Are relevant docs ranked higher? | 0–1 |
| **Context Recall** | Are all relevant docs retrieved? | 0–1 |
| **Hallucination Rate** | % of claims not supported by context | 0–1 |
| **Latency** | Time to generate response | Seconds |
| **Token Usage** | Tokens consumed per request | Count |

---

## 7.2 RAG Evaluation in Java

No direct RAGAS equivalent in Java. Build your own evaluation harness using LangChain4j's AiServices:

```java
// Model Evaluation: Calculate metrics to assess model performance
// Faithfulness judge: LLM evaluates if answer claims are supported by retrieved context
// This is an LLM-as-judge pattern: using another LLM to evaluate main LLM output
// PRINCIPLE: Offload evaluation complexity to powerful LLM; easier than writing heuristics
import dev.langchain4j.service.*;  // AiServices for building AI evaluation interface
import java.util.*;

// Data record to hold evaluation inputs (POJO for test data organization)
// FIELDS:
// - question: the original user query
// - answer: the system's answer to evaluate
// - contexts: list of retrieved documents (what RAG used as source material)
// - groundTruth: known correct answer (for comparison evaluation)
record EvalDataPoint(String question, String answer, List<String> contexts, String groundTruth) {}

// Interface that LangChain4j will implement to call an LLM judge
// The @SystemMessage tells the judge LLM what to evaluate and how to respond
// LangChain4j uses Java reflection to create a proxy that invokes the LLM backend
// METHOD: judge() accepts a formatted string describing the evaluation task
interface FaithfulnessJudge {
    // @SystemMessage: Instructions for the LLM judge on evaluation criteria and output format
    // "faithfulness = fraction of claims supported" = precise definition for consistency
    // Output format JSON = easier parsing and programmatic processing (vs free-text)
    // The judge LLM will:
    // 1. Parse the question, answer, and contexts
    // 2. Extract claims from the answer
    // 3. Check if each claim is supported by any context
    // 4. Calculate faithfulness as: supported_claims / total_claims
    @SystemMessage("""
        Given a question, an answer, and the source contexts, rate faithfulness on 0.0-1.0.
        Faithfulness = fraction of claims in the answer that are supported by the contexts.
        Return ONLY a JSON object: {"score": 0.XX, "reasoning": "..."}
        """)
    String judge(@UserMessage String input);  // User message = the evaluation task
}

// Create judge instance: LangChain4j generates implementation via reflection
// This judge will call the LLM (e.g., GPT-4) to evaluate faithfulness
// MECHANICS: LangChain4j creates a dynamic proxy implementing FaithfulnessJudge interface
// When judge() is called, proxy formats @SystemMessage and @UserMessage, sends HTTP request to LLM, returns response
var judge = AiServices.create(FaithfulnessJudge.class, chatModel);

// Create test data with question, answer, supporting contexts, and ground truth
// Contexts = what RAG retrieved; judge will check if answer aligns with these
// EvalDataPoint is immutable record for clean data representation
List<EvalDataPoint> evalData = List.of(
    new EvalDataPoint(
        "What produces ATP?",  // Question asked to RAG system (user's query)
        "Mitochondria produce ATP through oxidative phosphorylation.",  // System's answer (to evaluate)
        List.of("Mitochondria are the powerhouse of the cell, producing ATP."),  // Retrieved context (source docs)
        "Mitochondria produce ATP."  // Ground truth (expected/correct answer for comparison)
    )
);

// Evaluate each test case using the faithfulness judge
// This loop demonstrates how to batch-evaluate RAG answers
// Batching allows evaluation of multiple test cases and aggregation of metrics
for (var dp : evalData) {
    // Format input for the judge: question, answer, and contexts
    // Multi-line format makes context clear to the evaluating LLM
    // Judge receives this formatted string as @UserMessage parameter
    String input = """
        Question: %s
        Answer: %s
        Contexts: %s
        """.formatted(dp.question(), dp.answer(), String.join("\n", dp.contexts()));
    
    // Call judge: LLM evaluates faithfulness and returns JSON
    // judge.judge(input) makes HTTP request to LLM backend with system prompt + user message
    // LLM analyzes if answer claims are supported by contexts
    String result = judge.judge(input);
    
    // Output the judge's verdict (score 0.0-1.0 and reasoning)
    System.out.println(result);
    // Example output: {"score": 0.95, "reasoning": "The answer's claims are supported by context..."}
    // Interpretation: 0.95 = 95% of claims supported; reasoning explains the evaluation
}
```

---

## 7.3 LLM-as-Judge

```java
// Model Evaluation: Calculate metrics to assess model performance
// LLM-as-Judge: Use an LLM to rate answer quality on multiple dimensions
// Multi-dimensional scoring (correctness, completeness, conciseness) gives nuanced evaluation
// BENEFIT: Captures multiple quality aspects; single score (e.g., accuracy) is often insufficient
import dev.langchain4j.model.openai.OpenAiChatModel;  // OpenAI LLM for judgments (GPT-4 recommended)
import dev.langchain4j.service.*;  // AiServices for building judge interface
import com.fasterxml.jackson.databind.ObjectMapper;  // JSON parsing for judge output

// Record to hold parsed judgment scores from LLM judge
// Contains four metrics: three 1-5 scores and reasoning explanation
// FIELDS:
// - correctness: 1-5 scale (1=completely wrong, 5=perfect)
// - completeness: 1-5 scale (1=missing key points, 5=comprehensive)
// - conciseness: 1-5 scale (1=verbose, 5=efficient)
// - reasoning: explanation of the scores provided by judge
record JudgmentResult(int correctness, int completeness, int conciseness, String reasoning) {}

// Interface for multi-dimensional LLM judge
// Each method call asks LLM to rate answer on multiple quality aspects
// LangChain4j creates dynamic proxy implementing this interface
interface LlmJudge {
    // @SystemMessage: Instructs LLM judge on evaluation criteria (1-5 scale for each)
    // Defines three independent quality dimensions that should be rated separately
    // JSON output format = structured data for parsing and analysis
    // Judge will:
    // 1. Evaluate correctness: is the answer factually accurate?
    // 2. Evaluate completeness: does it address all aspects of the question?
    // 3. Evaluate conciseness: is it expressed efficiently without bloat?
    @SystemMessage("""
        Rate the answer on 1-5 for:
        - Correctness, Completeness, Conciseness
        Return JSON: {"correctness": X, "completeness": X, "conciseness": X, "reasoning": "..."}
        """)
    String evaluate(@UserMessage String input);  // Input = question, answer, reference
}

// Create judge implementation from interface
// LangChain4j uses reflection to generate proxy that calls LLM with @SystemMessage
// Proxy handles HTTP communication with LLM backend, response parsing, error handling
var judge = AiServices.create(LlmJudge.class, chatModel);

// Jackson ObjectMapper for deserializing JSON judge response into JudgmentResult
// Enables type-safe access to judgment scores (vs string parsing)
var mapper = new ObjectMapper();

// Format the evaluation input: question, answer from system, and reference answer
// Multi-line format helps judge understand context and make better evaluations
// Reference answer = ground truth or human-written answer for comparison
String input = """
    Question: %s
    Answer: %s
    Reference: %s
    """.formatted(question, answer, reference);

// Call judge with formatted input; LLM evaluates on three dimensions
// judge.evaluate(input) sends HTTP request with system message + user message to LLM
// LLM returns JSON string with scores (1-5) and reasoning
String judgeOutput = judge.evaluate(input);

// Parse JSON output from LLM judge into structured JudgmentResult record
// This deserialization converts string response to typed object
// Enables compile-time type checking and IDE autocompletion for .correctness(), etc.
JudgmentResult result = mapper.readValue(judgeOutput, JudgmentResult.class);

// Print evaluation results: correctness and completeness metrics
// These scores indicate quality of LLM's answer
// TODO: In production, aggregate scores across test set and compute statistics
System.out.printf("Correctness: %d, Completeness: %d%n",
    result.correctness(), result.completeness());
```

---

## 7.4 Custom Evaluation Pipeline

```java
// Model Evaluation: Calculate metrics to assess model performance
// Complete evaluation pipeline: measure latency, tokens, cost, and quality simultaneously
// This is a production-ready evaluation harness for comprehensive RAG assessment
// METRICS COLLECTED: Performance (latency, tokens, cost) + Quality (judge score)
import java.time.Duration;  // For timing measurements (represents a time duration)
import java.time.Instant;   // For precise timing (represents a point in time)
import java.util.*;  // ArrayList, List, Map, etc.

// Record to hold complete evaluation metrics for each test case
// FIELDS:
// - latencyMs: milliseconds from request to response (wall-clock time)
// - tokenCount: number of output tokens generated
// - costUsd: USD cost of this request (tokens * price_per_token)
// - qualityScore: LLM judge score (1-5 scale from JudgmentResult.correctness)
record EvalResult(double latencyMs, int tokenCount, double costUsd, double qualityScore) {}

// Benchmark LLM against test cases: measure latency, token usage, cost, and quality
// Comprehensive evaluation combining performance and quality metrics
// @param assistant - RAG assistant to evaluate (implements rag interface with .answer(question) method)
// @param testCases - List of {input: question, expected: answer} maps (test dataset)
// @return List of EvalResult with metrics for each test case (raw data for aggregation)
public List<EvalResult> benchmarkLlm(RagAssistant assistant, List<Map<String, String>> testCases) {
    var results = new ArrayList<EvalResult>();  // Accumulate results for all test cases

    // Evaluate each test case independently
    // Loop processes one question at a time; parallelization can be added later
    for (var testCase : testCases) {
        // LATENCY MEASUREMENT: track time from start to end of LLM call
        // Use Instant.now() for nanosecond precision (System.currentTimeMillis() is millisecond precision)
        // ACCURACY: Nanoseconds converted to milliseconds for human-readable reporting
        Instant start = Instant.now();
        
        // Get answer from RAG assistant (this calls LLM and retrieves documents)
        // assistant.answer() orchestrates: retrieval → LLM generation → response
        // This is where the actual latency occurs (API calls, network, inference)
        String response = assistant.answer(testCase.get("input"));
        
        // Calculate latency in milliseconds (Duration.between gives nanoseconds)
        // Duration.between(before, after) computes elapsed time
        // toNanos() returns nanoseconds; divided by 1_000_000 to convert to milliseconds
        double latency = Duration.between(start, Instant.now()).toNanos() / 1_000_000.0;

        // TOKEN USAGE: count tokens in response
        // Needed for cost calculation and performance analysis
        // TODO: In production, use tokenizer or response.usage().completionTokens from LLM
        // countTokens() is helper method; rough estimate = word count * 1.3
        int tokens = countTokens(response);
        
        // COST CALCULATION: multiply tokens by per-token cost
        // Cost depends on model (e.g., GPT-4: $0.03/1K input tokens, $0.06/1K output tokens)
        // calculateCost() helper multiplies token count by rate; tracks total cost for optimization
        // In production, query LLM provider's pricing API for current rates
        double cost = calculateCost(tokens);

        // QUALITY SCORE: use LLM judge to evaluate correctness
        // Format: question, answer from system, reference answer (ground truth)
        // Judge scores on 1-5 scale; extract correctness score from JudgmentResult
        // mapper.readValue() deserializes JSON from judge into typed JudgmentResult record
        var judgment = mapper.readValue(
            judge.evaluate("Question: %s\nAnswer: %s\nReference: %s".formatted(
                testCase.get("input"), response, testCase.get("expected"))),
            JudgmentResult.class);

        // Accumulate result with all metrics: performance + quality
        // EvalResult is immutable record; single result per test case
        // Later: aggregate across all results (mean latency, median tokens, total cost, etc.)
        results.add(new EvalResult(latency, tokens, cost, judgment.correctness()));
    }
    
    return results;  // Return all evaluation results for analysis
}
```

---

## 7.5 JUnit 5 Integration for LLM Testing

```java
// Model Evaluation: Calculate metrics to assess model performance
// JUnit 5 integration: automated testing of LLM evaluation metrics
// PRINCIPLE: Treat LLM quality requirements like code quality (with thresholds and CI/CD checks)
// CI/CD BENEFIT: Automated regression detection when RAG performance degrades
import org.junit.jupiter.api.Test;  // @Test annotation for test methods
import static org.assertj.core.api.Assertions.*;  // AssertJ fluent assertions

class RagEvaluationTest {
    
    // Test 1: Faithfulness score must exceed threshold
    // ASSERTION: faithfulness > 0.8 (80% of claims must be supported by context)
    // WHY: Hallucinations hurt user trust; enforce high bar before production deployment
    // FAILURE: Test fails if score ≤ 0.8; CI/CD blocks merge until fixed
    @Test
    void faithfulness_shouldExceedThreshold() {
        var result = evaluateFaithfulness(testData);  // Evaluate test dataset
        assertThat(result.score()).isGreaterThan(0.8);  // Assert faithfulness > 0.8
    }
    
    // Test 2: Response latency SLA must be met
    // ASSERTION: answer generation completes within 2 seconds (2000ms)
    // WHY: Users expect sub-2s response for conversational interaction
    // MEASUREMENT: Instant.now() before call, Duration.between() after call
    // FAILURE: Test fails if latency ≥ 2000ms; indicates performance regression
    @Test
    void latency_shouldBeUnder2Seconds() {
        Instant start = Instant.now();  // Record start time (nanosecond precision)
        assistant.answer("What produces ATP?");  // Execute RAG query
        long ms = Duration.between(start, Instant.now()).toMillis();  // Calculate latency in milliseconds
        assertThat(ms).isLessThan(2000);  // Assert latency < 2 seconds (2000 ms)
    }
    
    // Test 3: Hallucination rate must stay below threshold
    // ASSERTION: hallucination_rate < 10% (fewer than 10% of claims unsupported)
    // WHY: System must be generally trustworthy; high hallucination rate breaks user confidence
    // METHODOLOGY:
    // 1. Evaluate all test cases using faithfulness judge
    // 2. Count cases with low faithfulness (< 0.5 = considered hallucinated)
    // 3. Calculate hallucination_rate = count / total
    // 4. Assert hallucination_rate < 0.10
    @Test
    void hallucination_shouldBeBelow10Percent() {
        // Evaluate each test case for faithfulness
        var results = testCases.stream()
            .map(tc -> judge.evaluate(tc))  // Evaluate test case tc, get JudgmentResult
            .toList();  // Collect all results into list
        
        // Count hallucinated cases: faithfulness < 0.5 means majority of claims unsupported
        long hallucinated = results.stream()
            .filter(r -> r.faithfulness() < 0.5)  // Filter: only count low-faithfulness results
            .count();  // Count matching results
        
        // Calculate hallucination rate as percentage
        double rate = (double) hallucinated / results.size();  // hallucinated count / total count
        
        // Assert rate < 10% (0.10 in decimal form)
        assertThat(rate).isLessThan(0.10);  // Assertion: hallucination_rate < 10%
    }
}
```

---

## Interview Questions & Answers

**Tutor's framing:** Connect these answers to 2026 production reality — compound AI systems, eval gates, and observability — not just textbook definitions.

**Q: How do you evaluate a RAG system before deploying to production?**
> Four-layer evaluation: (1) **Retrieval quality**: check context precision (are retrieved docs relevant?) and recall (do we find all relevant docs?). Measure with annotated test set. (2) **Generation quality**: use RAGAS metrics — faithfulness (does answer stay in context?) and answer relevancy. (3) **End-to-end correctness**: compare against reference answers using LLM-as-judge or exact match. (4) **Non-functional**: latency P95, token cost per query, error rates under load.

**Q: What is the difference between faithfulness and hallucination in LLM evaluation?**
> They measure the same thing from different angles. Faithfulness (0-1) measures how well the answer is grounded in the provided context — a faithful answer only makes claims supported by the context. Hallucination rate (0-1) measures what fraction of the answer's claims are NOT in the context. A faithfulness of 0.9 corresponds roughly to a hallucination rate of 0.1.

**Q: Why is LLM-as-judge sometimes unreliable and how do you mitigate it?**
> Issues: (1) **Position bias** — LLMs favor the first answer in comparisons. Mitigation: randomize order. (2) **Verbosity bias** — LLMs prefer longer, more detailed answers. Mitigation: explicitly instruct to prefer conciseness. (3) **Self-enhancement** — GPT-4 prefers GPT-4 outputs. Mitigation: use a different model for judging. (4) **Inconsistency** — same input → different scores. Mitigation: temperature=0, few-shot examples with calibrated scores, run 3× and average.

**Q: How would you set up continuous evaluation for a production RAG system?**
> (1) **Log everything**: store every {question, retrieved_docs, answer} in a database. (2) **Automated nightly eval**: run RAGAS on a random sample of 100 queries per night; alert if faithfulness drops below threshold. (3) **User feedback**: add 👍/👎 buttons; monitor approval rate. (4) **Regression suite**: maintain 200 golden Q&A pairs; run on every deployment. (5) **Drift detection**: monitor embedding distribution of incoming queries — if queries shift, retrieval quality may degrade.

<!-- interview-addendum-2026 -->
### 2026 interview addendum

**Q: Explain RAGAS metrics an interviewer expects you to name.**
> **Faithfulness:** answer grounded in context. **Answer relevancy:** response addresses question. **Context precision/recall:** retrieval quality. Use on golden set in CI; sample production traces for online monitoring.

**Q: LLM-as-judge — pitfalls?**
> Judge model bias, position bias, and cost. Mitigate: rubric-based prompts, multiple judges, human audit sample, never sole gate for safety-critical decisions.

---


**Next:** [Chapter 8 — Prompt Engineering Techniques →](08_prompt_engineering.md)
