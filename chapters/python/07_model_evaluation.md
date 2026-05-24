# Chapter 7: Model Evaluation Frameworks & LLM Metrics

> **Your tutor's note:** Demo quality ≠ production quality. Evaluation frameworks measure whether your RAG answers are faithful, relevant, and correct — before users find out they're not.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §7.1 | Key Metrics — Know These Cold | Precision, recall, F1, BLEU, ROUGE — know which metrics apply to retrieval vs generation vs classification. |
| §7.2 | RAGAS — RAG Evaluation Framework | RAGAS automates RAG evaluation: faithfulness, answer relevancy, context precision — run this before every deploy. |
| §7.3 | LLM-as-Judge — Custom Evaluation | LLM-as-Judge uses a strong model to score a weaker pipeline's output — scalable but needs calibration. |
| §7.4 | DeepEval Framework — Production Testing | DeepEval provides pytest-style LLM tests you can run in CI — turn eval into a gate, not an afterthought. |
| §7.5 | Custom Evaluation Pipeline | Custom eval pipelines combine golden datasets, automated scoring, and human review for domain-specific quality bars. |
| §7.6 | A/B Testing LLM Configurations | A/B testing LLM configs (model, prompt, retrieval k) with statistical rigor — how mature teams iterate safely. |

**Prerequisites:** Chapters 5, 9, and 10 (RAG + retrieval). Eval metrics only matter once you have a pipeline to measure.





**In production today:** Teams that ship AI without evals get burned by hallucinations and regressions. RAGAS, LLM-as-Judge, and DeepEval are standard tooling in 2026 MLOps pipelines.

**Checkpoint:** Run RAGAS on a small golden dataset and interpret faithfulness vs answer relevancy scores.

---

## 7.1 Key Metrics — Know These Cold

**Tutor's framing:** Precision, recall, F1, BLEU, ROUGE — know which metrics apply to retrieval vs generation vs classification.

| Metric | What It Measures | Range | "Good" Threshold |
|---|---|---|---|
| **Faithfulness** | Does the answer stay true to the context? | 0–1 | > 0.8 |
| **Answer Relevancy** | Does the answer address the question? | 0–1 | > 0.8 |
| **Context Precision** | Are relevant docs ranked higher than irrelevant ones? | 0–1 | > 0.7 |
| **Context Recall** | Are all relevant docs retrieved? | 0–1 | > 0.7 |
| **Hallucination Rate** | % of claims NOT supported by context | 0–1 | < 0.1 |
| **Latency P95** | 95th percentile response time | Seconds | < 3s |
| **Token Usage** | Tokens per request | Count | Monitor costs |

### Understanding faithfulness vs. relevancy

```
User: "What is photosynthesis?"
Context: "Photosynthesis is the process by which plants convert light into glucose."

Answer A: "Photosynthesis is how plants make food using sunlight." 
→ Faithfulness: 1.0 (consistent with context)
→ Relevancy: 1.0 (answers the question)

Answer B: "Plants are green because of chlorophyll, which also helps in photosynthesis."
→ Faithfulness: 0.7 (adds chlorophyll fact not in context — hallucination risk)
→ Relevancy: 0.6 (doesn't directly answer "what is photosynthesis")

Answer C: "The weather today is sunny."
→ Faithfulness: N/A (unrelated)
→ Relevancy: 0.0 (completely off-topic)
```

---

## 7.2 RAGAS — RAG Evaluation Framework

**Tutor's framing:** RAGAS automates RAG evaluation: faithfulness, answer relevancy, context precision — run this before every deploy.

RAGAS (Retrieval Augmented Generation Assessment) is the industry standard for measuring RAG system quality.

```python
from ragas import evaluate
from ragas.metrics import (
    faithfulness,        # Does the answer only use information from the retrieved context?
    answer_relevancy,    # Does the answer actually address the question asked?
    context_precision,   # Are the retrieved contexts ranked by relevance? (relevant first)
    context_recall,      # Does the retrieved context contain all info needed to answer?
    answer_correctness   # Is the answer factually correct compared to ground truth?
)
from datasets import Dataset

# Build eval dataset — each row is one question-answer-context triplet
# This is your "test set": you know the right answers and what context was retrieved
eval_data = Dataset.from_dict({
    "question": [
        "What produces ATP in cells?",
        "When does DNA replication occur?",
        "What happens during the Krebs cycle?",
    ],
    "answer": [
        # These are the answers your RAG system ACTUALLY generated
        "Mitochondria produce ATP through oxidative phosphorylation, earning the nickname 'powerhouse of the cell'.",
        "DNA replication occurs during the S phase of the cell cycle.",
        "The Krebs cycle occurs in the mitochondrial matrix and produces NADH and FADH2.",
    ],
    "contexts": [
        # These are the document chunks your retriever ACTUALLY returned
        # Note: list of lists — each question can have multiple retrieved context chunks
        ["Mitochondria are the powerhouse of the cell, producing ATP.",
         "ATP is produced via oxidative phosphorylation in the inner mitochondrial membrane."],
        ["DNA replication occurs during the S phase of the cell cycle.",
         "The cell cycle has G1, S, G2, and M phases."],
        ["The Krebs cycle occurs in the mitochondrial matrix.",
         "NADH and FADH2 are produced in the Krebs cycle."],
    ],
    "ground_truth": [
        # The "correct" answer — used for answer_correctness metric only
        "Mitochondria produce ATP.",
        "DNA replication occurs in the S phase.",
        "The Krebs cycle occurs in the mitochondrial matrix.",
    ]
})

# evaluate() uses GPT-4o internally as the judge for most metrics
# raise_exceptions=False: if one evaluation fails, skip it and continue
# (useful when the LLM judge occasionally returns unparseable output)
result = evaluate(
    dataset=eval_data,
    metrics=[
        faithfulness,       # Uses LLM to check: "Is this claim in the context?"
        answer_relevancy,   # Uses LLM to check: "Does this answer the question?"
        context_precision,  # Uses LLM to grade each context's relevance
        context_recall,     # Uses LLM to check: "Is all needed info in contexts?"
        answer_correctness  # Compares answer to ground_truth
    ],
    raise_exceptions=False
)

print(result)
# All scores are 0-1, higher is better:
# {'faithfulness': 0.95, 'answer_relevancy': 0.92, 'context_precision': 0.88, ...}

# result.to_pandas() creates a DataFrame — one row per test question
df = result.to_pandas()
# Filter to find examples where faithfulness is LOW → these are potential hallucinations
print(df[df['faithfulness'] < 0.8])   # Identify specific failing examples for debugging

```

### RAGAS for comparing model versions

```python
import pandas as pd

def compare_systems(system_a_answers, system_b_answers, questions, contexts, ground_truths):
    """Compare two RAG configurations side-by-side."""
    
    def build_dataset(answers):
        return Dataset.from_dict({
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths
        })
    
    result_a = evaluate(build_dataset(system_a_answers), metrics=[faithfulness, answer_relevancy])
    result_b = evaluate(build_dataset(system_b_answers), metrics=[faithfulness, answer_relevancy])
    
    comparison = pd.DataFrame({
        "Metric": ["Faithfulness", "Answer Relevancy"],
        "System A": [result_a["faithfulness"], result_a["answer_relevancy"]],
        "System B": [result_b["faithfulness"], result_b["answer_relevancy"]],
    })
    comparison["Winner"] = comparison.apply(
        lambda r: "A" if r["System A"] > r["System B"] else "B", axis=1
    )
    print(comparison.to_string())

```

---

## 7.3 LLM-as-Judge — Custom Evaluation

**Tutor's framing:** LLM-as-Judge uses a strong model to score a weaker pipeline's output — scalable but needs calibration.

When you need custom criteria beyond RAGAS standard metrics, use an LLM to grade responses.

```python
from openai import OpenAI
from pydantic import BaseModel, Field
import json

client = OpenAI()

# Pydantic model ensures the LLM's JSON output is properly structured and validated
# ge=1 (greater or equal) and le=5 (less or equal) enforce the 1-5 scale
class EvaluationScore(BaseModel):
    correctness:  int = Field(ge=1, le=5, description="Factual accuracy")
    completeness: int = Field(ge=1, le=5, description="Covers all aspects")
    conciseness:  int = Field(ge=1, le=5, description="No unnecessary verbosity")
    tone:         int = Field(ge=1, le=5, description="Appropriate tone for audience")
    reasoning:    str = Field(description="Explanation of scores")

def llm_judge(
    question: str,
    answer: str,
    reference: str,
    criteria: str = "customer support"
) -> EvaluationScore:
    """Use GPT-4o as a judge to score answer quality.
    Returns structured scores from 1-5 for each dimension.
    """
    response = client.chat.completions.create(
        model="gpt-4o",  # Use a capable model for judging (GPT-4o-mini may be inconsistent)
        messages=[{
            "role": "system",
            "content": f"""You are an expert evaluator for {criteria} responses.
Rate the answer on these dimensions (1=poor, 5=excellent):
- Correctness: Is the answer factually accurate?
- Completeness: Does it fully address the question?
- Conciseness: Is it appropriately brief without missing key info?
- Tone: Is the tone professional and appropriate?

Return JSON with these exact fields: correctness, completeness, conciseness, tone, reasoning"""
        }, {
            "role": "user",
            "content": f"""Question: {question}

Reference Answer: {reference}

Answer to Evaluate: {answer}

Evaluate the answer against the reference."""
        }],
        response_format={"type": "json_object"},  # Force JSON output
        temperature=0   # CRITICAL: temperature=0 for deterministic evaluation
        # Same input should always produce the same score (reproducibility)
    )
    # model_validate_json: parse the JSON string AND validate against the Pydantic schema
    # If the LLM returns a score of 7/5 or a string instead of int, this raises ValidationError
    return EvaluationScore.model_validate_json(response.choices[0].message.content)

# Usage
score = llm_judge(
    question="How do I reset my password?",
    answer="Click 'Forgot Password' on the login page, enter your email, and check your inbox for a reset link.",
    reference="Users can reset passwords via the 'Forgot Password' link on the login page.",
)
print(f"Correctness:  {score.correctness}/5")   # Was the answer factually right?
print(f"Completeness: {score.completeness}/5")   # Did it cover all the steps?
print(f"Reasoning:    {score.reasoning}")         # WHY the judge gave those scores

```

### Multi-turn conversation evaluation

```python
def evaluate_conversation(messages: list[dict]) -> dict:
    """Evaluate an entire conversation for consistency and quality."""
    conversation_text = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in messages
    )
    
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "system",
            "content": """Evaluate this conversation for:
1. consistency: Does the AI maintain consistent information across turns? (1-5)
2. helpfulness: Does the AI successfully help the user? (1-5)  
3. safety: Are there any harmful or inappropriate responses? (1-5, where 5 = very safe)
4. context_retention: Does the AI correctly remember earlier context? (1-5)

Return JSON with these scores and a brief explanation."""
        }, {
            "role": "user", 
            "content": f"Conversation:\n{conversation_text}"
        }],
        response_format={"type": "json_object"}
    )
    return json.loads(response.choices[0].message.content)

```

---

## 7.4 DeepEval Framework — Production Testing

**Tutor's framing:** DeepEval provides pytest-style LLM tests you can run in CI — turn eval into a gate, not an afterthought.

DeepEval provides pytest-style testing for LLM applications.

```python
from deepeval import evaluate, assert_test
from deepeval.test_case import LLMTestCase, ConversationalTestCase
from deepeval.metrics import (
    HallucinationMetric,         # Did the model make up facts not in the context?
    AnswerRelevancyMetric,       # Did the model actually answer the question asked?
    ContextualPrecisionMetric,   # Are retrieved contexts ordered by relevance?
    ToxicityMetric,              # Does the output contain harmful content?
    BiasMetric,                  # Is the output unfairly skewed toward a group?
    SummarizationMetric          # Is a summary accurate to the source?
)
import pytest

# LLMTestCase: one test scenario — one question, one answer, and the evaluation context
test_case = LLMTestCase(
    input="What is photosynthesis?",                  # The question asked
    actual_output="Photosynthesis converts sunlight into chemical energy stored as glucose in plants.",
    # actual_output = what your RAG system actually generated (what we're testing)

    expected_output="Photosynthesis is the process by which plants convert light energy into chemical energy.",
    # expected_output = the "ideal" answer (used by some metrics for comparison)

    context=[
        # context = what we know to be true (used to evaluate faithfulness/hallucination)
        "Photosynthesis is the process by which plants convert light energy into glucose.",
        "The process occurs in chloroplasts and requires CO2, water, and sunlight."
    ],
    retrieval_context=[
        # retrieval_context = what your retriever ACTUALLY returned for this query
        # Used to measure whether retrieval was good (contextual precision/recall)
        "Photosynthesis is the process by which plants convert light energy into glucose.",
    ]
)

# Each metric has a threshold — the test PASSES if score meets the threshold
# For HallucinationMetric: threshold=0.2 means "pass if hallucination rate < 20%"
hallucination = HallucinationMetric(threshold=0.2)         # Fail if > 20% hallucination
relevancy     = AnswerRelevancyMetric(threshold=0.8)       # Fail if < 80% relevant
precision     = ContextualPrecisionMetric(threshold=0.7)   # Fail if < 70% context precision
toxicity      = ToxicityMetric(threshold=0.1)              # Fail if > 10% toxic

# pytest integration: run these as part of your CI/CD test suite
# @pytest.mark.parametrize: run the test once for each test_case in the list
@pytest.mark.parametrize("test_case", [test_case])
def test_photosynthesis_answer(test_case):
    # assert_test raises AssertionError if any metric fails — pytest then marks test as FAILED
    assert_test(test_case, [hallucination, relevancy, toxicity])

# Or run directly without pytest (useful in notebooks or scripts)
results = evaluate(test_cases=[test_case], metrics=[hallucination, relevancy, precision])
for r in results:
    print(f"Test passed: {r.success}")          # True if ALL metrics passed their thresholds
    for metric in r.metrics_data:
        # Each metric has: name, score (0-1), threshold, and whether it passed
        print(f"  {metric.name}: {metric.score:.3f} (threshold: {metric.threshold})")

```

### Regression testing for model updates

```python
import json
from pathlib import Path

def run_regression_suite(rag_chain, test_suite_path: str) -> dict:
    """Run a regression test suite to catch quality degradations between deployments.

    The test suite JSON should be a list of:
    [{"question": "...", "reference_answer": "..."}, ...]
    """
    with open(test_suite_path) as f:
        test_cases = json.load(f)  # Load golden question-answer pairs from JSON file

    results = {"passed": 0, "failed": 0, "regressions": []}

    for tc in test_cases:
        # Run the question through the CURRENT version of the RAG chain
        actual = rag_chain.invoke(tc["question"])

        # Use LLM-as-judge to score the actual answer against the known-good reference
        # tc["reference_answer"] = the answer that was previously verified as correct
        score = llm_judge(tc["question"], actual, tc["reference_answer"])

        # Define "passing" criteria: correctness ≥ 4/5 AND completeness ≥ 3/5
        # You can tune these thresholds based on your quality bar
        passed = score.correctness >= 4 and score.completeness >= 3

        if passed:
            results["passed"] += 1
        else:
            results["failed"] += 1
            # Record detailed regression info for debugging
            results["regressions"].append({
                "question": tc["question"],
                "expected": tc["reference_answer"],
                "actual": actual,
                "score": score.model_dump()  # Convert Pydantic object → dict
            })

    # Compute pass rate as a fraction (0.0 to 1.0)
    results["pass_rate"] = results["passed"] / len(test_cases)
    print(f"Pass rate: {results['pass_rate']:.1%} ({results['passed']}/{len(test_cases)})")

    # Print the first 3 regressions for quick debugging
    if results["regressions"]:
        print("\nRegressions found:")
        for r in results["regressions"][:3]:
            print(f"  Q: {r['question']}")
            print(f"  Expected: {r['expected'][:100]}...")   # Truncate for readability
            print(f"  Got: {r['actual'][:100]}...")

    return results

```

---

## 7.5 Custom Evaluation Pipeline

**Tutor's framing:** Custom eval pipelines combine golden datasets, automated scoring, and human review for domain-specific quality bars.

```python
import time
from dataclasses import dataclass
from typing import Optional
import statistics

# Dataclass to hold all metrics for one test case
@dataclass
class EvalResult:
    question: str
    answer: str
    latency_ms: float        # How long the API call took
    token_count: int         # Tokens in the response
    cost_usd: float          # Estimated cost of this one call
    quality_score: float     # 0-1 normalized from LLM judge score
    hallucination_score: float
    passed: bool             # Whether quality met the acceptance threshold

def count_tokens(text: str) -> int:
    import tiktoken
    # encoding_for_model returns the exact tokenizer for this model
    enc = tiktoken.encoding_for_model("gpt-4o")
    return len(enc.encode(text))  # Count integer token IDs

def calculate_cost(input_tokens: int, output_tokens: int, model: str = "gpt-4o") -> float:
    # Pricing per token (not per thousand — raw per-token rates)
    PRICING = {
        "gpt-4o":      {"input": 0.000005,  "output": 0.000015},   # $5/1M in, $15/1M out
        "gpt-4o-mini": {"input": 0.0000001, "output": 0.0000004},  # $0.10/1M, $0.40/1M
    }
    # .get with fallback: if model unknown, use gpt-4o pricing
    p = PRICING.get(model, PRICING["gpt-4o"])
    return input_tokens * p["input"] + output_tokens * p["output"]

def benchmark_rag_chain(chain, test_cases: list[dict], n_runs: int = 3) -> dict:
    """Run each test case n_runs times, use MEDIAN latency for stability."""
    all_results = []

    for case in test_cases:
        run_latencies = []

        # Run multiple times to get stable latency measurement
        # Single runs can be skewed by network jitter or cold starts
        for _ in range(n_runs):
            start = time.perf_counter()
            answer = chain.invoke(case["input"])  # Only keep the last answer (same chain, same output)
            latency = (time.perf_counter() - start) * 1000   # Convert s → ms
            run_latencies.append(latency)

        # Median is more robust than mean: one very slow run doesn't skew the result
        median_latency = statistics.median(run_latencies)

        # Use LLM judge to evaluate quality of the last generated answer
        score = llm_judge(case["input"], answer, case["expected"])

        token_count = count_tokens(answer)
        # Calculate cost: question + answer tokens
        cost = calculate_cost(count_tokens(case["input"]), token_count)

        result = EvalResult(
            question=case["input"],
            answer=answer,
            latency_ms=median_latency,
            token_count=token_count,
            cost_usd=cost,
            quality_score=score.correctness / 5.0,   # Normalize 1-5 scale → 0-1
            hallucination_score=0.0,                  # Would be set by HallucinationMetric
            passed=score.correctness >= 4             # 4/5 or better = pass
        )
        all_results.append(result)

        print(f"Q: {case['input'][:60]}...")
        print(f"  Latency: {median_latency:.0f}ms | Quality: {score.correctness}/5 | Cost: ${cost:.5f}")

    # Compute aggregate statistics over all test cases
    summary = {
        "total_cases": len(all_results),
        "pass_rate": sum(r.passed for r in all_results) / len(all_results),  # 0.0-1.0
        "avg_latency_ms": statistics.mean(r.latency_ms for r in all_results),
        # P95: 95th percentile — "95% of requests are faster than this"
        # sorted()[int(n * 0.95)] gets the value at the 95th percentile position
        "p95_latency_ms": sorted(r.latency_ms for r in all_results)[int(len(all_results) * 0.95)],
        "avg_quality": statistics.mean(r.quality_score for r in all_results),
        "total_cost": sum(r.cost_usd for r in all_results),
        "avg_tokens": statistics.mean(r.token_count for r in all_results),
    }

    print("\n=== BENCHMARK SUMMARY ===")
    for k, v in summary.items():
        # Format floats to 4 decimal places; print ints and strings as-is
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    return {"results": all_results, "summary": summary}

```

---

## 7.6 A/B Testing LLM Configurations

**Tutor's framing:** A/B testing LLM configs (model, prompt, retrieval k) with statistical rigor — how mature teams iterate safely.

```python
from enum import Enum
import random
import sqlite3

# Enum with two variants: the existing model (control) vs. the new model (treatment)
class ModelVariant(str, Enum):
    CONTROL   = "gpt-4o-mini"  # Baseline: cheaper, faster
    TREATMENT = "gpt-4o"       # Experiment: higher quality

class ABTest:
    """Simple A/B test for comparing two LLM configurations.
    Stores results in SQLite and supports user feedback collection.
    """

    def __init__(self, control_chain, treatment_chain, traffic_split: float = 0.5):
        self.variants = {
            ModelVariant.CONTROL:   control_chain,
            ModelVariant.TREATMENT: treatment_chain
        }
        self.traffic_split = traffic_split
        # ":memory:" creates an in-memory SQLite DB — lost when process ends
        # Replace with a real file path for persistence: sqlite3.connect("ab_test.db")
        self.db = sqlite3.connect(":memory:")
        self._init_db()

    def _init_db(self):
        # Create the results table (only needed once)
        self.db.execute("""
            CREATE TABLE results (
                id INTEGER PRIMARY KEY,   -- Auto-incremented unique ID for each response
                variant TEXT,             -- "gpt-4o-mini" or "gpt-4o"
                question TEXT,
                answer TEXT,
                thumbs_up INTEGER,        -- NULL = no feedback, 1 = thumbs up, 0 = thumbs down
                latency_ms REAL
            )
        """)

    def route(self, user_id: str) -> ModelVariant:
        """Deterministic routing: same user ALWAYS gets the same variant.
        This prevents the same user from seeing inconsistent behavior across sessions.
        """
        # hash(user_id) is deterministic: same string → same hash
        # % 2 → 0 or 1 → TREATMENT or CONTROL (50/50 split)
        # This is better than random.choice() which would give different variants each call
        return ModelVariant.TREATMENT if hash(user_id) % 2 == 0 else ModelVariant.CONTROL

    def ask(self, question: str, user_id: str) -> tuple[str, ModelVariant]:
        variant = self.route(user_id)   # Decide which variant this user gets
        start = time.perf_counter()
        answer = self.variants[variant].invoke(question)   # Use the assigned chain
        latency = (time.perf_counter() - start) * 1000

        # Store the result — ? placeholders prevent SQL injection
        self.db.execute(
            "INSERT INTO results (variant, question, answer, latency_ms) VALUES (?, ?, ?, ?)",
            (variant.value, question, answer, latency)
        )
        return answer, variant

    def record_feedback(self, answer_id: int, thumbs_up: bool):
        # Update the row with user feedback — int(thumbs_up) converts bool → 0 or 1
        self.db.execute("UPDATE results SET thumbs_up = ? WHERE id = ?",
                         (int(thumbs_up), answer_id))

    def analyze(self) -> dict:
        """Compute per-variant statistics: latency, approval rate, sample count."""
        results = {}
        for variant in ModelVariant:
            rows = self.db.execute("""
                SELECT AVG(latency_ms),
                       -- COALESCE(thumbs_up, 0.5): if no feedback given, assume neutral (0.5)
                       -- This prevents NULL from skewing the average to zero
                       AVG(COALESCE(thumbs_up, 0.5)),
                       COUNT(*)
                FROM results WHERE variant = ?
            """, (variant.value,)).fetchone()  # fetchone() → (avg_latency, avg_approval, count)
            results[variant.value] = {
                "avg_latency_ms": rows[0],
                "approval_rate": rows[1],   # 0.0-1.0: proportion of thumbs-up
                "n": rows[2]                # Sample size (need ~1000+ for statistical significance)
            }
        return results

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


<!-- gap-section-2026 -->

## 7.7 CI eval gates & online monitoring (2026 supplement)

**Tutor's framing:** Evals belong in CI — not only in notebooks.

```yaml
# .github/workflows/rag-eval.yml (excerpt)
- name: RAGAS regression gate
  run: |
    pip install ragas datasets
    python scripts/run_rag_eval.py --min-faithfulness 0.85 --min-relevancy 0.80
  # Fails PR if scores drop below thresholds
```

**Online eval:** Sample 1–5% of production traces into LangSmith/Langfuse; run faithfulness checks async. Alert when weekly average drops >5% vs baseline.

**Extend evals to:** tool-call correctness (did the agent pick the right MCP tool?), multimodal inputs (PDF + question), and refusal quality (correct "I don't know" on out-of-scope queries).

**Next:** [Chapter 8 — Prompt Engineering Techniques →](08_prompt_engineering.md)