# Chapter 24: MLOps for LLM Applications

> **Your tutor's note:** LLMOps is MLOps adapted for non-deterministic models — experiment tracking, prompt versioning, production monitoring, and safe rollouts.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §24.1 | LLMOps Lifecycle | LLMOps lifecycle: develop → eval → deploy → monitor → iterate — same loop as ML, different artifacts. |
| §24.2 | Experiment Tracking (MLflow) | MLflow for tracking prompts, models, retrieval configs, and eval metrics across experiments. |
| §24.3 | Monitoring in Production | Production monitoring: latency, cost, retrieval quality, and user feedback as continuous signals. |
| §24.4 | A/B Testing LLM Versions | A/B testing LLM versions: traffic splitting, statistical significance, and rollback criteria. |

**Prerequisites:** Chapters 7 and 17. LLMOps = eval frameworks + production monitoring.




**In production today:** MLflow tracks prompt + model experiments; production monitoring catches drift in retrieval quality and answer faithfulness; A/B tests validate changes before full rollout.

**Checkpoint:** Log one experiment in MLflow with prompt version, model, and eval score — then define one production alert.

---

## 24.1 LLMOps Lifecycle

**Tutor's framing:** LLMOps lifecycle: develop → eval → deploy → monitor → iterate — same loop as ML, different artifacts.

```
┌─────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│  Data    │───►│  Train/  │───►│ Evaluate │───►│  Deploy  │
│  Prep    │    │ Fine-tune│    │  & Test  │    │          │
└─────────┘    └──────────┘    └──────────┘    └──────┬───┘
     ▲                                                │
     │          ┌──────────┐    ┌──────────┐         │
     └──────────│ Retrain  │◄───│ Monitor  │◄────────┘
                └──────────┘    └──────────┘
```

---

## 24.2 Experiment Tracking (MLflow)

**Tutor's framing:** MLflow for tracking prompts, models, retrieval configs, and eval metrics across experiments.

```python
import mlflow

# MLflow: open-source platform for tracking ML experiments
# It records parameters, metrics, and artifacts (files) for each experiment run
# Think of it as "Git for ML experiments" — you can compare different runs later

# Set the experiment — all runs below this point belong to this experiment
mlflow.set_experiment("rag-pipeline-optimization")

# start_run(): begins a new experiment run — like starting a Git commit
# run_name: human-readable label for this specific configuration
with mlflow.start_run(run_name="hybrid-search-v2"):
    # ── Log parameters: the "knobs" you're tweaking ────────────────────────
    mlflow.log_params({
        "embedding_model": "text-embedding-3-small",  # Which embedding model
        "chunk_size": 1000,  # RAG chunk size
        "chunk_overlap": 200,  # Overlap between chunks
        "retriever_k": 5,  # Number of docs to retrieve
        "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2",  # Reranker model
        "llm_model": "gpt-4o",  # Which LLM to generate answers
        "temperature": 0  # LLM temperature (0=deterministic)
    })

    # Run the evaluation — this returns quality scores for this configuration
    eval_results = evaluate_rag_pipeline(test_dataset)

    # ── Log metrics: the measurable outcomes ────────────────────────────────
    mlflow.log_metrics({
        "faithfulness": eval_results["faithfulness"],  # 0-1: does the answer stay in context?
        "answer_relevancy": eval_results["answer_relevancy"],  # 0-1: does it answer the question?
        "context_precision": eval_results["context_precision"],  # 0-1: are relevant docs ranked first?
        "avg_latency_ms": eval_results["avg_latency_ms"],  # Performance metric
        "avg_cost_per_query": eval_results["avg_cost_per_query"]  # Cost metric
    })

    # log_artifact: save a file (HTML report, model file, config) alongside this run
    mlflow.log_artifact("evaluation_report.html")
    # You can download this artifact from the MLflow UI to view the full report

```

---

## 24.3 Monitoring in Production

**Tutor's framing:** Production monitoring: latency, cost, retrieval quality, and user feedback as continuous signals.

```python
from prometheus_client import Counter, Histogram, start_http_server

# Prometheus metrics — global singletons shared across the application
llm_requests = Counter("llm_requests_total", "Total LLM requests", ["model", "status"])
# Labels: each unique (model, status) combination gets its own counter

llm_latency = Histogram("llm_latency_seconds", "LLM response latency", ["model"])
# Histogram: tracks distribution — can compute P50/P95/P99 percentiles

llm_tokens = Counter("llm_tokens_total", "Total tokens used", ["model", "type"])
# type label: "prompt" (input) vs "completion" (output) — different pricing

hallucination_rate = Histogram("hallucination_score", "Hallucination detection score")

def monitored_llm_call(messages, model="gpt-4o"):
    """Wrap LLM call with automatic metric recording."""
    # .time(): a context manager that measures the time spent inside the block
    # and automatically records it as a histogram observation
    with llm_latency.labels(model=model).time():
        try:
            response = client.chat.completions.create(model=model, messages=messages)
            # Record a successful request with model and status labels
            llm_requests.labels(model=model, status="success").inc()
            # Track token usage separately for input (prompt) and output (completion)
            # This is essential for cost analysis — output tokens are 3x more expensive
            llm_tokens.labels(model=model, type="prompt").inc(response.usage.prompt_tokens)
            llm_tokens.labels(model=model, type="completion").inc(response.usage.completion_tokens)
            return response
        except Exception as e:
            # Record a failed request — alerts can trigger if error rate spikes
            llm_requests.labels(model=model, status="error").inc()
            raise

# start_http_server(9090): start a Prometheus metrics endpoint on port 9090
# Prometheus scrapes this endpoint every 15s to collect all metrics
start_http_server(9090)

```

---

## 24.4 A/B Testing LLM Versions

**Tutor's framing:** A/B testing LLM versions: traffic splitting, statistical significance, and rollback criteria.

```python
import random

class LLMABTest:
    """Run A/B tests between different LLM configurations.
    Users are deterministically assigned to a variant (same user always gets same variant).
    """
    def __init__(self, experiments: dict):
        """
        experiments = {
            "control": {"model": "gpt-4o-mini", "prompt_version": "v1", "weight": 0.5},
            "treatment": {"model": "gpt-4o", "prompt_version": "v2", "weight": 0.5}
        }
        weight: percentage of traffic this variant receives (0.5 = 50%)
        """
        self.experiments = experiments

    def get_variant(self, user_id: str) -> str:
        """Deterministically assign a user to a variant based on their ID hash.
        Why deterministic? So a user doesn't see different behavior on every request.
        This ensures consistent user experience during the A/B test.
        """
        # hash(user_id): produces a large integer — same input always gives same output
        # % 100: map to range 0-99 (percentage)
        hash_val = hash(user_id) % 100
        cumulative = 0
        for name, config in self.experiments.items():
            cumulative += config["weight"] * 100  # Convert weight (0.5) to percentage (50)
            if hash_val < cumulative:
                return name  # User falls in this variant's range
        return list(self.experiments.keys())[-1]  # Fallback (shouldn't happen if weights sum to 1.0)

    def run(self, user_id: str, messages: list):
        """Execute the A/B test: select variant, call LLM, log the experiment."""
        variant = self.get_variant(user_id)  # Which variant this user gets
        config = self.experiments[variant]  # The config for that variant (model, prompt, etc.)

        response = client.chat.completions.create(
            model=config["model"], messages=messages
        )

        # Log: who saw what — essential for later analysis (conversion, satisfaction, etc.)
        log_experiment(user_id, variant, response)
        return response

```

---



<!-- interview-prep-2026 -->

## Interview Questions & Answers

**Tutor's framing:** LLMOps = versioning model + prompt + index together. Interviewers ask about rollback and drift.

**Q: What three artifacts must you version together in LLMOps?**
> **Model** (or API model ID), **prompt** (registry tag), **index** (embedding model + chunk pipeline version). Deploying new prompt against old index (or vice versa) causes silent quality regression.

**Q: How do you detect retrieval drift in production?**
> Weekly job: compare distribution of retrieval similarity scores and faithfulness vs baseline; alert on >10% shift. Trigger re-index or chunking review when source corpus or embedding model changes.

**Q: Describe an LLM incident rollback runbook.**
> (1) Revert prompt registry to last known good tag, (2) swap vector index alias to previous version, (3) pin model version in gateway, (4) canary verify on golden set, (5) post-mortem — add failing case to eval set.

**Q: What do you log in MLflow for a RAG experiment?**
> embedding_model, chunk_size, overlap, prompt_version, reranker, top_k, eval faithfulness/relevancy scores — enables reproducible comparison across pipeline changes.

---

<!-- gap-section-2026 -->

## 24.5 LLMOps artifacts & rollback (2026 supplement)

**Tutor's framing:** LLMOps tracks three versioned artifacts together: **model**, **prompt**, **index**.

```python
# MLflow — log full RAG config per experiment
import mlflow
mlflow.log_params({
    "embedding_model": "text-embedding-3-small",
    "chunk_size": 1000,
    "prompt_version": "support_v4",
    "index_version": "2026-05-01",
    "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2",
})

```

**Drift detection:** Weekly job compares retrieval similarity distribution and faithfulness score vs baseline — alert on >10% shift.

**Rollback runbook:** (1) revert prompt registry tag, (2) swap index alias to previous version, (3) pin model version in gateway — test on canary before full rollback.

**Next:** [Chapter 25 — Security Best Practices →](25_security.md)