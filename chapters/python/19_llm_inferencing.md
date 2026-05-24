# Chapter 19: LLM Inferencing (vLLM)

> **Your tutor's note:** Self-hosted inference with vLLM cuts API costs at scale. PagedAttention and continuous batching are the engineering breakthroughs behind high-throughput LLM serving.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §19.1 | What is vLLM? | vLLM overview: why it's faster than naive HuggingFace inference for serving many concurrent users. |
| §19.2 | Setting Up vLLM | Setup: model download, GPU requirements, and OpenAI-compatible API server configuration. |
| §19.3 | Optimization Knobs | Optimization knobs: max batch size, tensor parallelism, quantization — tune for your hardware. |
| §19.4 | Key Inferencing Concepts | Key concepts: PagedAttention, continuous batching, KV cache — know these for system design interviews. |
| §19.5 | Benchmarking Inference | Benchmarking: tokens/sec, time-to-first-token, and concurrent user capacity. |
| §19.6 | Docker Deployment | Docker deployment for reproducible inference environments in staging and production. |

**Prerequisites:** Chapters 6 and 15 (ML basics + API layer). Add Chapter 13 after you containerize.





**In production today:** When API bills exceed infrastructure costs, teams deploy vLLM or TGI on GPU clusters. Quantization (AWQ, GPTQ) and batching knobs determine throughput vs quality trade-offs.

**Checkpoint:** Run vLLM locally or in Docker, hit the OpenAI-compatible endpoint, and explain one optimization knob.

---

## 19.1 What is vLLM?

**Tutor's framing:** vLLM overview: why it's faster than naive HuggingFace inference for serving many concurrent users.

vLLM is a **high-throughput LLM serving engine** that makes self-hosted models fast via:
- **PagedAttention** — Efficient memory management (like OS virtual memory for KV cache)
- **Continuous Batching** — Don't wait for all requests to finish; process new ones as slots free up
- **Tensor Parallelism** — Split model across multiple GPUs

---

## 19.2 Setting Up vLLM

**Tutor's framing:** Setup: model download, GPU requirements, and OpenAI-compatible API server configuration.

```bash
pip install vllm

# Serve a model (OpenAI-compatible API)
# vllm serve: launches the vLLM server with the specified model
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --port 8000 \                    # Port to listen on (default: 8000)
    --tensor-parallel-size 1 \       # Number of GPUs to split the model across (1 = single GPU)
    --max-model-len 8192 \           # Maximum context length (prompt + response tokens)
    --gpu-memory-utilization 0.9     # Use 90% of GPU memory for KV cache (leave 10% for overhead)
```

```python
# ── vLLM exposes an OpenAI-compatible API ────────────────────────────────────
# This means ANY code written for OpenAI's API works with vLLM by just changing base_url!
# No code changes needed — same SDK, same method signatures
from openai import OpenAI

# base_url: point to your LOCAL vLLM server instead of OpenAI's cloud API
# api_key: vLLM doesn't require authentication — but the SDK still needs a value
client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

# Same chat.completions.create() call as with OpenAI — the API is identical
response = client.chat.completions.create(
    model="meta-llama/Llama-3.1-8B-Instruct",  # Model name must match the served model
    messages=[{"role": "user", "content": "What is vLLM?"}],
    temperature=0.7,        # Controls randomness (0=deterministic, 1=creative)
    max_tokens=256          # Cap response length to 256 tokens
)
print(response.choices[0].message.content)  # Same response format as OpenAI

```

---

## 19.3 Optimization Knobs

**Tutor's framing:** Optimization knobs: max batch size, tensor parallelism, quantization — tune for your hardware.

```bash
# ── Multi-GPU: Tensor Parallelism ────────────────────────────────────────────
# --tensor-parallel-size 4: splits the model across 4 GPUs
# Each GPU holds 1/4 of the model's weights — they work together as one big GPU
# Required for large models (70B+ won't fit on a single GPU)
vllm serve meta-llama/Llama-3.1-70B-Instruct --tensor-parallel-size 4

# ── Quantization: reduce model precision ─────────────────────────────────────
# --quantization awq: use AWQ (Activation-aware Weight Quantization) to 4-bit
# Effect: model uses ~1/4 the VRAM, slight quality loss (~1-2% accuracy drop)
# Trade-off: smaller model = can fit on cheaper hardware, runs faster
vllm serve meta-llama/Llama-3.1-8B-Instruct --quantization awq

# ── Speculative Decoding: faster token generation ────────────────────────────
# How it works: a small "draft" model (Llama-3.1-8B) guesses next 5 tokens
# The big "target" model (Llama-3.1-70B) verifies/corrects them in one pass
# Instead of generating 1 token per pass → generates ~3-5 tokens per pass
# Speed-up: 2-3x faster generation with minimal quality loss
vllm serve meta-llama/Llama-3.1-70B-Instruct \
    --speculative-model meta-llama/Llama-3.1-8B-Instruct \  # Small draft model
    --num-speculative-tokens 5                               # How many tokens to guess
```

---

## 19.4 Key Inferencing Concepts

**Tutor's framing:** Key concepts: PagedAttention, continuous batching, KV cache — know these for system design interviews.

| Concept | Description | Why It Matters |
|---|---|---|
| **KV Cache** | Stores computed key-value pairs to avoid re-computing them for each generated token | Without it, each new token would re-process all previous tokens — O(n²) instead of O(n) |
| **Prefill** | Processing the input prompt — computing attention over all prompt tokens at once | This is the slowest part for long prompts — compute-bound (uses GPU math) |
| **Decode** | Generating tokens one by one after the prompt is processed | Memory-bound (limited by GPU memory bandwidth, not compute) |
| **TTFT** | Time to First Token — how long until the user sees ANY output | Critical for user experience — long TTFT feels like the app is frozen |
| **TPS** | Tokens Per Second — how fast tokens are generated after the first one | Determines throughput — how many concurrent users you can serve |
| **Batching** | Processing multiple requests' prefill/decode steps together | Increases GPU utilization — processes many users per GPU cycle |
| **Quantization** | Reducing precision (FP16→INT8→INT4) to save memory | Lets you run bigger models on smaller GPUs; slight quality trade-off |

---

## 19.5 Benchmarking Inference

**Tutor's framing:** Benchmarking: tokens/sec, time-to-first-token, and concurrent user capacity.

```python
import time
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="na")

def benchmark(prompt, n_runs=10):
    """Measure TTFT (Time to First Token) and TPS (Tokens Per Second)."""
    ttfts, tps_list = [], []
    for _ in range(n_runs):
        start = time.perf_counter()
        first_token_time = None   # Will capture the timestamp when first token arrives
        total_tokens = 0          # Count all tokens received in the response

        # Stream=True: receive tokens as they're generated (not wait for full response)
        for chunk in client.chat.completions.create(
            model="meta-llama/Llama-3.1-8B-Instruct",
            messages=[{"role": "user", "content": prompt}],
            stream=True,           # Essential for measuring TTFT
            max_tokens=200         # Cap length to keep benchmark consistent
        ):
            # The FIRST chunk that has actual text content = first token received
            if first_token_time is None and chunk.choices[0].delta.content:
                first_token_time = time.perf_counter() - start   # Time from request to first token
            # Count each token chunk received (for TPS calculation)
            if chunk.choices[0].delta.content:
                total_tokens += 1

        elapsed = time.perf_counter() - start   # Total time for the full response
        ttfts.append(first_token_time)           # Track TTFT for this run
        tps_list.append(total_tokens / elapsed)  # TPS = tokens / total_seconds

    # Average TTFT across all runs — converted to milliseconds for readability
    print(f"Avg TTFT: {sum(ttfts)/len(ttfts)*1000:.0f}ms")
    # Average TPS across all runs — higher = faster generation
    print(f"Avg TPS: {sum(tps_list)/len(tps_list):.1f} tokens/sec")

```

---

## 19.6 Docker Deployment

**Tutor's framing:** Docker deployment for reproducible inference environments in staging and production.

```dockerfile
# Use the official vLLM image — comes with vLLM + CUDA + all dependencies pre-installed
FROM vllm/vllm-openai:latest

# Environment variables for the Docker container
ENV MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct
ENV MAX_MODEL_LEN=8192

# Launch vLLM's OpenAI-compatible API server
# -m vllm.entrypoints.openai.api_server: runs vLLM as a module (same as `vllm serve`)
CMD ["python", "-m", "vllm.entrypoints.openai.api_server", \
     "--model", "${MODEL_NAME}", \
     "--max-model-len", "${MAX_MODEL_LEN}", \
     "--port", "8000"]
```

```yaml
# ── Kubernetes deployment with GPU ────────────────────────────────────────────
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-server
spec:
  replicas: 1                   # Number of pod replicas (increase for load balancing)
  template:
    spec:
      containers:
        - name: vllm
          image: vllm/vllm-openai:latest
          args:
            - --model=meta-llama/Llama-3.1-8B-Instruct
            - --tensor-parallel-size=1   # 1 GPU per replica
            - --gpu-memory-utilization=0.9  # Use 90% of GPU VRAM
          resources:
            limits:
              nvidia.com/gpu: 1   # Request 1 NVIDIA GPU from Kubernetes
              # K8s needs the NVIDIA device plugin installed to schedule GPUs
          ports:
            - containerPort: 8000
      # nodeSelector: only schedule this pod on nodes that have A100 GPUs
      # This prevents the pod from being placed on CPU-only nodes
      nodeSelector:
        gpu-type: a100
```

---



<!-- interview-prep-2026 -->

## Interview Questions & Answers

**Tutor's framing:** Self-hosting questions test PagedAttention, batching, and cost/latency trade-offs — common in senior system design.

**Q: What is PagedAttention and why does vLLM use it?**
> KV cache memory is fragmented across requests like OS virtual memory. PagedAttention stores KV blocks in non-contiguous pages, reducing waste and allowing more concurrent requests on the same GPU — higher throughput vs naive HF serving.

**Q: Explain continuous batching vs static batching.**
> **Static:** wait until batch full, process, wait again — GPU idle between batches. **Continuous:** new requests join mid-batch as others finish — keeps GPU utilized. Critical for variable-length chat workloads.

**Q: When does self-hosted inference beat API pricing?**
> High stable volume (millions tokens/day), data can't leave VPC, or need custom LoRA adapters at scale. Break-even depends on GPU cost, utilization, and ops headcount — always run total cost of ownership vs API quote.

**Q: What metrics do you benchmark on an inference server?**
> Tokens/sec (throughput), time-to-first-token (TTFT), p95 latency under concurrent load, GPU memory utilization, and cost per 1M tokens. Compare at target concurrency (e.g., 50 simultaneous chats).

---

<!-- gap-section-2026 -->

## 19.7 Inference server landscape (2026 supplement)

**Tutor's framing:** vLLM is the default but not the only option.

| Server | Strength |
|--------|----------|
| **vLLM** | Highest throughput, PagedAttention, OpenAI-compatible |
| **TGI (Hugging Face)** | Tight HF model integration, production-ready on AWS/GCP |
| **SGLang** | Strong multi-modal and structured generation throughput |

**Speculative decoding:** Draft model proposes tokens; target model verifies — ~1.5–2× speedup with compatible model pairs.

**Multi-LoRA serving:** vLLM can serve multiple LoRA adapters on one base model — route by `model` name in request header.

---

## 19.8 Quantization & load testing (2026 supplement)

**Tutor's framing:** Senior interviews ask for numbers — VRAM, quality trade-off, and break-even vs API.

### Quantization trade-off matrix

| Format | VRAM (8B model) | Quality vs FP16 | When to use |
|--------|-----------------|-----------------|-------------|
| **FP16** | ~16 GB | Baseline | Max quality, plenty of VRAM |
| **AWQ / GPTQ (4-bit)** | ~5–6 GB | ~1–2% eval drop | Production default on single GPU |
| **INT8** | ~8 GB | Minimal drop | Middle ground if 4-bit too lossy |

```bash
# AWQ — common production choice
vllm serve meta-llama/Llama-3.1-8B-Instruct --quantization awq --gpu-memory-utilization 0.9
```

### Break-even vs API (rough TCO)

```python
# Monthly cost comparison — adjust for your region and utilization
API_COST_PER_1M_TOKENS = 0.60   # e.g. gpt-4o-mini blended in/out
MONTHLY_TOKENS = 500_000_000    # 500M tokens/month

api_monthly = (MONTHLY_TOKENS / 1_000_000) * API_COST_PER_1M_TOKENS  # ~$300

GPU_HOUR = 2.50                 # e.g. A10G on-demand
GPU_UTILIZATION = 0.65          # realistic avg — not 100%
TOKENS_PER_GPU_HOUR = 2_000_000 # measure with your benchmark below
gpu_hours_needed = MONTHLY_TOKENS / TOKENS_PER_GPU_HOUR
gpu_monthly = gpu_hours_needed * GPU_HOUR / GPU_UTILIZATION  # ~$480 + ops

print(f"API: ${api_monthly:,.0f}/mo | Self-host: ${gpu_monthly:,.0f}/mo + engineer time")
# Self-host wins at higher volume, VPC-only data, or multi-LoRA — not always at 500M

```

### Concurrent load test (locust)

```python
# locustfile.py — run: locust -f locustfile.py --host http://localhost:8000
from locust import HttpUser, task, between

class ChatUser(HttpUser):
    wait_time = between(1, 3)

    @task
    def chat(self):
        self.client.post(
            "/v1/chat/completions",
            json={
                "model": "meta-llama/Llama-3.1-8B-Instruct",
                "messages": [{"role": "user", "content": "Summarize RAG in 2 sentences."}],
                "max_tokens": 100,
            },
            headers={"Authorization": "Bearer not-needed"},
        )
# Watch: p95 latency, error rate, GPU util — target concurrency = expected peak users

```

<!-- interview-addendum-2026 -->
### 2026 interview addendum

**Q: FP16 vs AWQ — how do you decide?**
> Run your golden eval set on both; if faithfulness drops <2%, use AWQ for 3× VRAM savings. If domain is legal/medical, test on domain-specific golden set — generic benchmarks lie.

**Q: What concurrency breaks vLLM first?**
> KV cache exhaustion (OOM) or queue latency spike — scale replicas before single-GPU max batch. Monitor TTFT p95, not just average TPS.

**Next:** [Chapter 20 — Google ADK, A2A, AutoGen & OpenAI APIs →](20_adk_autogen_openai.md)