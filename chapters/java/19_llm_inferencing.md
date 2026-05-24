# Chapter 19: LLM Inferencing (vLLM)

> Self-hosting LLMs gives you full control over data, latency, and cost. **vLLM** is the leading open-source serving engine.

---

## 19.1 What is vLLM?

vLLM is a **high-throughput LLM serving engine** that makes self-hosted models fast via:
- **PagedAttention** — Efficient memory management (like OS virtual memory for KV cache)
- **Continuous Batching** — Don't wait for all requests to finish; process new ones as slots free up
- **Tensor Parallelism** — Split model across multiple GPUs

---

## 19.2 Setting Up vLLM

```bash
pip install vllm

# Serve a model (OpenAI-compatible API)
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --port 8000 \
    --tensor-parallel-size 1 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.9
```

### Calling vLLM from Java (OpenAI-compatible)

```java
// LLM Inference: Deploy and serve large language models
// Calling vLLM from Java: Use OpenAI-compatible API client pointing to local vLLM server
// ARCHITECTURE: vLLM (Python) runs on GPU machine; Java makes HTTP requests for inference
// BENEFIT: Same code works locally with vLLM or remotely with OpenAI by changing baseUrl
import com.openai.client.OpenAIClient;  // OpenAI API client for making completion requests
import com.openai.client.okhttp.OpenAIOkHttpClient;  // HTTP client implementation (OkHttp)
import com.openai.models.*;  // Model classes for request/response types (ChatCompletionCreateParams, etc)

// Initialize OpenAI-compatible client pointing to local vLLM server
// PARAMETER: baseUrl = http://localhost:8000/v1 (vLLM's OpenAI-compatible REST endpoint)
// vLLM exposes /v1/chat/completions endpoint that mimics OpenAI API, allowing SDK reuse
// GOTCHA: vLLM doesn't validate API keys; use placeholder "not-needed" to satisfy OpenAI SDK requirement
// ALTERNATIVE: Point to remote vLLM for production (e.g., http://vllm-server.example.com:8000/v1)
OpenAIClient client = OpenAIOkHttpClient.builder()
    .baseUrl("http://localhost:8000/v1")  // Local vLLM server endpoint (http://localhost:port/v1)
    .apiKey("not-needed")  // vLLM doesn't validate keys; placeholder required by OpenAI SDK
    .build();  // Creates immutable client; can reuse across requests

// Create and execute chat completion request using OpenAI SDK (same code works with real OpenAI)
// ChatCompletionCreateParams.builder() constructs HTTP request payload with model/messages/parameters
var response = client.chat().completions().create(ChatCompletionCreateParams.builder()
    .model("meta-llama/Llama-3.1-8B-Instruct")  // Model name identifier (must match vLLM --model flag)
    .addMessage(ChatCompletionMessageParam.ofUser("What is vLLM?"))  // User message (prompt)
    .temperature(0.7)  // Sampling temperature: 0=deterministic/focused, 0.7=balanced, 1.0=creative
    .maxTokens(256)  // Maximum tokens for response; vLLM stops generation at this limit
    .build());  // Finalize request and send HTTP POST to vLLM server

// Extract and print response content from the first (and typically only) completion choice
// response.choices() returns list of completions (usually size 1 for single request)
// .getFirst() gets first completion; .message().content() extracts text.orElse("") handles Optional
System.out.println(response.choices().getFirst().message().content().orElse(""));
```

### Or via LangChain4j

```java
// LLM Inference: Deploy and serve large language models
// Using vLLM via LangChain4j: simpler abstraction than raw OpenAI client
// BENEFIT: LangChain4j provides unified interface; same code works with OpenAI, vLLM, Ollama, etc.
// APPROACH: Abstract underlying provider; switch providers by changing baseUrl only
import dev.langchain4j.model.openai.OpenAiChatModel;  // LangChain4j abstraction for OpenAI-compatible APIs

// Build chat model pointing to local vLLM server using LangChain4j wrapper
// baseUrl: http://localhost:8000/v1 (vLLM's OpenAI-compatible endpoint matching /v1/chat/completions)
// apiKey: placeholder "not-needed" because vLLM doesn't validate; required for SDK compatibility
// modelName: identifier vLLM knows (must match --model flag when starting vLLM server)
// temperature: 0.7 = balanced between deterministic (0) and creative (1); adjust for use case
var model = OpenAiChatModel.builder()
    .baseUrl("http://localhost:8000/v1")  // Local vLLM server; change to remote URL for production
    .apiKey("not-needed")  // vLLM placeholder; use real API key if pointing to OpenAI
    .modelName("meta-llama/Llama-3.1-8B-Instruct")  // Model served by vLLM (check vLLM startup logs)
    .temperature(0.7)  // Sampling temperature: 0.7 is balanced; 0 for factual, 1.0 for creative
    .build();  // Creates immutable model; reuse across multiple generate() calls

// Generate response using LangChain4j abstraction layer
// Single method call hides complexity of constructing HTTP payloads, parsing responses
// ADVANTAGE: If switching to OpenAI, just change baseUrl; generation code stays identical
// Internal behavior: constructs ChatCompletionCreateParams, sends HTTP POST, parses response, returns text
String answer = model.generate("What is vLLM?");  // Simple, clean API; returns complete generated response
```

---

## 19.3 Optimization Knobs

```bash
# Multi-GPU (tensor parallelism)
vllm serve meta-llama/Llama-3.1-70B-Instruct --tensor-parallel-size 4

# Quantization (reduce memory, slight quality loss)
vllm serve meta-llama/Llama-3.1-8B-Instruct --quantization awq

# Speculative decoding (faster generation)
vllm serve meta-llama/Llama-3.1-70B-Instruct \
    --speculative-model meta-llama/Llama-3.1-8B-Instruct \
    --num-speculative-tokens 5
```

---

## 19.4 Key Inferencing Concepts

| Concept | Description |
|---|---|
| **KV Cache** | Stores computed key-value pairs to avoid re-computation during generation |
| **Prefill** | Processing the input prompt (compute-bound) |
| **Decode** | Generating tokens one by one (memory-bound) |
| **TTFT** | Time to First Token — how fast user sees first output |
| **TPS** | Tokens Per Second — generation speed |
| **Batching** | Processing multiple requests together for efficiency |
| **Quantization** | Reducing model precision (FP16 → INT8 → INT4) to save memory |

---

## 19.5 Benchmarking Inference

```java
// LLM Inference: Deploy and serve large language models
// Benchmarking vLLM inference performance: measure TTFT (time to first token) and TPS (tokens per second)
// WHAT WE MEASURE: TTFT = latency before first output appears; TPS = token generation rate
// WHY IT MATTERS: TTFT affects user experience (perceived responsiveness); TPS affects throughput
import com.openai.client.OpenAIClient;  // For making streaming completion requests
import com.openai.models.*;  // ChatCompletionCreateParams, ChatCompletionMessage, etc.
import java.util.*;  // ArrayList, List, etc.

public class InferenceBenchmark {
    private final OpenAIClient client;  // Initialized client for making vLLM requests

    // Benchmark vLLM inference on a given prompt, collecting TTFT and TPS metrics over multiple runs
    // @param prompt: input text to send to model (can be question, instruction, context, etc.)
    // @param nRuns: number of times to run inference (higher = more stable average, more time)
    // METHODOLOGY: Execute streaming completions nRuns times; collect TTFT and TPS for each
    public void benchmark(String prompt, int nRuns) {
        var ttfts = new ArrayList<Double>();  // Collect time-to-first-token for each run (milliseconds)
        var tpsList = new ArrayList<Double>();  // Collect tokens-per-second for each run

        // Run inference nRuns times and collect metrics for each execution
        for (int i = 0; i < nRuns; i++) {
            long start = System.nanoTime();  // Record wall-clock start time (nanosecond precision)
            Double firstTokenTime = null;  // Track when first token arrives; null until first chunk received
            int totalTokens = 0;  // Count output tokens generated

            // Create streaming completion request: returns iterable of chunks as they arrive
            // createStreaming() enables streaming; model outputs tokens as generated (vs. waiting for full response)
            // BENEFIT: Can measure TTFT (when first chunk arrives); shows real latency perceived by user
            var stream = client.chat().completions().createStreaming(
                ChatCompletionCreateParams.builder()
                    .model("meta-llama/Llama-3.1-8B-Instruct")  // Model identifier
                    .addMessage(ChatCompletionMessageParam.ofUser(prompt))  // User input
                    .maxTokens(200)  // Limit output to 200 tokens for consistent benchmarking
                    .build());

            // Iterate through streaming response chunks as they arrive from vLLM server
            for (var chunk : stream) {
                // Extract text content from this chunk (each chunk contains partial token)
                var content = chunk.choices().getFirst().delta().content();
                
                // Measure time to first token: capture latency when first text chunk arrives
                // firstTokenTime == null means we haven't seen first token yet
                if (firstTokenTime == null && content.isPresent()) {
                    // Calculate elapsed time in milliseconds since start (convert nanoseconds)
                    // This is TTFT: time from request to first token appearance
                    firstTokenTime = (System.nanoTime() - start) / 1_000_000.0;
                }
                
                // Count non-empty content chunks as tokens (proxy; each chunk ≈ one token)
                // CAVEAT: In practice, token counting is complex (some chunks = partial tokens)
                // This is approximate; for precise token counts use response.usage() field
                if (content.isPresent()) totalTokens++;
            }

            // Calculate total elapsed time for this run (end time - start time)
            // Convert from nanoseconds to seconds for TPS calculation
            double elapsed = (System.nanoTime() - start) / 1_000_000_000.0;
            
            // Record TTFT if we captured first token (should always happen with valid response)
            if (firstTokenTime != null) ttfts.add(firstTokenTime);
            
            // Record TPS if elapsed time > 0 (avoid division by zero edge case)
            // TPS = totalTokens / elapsed, measured in tokens per second
            if (elapsed > 0) tpsList.add(totalTokens / elapsed);
        }

        // Print aggregated benchmark results across all runs
        // Calculate average TTFT: sum all TTFTs / count; format as milliseconds (%.0f)
        System.out.printf("Avg TTFT: %.0fms%n",
            ttfts.stream().mapToDouble(d -> d).average().orElse(0));
        
        // Calculate average TPS: sum all TPS measurements / count; format as tokens/sec (%.1f)
        // %.1f shows one decimal place (e.g., 22.3 tokens/sec)
        System.out.printf("Avg TPS: %.1f tokens/sec%n",
            tpsList.stream().mapToDouble(d -> d).average().orElse(0));
    }
}
```

---

## 19.6 Docker Deployment

```dockerfile
FROM vllm/vllm-openai:latest

ENV MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct
ENV MAX_MODEL_LEN=8192

CMD ["python", "-m", "vllm.entrypoints.openai.api_server", \
     "--model", "${MODEL_NAME}", \
     "--max-model-len", "${MAX_MODEL_LEN}", \
     "--port", "8000"]
```

```yaml
# Kubernetes deployment with GPU
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-server
spec:
  replicas: 1
  template:
    spec:
      containers:
        - name: vllm
          image: vllm/vllm-openai:latest
          args:
            - --model=meta-llama/Llama-3.1-8B-Instruct
            - --tensor-parallel-size=1
            - --gpu-memory-utilization=0.9
          resources:
            limits:
              nvidia.com/gpu: 1
          ports:
            - containerPort: 8000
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

```java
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

```java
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

```java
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

```java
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

---


**Next:** [Chapter 20 — Google ADK, A2A, AutoGen & OpenAI APIs →](20_adk_autogen_openai.md)
