# Chapter 13: Containerization & Microservices Architecture

> **Your tutor's note:** AI services are still services — they need Docker, health checks, and Kubernetes for GPU workloads. This chapter covers how GenAI apps deploy at scale.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §13.1 | Docker for AI Services | Docker images for AI: multi-stage builds, model caching, and non-root containers for security. |
| §13.2 | Microservice Architecture for GenAI | Microservice boundaries for GenAI — separate ingestion, retrieval, generation, and eval services. |
| §13.3 | Kubernetes for AI Workloads | Kubernetes GPU scheduling, HPA, and resource limits — run inference reliably under load. |
| §13.4 | Distributed Architecture Deep Dive | Circuit breakers, retries, and service mesh patterns — LLM APIs fail; your architecture must absorb it. |

**Prerequisites:** Chapters 1 and 3 (Python services). Complete Chapter 15 (FastAPI) before deploying containers — or read 15 first if you learn backend-first.





**In production today:** Production LLM apps split into embedding workers, inference servers (vLLM), API gateways, and vector DBs — each containerized and orchestrated. K8s with GPU node pools is standard for self-hosted inference.

**Checkpoint:** Dockerize a FastAPI RAG service and sketch a microservice diagram with at least four components.

---

## 13.1 Docker for AI Services

**Tutor's framing:** Docker images for AI: multi-stage builds, model caching, and non-root containers for security.

```dockerfile
# Dockerfile for an LLM API service
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Don't run as root (security best practice)
RUN useradd -m appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Docker Compose — Full AI Stack

```yaml
version: '3.8'
services:
  api:
    build: ./api
    ports: ["8000:8000"]
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - REDIS_URL=redis://redis:6379
      - QDRANT_URL=http://qdrant:6333
    depends_on: [redis, qdrant]

  frontend:
    build: ./frontend
    ports: ["3000:3000"]

  redis:
    image: redis:7-alpine
    ports: ["6379:6379"]

  qdrant:
    image: qdrant/qdrant:latest
    ports: ["6333:6333"]
    volumes: [qdrant_data:/qdrant/storage]

volumes:
  qdrant_data:
```

---

## 13.2 Microservice Architecture for GenAI

**Tutor's framing:** Microservice boundaries for GenAI — separate ingestion, retrieval, generation, and eval services.

```
┌─────────┐   ┌──────────────┐   ┌──────────────┐   ┌─────────────┐
│ Frontend │──►│ API Gateway  │──►│ Chat Service │──►│ LLM Service │
│ (React)  │   │ (Kong/Nginx) │   │ (FastAPI)    │   │ (vLLM)      │
└─────────┘   └──────┬───────┘   └──────┬───────┘   └─────────────┘
                     │                   │
              ┌──────▼───────┐    ┌──────▼───────┐
              │ Auth Service │    │ RAG Service  │──► Vector DB
              └──────────────┘    └──────────────┘
```

### FastAPI Microservice

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class ChatRequest(BaseModel):
    message: str
    session_id: str

class ChatResponse(BaseModel):
    reply: str
    sources: list[str]

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    docs = await rag_service.retrieve(req.message)
    reply = await llm_service.generate(
        message=req.message, context=docs, session_id=req.session_id
    )
    return ChatResponse(reply=reply, sources=[d.source for d in docs])

```

---

## 13.3 Kubernetes for AI Workloads

**Tutor's framing:** Kubernetes GPU scheduling, HPA, and resource limits — run inference reliably under load.

```yaml
# GPU-enabled LLM deployment
apiVersion: apps/v1
kind: Deployment
metadata:
  name: llm-service
spec:
  replicas: 2
  selector:
    matchLabels:
      app: llm-service
  template:
    spec:
      containers:
      - name: vllm
        image: vllm/vllm-openai:latest
        resources:
          limits:
            nvidia.com/gpu: 1
            memory: "32Gi"
        ports:
        - containerPort: 8000
---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: llm-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: llm-service
  minReplicas: 1
  maxReplicas: 10
  metrics:
  - type: Pods
    pods:
      metric:
        name: gpu_utilization
      target:
        type: AverageValue
        averageValue: "70"
```

---

## 13.4 Distributed Architecture Deep Dive

**Tutor's framing:** Circuit breakers, retries, and service mesh patterns — LLM APIs fail; your architecture must absorb it.

### Service Communication Patterns

| Pattern | When | Example |
|---|---|---|
| **Sync (REST/gRPC)** | Need immediate response | Chat API → LLM service |
| **Async (Message Queue)** | Fire-and-forget, long processing | Document ingestion → Kafka → Embedding service |
| **Event-Driven** | React to state changes | New doc uploaded → trigger re-indexing |

### Service Mesh (Istio/Linkerd)

```yaml
# Retry policy for flaky LLM service
apiVersion: networking.istio.io/v1alpha3
kind: VirtualService
metadata:
  name: llm-service
spec:
  hosts: [llm-service]
  http:
  - route:
    - destination:
        host: llm-service
    retries:
      attempts: 3
      perTryTimeout: 30s
      retryOn: 5xx,reset,connect-failure
    timeout: 90s
```

### Circuit Breaker Pattern

```python
import circuitbreaker

@circuitbreaker.circuit(failure_threshold=5, recovery_timeout=30)
async def call_llm(prompt: str):
    """If LLM service fails 5 times, stop calling for 30s."""
    response = await httpx.post("http://llm-service:8000/generate", json={"prompt": prompt})
    response.raise_for_status()
    return response.json()

```

---



<!-- interview-prep-2026 -->

## Interview Questions & Answers

**Tutor's framing:** Senior loops ask how you'd deploy RAG + inference on Kubernetes — GPU scheduling, secrets, and health checks.

**Q: How do you containerize a RAG microservice stack?**
> Separate images: (1) API gateway / FastAPI, (2) embedding worker (CPU), (3) optional vLLM inference (GPU). Shared secrets via K8s Secrets or External Secrets Operator — never bake API keys into images. Readiness probe checks vector DB + model loaded.

**Q: How do you request GPUs in Kubernetes for vLLM?**
> Install NVIDIA device plugin; set `resources.limits.nvidia.com/gpu: 1` on the pod; use `nodeSelector` or taints/tolerations for GPU node pools. Embedding workers stay on CPU pools to save GPU budget.

**Q: Liveness vs readiness for an LLM serving pod?**
> **Liveness:** process responds (restart if hung). **Readiness:** model weights loaded, GPU memory allocated, dependency health (vector DB ping). Don't route traffic until readiness passes — cold-start can take minutes.

**Q: How do you scale RAG under load?**
> Horizontally scale stateless API replicas; embedding workers via queue (Redis/SQS); cache query embeddings; vector DB read replicas or sharding. GPU inference scales on queue depth + autoscaling policies, not raw HTTP RPS alone.

---

<!-- gap-section-2026 -->

## 13.5 GPU & secrets for AI workloads (2026 supplement)

**Tutor's framing:** GenAI microservices differ from typical APIs — GPU memory and API keys need special handling.

**Kubernetes GPU node pools:** Label nodes `nvidia.com/gpu=true`; request `resources.limits.nvidia.com/gpu: 1` for vLLM pods. Use separate pools for inference vs embedding workers.

**Secrets:** Never bake `OPENAI_API_KEY` into images — use K8s Secrets, AWS Secrets Manager, or External Secrets Operator. Rotate keys without redeploying app code.

**Health checks:** Liveness = process up; readiness = model loaded + vector DB reachable. Embedding workers should expose queue depth metrics.

**Next:** [Chapter 14 — Infrastructure-as-Code & Cloud Platforms →](14_infrastructure_as_code.md)