# Chapter 14: Infrastructure-as-Code & Cloud Platforms (AWS, Azure, GCP)

> **Your tutor's note:** Infrastructure as Code means your GPU clusters, vector DBs, and API gateways are reproducible — not snowflake servers someone SSH'd into once.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §14.1 | Terraform (Multi-Cloud IaC) | Terraform state, modules, and multi-cloud patterns — the IaC foundation for AI infrastructure. |
| §14.2 | AWS for AI Applications | AWS services for AI: Bedrock, SageMaker, S3 for model artifacts, and IAM for least-privilege access. |
| §14.3 | GCP Vertex AI | GCP Vertex AI: managed endpoints, model registry, and integration with BigQuery for data pipelines. |
| §14.4 | Azure AI Foundry | Azure AI Foundry: model deployment, prompt flow, and enterprise AD integration. |
| §14.5 | Ansible for Configuration Management | Ansible automates post-provision config — drivers, CUDA, monitoring agents on GPU nodes. |

**Prerequisites:** Chapter 13 (Docker). IaC provisions the infrastructure containers run on.




**In production today:** Terraform modules for AWS/GCP/Azure AI services let teams spin up identical dev/staging/prod environments. Ansible handles configuration; Terraform handles provisioning.

**Checkpoint:** Read a Terraform module that provisions a vector DB or managed LLM endpoint and explain each resource.

---

## 14.1 Terraform (Multi-Cloud IaC)

**Tutor's framing:** Terraform state, modules, and multi-cloud patterns — the IaC foundation for AI infrastructure.

```hcl
# main.tf — Deploy an AI application on AWS

terraform {
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.0" }
  }
}

provider "aws" {
  region = "us-east-1"
}

# ECS Fargate for LLM API microservice
resource "aws_ecs_cluster" "ai_cluster" {
  name = "genai-cluster"
}

resource "aws_ecs_task_definition" "llm_api" {
  family                   = "llm-api"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = "1024"
  memory                   = "4096"

  container_definitions = jsonencode([{
    name  = "llm-api"
    image = "123456789.dkr.ecr.us-east-1.amazonaws.com/llm-api:latest"
    portMappings = [{ containerPort = 8000 }]
    environment = [
      { name = "OPENAI_API_KEY", valueFrom = aws_secretsmanager_secret.api_key.arn }
    ]
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        "awslogs-group" = "/ecs/llm-api"
        "awslogs-region" = "us-east-1"
      }
    }
  }])
}

# S3 bucket for document storage (RAG source)
resource "aws_s3_bucket" "documents" {
  bucket = "genai-documents-${var.environment}"
  
  server_side_encryption_configuration {
    rule {
      apply_server_side_encryption_by_default {
        sse_algorithm = "aws:kms"
      }
    }
  }
}

# RDS PostgreSQL with pgvector for vector search
resource "aws_db_instance" "vectordb" {
  engine               = "postgres"
  engine_version       = "16"
  instance_class       = "db.r6g.large"
  allocated_storage    = 100
  db_name              = "vectors"
  username             = var.db_username
  password             = var.db_password
  skip_final_snapshot  = true
}
```

```bash
# Terraform workflow
terraform init      # Install providers
terraform plan      # Preview changes (dry run)
terraform apply     # Create/update resources
terraform destroy   # Tear down everything
```

---

## 14.2 AWS for AI Applications

**Tutor's framing:** AWS services for AI: Bedrock, SageMaker, S3 for model artifacts, and IAM for least-privilege access.

| Service | Purpose | Use in GenAI |
|---|---|---|
| **Bedrock** | Managed LLM APIs | Access Claude, Llama, Titan |
| **SageMaker** | ML training & hosting | Fine-tune & deploy custom models |
| **S3** | Object storage | Store documents for RAG |
| **Lambda** | Serverless functions | Lightweight API endpoints |
| **ECS/EKS** | Container orchestration | Run vLLM, microservices |
| **OpenSearch** | Search engine | Hybrid vector + keyword search |
| **DynamoDB** | NoSQL database | Chat history, session state |

### AWS Bedrock Example

```python
import boto3
import json

bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")

response = bedrock.invoke_model(
    modelId="anthropic.claude-3-5-sonnet-20241022-v2:0",
    body=json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": "What is RAG?"}]
    })
)
result = json.loads(response["body"].read())
print(result["content"][0]["text"])

```

---

## 14.3 GCP Vertex AI

**Tutor's framing:** GCP Vertex AI: managed endpoints, model registry, and integration with BigQuery for data pipelines.

```python
import vertexai
from vertexai.generative_models import GenerativeModel, Part

vertexai.init(project="my-project", location="us-central1")

model = GenerativeModel("gemini-2.0-flash")
response = model.generate_content("Explain Kubernetes simply")
print(response.text)

# Multimodal (image + text)
image = Part.from_uri("gs:// my-bucket/chart.png", mime_type="image/png")
response = model.generate_content(["Analyze this chart:", image])

# Vertex AI Vector Search
from google.cloud import aiplatform

my_index = aiplatform.MatchingEngineIndex.create_tree_ah_index(
    display_name="product-embeddings",
    dimensions=768,
    approximate_neighbors_count=10,
    distance_measure_type="COSINE_DISTANCE"
)

```

---

## 14.4 Azure AI Foundry

**Tutor's framing:** Azure AI Foundry: model deployment, prompt flow, and enterprise AD integration.

```python
from openai import AzureOpenAI

client = AzureOpenAI(
    api_key="YOUR_KEY",
    api_version="2024-06-01",
    azure_endpoint="https://myresource.openai.azure.com"
)

response = client.chat.completions.create(
    model="gpt-4o",  # Deployment name in Azure
    messages=[{"role": "user", "content": "Hello"}]
)

# Azure AI Search (vector + keyword hybrid)
from azure.search.documents import SearchClient
from azure.core.credentials import AzureKeyCredential

search_client = SearchClient(
    endpoint="https://mysearch.search.windows.net",
    index_name="documents",
    credential=AzureKeyCredential("KEY")
)

results = search_client.search(
    search_text="machine learning applications",
    vector_queries=[{
        "vector": embedding_vector, "k_nearest_neighbors": 5, "fields": "embedding"
    }],
    select=["id", "content"]
)

```

---

## 14.5 Ansible for Configuration Management

**Tutor's framing:** Ansible automates post-provision config — drivers, CUDA, monitoring agents on GPU nodes.

```yaml
# playbook.yml — Configure AI servers
---
- hosts: ai_servers
  become: yes
  tasks:
    - name: Install NVIDIA drivers
      apt:
        name: nvidia-driver-535
        state: present

    - name: Install Docker
      apt:
        name: [docker.io, docker-compose-v2]
        state: present

    - name: Pull vLLM image
      docker_image:
        name: vllm/vllm-openai:latest
        source: pull

    - name: Start LLM service
      docker_container:
        name: llm-service
        image: vllm/vllm-openai:latest
        state: started
        restart_policy: always
        ports: ["8000:8000"]
        env:
          MODEL: "meta-llama/Llama-3.1-8B-Instruct"
        devices: ["/dev/nvidia0:/dev/nvidia0"]

    - name: Configure Prometheus node exporter
      docker_container:
        name: node-exporter
        image: prom/node-exporter:latest
        state: started
        ports: ["9100:9100"]
```

```bash
# Run playbook
ansible-playbook -i inventory.ini playbook.yml

# inventory.ini
[ai_servers]
gpu-server-1 ansible_host=10.0.1.10
gpu-server-2 ansible_host=10.0.1.11
```

### Terraform vs Ansible

| Tool | What It Does | When to Use |
|---|---|---|
| **Terraform** | Create infrastructure (VMs, VPCs, DBs) | Provisioning cloud resources |
| **Ansible** | Configure existing servers | Install software, deploy apps |
| **Both** | Terraform creates VMs → Ansible configures them | Full automation |

---



<!-- interview-prep-2026 -->

## Interview Questions & Answers

**Tutor's framing:** System design interviews expect you to provision the full AI stack — not just a VM.

**Q: What resources do you Terraform for a production RAG system?**
> Object storage (raw docs), ingestion workers, vector DB (pgvector RDS / managed Qdrant), GPU autoscaling group or EKS node pool, API gateway with WAF, secrets manager, observability (CloudWatch/Datadog), and per-environment indexes (`docs_staging`, `docs_prod`).

**Q: How do you prevent staging from touching production AI data?**
> Separate indexes, separate API keys, separate S3 buckets, and IAM boundaries in Terraform workspaces. Never share a vector index alias across envs. Promote via CI artifact (prompt version + index version) together.

**Q: What tags matter for AI FinOps?**
> `team`, `project`, `model`, `feature`, `environment` on every GPU instance, API gateway, and embedding job. Finance asks for cost per product line — tags enable chargeback in Cost Explorer / billing exports.

---

<!-- gap-section-2026 -->

## 14.6 IaC for AI-specific resources (2026 supplement)

**Tutor's framing:** Terraform modules for AI include more than VMs — vector DBs, GPU pools, and prompt artifact storage.

**Provision together:** vector DB (pgvector RDS / Qdrant cluster), object storage for raw docs, GPU autoscaling group for vLLM, API gateway with rate limits.

**Environment promotion:** Dev/staging/prod each get isolated indexes (`docs_dev`, `docs_prod`) — never point staging API at production vector index.

**FinOps tags:** Tag resources with `team`, `project`, `model` for cost allocation — CFOs ask for AI spend breakdowns in 2026.

**Next:** [Chapter 15 — REST Web APIs (FastAPI) →](15_rest_web_apis.md)