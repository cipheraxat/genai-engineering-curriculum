# Chapter 14: Infrastructure-as-Code & Cloud Platforms (AWS, Azure, GCP)

> **Infrastructure-as-Code (IaC)** = define your cloud resources in version-controlled files instead of clicking through console UIs. Reproducible, auditable, reviewable.

---

## 14.1 Terraform (Multi-Cloud IaC)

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
    portMappings = [{ containerPort = 8080 }]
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

## 14.2 AWS for AI Applications (Java SDK)

| Service | Purpose | Use in GenAI |
|---|---|---|
| **Bedrock** | Managed LLM APIs | Access Claude, Llama, Titan |
| **SageMaker** | ML training & hosting | Fine-tune & deploy custom models |
| **S3** | Object storage | Store documents for RAG |
| **Lambda** | Serverless functions | Lightweight API endpoints |
| **ECS/EKS** | Container orchestration | Run vLLM, microservices |
| **OpenSearch** | Search engine | Hybrid vector + keyword search |
| **DynamoDB** | NoSQL database | Chat history, session state |

### AWS Bedrock with Java SDK

```java
// Infrastructure as Code: Provision cloud resources programmatically
// AWS Bedrock: Managed service for calling Claude, Llama, and other LLMs
import software.amazon.awssdk.services.bedrockruntime.BedrockRuntimeClient;  // AWS Bedrock client
import software.amazon.awssdk.services.bedrockruntime.model.*;  // Bedrock request/response models
import com.fasterxml.jackson.databind.ObjectMapper;  // JSON serialization

// Create Bedrock client pointing to US East 1 region
// Client is thread-safe and reusable - create once, reuse
var bedrock = BedrockRuntimeClient.builder()
    .region(Region.US_EAST_1)  // AWS region where Bedrock is available
    .build();

// Build request as JSON (Bedrock expects Anthropic message format)
// This is the raw JSON that gets sent to the model
var mapper = new ObjectMapper();  // Jackson for JSON serialization
String requestBody = mapper.writeValueAsString(Map.of(
    "anthropic_version", "bedrock-2023-05-31",  // API version for compatibility
    "max_tokens", 1024,  // Maximum tokens in response
    "messages", List.of(Map.of("role", "user", "content", "What is RAG?"))  // User message
));

// Invoke model via Bedrock: sends request and gets response
// InvokeModelRequest wraps the JSON payload and model ID
var response = bedrock.invokeModel(InvokeModelRequest.builder()
    .modelId("anthropic.claude-3-5-sonnet-20241022-v2:0")  // Model identifier
    .body(SdkBytes.fromUtf8String(requestBody))  // Request body as bytes
    .build());

// Parse response (also JSON from Bedrock)
// Extract the text from response structure: content[0].text
var result = mapper.readTree(response.body().asUtf8String());  // Convert to JSON tree
System.out.println(result.at("/content/0/text").asText());  // Extract and print text
```

### Or via LangChain4j Bedrock Integration

```java
// Infrastructure as Code: Simplified cloud resource provisioning
// LangChain4j abstraction layer simplifies Bedrock API details
import dev.langchain4j.model.bedrock.BedrockAnthropicChatModel;  // LangChain4j Bedrock wrapper

// Build Bedrock model instance via LangChain4j
// LangChain4j handles JSON serialization and response parsing internally
var model = BedrockAnthropicChatModel.builder()
    .region(Region.US_EAST_1)  // AWS region for Bedrock service
    .model("anthropic.claude-3-5-sonnet-20241022-v2:0")  // Claude model ID
    .maxTokens(1024)  // Maximum response tokens
    .build();  // Create model instance

// Generate response: LangChain4j handles all serialization/parsing
// Much simpler than raw Bedrock SDK - abstracts away JSON details
String answer = model.generate("What is RAG?");
```

---

## 14.3 GCP Vertex AI (Java SDK)

```java
// Infrastructure as Code: Provision cloud resources programmatically
import com.google.cloud.vertexai.VertexAI;
import com.google.cloud.vertexai.generativeai.GenerativeModel;
import com.google.cloud.vertexai.api.*;

try (VertexAI vertexAI = new VertexAI("my-project", "us-central1")) {
    GenerativeModel model = new GenerativeModel("gemini-2.0-flash", vertexAI);
    var response = model.generateContent("Explain Kubernetes simply");
    System.out.println(response.getCandidates(0).getContent()
        .getParts(0).getText());
}
```

---

## 14.4 Azure OpenAI (Java SDK)

```java
// Infrastructure as Code: Provision cloud resources programmatically
import com.azure.ai.openai.OpenAIClient;
import com.azure.ai.openai.OpenAIClientBuilder;
import com.azure.ai.openai.models.*;
import com.azure.core.credential.AzureKeyCredential;

OpenAIClient client = new OpenAIClientBuilder()
    .credential(new AzureKeyCredential("YOUR_KEY"))
    .endpoint("https://myresource.openai.azure.com")
    .buildClient();

var chatCompletions = client.getChatCompletions("gpt-4o",
    new ChatCompletionsOptions(List.of(
        new ChatRequestUserMessage("Hello")
    )));

System.out.println(chatCompletions.getChoices().getFirst()
    .getMessage().getContent());
```

---

## 14.5 Ansible for Configuration Management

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

    - name: Install JDK 21
      apt:
        name: temurin-21-jdk
        state: present

    - name: Deploy Spring Boot application
      copy:
        src: target/llm-api.jar
        dest: /opt/llm-api/app.jar

    - name: Start application as systemd service
      systemd:
        name: llm-api
        state: started
        enabled: yes

    - name: Configure Prometheus node exporter
      docker_container:
        name: node-exporter
        image: prom/node-exporter:latest
        state: started
        ports: ["9100:9100"]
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

**Next:** [Chapter 15 — REST Web APIs (Spring Boot) →](15_rest_web_apis.md)
