# Chapter 18: Cloud AI Platforms (Vertex AI, Azure AI, AWS Bedrock)

> **Your tutor's note:** Cloud AI platforms bundle models, fine-tuning, and deployment — GCP Vertex, Azure AI Foundry, and AWS Bedrock each have different strengths.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §18.1 | GCP Vertex AI | GCP Vertex AI: Gemini models, custom training, vector search, and BigQuery integration. |
| §18.2 | Azure AI Foundry (formerly Azure AI Studio) | Azure AI Foundry: OpenAI models, prompt flow, content safety, and Active Directory integration. |
| §18.3 | AWS Bedrock | AWS Bedrock: multi-model access, knowledge bases (managed RAG), and IAM-native security. |
| §18.4 | Platform Comparison | Platform comparison matrix — model availability, RAG features, pricing, and enterprise compliance. |

**Prerequisites:** Chapter 14 (IaC). Cloud AI platforms are often provisioned via Terraform modules.




**In production today:** Most enterprises pick one cloud and use its managed AI services for compliance, billing integration, and VPC isolation. Know all three for interviews and architecture discussions.

**Checkpoint:** Compare pricing and features for the same model across two cloud providers and pick one with justification.

---

## 18.1 GCP Vertex AI

**Tutor's framing:** GCP Vertex AI: Gemini models, custom training, vector search, and BigQuery integration.

```python
import vertexai
from vertexai.generative_models import GenerativeModel, Part

# Initialize Vertex AI with your GCP project
# project="my-project": your Google Cloud project ID (not the display name)
# location="us-central1": region where Vertex AI services run
# This authenticates using your gcloud credentials or service account key
vertexai.init(project="my-project", location="us-central1")

# Load the Gemini model — Vertex AI handles model downloads and caching
# "gemini-2.0-flash": Google's fast multimodal model (text + image + audio)
model = GenerativeModel("gemini-2.0-flash")

# generate_content(): send a prompt and get a text response
response = model.generate_content("Explain Kubernetes in simple terms")
print(response.text)   # .text extracts the text content from the response

# ── Multimodal input: combine text and images in one request ──────────────────
# Part.from_uri: reference a file stored in Google Cloud Storage (GCS)
# gs:// = GCS URI format (like s3:// for AWS)
# mime_type tells Vertex AI how to interpret the file
image = Part.from_uri("gs:// my-bucket/chart.png", mime_type="image/png")

# Gemini can process BOTH text and image in the same prompt
# Pass a list: [text_instruction, image_part] — Gemini fuses both inputs
response = model.generate_content([
    "Analyze this chart and summarize the trends:",  # Text instruction
    image                                            # Image content
])
# Gemini sees the chart image AND reads the instruction → produces analysis

```

### Vertex AI Vector Search (Production RAG)

```python
from google.cloud import aiplatform

# ── Step 1: Create the vector index ──────────────────────────────────────────
# MatchingEngineIndex: Google's enterprise-scale vector search (similar to Pinecone)
# create_tree_ah_index: builds a Tree-AH index (optimized for high-throughput ANN search)
my_index = aiplatform.MatchingEngineIndex.create_tree_ah_index(
    display_name="product-embeddings",   # Human-readable name in GCP Console
    dimensions=768,                      # MUST match your embedding model's output
    approximate_neighbors_count=10,      # Default k for search — how many neighbors to return
    distance_measure_type="COSINE_DISTANCE"  # Use cosine similarity for text embeddings
    # Other options: "SQUARED_L2_DISTANCE" (Euclidean), "DOT_PRODUCT_DISTANCE"
)

# ── Step 2: Create an index endpoint ─────────────────────────────────────────
# Index: the vector data itself (stored offline)
# IndexEndpoint: a running service that serves the index (the "API" for searching)
# Think: index = the book, endpoint = the librarian who can look things up in it
my_endpoint = aiplatform.MatchingEngineIndexEndpoint.create(
    display_name="product-search-endpoint",
    public_endpoint_enabled=True  # Allow access from outside the VPC (for testing)
)
# deploy_index: loads the index into memory on the endpoint's serving infrastructure
my_endpoint.deploy_index(index=my_index, deployed_index_id="deployed-products")

# ── Step 3: Search (find nearest neighbors) ───────────────────────────────────
# find_neighbors: search for the most similar vectors in the index
response = my_endpoint.find_neighbors(
    deployed_index_id="deployed-products",  # Which deployed index to search
    queries=[[0.1, 0.2, ...]],              # Query embedding vector(s) — can batch multiple
    num_neighbors=5                          # Return top-5 most similar vectors
)
# Response contains the neighbor IDs and their distances from the query vector

```

### Vertex AI Pipelines (MLOps)

```python
from kfp import dsl   # Kubeflow Pipelines — Google's pipeline orchestration framework

# @dsl.pipeline: defines a reusable pipeline — each task is a step that runs in order
# name="rag-pipeline": shown in Vertex AI Pipelines UI
@dsl.pipeline(name="rag-pipeline")
def rag_pipeline(data_uri: str):
    # Each task is a component that runs in its own container
    # .output passes the result from one task to the next (like piping)
    ingest_task = ingest_documents(data_uri=data_uri)         # Step 1: load documents
    embed_task = embed_chunks(chunks=ingest_task.output)      # Step 2: embed the chunks
    eval_task = evaluate_retrieval(index=embed_task.output)   # Step 3: evaluate quality
    # Vertex AI runs these steps as separate containers, automatically passing outputs

```

---

## 18.2 Azure AI Foundry (formerly Azure AI Studio)

**Tutor's framing:** Azure AI Foundry: OpenAI models, prompt flow, content safety, and Active Directory integration.

```python
from openai import AzureOpenAI

# AzureOpenAI: same SDK as OpenAI, but connects to Azure's hosted OpenAI service
# Benefits: enterprise compliance, data stays in Azure, integrates with Azure AD
client = AzureOpenAI(
    api_key="YOUR_KEY",                       # Azure API key (from Azure Portal)
    api_version="2024-06-01",                 # Azure API version (changes periodically)
    azure_endpoint="https://myresource.openai.azure.com"  # Your Azure deployment URL
    # Note: the URL is unique to your Azure resource — not the standard OpenAI URL
)

# model="gpt-4o": this is the DEPLOYMENT NAME in Azure (not necessarily the model name)
# You create deployments in Azure Portal with specific model versions
response = client.chat.completions.create(
    model="gpt-4o",   # Deployment name configured in your Azure resource
    messages=[{"role": "user", "content": "Hello"}]
)
# The SDK is identical to OpenAI's — you can swap between them with minimal code changes

```

### Azure AI Search (Enterprise RAG)

```python
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchIndex, SearchField, VectorSearch,
    HnswAlgorithmConfiguration, VectorSearchProfile
)
from azure.core.credentials import AzureKeyCredential

# ── Step 1: Define the index schema ─────────────────────────────────────────
# SearchIndex: defines the structure of your searchable data
index = SearchIndex(
    name="documents",     # Index name — used to reference this index later
    fields=[
        # Edm.String: Azure's string type; key=True means this is the primary key
        SearchField(name="id", type="Edm.String", key=True),
        # searchable=True: this field can be used in full-text keyword search
        SearchField(name="content", type="Edm.String", searchable=True),
        # Collection(Edm.Single): array of 32-bit floats (the embedding vector)
        SearchField(name="embedding", type="Collection(Edm.Single)",
                    vector_search_dimensions=1536,   # Must match embedding model
                    vector_search_profile_name="my-profile")  # Links to vector search config below
    ],
    vector_search=VectorSearch(
        # HnswAlgorithm: Hierarchical Navigable Small World — fast approximate nearest neighbor
        algorithms=[HnswAlgorithmConfiguration(name="my-hnsw")],
        # VectorSearchProfile: connects a field to an algorithm configuration
        profiles=[VectorSearchProfile(
            name="my-profile",  # Referenced by the "embedding" field above
            algorithm_configuration_name="my-hnsw"  # Uses the HNSW algorithm defined above
        )]
    )
)

# ── Step 2: Create the index in Azure AI Search ─────────────────────────────
# SearchIndexClient: manages index schemas (create, update, delete)
index_client = SearchIndexClient(
    endpoint="https://mysearch.search.windows.net",   # Your Azure Search service URL
    credential=AzureKeyCredential("YOUR_KEY")          # API key for authentication
)
index_client.create_index(index)   # Creates the index in the cloud (one-time setup)

# ── Step 3: Search with hybrid (keyword + vector) ───────────────────────────
# SearchClient: performs searches against an existing index
search_client = SearchClient(
    endpoint="https://mysearch.search.windows.net",
    index_name="documents",         # Which index to search
    credential=AzureKeyCredential("YOUR_KEY")
)

# Hybrid search: combines keyword matching (search_text) with vector similarity
results = search_client.search(
    search_text="machine learning applications",   # Keyword search term (BM25 scoring)
    vector_queries=[{
        "vector": embedding_vector,     # Your pre-computed query embedding
        "k_nearest_neighbors": 5,       # Return top-5 most similar vectors
        "fields": "embedding"           # Which vector field to search against
    }],
    select=["id", "content"]   # Only return these fields (reduces response size)
    # Azure AI Search merges keyword scores and vector scores for hybrid ranking
)

```

---

## 18.3 AWS Bedrock

**Tutor's framing:** AWS Bedrock: multi-model access, knowledge bases (managed RAG), and IAM-native security.

```python
import boto3, json

# boto3: AWS SDK for Python
# bedrock-runtime: the service for invoking models (separate from bedrock management API)
bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")

# invoke_model: call a model hosted on Bedrock
# modelId: identifies the specific model — format is "{provider}.{model-name}"
# "anthropic.claude-3-5-sonnet-20241022-v2:0" → Claude 3.5 Sonnet v2 from Anthropic
response = bedrock.invoke_model(
    modelId="anthropic.claude-3-5-sonnet-20241022-v2:0",
    # Bedrock models accept model-specific JSON bodies (unlike OpenAI's uniform API)
    body=json.dumps({
        "anthropic_version": "bedrock-2023-05-31",   # Required for Anthropic models on Bedrock
        "max_tokens": 1024,                            # Max tokens in the response
        "messages": [{"role": "user", "content": "What is RAG?"}]
    })
)
# response["body"] is a streaming body — .read() gets the full JSON response
result = json.loads(response["body"].read())
# Claude's response format: content is a list of blocks; [0] is the first text block
print(result["content"][0]["text"])

```

### Bedrock Knowledge Bases (Managed RAG)

```python
# bedrock-agent-runtime: the API for querying Knowledge Bases and Agents on Bedrock
bedrock_agent = boto3.client("bedrock-agent-runtime")

# retrieve_and_generate: Bedrock's one-call RAG API
# It handles embedding, vector search, context building, and LLM generation — all in one call
response = bedrock_agent.retrieve_and_generate(
    input={"text": "What is our refund policy?"},   # The user's question
    retrieveAndGenerateConfiguration={
        "type": "KNOWLEDGE_BASE",                   # Use a Knowledge Base (Bedrock's RAG)
        "knowledgeBaseConfiguration": {
            "knowledgeBaseId": "KB-abc123",          # ID of the pre-configured knowledge base
            # Which LLM to use for generating the final answer
            "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-5-sonnet-20241022-v2:0"
        }
    }
)
# Bedrock automatically: embeds query → searches vector store → builds context → generates answer
print(response["output"]["text"])

```

### AWS SageMaker (Custom Model Hosting)

```python
import sagemaker
from sagemaker.huggingface import HuggingFaceModel

# Deploy a Hugging Face model directly to SageMaker (fully managed infrastructure)
# hub: tells SageMaker which HuggingFace model to download and deploy
hub = {
    "HF_MODEL_ID": "meta-llama/Llama-3.1-8B-Instruct",  # Model from HuggingFace Hub
    "HF_TASK": "text-generation"                         # Task type (text-generation, summarization, etc.)
}

model = HuggingFaceModel(
    env=hub,                        # Environment variables passed to the container
    role=sagemaker.get_execution_role(),  # IAM role with S3 and ECR permissions
    transformers_version="4.37",    # Version of the HuggingFace transformers library
    pytorch_version="2.1",          # PyTorch version for inference
    py_version="py310"              # Python version
)

# deploy(): provisions an EC2 instance and deploys the model as a REST endpoint
# ml.g5.2xlarge: GPU instance type (NVIDIA A10G GPU — good for 7B-13B models)
predictor = model.deploy(
    initial_instance_count=1,       # Number of instances (scale horizontally)
    instance_type="ml.g5.2xlarge"   # GPU instance — must have enough VRAM for the model
)

# predict(): send a request to the deployed endpoint
# predictor wraps the raw HTTP call with the SageMaker SDK
predictor.predict({"inputs": "Explain transformers in one paragraph"})

```

---

## 18.4 Platform Comparison

**Tutor's framing:** Platform comparison matrix — model availability, RAG features, pricing, and enterprise compliance.

| Feature | GCP Vertex AI | Azure AI Foundry | AWS Bedrock |
|---|---|---|---|
| **Top Models** | Gemini, PaLM | GPT-4o, GPT-4o-mini | Claude, Llama, Titan |
| **Vector Search** | Matching Engine | Azure AI Search | OpenSearch / Knowledge Bases |
| **MLOps** | Vertex Pipelines (KFP) | Azure ML Pipelines | SageMaker Pipelines |
| **Fine-tuning** | Vertex AI tuning | Azure fine-tuning | Bedrock custom models |
| **Key advantage** | Best multimodal (Gemini) | Enterprise Microsoft ecosystem | Multi-model marketplace |

---



<!-- interview-prep-2026 -->

## Interview Questions & Answers

**Tutor's framing:** Know when managed cloud RAG beats DIY LangChain — and IAM/VPC patterns for enterprise.

**Q: Compare DIY RAG vs AWS Bedrock Knowledge Bases (or Azure/GCP equivalent).**
> **DIY:** full control (hybrid search, custom rerankers, MCP tools) — more engineering. **Managed:** faster compliance path, built-in ingestion, less retrieval tuning — less flexibility. Choose managed for standard doc Q&A; DIY when proprietary tools, custom eval, or multi-tenant isolation rules dominate.

**Q: How do you keep LLM traffic inside a corporate VPC?**
> Private endpoints (AWS PrivateLink, GCP Private Service Connect), VPC-SC perimeter, no public internet for embedding/inference calls. Document data residency (EU region for EU customers) in architecture review.

**Q: When would you use Azure OpenAI vs direct OpenAI API?**
> Azure OpenAI when enterprise needs Microsoft contract, private networking, and regional deployment on Microsoft's footprint. Direct API for fastest model access and simpler dev. Same SDK patterns with different `base_url`.

**Q: Name the three major cloud AI stacks and one strength each.**
> **AWS:** Bedrock + SageMaker ecosystem. **GCP:** Vertex AI + Gemini integration. **Azure:** OpenAI on Azure + Azure AI Search for hybrid retrieval. AI engineers should map company cloud to managed services in interviews.

---

<!-- gap-section-2026 -->

## 18.5 Managed RAG & current SDKs (2026 supplement)

**Tutor's framing:** Cloud vendors bundle retrieval — know when managed RAG beats DIY LangChain.

| Platform | Managed RAG product |
|----------|----------------------|
| **AWS Bedrock** | Knowledge Bases for Amazon Bedrock |
| **GCP Vertex AI** | Vertex AI Search (formerly Enterprise Search) |
| **Azure** | Azure AI Search + Azure OpenAI on your data |

**SDK refresh:** Google recommends `google-genai` over legacy `vertexai.generative_models` for new projects. Always verify model IDs in provider console — e.g. `claude-sonnet-4-20250514`, `gemini-2.5-flash` (IDs change frequently).

**Enterprise IAM:** Use VPC-SC / private endpoints so document embeddings and queries never traverse public internet.

**Next:** [Chapter 19 — LLM Inferencing (vLLM) →](19_llm_inferencing.md)