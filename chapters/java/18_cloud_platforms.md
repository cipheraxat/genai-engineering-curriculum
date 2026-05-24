# Chapter 18: Cloud AI Platforms (Vertex AI, Azure AI, AWS Bedrock)

> Managed AI platforms let you use LLMs, deploy models, and build RAG pipelines without managing GPU infrastructure.

---

## 18.1 GCP Vertex AI (Java SDK)

```java
// Cloud Platform: Deploy and manage on AWS/GCP/Azure
// GCP Vertex AI: Google's managed platform for training, deploying, and using models
// Provides serverless access to Google's latest models (Gemini) without GPU management
import com.google.cloud.vertexai.VertexAI;  // Main Vertex AI client
import com.google.cloud.vertexai.generativeai.GenerativeModel;  // Generative model wrapper
import com.google.cloud.vertexai.api.*;  // API response models

// Initialize VertexAI client with GCP project and region
// Try-with-resources ensures proper cleanup of resources (connection pooling, etc)
try (VertexAI vertexAI = new VertexAI("my-project", "us-central1")) {
    // Create model instance: uses gemini-2.0-flash for fast, cost-effective generation
    // This model is optimized for speed and reasonable quality (good for production)
    GenerativeModel model = new GenerativeModel("gemini-2.0-flash", vertexAI);
    
    // Generate content: sends prompt to model, waits for response (blocking call)
    // Returns response with candidates (multiple completions) and metadata
    var response = model.generateContent("Explain Kubernetes in simple terms");
    
    // Extract generated text from response structure
    // getCandidates(0) = first candidate (best response)
    // getContent().getParts(0) = first part of response (usually text)
    // getText() = extract the text string
    System.out.println(response.getCandidates(0).getContent()
        .getParts(0).getText());  // Print model's explanation
}

// Multimodal capability: process image + text together
// Useful for analyzing charts, diagrams, screenshots with natural language
try (VertexAI vertexAI = new VertexAI("my-project", "us-central1")) {
    GenerativeModel model = new GenerativeModel("gemini-2.0-flash", vertexAI);
    
    // Image stored in GCP Cloud Storage bucket (gs:// URI path)
    // Vertex AI can access images directly from GCS without downloading
    var imageUri = "gs://my-bucket/chart.png";
    
    // Create multimodal request: text prompt + image data combined
    // ContentMaker.fromMultiModalData() combines different input types
    var response = model.generateContent(
        ContentMaker.fromMultiModalData(
            "Analyze this chart and summarize the trends:",  // Text question for model
            PartMaker.fromMimeTypeAndData("image/png", imageUri)  // Image reference
        ));
    
    // Parse response: contains model's analysis of image + text combination
    // Models understand both image visual content and the text question
    System.out.println(response.getCandidates(0).getContent()
        .getParts(0).getText());  // Print model's analysis of chart
}
```

### Vertex AI via LangChain4j

```java
// Cloud Platform: Deploy and manage on AWS/GCP/Azure
// Simplified Vertex AI integration through LangChain4j abstraction layer
// LangChain4j provides a unified interface across multiple cloud providers
import dev.langchain4j.model.vertexai.VertexAiGeminiChatModel;

// Build Vertex AI model instance using LangChain4j wrapper
// LangChain4j handles underlying Vertex AI client initialization automatically
// This abstraction makes swapping providers easier (OpenAI ↔ Vertex AI)
var model = VertexAiGeminiChatModel.builder()
    .project("my-project")  // GCP project ID (used for billing and isolation)
    .location("us-central1")  // GCP region (affects latency/data residency/compliance)
    .modelName("gemini-2.0-flash")  // Model to use (latest optimized Gemini version)
    .build();  // Create model instance

// Generate response using LangChain4j's simpler API
// Compared to raw Vertex AI SDK, this is much simpler and abstraction-friendly
// Easy to switch to Azure or AWS later by just changing the model builder
String answer = model.generate("Explain Kubernetes in simple terms");
```

---

## 18.2 Azure AI Foundry (Java SDK)

```java
// Cloud Platform: Deploy and manage on AWS/GCP/Azure
// Azure OpenAI: Microsoft's managed service providing OpenAI models (GPT-4o) deployed on Azure
// Includes Azure's security, compliance, and enterprise features
import com.azure.ai.openai.OpenAIClient;  // Azure-specific OpenAI client
import com.azure.ai.openai.OpenAIClientBuilder;  // Builder pattern for configuration
import com.azure.ai.openai.models.*;  // Request/response models specific to Azure
import com.azure.core.credential.AzureKeyCredential;  // Authentication using API key

// Create Azure OpenAI client with authentication and endpoint
// Azure uses different endpoints and authentication than OpenAI.com
OpenAIClient client = new OpenAIClientBuilder()
    .credential(new AzureKeyCredential("YOUR_KEY"))  // Azure API key for authentication
    .endpoint("https://myresource.openai.azure.com")  // Azure resource endpoint (not OpenAI.com)
    .buildClient();  // Create client instance

// Create chat completion request: message to LLM
// Model deployment name must match the deployment created in Azure
var completions = client.getChatCompletions("gpt-4o",  // Deployment name on Azure (not model name)
    new ChatCompletionsOptions(List.of(
        new ChatRequestUserMessage("Hello")  // User message for model to process
    )));

// Extract and print response text from Azure
// Response structure: complete response object with choices and metadata
System.out.println(completions.getChoices().getFirst()  // Get first choice (primary response)
    .getMessage().getContent());  // Extract response text
```

### Azure AI Search (Enterprise RAG)

```java
// Cloud Platform: Deploy and manage on AWS/GCP/Azure
// Azure Cognitive Search: Enterprise-grade hybrid search (vector + keyword) for RAG
import com.azure.search.documents.SearchClient;  // Client for searching
import com.azure.search.documents.SearchClientBuilder;  // Builder for configuration
import com.azure.core.credential.AzureKeyCredential;  // Authentication

// Create search client pointing to Azure Search service and index
SearchClient searchClient = new SearchClientBuilder()
    .endpoint("https://mysearch.search.windows.net")  // Azure Search service endpoint
    .indexName("documents")  // Index name containing documents to search
    .credential(new AzureKeyCredential("YOUR_KEY"))  // API key for authentication
    .buildClient();

// Configure search options: hybrid search (vector + keyword matching)
var options = new SearchOptions()
    .setSearchText("machine learning applications")  // Query text for keyword search
    .setSelect("id", "content")  // Fields to return in results (not all fields)
    .setTop(5);  // Limit to top 5 results

// Execute hybrid search: Azure combines BM25 keyword scores with vector similarity
searchClient.search("machine learning applications", options, null)
    .forEach(result -> {
        // Process each search result document
        System.out.println(result.getDocument(Map.class).get("content"));  // Extract content field
    });
```

---

## 18.3 AWS Bedrock (Java SDK)

```java
// Cloud Platform: Deploy and manage on AWS/GCP/Azure
// AWS Bedrock: managed service providing access to multiple foundation models (Claude, Llama, etc.)
import software.amazon.awssdk.services.bedrockruntime.BedrockRuntimeClient;  // Bedrock API client
import software.amazon.awssdk.services.bedrockruntime.model.*;  // Request/response types
import software.amazon.awssdk.core.SdkBytes;  // Byte handling utilities
import com.fasterxml.jackson.databind.ObjectMapper;  // JSON serialization

// Create Bedrock client for specified AWS region (charges incur in this region)
var bedrock = BedrockRuntimeClient.builder()
    .region(Region.US_EAST_1)  // Region for Bedrock service
    .build();

// Create ObjectMapper for JSON serialization of request payload
var mapper = new ObjectMapper();

// Build request body following Claude's Bedrock API format
// anthropic_version: specifies API version (bedrock-2023-05-31 is standard)
// max_tokens: limits response length (1024 tokens ≈ 750 words)
String requestBody = mapper.writeValueAsString(Map.of(
    "anthropic_version", "bedrock-2023-05-31",  // Claude API version on Bedrock
    "max_tokens", 1024,  // Max tokens in response
    "messages", List.of(Map.of("role", "user", "content", "What is RAG?"))  // Message to Claude
));

// Send request to Bedrock: invokes Claude model
var response = bedrock.invokeModel(InvokeModelRequest.builder()
    .modelId("anthropic.claude-3-5-sonnet-20241022-v2:0")  // Full model ID on Bedrock
    .body(SdkBytes.fromUtf8String(requestBody))  // Request payload as bytes
    .build());

// Parse response: extract text from Claude's structured response
var result = mapper.readTree(response.body().asUtf8String());
System.out.println(result.at("/content/0/text").asText());  // Navigate to response text using JSON path
```

### Bedrock via LangChain4j

```java
// Cloud Platform: Deploy and manage on AWS/GCP/Azure
// Simplified Bedrock integration through LangChain4j abstraction layer
import dev.langchain4j.model.bedrock.BedrockAnthropicChatModel;

// Build Bedrock chat model using LangChain4j wrapper (vs raw AWS SDK)
// Simplifies configuration and enables easier provider switching
var model = BedrockAnthropicChatModel.builder()
    .region(Region.US_EAST_1)  // AWS region where Bedrock is provisioned
    .model("anthropic.claude-3-5-sonnet-20241022-v2:0")  // Claude model ID on Bedrock
    .maxTokens(1024)  // Response length limit
    .build();

// Generate response: simplified API abstracts Bedrock protocol details
String answer = model.generate("What is RAG?");
```

### Bedrock Knowledge Bases (Managed RAG)

```java
// Cloud Platform: Deploy and manage on AWS/GCP/Azure
// Bedrock Knowledge Bases: managed RAG service (no manual vector store setup needed)
// Automatically handles document ingestion, embedding generation, and retrieval
import software.amazon.awssdk.services.bedrockagentruntime.BedrockAgentRuntimeClient;  // Agent runtime for KB queries
import software.amazon.awssdk.services.bedrockagentruntime.model.*;  // Request/response models

// Create client for Bedrock Agent Runtime (different from regular Bedrock Runtime)
var agentRuntime = BedrockAgentRuntimeClient.builder()
    .region(Region.US_EAST_1)  // AWS region
    .build();

// Execute retrieve-and-generate: retrieves relevant docs + generates answer using them
var response = agentRuntime.retrieveAndGenerate(RetrieveAndGenerateRequest.builder()
    // Input: user question to answer
    .input(RetrieveAndGenerateInput.builder()
        .text("What is our refund policy?")  // Question about company knowledge base
        .build())
    // Configuration: specify retrieval source and generation model
    .retrieveAndGenerateConfiguration(RetrieveAndGenerateConfiguration.builder()
        .type(RetrieveAndGenerateType.KNOWLEDGE_BASE)  // Use Knowledge Base retrieval
        .knowledgeBaseConfiguration(KnowledgeBaseRetrieveAndGenerateConfiguration.builder()
            .knowledgeBaseId("KB-abc123")  // Knowledge Base ID (created beforehand)
            .modelArn("arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-5-sonnet-20241022-v2:0")  // Model ARN for generation
            .build())
        .build())
    .build());

// Extract and print answer: KB retrieves relevant docs, Claude generates answer
System.out.println(response.output().text());
```

---

## 18.4 Platform Comparison

| Feature | GCP Vertex AI | Azure AI Foundry | AWS Bedrock |
|---|---|---|---|
| **Top Models** | Gemini, PaLM | GPT-4o, GPT-4o-mini | Claude, Llama, Titan |
| **Java SDK** | google-cloud-vertexai | azure-ai-openai | aws-sdk-bedrockruntime |
| **Vector Search** | Matching Engine | Azure AI Search | OpenSearch / Knowledge Bases |
| **MLOps** | Vertex Pipelines (KFP) | Azure ML Pipelines | SageMaker Pipelines |
| **Fine-tuning** | Vertex AI tuning | Azure fine-tuning | Bedrock custom models |
| **Key advantage** | Best multimodal (Gemini) | Enterprise MS ecosystem | Multi-model marketplace |

---

<!-- interview-prep-2026 -->

## Interview Questions & Answers

**Tutor's framing:** Know when managed cloud RAG beats DIY LangChain4j — and IAM/VPC patterns for enterprise.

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

**Tutor's framing:** Cloud vendors bundle retrieval — know when managed RAG beats DIY LangChain4j.

| Platform | Managed RAG product |
|----------|----------------------|
| **AWS Bedrock** | Knowledge Bases for Amazon Bedrock |
| **GCP Vertex AI** | Vertex AI Search (formerly Enterprise Search) |
| **Azure** | Azure AI Search + Azure OpenAI on your data |

**SDK refresh:** Google recommends `google-genai` over legacy `vertexai.generative_models` for new projects. Always verify model IDs in provider console — e.g. `claude-sonnet-4-20250514`, `gemini-2.5-flash` (IDs change frequently).

**Enterprise IAM:** Use VPC-SC / private endpoints so document embeddings and queries never traverse public internet.

**Next:** [Chapter 19 — LLM Inferencing (vLLM) →](19_llm_inferencing.md)

---

<!-- gap-section-2026 -->

## 18.5 Managed RAG & current SDKs (2026 supplement)

**Tutor's framing:** Cloud vendors bundle retrieval — know when managed RAG beats DIY LangChain4j.

| Platform | Managed RAG product |
|----------|----------------------|
| **AWS Bedrock** | Knowledge Bases for Amazon Bedrock |
| **GCP Vertex AI** | Vertex AI Search (formerly Enterprise Search) |
| **Azure** | Azure AI Search + Azure OpenAI on your data |

**SDK refresh:** Google recommends `google-genai` over legacy `vertexai.generative_models` for new projects. Always verify model IDs in provider console — e.g. `claude-sonnet-4-20250514`, `gemini-2.5-flash` (IDs change frequently).

**Enterprise IAM:** Use VPC-SC / private endpoints so document embeddings and queries never traverse public internet.

**Next:** [Chapter 19 — LLM Inferencing (vLLM) →](19_llm_inferencing.md)

---


**Next:** [Chapter 19 — LLM Inferencing (vLLM) →](19_llm_inferencing.md)
