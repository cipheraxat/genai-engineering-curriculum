# Chapter 5: RAG Architectures & Embedding Techniques

> **RAG = Retrieval-Augmented Generation.** Instead of relying on the LLM's training data, retrieve relevant documents and inject them into the prompt. This is the backbone of enterprise GenAI.

---

## 5.1 RAG Pipeline Flow

```
User Query → [Embed] → [Vector Search] → Top-K Docs → [LLM + Docs] → Answer
```

---

## 5.2 Basic RAG Pipeline (End-to-End)

```java
// RAG Pipeline: Complete end-to-end process - vectorize documents, store embeddings, retrieve on query
// This pattern forms the foundation of grounded AI systems that cite source documents
// GOTCHA: Embedding model used during indexing MUST match the one used during queries - mismatch = poor results
import dev.langchain4j.data.document.Document;  // Document wrapper with metadata
import dev.langchain4j.data.document.splitter.DocumentSplitters;  // Chunking strategies for large docs
import dev.langchain4j.data.segment.TextSegment;  // Represents individual chunks of text
import dev.langchain4j.model.embedding.EmbeddingModel;  // Interface for text-to-vector conversion
import dev.langchain4j.model.openai.*;  // OpenAI embedding and chat model implementations
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;  // Retrieves docs from vector store
import dev.langchain4j.service.*;  // AI service annotations (@SystemMessage, @UserMessage, etc)
import dev.langchain4j.store.embedding.EmbeddingStoreIngestor;  // Orchestrates document ingestion pipeline
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;  // In-memory vector storage

import java.util.List;

// --- INDEXING (done once) ---
// Create source documents to index - these become the knowledge base for RAG retrieval
// Having quality documents here is critical for good RAG performance
// BEST PRACTICE: Use diverse, authoritative sources to minimize hallucination and improve relevance
List<Document> documents = List.of(
    Document.from("Photosynthesis converts CO2 and water into glucose using sunlight."),
    Document.from("Mitochondria are the powerhouse of the cell, producing ATP."),
    Document.from("DNA replication occurs during the S phase of the cell cycle."),
    Document.from("The Krebs cycle occurs in the mitochondrial matrix.")
);

// Initialize embedding model: converts text into dense vector representations
// Vectors enable semantic similarity search (meanings can be compared mathematically)
// text-embedding-3-small: 1536-dimension vectors, good balance of speed/quality, low cost (~$0.02/1M tokens)
// CONSTRAINTS: Requires valid OPENAI_API_KEY in environment; rate-limited by OpenAI
var embeddingModel = OpenAiEmbeddingModel.builder()
    .apiKey(System.getenv("OPENAI_API_KEY"))  // Load API key securely from environment (never hardcode)
    .modelName("text-embedding-3-small")  // Model choice: small for cost, large for accuracy
    .build();

// Create in-memory vector store for storing embeddings (replace with Pinecone/Weaviate for production)
// InMemoryEmbeddingStore is fast but loses data on restart - fine for demos, not production
// GOTCHA: All embeddings stored in RAM; not suitable for >100MB of embeddings (use Pinecone/Weaviate instead)
var embeddingStore = new InMemoryEmbeddingStore<TextSegment>();

// Build ingestor pipeline: documents → split → embed → store
// This orchestrates the entire indexing workflow efficiently
// PARAMETERS: recursive splitter uses token count; overlap ensures context preservation between chunks
var ingestor = EmbeddingStoreIngestor.builder()
    .documentSplitter(DocumentSplitters.recursive(200, 50))  // Chunk size: 200 chars max, overlap: 50 chars for context
    .embeddingModel(embeddingModel)  // Model used to generate embeddings for each chunk
    .embeddingStore(embeddingStore)  // Vector store destination
    .build();

// Perform one-time ingestion: chunks are created, embedded, and stored in vectors
// After this, documents are indexed and searchable by similarity
// IMPORTANT: This makes OpenAI API calls; each chunk is embedded separately (batched by LangChain4j)
ingestor.ingest(documents);

// --- QUERYING (every request) ---
// Define AI service interface that automatically includes RAG via content retrieval
// This interface abstracts away prompt building and parameter passing - LangChain4j generates implementation
interface RagAssistant {
    // @SystemMessage: Instructs LLM to use only retrieved context (prevents hallucination)
    // This system message is prepended to EVERY message to enforce grounding constraint
    @SystemMessage("""
        Answer based ONLY on the context provided via RAG.
        If unsure, say "I don't know."
        """)
    String answer(@UserMessage String question);  // User query parameter - converted to embedding for retrieval
}

// Build content retriever: user query → embed → vector search → return top-K similar docs
// This handles semantic search - finding documents with similar meaning to the query
// PARAMETERS: maxResults controls trade-off between context window and retrieval accuracy
var contentRetriever = EmbeddingStoreContentRetriever.builder()
    .embeddingStore(embeddingStore)  // Vector store to search (must contain indexed docs)
    .embeddingModel(embeddingModel)  // Model to embed user query (MUST be same as indexing - critical!)
    .maxResults(2)  // Return top 2 most similar documents (increase for more context, decrease for focus)
    .build();

// Initialize chat model: generates final answers from LLM given augmented context
// This is the generation phase of Retrieval-Augmented Generation
// PARAMETERS: temperature=0.0 ensures consistent, deterministic output (no creativity); use 0.7 for variety
var chatModel = OpenAiChatModel.builder()
    .apiKey(System.getenv("OPENAI_API_KEY"))  // Requires valid OpenAI API key
    .modelName("gpt-4o")  // Most capable; use gpt-4-turbo for cost optimization, gpt-4o-mini for speed
    .temperature(0.0)  // Deterministic output (no randomness) for consistent answers
    .build();

// Build RAG AI service that automatically:
// 1. Embeds user query, retrieves similar docs, injects them into prompt context
// 2. Calls LLM with augmented prompt (query + retrieved documents)
// 3. Returns answer grounded in retrieved documents (factual, not hallucinated)
// GOTCHA: AiServices.builder generates implementation via reflection - works with interfaces only
RagAssistant assistant = AiServices.builder(RagAssistant.class)
    .chatLanguageModel(chatModel)  // LLM to generate final answer
    .contentRetriever(contentRetriever)  // Retriever for augmenting context
    .build();  // LangChain4j generates implementation automatically

// Execute query: returns answer constrained to provided documents only
// Query is embedded, top-2 similar docs retrieved, then passed to LLM
// BEST PRACTICE: Monitor if LLM outputs "I don't know" - indicates missing relevant documents
String answer = assistant.answer("What produces ATP in cells?");
// → "Mitochondria produce ATP and are known as the powerhouse of the cell."
```

---

## 5.3 Advanced RAG Patterns

### a) Hybrid Search (Dense + Sparse)

LangChain4j's `EmbeddingStoreContentRetriever` supports filtering. For hybrid search, combine results from a keyword index and vector store:

```java
// Hybrid RAG retriever: combines keyword (BM25) and vector (semantic) search
// Improves recall by using both sparse (keywords) and dense (semantics) retrieval
// RATIONALE: Some queries need exact keyword matches (e.g., "Q4 revenue 2024"), others need semantic understanding
// RETURN VALUE: ContentRetriever that can be used in place of single-mode retrievers
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.query.Query;

import java.util.*;
import java.util.stream.Stream;

// Combine keyword (BM25 via Elasticsearch) and vector retrieval using Reciprocal Rank Fusion
// ContentRetriever is a functional interface that takes Query and returns List<Content>
ContentRetriever hybridRetriever = query -> {
    // Retrieve from keyword index: 40% weight (good for exact terms)
    // BM25 excels at finding documents with exact keywords or phrase matches
    var keywordResults = elasticsearchRetriever.retrieve(query);  // Returns top results from BM25
    
    // Retrieve from vector store: 60% weight (good for semantic similarity)
    // Vector search finds conceptually similar documents even if keywords differ
    var vectorResults  = embeddingStoreRetriever.retrieve(query);  // Returns top results from embedding similarity

    // Reciprocal Rank Fusion (RRF): mathematically merge two ranked lists without re-ranking
    // This avoids need for LLM re-ranking or sophisticated fusion logic
    // Formula: score = weight / (position + k), where k=60 is standard offset
    // GOTCHA: Must use same k value for both retrievers, or weights will be misaligned
    Map<String, Double> scores = new LinkedHashMap<>();
    
    // Add keyword search scores: keyword-matched docs get 0.4 * (1/(rank+60))
    // 0.4 weight means BM25 contributes 40% of final score (secondary importance)
    for (int i = 0; i < keywordResults.size(); i++)
        scores.merge(keywordResults.get(i).textSegment().text(),
            0.4 / (i + 60.0), Double::sum);  // Offset 60 prevents rank=0 division issues; merge aggregates duplicate docs
    
    // Add vector search scores: semantically similar docs get 0.6 * (1/(rank+60))
    // 0.6 weight means vector search contributes 60% of final score (primary importance)
    // BEST PRACTICE: Adjust weights based on your domain (e.g., 0.5/0.5 for balanced, 0.7/0.3 for semantic dominance)
    for (int i = 0; i < vectorResults.size(); i++)
        scores.merge(vectorResults.get(i).textSegment().text(),
            0.6 / (i + 60.0), Double::sum);

    // Sort by combined score (descending) and return top 5 results to LLM
    // Stream pipeline: score → sort descending → limit to top-5 → convert back to Content objects
    return scores.entrySet().stream()
        .sorted(Map.Entry.<String, Double>comparingByValue().reversed())  // Highest score first
        .limit(5)  // Limit to 5 results for context window efficiency; increase if LLM context allows
        .map(e -> Content.from(TextSegment.from(e.getKey())))  // Convert scored text back to Content/TextSegment format
        .toList();
};
```

### b) Multi-Query RAG

```java
// Multi-Query RAG: generate multiple interpretations of user query to improve recall
// Reduces chance of missing relevant documents due to poor initial query formulation
// Problem solved: user query "energy in cells" might miss docs about "ATP synthesis" or "metabolism"
// TECHNIQUE: LLM generates N variations of query, each searches independently, results are deduplicated
import dev.langchain4j.rag.query.transformer.ExpandingQueryTransformer;

// Configure query transformer to generate N variations of the original question
// Each variation is a different phrasing that might retrieve different relevant documents
// PARAMETERS: n=3 generates 3 alternative queries; increase for higher recall (more API calls), decrease for speed
var queryTransformer = ExpandingQueryTransformer.builder()
    .chatLanguageModel(chatModel)  // LLM used to generate creative query variations (usually gpt-4o or gpt-3.5-turbo)
    .n(3)  // Generate 3 alternative phrasings of the original query
    .build();

// Example expansion: "How do cells make energy?" becomes:
// Query 1: "ATP production in cells"
// Query 2: "cellular respiration process"
// Query 3: "mitochondria energy generation"
// BEST PRACTICE: Each query is sent to retriever independently, then results are unified and deduplicated
// This increases recall (more docs retrieved) but increases latency (N times more retrievals)

// Build AI service with query expansion enabled
// This wraps retrieval in multiple queries to increase recall (more docs retrieved)
// GOTCHA: Query expansion adds LLM calls (cost), so monitor token usage
RagAssistant assistant = AiServices.builder(RagAssistant.class)
    .chatLanguageModel(chatModel)  // LLM for final answer generation
    .contentRetriever(contentRetriever)  // Base retriever (used by each expanded query)
    .retrievalAugmentor(DefaultRetrievalAugmentor.builder()
        .queryTransformer(queryTransformer)  // Applies query expansion before each retrieval
        .contentRetriever(contentRetriever)  // Uses same retriever for all expanded queries
        .build())  // Combines results from all parallel retrievals; deduplicates using document ID/content
    .build();
```

### c) Parent Document Strategy

```java
// Parent Document Strategy: embed small chunks for precise retrieval, return full context for better answers
// Solves problem: small chunks are good for retrieval but may lose context needed for LLM understanding
// Strategy: index small chunks (children), but retrieved results include large parent document
// GOTCHA: Requires careful tracking of chunk-to-parent mappings; lost mappings = semantic fragments
import dev.langchain4j.store.embedding.EmbeddingStoreIngestor;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import java.util.HashMap;
import java.util.Map;

// Create two splitters: one for embedding (small for precision), one for retrieval (large for context)
// Small chunks are precise but may lack surrounding context needed by LLM for good answers
// TRADEOFF: Small chunks = better retrieval precision, but return less context for LLM reasoning
var childSplitter = DocumentSplitters.recursive(400, 50);  // Child chunks: 400 chars max, 50 overlap

// Large chunks preserve document structure and provide rich context
// LLM works better with more context, even if semantically less precise
// PARAMETERS: Increase parent size (2000) if documents are long; decrease if LLM context window limited
var parentSplitter = DocumentSplitters.recursive(2000, 200);  // Parent chunks: 2000 chars max, 200 overlap

// Index documents using small chunks (children) to enable precise semantic retrieval
// During embeddings, small chunks capture atomic concepts for better vector search precision
// PROCESS: For each document, split into children, generate embeddings, store in vector DB with child ID
var childIngestor = EmbeddingStoreIngestor.builder()
    .documentSplitter(childSplitter)  // Split into small chunks for embedding precision
    .embeddingModel(embeddingModel)  // Generate embeddings from small chunks only
    .embeddingStore(embeddingStore)  // Store embeddings indexed by child chunk ID
    .build();

// At retrieval time, map child chunks back to their parent documents for context
// When user queries, small chunk embeddings are matched (precise), but full parent is returned (contextual)
// Store mapping: child chunk ID → full parent document text containing that child
// This hybrid approach gets best of both: precision in retrieval + context for LLM reasoning
// GOTCHA: Must maintain this mapping throughout document lifecycle; use UUID for stability
Map<String, String> childToParent = new HashMap<>();
// Populate during ingestion: for each small chunk, store reference to its full parent document
// Example: child "mitochondria produce ATP" maps to parent "Section 3: Cellular Energy [...full section...]"
// On retrieval: retrieve precise chunk, return full parent document section to LLM
// This gives LLM full context while ensuring most relevant chunk was selected for retrieval
```

### d) Corrective RAG (CRAG)
```
1. Retrieve documents
2. Grade each doc: "Is this relevant?" (LLM judge)
3. If relevant → use it
4. If NOT relevant → rewrite query → web search → use those instead
5. Generate answer from validated docs only
```

### e) Agentic RAG (Router)

```java
// Agentic RAG with query routing: classify queries and route to domain-specific retrievers
// Improves accuracy by using specialized knowledge bases for different query types
// ARCHITECTURE: Query Classifier (LLM) → Route to specialized retriever → Augment → Answer
// BENEFIT: Avoid mixing technical docs with HR docs; improves retrieval precision and relevance
import dev.langchain4j.rag.content.retriever.ContentRetriever;

// Define service interface for classifying query intent
// Uses @UserMessage template with placeholder injection to classify the query
interface QueryClassifier {
    // LLM classifies query into domain categories; @V injects the query parameter into template
    // TEMPLATE SYNTAX: {{query}} is replaced with method parameter value; returns one of three categories
    @UserMessage("Classify this query as TECHNICAL, FINANCIAL, or HR: {{query}}")
    String classify(@V("query") String query);  // Returns one of the three categories (lowercase or uppercase)
}

// Create instance of classifier service (LLM-backed)
// AiServices.create generates implementation using provided chatModel
var classifier = AiServices.create(QueryClassifier.class, chatModel);

// Map domain categories to specialized retrievers (each trained on relevant knowledge base)
// TECHNICAL retriever: documents about software, architecture, infrastructure
// FINANCIAL retriever: documents about budgets, costs, revenue, financial statements
// HR retriever: documents about hiring, policies, benefits, organizational structure
// Each retriever can have different embedding model, chunk size, or even vector DB for optimal fit
Map<String, ContentRetriever> retrievers = Map.of(
    "TECHNICAL", techRetriever,      // Tech-specific vector store (optimized for code, architecture docs)
    "FINANCIAL", financeRetriever,   // Finance-specific vector store (optimized for reports, numbers)
    "HR",        hrRetriever         // HR-specific vector store (optimized for policy, procedure docs)
);

// Build routing retriever: classifies query, then routes to appropriate domain retriever
// ContentRetriever functional interface: takes Query → returns List<Content>
ContentRetriever routingRetriever = query -> {
    // Classify query into domain using LLM (example: "What's our Q4 revenue?" → "FINANCIAL")
    // IMPORTANT: Query.text() extracts the actual text; classification is LLM call (costs tokens)
    String category = classifier.classify(query.text()).trim();  // trim() removes whitespace; handles case variations
    
    // Route to specialized retriever, fall back to tech retriever if category not found
    // getOrDefault prevents NullPointerException if LLM returns unexpected category
    return retrievers.getOrDefault(category, techRetriever)
        .retrieve(query);  // Returns top-K docs from appropriate domain knowledge base
};
```

---

## 5.4 Embedding Techniques

**What are embeddings?** Dense vector representations where similar meanings are close in vector space.

```java
// Embedding fundamentals: convert text to dense vectors where semantic similarity = vector proximity
// Embeddings enable semantic search: "king" and "queen" are close, "king" and "bicycle" are far
// MATHEMATICAL BASIS: vectors are real numbers in N-dimensional space; "close" = small Euclidean distance
import dev.langchain4j.model.openai.OpenAiEmbeddingModel;
import dev.langchain4j.data.embedding.Embedding;

// Initialize embedding model: converts any text into a 1536-dimensional vector
// Returns Embedding object wrapping float[] array (can be extracted via .vector())
var embeddingModel = OpenAiEmbeddingModel.builder()
    .apiKey(System.getenv("OPENAI_API_KEY"))  // Requires valid OpenAI API key
    .modelName("text-embedding-3-small")  // Latest, fastest: ~0.02/1M tokens, 1536 dims
    .build();

// Embed similar words: semantically close concepts produce similar vectors
// Each embed() call is an API request to OpenAI; batching recommended for multiple embeds
var king  = embeddingModel.embed("king").content();    // Returns Embedding with 1536-dim vector
var queen = embeddingModel.embed("queen").content();   // Same-sized vector representation
var bike  = embeddingModel.embed("bicycle").content(); // Another 1536-dim vector

// Compare vectors using cosine similarity: measures angle between vectors (0=orthogonal, 1=identical)
// INTERPRETATION: 0.85 = semantically very close, 0.5 = somewhat related, 0.15 = semantically distant
System.out.println(cosineSimilarity(king, queen)); // ~0.85 (similar semantically: both royalty/power)
System.out.println(cosineSimilarity(king, bike));   // ~0.15 (semantically unrelated: no conceptual overlap)

// Static helper: compute cosine similarity between two embeddings
// FORMULA: (a·b) / (||a|| * ||b||) where · is dot product, || || is L2 norm
// RESULT RANGE: [-1, 1] in theory; [-1, 1] practically for normalized embeddings
// PERFORMANCE: O(n) where n = embedding dimension (1536 for text-embedding-3-small)
static double cosineSimilarity(Embedding a, Embedding b) {
    float[] va = a.vector(), vb = b.vector();  // Extract float arrays from embeddings (immutable)
    double dot = 0, normA = 0, normB = 0;
    
    // Single pass: compute dot product and norms simultaneously for efficiency
    for (int i = 0; i < va.length; i++) {
        dot   += va[i] * vb[i];        // Accumulate dot product: sum of element-wise products
        normA += va[i] * va[i];        // Accumulate squared norm of vector a
        normB += vb[i] * vb[i];        // Accumulate squared norm of vector b
    }
    
    // Return normalized dot product (cosine of angle between vectors)
    // GOTCHA: If either norm is 0 (shouldn't happen with embeddings), result is NaN/infinity
    return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}
```

**Model Comparison:**
| Model | Dims | Speed | Quality | Cost |
|---|---|---|---|---|
| `text-embedding-3-small` | 1536 | Fast | Good | $0.02/1M tokens |
| `text-embedding-3-large` | 3072 | Slower | Best | $0.13/1M tokens |
| `all-MiniLM-L6-v2` (local) | 384 | Very fast | OK | Free |
| Cohere `embed-v3` | 1024 | Fast | Great | $0.10/1M tokens |

**Dimensionality Reduction (Matryoshka embeddings):**
```java
// Dimensionality reduction using Matryoshka embeddings: reduce vector size while maintaining quality
// Trade-off: smaller vectors (256 dims) use less storage/memory but may lose some semantic precision
// WHEN TO USE: High-volume RAG systems where storage/latency is bottleneck; sacrifice 1-2% accuracy for 8x savings
import dev.langchain4j.model.openai.OpenAiEmbeddingModel;

// Build embedding model with reduced dimensionality
// text-embedding-3-large normally produces 3072-dim vectors
// Matryoshka compression reduces to 256 dims (8x smaller) with minimal accuracy loss (~1-2%)
// GOTCHA: Matryoshka embeddings must be from a compatible model; not all models support this
var model = OpenAiEmbeddingModel.builder()
    .apiKey(System.getenv("OPENAI_API_KEY"))  // Requires valid OpenAI API key
    .modelName("text-embedding-3-large")  // Use large model for better quality before compression
    .dimensions(256)  // Reduce from default 3072 → 256 dimensions
    .build();  // Cost: same as full model, but storage reduced 8x

// Embed text: returns 256-dimensional vector instead of 3072
// PERFORMANCE: Same latency as full embedding, but vector operations are 8x faster
var embedding = model.embed("Hello world").content();

// Verify dimensionality: will be exactly 256
// VERIFICATION: Always verify dimensions in production to catch configuration errors early
// Note: Matryoshka embeddings are mathematically derived by truncating the full 3072-dim vector
// This works well in practice because OpenAI's models are trained to support this reduction
// BEST PRACTICE: Test ranking quality before deploying; 256 dims often sufficient for many RAG use cases
System.out.println(embedding.vector().length); // Output: 256
```

---

## 5.5 Chunking Strategies

```java
// Chunking strategies: different approaches to split documents into retrievable chunks
// Quality of chunks directly impacts RAG quality: poor chunks = poor retrieval = poor answers
// TRADEOFF: Too large = loses context precision, too small = fragments context, both hurt retrieval accuracy
import dev.langchain4j.data.document.splitter.*;

// Strategy 1: Fixed-size chunking (simplest, least effective)
// Splits every N characters regardless of semantic boundaries
// WHEN TO USE: Simple text (logs, raw data); never use for structured documents (code, reports)
// Problem: may split mid-sentence, loses context; only use for very simple documents
var fixedSplitter = DocumentSplitters.recursive(500, 50);  // 500 char chunks, 50 char overlap

// Strategy 2: Recursive intelligent splitting (RECOMMENDED FOR MOST CASES)
// Respects document structure: tries to split on paragraph → sentence → word boundaries
// Token-aware: uses OpenAI tokenizer to ensure chunks don't exceed token limits
// ALGORITHM: Tries to split on \n\n first (paragraphs), then \n (lines), then sentences, then words
// Benefits: preserves semantic units, maintains context, respects LLM token limits
// GOTCHA: Slower than fixed-size due to recursive processing, but quality improvement worth it
var recursiveSplitter = DocumentSplitters.recursive(
    1000, 200,  // 1000 token chunks, 200 token overlap (not 1000 chars!)
    new OpenAiTokenizer("gpt-4o")  // Uses gpt-4o tokenizer for accuracy; different models have different token counts
);  // Intelligently chooses split points: prefers \n\n, then \n, then sentences, then words

// Strategy 3: Structural splitting by document units (for specific formats)
// Split on paragraph boundaries: each chunk = whole paragraphs up to max size
// WHEN TO USE: Documents with clear paragraph structure (essays, reports, articles)
var paragraphSplitter = new DocumentByParagraphSplitter(1000, 100);  // Max 1000 chars per paragraph unit

// Split on sentence boundaries: each chunk = complete sentences up to max size
// Best for conversational or fine-grained documents; ensures no mid-sentence splits
// WHEN TO USE: Dialog transcripts, Q&A documents, fine-grained reference materials
var sentenceSplitter  = new DocumentBySentenceSplitter(500, 50);  // Max 500 chars per sentence unit

// Strategy 4: Agentic chunking (most expensive but highest quality)
// Let LLM decide chunk boundaries based on semantic content
// APPROACH: prompt LLM with document, ask it to identify logical sections, split there
// WHEN TO USE: High-value documents where retrieval quality is critical; budget allows LLM calls
// Pros: captures semantic structure perfectly; Cons: slow (one LLM call per doc), expensive (~$0.001-0.01/doc)
// Implement as custom DocumentSplitter that calls LLM to identify boundaries
// GOTCHA: Ensure LLM has sufficient context window to read entire document before splitting
```

---

### RAG vs Fine-tuning vs Prompt Engineering (2026 interview decision framework)

**Tutor's framing:** Interviewers love this question because it shows you understand trade-offs across the stack. Memorize the table, then narrate one real scenario from your work.

| Technique | When it wins | Cost / Latency | Freshness | When it loses |
|-----------|--------------|----------------|-----------|---------------|
| **Prompt engineering** | Simple tasks, clear instructions, few examples | Lowest | Instant | Ambiguous domain knowledge, long context needed |
| **RAG** | Company knowledge, changing facts, citations required | Medium | Real-time (if index fresh) | Style/behavior change, very specific domain (needs 1000s of examples) |
| **Fine-tuning (LoRA)** | Consistent style, domain vocabulary, output format | High (GPU) | Static until retrained | Rapidly changing knowledge, one-off tasks |

**Rule of thumb (say this in interviews):**
1. Start with **prompt + RAG** (cheapest, most flexible).
2. Add **few-shot examples** or **CoT** if accuracy is still low.
3. Only **fine-tune** when you have 500–5000 high-quality labeled examples **and** the task is repetitive (support tone, legal clause extraction, code style).
4. Never fine-tune to "teach facts" — that's what RAG is for.

**Portfolio tip:** Show a golden-set eval where RAG alone beat a fine-tuned baseline, or where LoRA + RAG hybrid won on both quality and cost.

---

## Interview Questions & Answers

**Tutor's framing:** RAG is the most common enterprise AI interview topic in 2026. Expect questions on chunking trade-offs, hybrid search, production failure modes, and RAG vs fine-tuning.

**Q: What is RAG and why is it preferred over fine-tuning for adding company knowledge?**
> RAG retrieves relevant documents at query time and injects them into the prompt. Fine-tuning bakes knowledge into model weights. RAG is preferred because: (1) knowledge can be updated without retraining, (2) you can trace exactly what sources the answer came from (citations), (3) significantly cheaper — no GPU training needed, (4) works with any LLM. Fine-tuning is better for changing the model's behavior/style, not for adding factual knowledge.

**Q: Walk me through how you would build a RAG system for a 10,000-page PDF library.**
> (1) **Chunking**: split each PDF by page/section with RecursiveCharacterTextSplitter (1000 tokens, 200 overlap). Add metadata: filename, page number, section. (2) **Embedding**: use text-embedding-3-small for cost, batch 100 chunks per API call. (3) **Storage**: use pgvector (already have Postgres) or Qdrant for hybrid search. (4) **Retrieval**: hybrid retriever (BM25 + dense), retrieve k=10, then cross-encoder rerank to top-3. (5) **Prompting**: instruct LLM to cite sources. (6) **Evaluation**: RAGAS metrics for faithfulness and relevancy. (7) **Monitoring**: log queries, retrieved docs, and user feedback for continuous improvement.

**Q: What is the difference between dense and sparse retrieval? When would you use hybrid?**
> Dense (semantic) uses embeddings to find meaning-similar documents — good for "how do I fix a bug?" matching "debugging techniques". Sparse (BM25) uses keyword frequency — good for exact matches, SKU numbers, names. Hybrid combines both: use when queries mix natural language with exact terms (e.g., "invoice #INV-2024 refund request").

**Q: How do you prevent hallucination in RAG?**
> (1) Strict grounding prompt: "Answer ONLY from the provided context. If uncertain, say 'I don't know'." (2) Corrective RAG: grade retrieved docs before generating — if none are relevant, don't answer. (3) Citations: require the model to cite specific sources, making hallucinations detectable. (4) RAGAS evaluation: measure faithfulness score — high faithfulness means claims are supported by context. (5) Temperature = 0: deterministic output is less likely to invent facts.

**Q: What production issues have you seen with RAG and how did you fix them?**
> Common issues: irrelevant retrieval (fix chunking, hybrid search, reranking), stale indexes (incremental upsert on doc change, version metadata), latency (cache query embeddings, smaller context, batch indexing offline), and hallucination (grounding prompt, CRAG, citations, logging retrieved chunk IDs). Always maintain a golden eval set and monitor precision@k plus user feedback on low-confidence answers.

<!-- interview-addendum-2026 -->
### 2026 interview addendum

**Q: Design RAG for 10M documents — what breaks first?**
> Naive flat vector index (recall/latency), duplicate chunks across versions, stale metadata, and unbounded context. Fixes: hierarchical retrieval, hybrid search, reranking, index sharding, incremental ingest with content hashes, and confidence-gated generation.

**Q: What is HyDE and when does it help?**
> Hypothetical Document Embeddings: LLM generates a fake answer, embed that for retrieval. Helps short/vague queries match document wording — adds latency and cost; A/B on your golden set before enabling.

---

### RAG vs Fine-tuning vs Prompt Engineering (2026 interview decision framework)

**Tutor's framing:** Interviewers love this question because it shows you understand trade-offs across the stack. Memorize the table, then narrate one real scenario from your work.

| Technique | When it wins | Cost / Latency | Freshness | When it loses |
|-----------|--------------|----------------|-----------|---------------|
| **Prompt engineering** | Simple tasks, clear instructions, few examples | Lowest | Instant | Ambiguous domain knowledge, long context needed |
| **RAG** | Company knowledge, changing facts, citations required | Medium | Real-time (if index fresh) | Style/behavior change, very specific domain (needs 1000s of examples) |
| **Fine-tuning (LoRA)** | Consistent style, domain vocabulary, output format | High (GPU) | Static until retrained | Rapidly changing knowledge, one-off tasks |

**Rule of thumb (say this in interviews):**
1. Start with **prompt + RAG** (cheapest, most flexible).
2. Add **few-shot examples** or **CoT** if accuracy is still low.
3. Only **fine-tune** when you have 500–5000 high-quality labeled examples **and** the task is repetitive (support tone, legal clause extraction, code style).
4. Never fine-tune to "teach facts" — that's what RAG is for.

**Portfolio tip:** Show a golden-set eval where RAG alone beat a fine-tuned baseline, or where LoRA + RAG hybrid won on both quality and cost.

---

<!-- gap-section-2026 -->

## 5.10 Advanced retrieval topics (2026 supplement)

**Tutor's framing:** Production RAG teams layer these on top of the basics in §5.2–5.9.

### Contextual retrieval (Anthropic-style)

Embed chunks **with surrounding document context** prepended — reduces "lost context" when chunks are small.

```java
def contextualize_chunk(doc_title: str, section: str, chunk: str, llm) -> str:
    # Prepend generated context before embedding
    context = llm.invoke(f"Document: {doc_title}
Section: {section}
Chunk: {chunk}
"
                         "Write 1-2 sentences situating this chunk in the document.")
    return f"{context.content}

{chunk}"

```

### GraphRAG (when to use)

Use when answers require **relationships across many documents** (org charts, supply chains, legal citations). Pipeline: extract entities → build knowledge graph → community summaries → retrieve subgraph + text chunks. Tools: Microsoft GraphRAG, Neo4j + LLM extraction. Overkill for simple FAQ RAG.

### Embedding index versioning

Never mix embedding models in one index. On model change: (1) version index name (`docs_v2_3small`), (2) dual-write during migration, (3) A/B retrieval quality, (4) cutover and delete old index.

**Next:** [Chapter 6 — ML & Deep Learning: PyTorch & GenAI Fine-Tuning →](06_ml_deep_learning.md)

---

### RAG vs Fine-tuning vs Prompt Engineering (2026 interview decision framework)

**Tutor's framing:** Interviewers love this question because it shows you understand trade-offs across the stack. Memorize the table, then narrate one real scenario from your work.

| Technique | When it wins | Cost / Latency | Freshness | When it loses |
|-----------|--------------|----------------|-----------|---------------|
| **Prompt engineering** | Simple tasks, clear instructions, few examples | Lowest | Instant | Ambiguous domain knowledge, long context needed |
| **RAG** | Company knowledge, changing facts, citations required | Medium | Real-time (if index fresh) | Style/behavior change, very specific domain (needs 1000s of examples) |
| **Fine-tuning (LoRA)** | Consistent style, domain vocabulary, output format | High (GPU) | Static until retrained | Rapidly changing knowledge, one-off tasks |

**Rule of thumb (say this in interviews):**
1. Start with **prompt + RAG** (cheapest, most flexible).
2. Add **few-shot examples** or **CoT** if accuracy is still low.
3. Only **fine-tune** when you have 500–5000 high-quality labeled examples **and** the task is repetitive (support tone, legal clause extraction, code style).
4. Never fine-tune to "teach facts" — that's what RAG is for.

**Portfolio tip:** Show a golden-set eval where RAG alone beat a fine-tuned baseline, or where LoRA + RAG hybrid won on both quality and cost.

---

<!-- gap-section-2026 -->

## 5.10 Advanced retrieval topics (2026 supplement)

**Tutor's framing:** Production RAG teams layer these on top of the basics in §5.2–5.9.

### Contextual retrieval (Anthropic-style)

Embed chunks **with surrounding document context** prepended — reduces "lost context" when chunks are small.

```java
def contextualize_chunk(doc_title: str, section: str, chunk: str, llm) -> str:
    # Prepend generated context before embedding
    context = llm.invoke(f"Document: {doc_title}\nSection: {section}\nChunk: {chunk}\n"
                         "Write 1-2 sentences situating this chunk in the document.")
    return f"{context.content}\n\n{chunk}"

```

### GraphRAG (when to use)

Use when answers require **relationships across many documents** (org charts, supply chains, legal citations). Pipeline: extract entities → build knowledge graph → community summaries → retrieve subgraph + text chunks. Tools: Microsoft GraphRAG, Neo4j + LLM extraction. Overkill for simple FAQ RAG.

### Embedding index versioning

Never mix embedding models in one index. On model change: (1) version index name (`docs_v2_3small`), (2) dual-write during migration, (3) A/B retrieval quality, (4) cutover and delete old index.

**Next:** [Chapter 6 — ML & Deep Learning: PyTorch & GenAI Fine-Tuning →](06_ml_deep_learning.md)

---


<!-- gap-section-2026 -->

## 5.10 Advanced retrieval topics (2026 supplement)

**Tutor's framing:** Production RAG teams layer these on top of the basics in §5.2–5.9.

### Contextual retrieval (Anthropic-style)

Embed chunks **with surrounding document context** prepended — reduces "lost context" when chunks are small.

```java
def contextualize_chunk(doc_title: str, section: str, chunk: str, llm) -> str:
    # Prepend generated context before embedding
    context = llm.invoke(f"Document: {doc_title}\nSection: {section}\nChunk: {chunk}\n"
                         "Write 1-2 sentences situating this chunk in the document.")
    return f"{context.content}\n\n{chunk}"

```

### GraphRAG (when to use)

Use when answers require **relationships across many documents** (org charts, supply chains, legal citations). Pipeline: extract entities → build knowledge graph → community summaries → retrieve subgraph + text chunks. Tools: Microsoft GraphRAG, Neo4j + LLM extraction. Overkill for simple FAQ RAG.

### Embedding index versioning

Never mix embedding models in one index. On model change: (1) version index name (`docs_v2_3small`), (2) dual-write during migration, (3) A/B retrieval quality, (4) cutover and delete old index.

---


**Next:** [Chapter 6 — ML & Deep Learning →](06_ml_deep_learning.md)
