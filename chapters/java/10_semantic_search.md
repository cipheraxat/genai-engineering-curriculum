# Chapter 10: Semantic Search & Document Retrieval Systems

> **Semantic search** finds results by meaning, not just keywords. Combined with re-ranking and chunking, it powers enterprise knowledge bases.

---

## 10.1 Semantic vs. Keyword Search

| Feature | Keyword (BM25) | Semantic (Embeddings) |
|---|---|---|
| "car repair" matches "automobile fix" | ✗ | ✓ |
| Exact phrase matching | ✓ | Weak |
| Speed | Very fast | Fast (with ANN) |
| Setup | Simple | Needs embeddings |
| Best for | Known terminology | Natural language queries |

---

## 10.2 Full Document Retrieval System

```java
// Semantic Search: Find similar documents using embeddings
// Full Document Retrieval System: load files → chunk → embed → store → search → rerank
// PURPOSE: Enable semantic search over document collections (PDFs, DOCX, TXT, HTML)
// PIPELINE: File ingestion → chunking → embedding → storage → semantic search → reranking
import dev.langchain4j.data.document.Document;  // Document with text + metadata
import dev.langchain4j.data.document.DocumentParser;  // Parses files into text
import dev.langchain4j.data.document.loader.FileSystemDocumentLoader;  // Loads files from disk
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;  // Apache Tika (PDF, DOCX, etc.)
import dev.langchain4j.data.document.splitter.DocumentSplitters;  // Chunks documents
import dev.langchain4j.data.segment.TextSegment;  // Text chunk with metadata
import dev.langchain4j.model.embedding.EmbeddingModel;  // Text → vector
import dev.langchain4j.model.scoring.ScoringModel;  // Re-ranking via cross-encoder
import dev.langchain4j.store.embedding.EmbeddingStore;  // Vector database
import dev.langchain4j.store.embedding.EmbeddingStoreIngestor;  // Batch indexing

import java.nio.file.Path;  // File path
import java.security.MessageDigest;  // MD5 hashing
import java.util.*;  // List, Map, ArrayList

public class DocumentRetriever {

    private final EmbeddingStore<TextSegment> store;  // Vector database
    private final EmbeddingModel embeddingModel;  // Embedding model
    private final ScoringModel scoringModel;  // Cross-encoder for re-ranking
    private final DocumentParser parser = new ApacheTikaDocumentParser(); // PDF, DOCX, TXT parser

    // Constructor: initialize semantic search system
    // @param store: EmbeddingStore (Pinecone, Qdrant, pgvector, etc.)
    // @param embeddingModel: model for embedding text (text-embedding-3-small, etc.)
    // @param scoringModel: cross-encoder for re-ranking (more accurate than embeddings)
   public DocumentRetriever(EmbeddingStore<TextSegment> store,
                             EmbeddingModel embeddingModel,
                             ScoringModel scoringModel) {
        this.store = store;
        this.embeddingModel = embeddingModel;
        this.scoringModel = scoringModel;
    }

    // Ingest document: load file → chunk → embed → store (full pipeline)
    // WORKFLOW: Tika parses file (handle PDF/DOCX/TXT) → split into chunks → embed each → index
    // @param filePath: path to file (PDF, DOCX, TXT, etc.)
    // @return: approx character count (estimates chunk count for monitoring)
    public int ingest(Path filePath) {
        // Step 1: Load file using Apache Tika (handles multiple file formats)
        // FileSystemDocumentLoader + ApacheTikaDocumentParser = universal file parser
        Document doc = FileSystemDocumentLoader.loadDocument(filePath, parser);
        
        // Step 2: Add metadata (source file, deduplication hash)
        doc.metadata().put("source", filePath.toString());  // Track document source
        doc.metadata().put("hash", md5(doc.text()));  // MD5 hash for deduplication detection

        // Step 3: Create ingestor (orchestrates chunking, embedding, storage)
        // DocumentSplitters.recursive(1000, 200): 1000 char chunks, 200 char overlap
        // REASONING: Larger chunks = more context; overlap = semantic continuity
        var ingestor = EmbeddingStoreIngestor.builder()
            .documentSplitter(DocumentSplitters.recursive(1000, 200))  // Recursive chunking strategy
            .embeddingModel(embeddingModel)  // Embed each chunk
            .embeddingStore(store)  // Store in vector DB
            .build();

        // Step 4: Ingest (chunking + embedding + storage happens internally)
        ingestor.ingest(doc);
        
        // Return approximate chunk count (character count / avg chunk size)
        return doc.text().length();
    }

    // Search: embed query → find similar documents in vector store
    // TECHNIQUE: Vector similarity search (fast approximate nearest neighbor)
    // @param query: user's search query/question
    // @param k: number of results to return (top-K)
    // @return: most similar text segments
    public List<TextSegment> search(String query, int k) {
        // Step 1: Embed query using same model as indexing (critical for consistency)
        var queryEmbedding = embeddingModel.embed(query).content();
        
        // Step 2: Search store for top-K similar embeddings
        // findRelevant() returns matches sorted by similarity (highest first)
        // Returns EmbeddingMatch objects (include embedded text + similarity score)
        return store.findRelevant(queryEmbedding, k).stream()
            .map(match -> match.embedded())  // Extract TextSegment from match
            .toList();  // Convert to list
    }

    // Re-rank: use cross-encoder to improve ranking precision
    // METHODOLOGY: Cross-encoder scores pairs (query, doc) directly (vs embedding similarity)
    // BENEFIT: More accurate ranking than embedding similarity (at cost of latency
    // TYPICAL USE: Search returns 20 candidates → rerank keeps top 3 for LLM
    // @param query: user's search query
    // @param docs: candidate documents from search (typically 10-50 results)
    // @param topN: number of final results after reranking
    // @return: top-N documents, reranked by cross-encoder score
    public List<TextSegment> rerank(String query, List<TextSegment> docs, int topN) {
        // Step 1: Score all documents against query using cross-encoder
        // scoringModel.scoreAll() compares each doc to query directly (no embeddings)
        // Returns scores list (parallel to docs list)
        var scores = scoringModel.scoreAll(docs, query).content();
        
        // Step 2: Pair each document with its score
        var paired = new ArrayList<Map.Entry<TextSegment, Double>>();
        for (int i = 0; i < docs.size(); i++) {
            // Create (document, score) pair for sorting
            paired.add(Map.entry(docs.get(i), scores.get(i)));
        }
        
        // Step 3: Sort by score (highest first), keep top-N
        return paired.stream()
            .sorted(Map.Entry.<TextSegment, Double>comparingByValue().reversed())  // Descending score
            .limit(topN)  // Keep top-N
            .map(Map.Entry::getKey)  // Extract document
            .toList();  // Convert to list
    }

    // Helper: MD5 hash (deduplication detection)
    // @param input: text to hash
    // @return: hex-encoded MD5 hash
    private static String md5(String input) {
        try {
            var digest = MessageDigest.getInstance("MD5");  // MD5 hash function
            return HexFormat.of().formatHex(digest.digest(input.getBytes()));  // Byte array to hex string
        } catch (Exception e) { throw new RuntimeException(e); }
    }
}
```

---

## 10.3 Retrieval Pipeline: Retrieve → Rerank → Generate

```
Query → [Embed] → [ANN Search: Top 20] → [Cross-Encoder Rerank: Top 3] → [LLM + Context] → Answer
```

**Why rerank?** ANN search is fast but approximate. A cross-encoder (ScoringModel) compares each doc to the query directly (slower but much more precise). Use both: fast retrieval, then precise reranking.

```java
// Semantic Search: Find similar documents using embeddings
// Full RAG pipeline: Retrieve → Rerank → Generate
// FLOW: Query embedded → ANN search (fast, approximate) → Cross-encoder rerank (slow, precise) → LLM gen
// WHY TWO STAGES: ANN is fast but approximate; rerank improves precision for LLM context
import java.util.stream.Collectors;  // Stream collectors

// Step 1: Initialize retriever with store, embedding model, and scoring model
var retriever = new DocumentRetriever(store, embeddingModel, scoringModel);

// Step 2: Retrieve: Fast semantic search (approximate nearest neighbor)
// Returns top 20 candidates using embedding similarity (sub-millisecond)
// ANN trade-off: fast but ~5% miss rate (might skip some relevant docs)
List<TextSegment> candidates = retriever.search("What produces ATP?", 20);  // Top 20 candidates

// Step 3: Re-rank: Precise cross-encoder ranking
// Cross-encoder scores each of 20 candidates directly against query (more accurate than embeddings)
// Selects top 3 most relevant (slower than ANN but very precise)
// LATENCY: ~100-200ms for 20 candidates (vs ~1ms for ANN search)
// BENEFIT: Top-3 results highly relevant; LLM gets best context
List<TextSegment> topDocs = retriever.rerank("What produces ATP?", candidates, 3);  // Final top 3

// Step 4: Format context: concatenate top documents with separator
// Combines 3 best documents into single context string for LLM
// Format: "doc1\n\n---\n\ndoc2\n\n---\n\ndoc3"
String context = topDocs.stream()
    .map(TextSegment::text)  // Extract text from each segment
    .collect(Collectors.joining("\n\n"));  // Join with double newline separator

// Step 5: Generate answer: LLM uses retrieved context
// assistant.answer() = RAG system that injects context into prompt automatically
// LLM sees: "Context: [formatted documents]\n\nQuestion: What produces ATP?"
String answer = assistant.answer("What produces ATP?");
// Context is automatically injected by ContentRetriever if using AiServices
```

---

## Interview Questions & Answers

**Tutor's framing:** Connect these answers to 2026 production reality — compound AI systems, eval gates, and observability — not just textbook definitions.

**Q: What is the difference between a bi-encoder and a cross-encoder? When do you use each?**
> A **bi-encoder** (like text-embedding-3) encodes query and document independently into vectors, then measures similarity. Fast — you can pre-compute document embeddings and search in milliseconds, but less accurate. A **cross-encoder** takes both query and document as input together and outputs a relevance score — much more accurate but ~100× slower because you can't pre-compute. **Use bi-encoder for first-pass retrieval (speed), cross-encoder for reranking top results (accuracy).**

**Q: What is NDCG and why use it over simple precision/recall for evaluating retrieval?**
> NDCG (Normalized Discounted Cumulative Gain) is a ranking metric that rewards finding relevant documents in the TOP positions. Precision@5 doesn't distinguish between: [relevant, irrelevant, relevant, irrelevant, relevant] and [irrelevant, irrelevant, relevant, relevant, relevant]. NDCG gives the first ranking a higher score because the relevant docs appear earlier. This matters because in RAG, you typically only use the top 3 results — if relevant docs are ranked 4th and 5th, they don't help you.

**Q: How do you handle documents in multiple languages in a semantic search system?**
> Options: (1) **Multilingual embeddings**: use models like `multilingual-e5-large` or Cohere's multilingual embedding model that map different languages to the same semantic space — "cat" and "chat" (French) are close in the vector space. (2) **Translation pipeline**: translate all documents to English at index time, then search in English. Simpler but loses nuance. (3) **Language-specific indexes**: separate indexes per language; route queries to the right index after language detection. Best when queries are clearly in one language.

**Q: Walk me through what happens when a user submits a query to your retrieval system.**
> (1) Query preprocessing: clean input, detect language, extract key terms. (2) Parallel retrieval: simultaneously run BM25 (keyword) and ANN (semantic) search on the vector DB. (3) Score fusion: combine keyword and semantic scores (e.g., 40% BM25 + 60% cosine). (4) Candidate pool: typically top 15-20 docs after fusion. (5) Cross-encoder reranking: run cross-encoder on all candidates, get more accurate relevance scores. (6) Threshold + trim: drop docs below minimum relevance, keep top 3-5. (7) Contextual compression: optionally use LLM to extract only relevant sentences from each chunk. (8) Return to generator.

<!-- interview-addendum-2026 -->
### 2026 interview addendum

**Interview must-say:** "Bi-encoder for recall, cross-encoder for precision" — vector search gets top-20 candidates cheaply; reranker sorts top-5 accurately before the LLM sees context.

**Q: Why reciprocal rank fusion (RRF) for hybrid search?**
> BM25 and dense scores aren't on the same scale — RRF merges ranked lists without normalizing raw scores. Robust default when you don't have labeled data to tune fusion weights.

---


**Next:** [Chapter 11 — Structured & Unstructured Data Processing →](11_data_processing.md)
