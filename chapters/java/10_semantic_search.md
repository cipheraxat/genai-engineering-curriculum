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

**Next:** [Chapter 11 — Structured & Unstructured Data Processing →](11_data_processing.md)
