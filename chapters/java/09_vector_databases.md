# Chapter 9: Vector Databases & Efficient Retrieval

> **Vector databases** store high-dimensional embeddings and enable fast similarity search. They're the backbone of every RAG system.

---

## 9.1 How Vector Search Works

Traditional DB: `WHERE name = 'Alice'` (exact match)
Vector DB: `Find 5 most similar vectors to [0.1, 0.2, ...]` (approximate nearest neighbor)

---

## 9.2 Database Comparison

| Database | Type | Hosted? | Best For |
|---|---|---|---|
| **Pinecone** | Managed | Yes | Production, zero-ops |
| **Weaviate** | Hybrid | Both | Hybrid search (vector + keyword) |
| **ChromaDB** | Embedded | No | Prototyping, local dev |
| **Qdrant** | Self-hosted | Both | High performance, filtering |
| **pgvector** | Postgres ext | Both | Already using PostgreSQL |
| **FAISS** | Library | No | Research, benchmarking |
| **Milvus** | Distributed | Both | Massive scale (billions) |

---

## 9.3 Working Examples

### LangChain4j InMemoryEmbeddingStore (Simplest — Great for Dev)

```java
// Vector Database: Store and query embeddings for semantic search
// InMemoryEmbeddingStore: Simplest implementation; all data in RAM; good for prototyping/development
// USE CASE: Development, testing, demos with small datasets (<1M embeddings); not for production at scale
// GOTCHA: Data lost on restart; no persistence; single-threaded (not concurrent-safe); linear search O(n)
import dev.langchain4j.data.embedding.Embedding;  // Represents a vector (list of floats)
import dev.langchain4j.data.segment.TextSegment;  // Text + metadata wrapper
import dev.langchain4j.model.openai.OpenAiEmbeddingModel;  // Generates embeddings using OpenAI API
import dev.langchain4j.store.embedding.EmbeddingMatch;  // Query result: embedding + text + similarity score
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;  // In-memory vector store

// Initialize embedding model: converts text strings to numerical vectors (embeddings)
// OpenAiEmbeddingModel: calls OpenAI's embedding API (text-embedding-3-small)
// API KEY: requires OPENAI_API_KEY environment variable (get from platform.openai.com)
// MODEL CHOICE: text-embedding-3-small (1536 dims, fast, cheap) vs text-embedding-3-large (3072 dims, better quality)
var embeddingModel = OpenAiEmbeddingModel.builder()
    .apiKey(System.getenv("OPENAI_API_KEY"))  // Requires valid OpenAI API key; fails if null/invalid
    .modelName("text-embedding-3-small")  // Small model (~0.02/1M tokens); fast, suitable for prototyping
    .build();  // Creates immutable model; reuse across many embed() calls

// Create in-memory vector store: stores embeddings and associated text segments
// All data in RAM; loses on JVM restart; no persistence to disk/database
// Thread safety: NOT thread-safe; synchronize externally if multi-threaded access needed
var store = new InMemoryEmbeddingStore<TextSegment>();

// Create text segments to index (documents or document chunks)
// TextSegment: immutable wrapper of text + optional metadata
// Chunks should be reasonably sized (100-500 words); larger chunks provide more context, less precise retrieval
var seg1 = TextSegment.from("AI is transforming healthcare");  // Single segment; embeds to 1536-dim vector
var seg2 = TextSegment.from("Quantum computing basics");  // Second segment for testing

// Index documents: embed text and store in vector store (UPSERT = insert or update)
// embeddingModel.embed() makes API call to OpenAI; converts text string to Embedding vector
// PERFORMANCE: API calls are slow (~100ms each, rate-limited); batch embedding if possible for speed
// PRODUCTION: Deduplication needed before indexing; store deduplicates by content hash to avoid duplicates
store.add(embeddingModel.embed(seg1).content(), seg1);  // Store embedding + text for "AI in healthcare"
store.add(embeddingModel.embed(seg2).content(), seg2);  // Store embedding + text for "Quantum computing"

// Search phase: find most semantically similar documents to query
// Query string "medical AI" is embedded, then compared to all stored embeddings
// Similarity metric: usually cosine similarity (0=not similar, 1=identical)
// CRITICAL: Must use SAME embedding model for query and indexing; model mismatch = wrong results
Embedding queryEmbedding = embeddingModel.embed("medical AI").content();  // Embed query string
List<EmbeddingMatch<TextSegment>> results = store.findRelevant(queryEmbedding, 1);  // Top 1 result (k=1)
System.out.println(results.getFirst().embedded().text());
// Output: "AI is transforming healthcare"
// REASONING: Query "medical AI" is semantically closer to "AI in healthcare" than "Quantum computing"
// Cosine similarity drives the ranking
```

### Pinecone (Production)

```java
// Vector Database: Store and query embeddings for semantic search
// Using Pinecone Java client - production-grade managed vector database
// Pinecone: Serverless, fully managed; handles scaling, backups, replicas automatically
// ADVANTAGE: No ops burden; scales to billions of vectors; built-in filtering and hybrid search
import io.pinecone.PineconeClient;  // Client for API requests
import io.pinecone.PineconeClientConfig;  // Configuration for authentication and endpoints

// Configure Pinecone client: authentication and endpoint selection
// apiKey: from Pinecone console (Settings > API Keys); required for authentication
// environment: AWS region (e.g., "us-east-1"); check your Pinecone project settings
// SECURITY: Store API key in environment variable, not hardcoded; treat as secret
var config = new PineconeClientConfig()
    .withApiKey(System.getenv("PINECONE_API_KEY"))  // Requires valid Pinecone API key
    .withEnvironment("us-east-1");  // Deployment region; must match Pinecone console
var client = new PineconeClient(config);  // Initialize client; reuse across requests
var index = client.getIndexConnection("my-index");  // Connect to specific index (must exist in Pinecone)

// Upsert (insert or update) vectors: add embeddings with metadata to index
// Each vector needs: unique ID, embedding values (float array), optional metadata (JSON)
// GOTCHA: Each vector has id (unique identifier), values (embedding), metadata (for filtering)
// IMPORTANT: Dimension of values must match index dimension (usually 1536 for text-embedding-3-small)
index.upsert(List.of(
    Vector.newBuilder()
        .setId("doc1")  // Unique identifier for this document (string, URL, UUID, etc.)
        .addAllValues(List.of(0.1f, 0.2f))  // Embedding values (full vector: 1536 floats for text-embedding-3-small)
        // In production, replace with actual embeddings from OpenAI API, not hardcoded 0.1, 0.2
        .setMetadata(Struct.newBuilder()
            .putFields("source", Value.newBuilder().setStringValue("paper1").build()))  // Metadata: document source
        // Metadata enables filtering: only search within specific documents (e.g., source="paper1")
        .build()
));

// Query with metadata filter: find similar vectors AND filter by metadata criteria
// PARAMETERS: vector (query embedding), topK (number of results), filter (metadata constraint)
// FILTERING: Metadata filters reduce search space; search only across relevant documents
// BENEFIT: Faster search; fewer irrelevant results; e.g., search only in Q1 reports
var queryResponse = index.query(QueryRequest.newBuilder()
    .addAllVector(List.of(0.1f, 0.2f))  // Query vector (1536 dims for text-embedding-3-small)
    // This should be actual embedding from your query string, not hardcoded 0.1, 0.2
    .setTopK(5)  // Return top 5 most similar vectors (sorted by cosine similarity, highest first)
    .setFilter(Struct.newBuilder()
        .putFields("source", Value.newBuilder()
            .setStructValue(Struct.newBuilder()
                .putFields("$eq", Value.newBuilder().setStringValue("paper1").build()))  // Filter: source == "paper1"
            .build()))
    .build());
// GOTCHA: Filter syntax is Pinecone-specific JSON; "$eq"=equals, "$ne"=not equals, "$gt"=greater than
// EXAMPLE FILTERS: {"source": {"$eq": "paper1"}}, {"year": {"$gte": 2020}}, {"category": {"$in": ["tech", "ai"]}}
```

### pgvector (PostgreSQL Extension)

```sql
CREATE EXTENSION vector;

CREATE TABLE documents (
    id SERIAL PRIMARY KEY,
    content TEXT,
    embedding vector(1536)
);

INSERT INTO documents (content, embedding) VALUES ('AI is great', '[0.1, 0.2, ...]');

-- Cosine similarity search
SELECT content, 1 - (embedding <=> '[0.1, 0.2, ...]') AS similarity
FROM documents
ORDER BY embedding <=> '[0.1, 0.2, ...]'
LIMIT 5;

-- HNSW index for fast search
CREATE INDEX ON documents USING hnsw (embedding vector_cosine_ops);
```

**Java with JDBC:**

```java
// Vector Database: Store and query embeddings for semantic search
// pgvector: PostgreSQL extension for vector operations; leverage existing Postgres infrastructure
// ADVANTAGE: If already using PostgreSQL, no new DB needed; uses standard SQL for queries
// LIMITATION: Linear search unless HNSW index created; slower than specialized vector DBs at massive scale
import java.sql.*;  // JDBC database connectivity (PreparedStatement, ResultSet, etc.)

// Connect to PostgreSQL database with pgvector extension installed
// REQUIREMENT: ALTER EXTENSION vector CASCADE; (must enable vector extension in Postgres first)
// Connection string: jdbc:postgresql://host/dbname; username/password for database authentication
// TIMEOUT: Set connection timeouts to prevent hanging on network issues
try (var conn = DriverManager.getConnection(
        "jdbc:postgresql://localhost/mydb", "user", "pass")) {  // JDBC connection to local PostgreSQL

    // Query with pgvector: find similar documents using cosine distance operator "<=>''
    // pgvector provides several distance operators:
    // <=> = L2 (Euclidean) distance (most common for cosine similarity)
    // <-> = inner product distance (dot product similarity)
    // Formula: SELECT ... WHERE embedding <=> query_vector LIMIT K (returns K nearest vectors)
    // PERFORMANCE: Create HNSW index for fast search; without index, query is O(n) full scan
    // OPTIMIZATION: 1 - (embedding <=> vector) converts distance to similarity score (0-1, where 1=identical)
    String sql = """
        SELECT content, 1 - (embedding <=> ?::vector) AS similarity
        FROM documents
        ORDER BY embedding <=> ?::vector
        LIMIT ?
        """;

    try (var ps = conn.prepareStatement(sql)) {
        // Construct embedding string as PostgreSQL vector literal: "[0.1, 0.2, ..., 0.n]"
        // Vector format: comma-separated floats in square brackets (e.g., "[0.123, 0.456, 0.789]")
        // ENSURE: Dimension matches stored embeddings (should be 1536 for text-embedding-3-small)
        String embeddingStr = "[" + String.join(",",
            Arrays.stream(queryVector).mapToObj(String::valueOf).toList()) + "]";
        
        // Bind query vector for distance calculation in ORDER BY clause
        ps.setString(1, embeddingStr);  // Cast to ::vector PostgreSQL type for pgvector operations
        
        // Bind query vector again for filtering in WHERE clause (same vector used for both)
        ps.setString(2, embeddingStr);  // Same query embedding for consistent ranking
        
        // Limit results to top K (5 in this example)
        ps.setInt(3, 5);  // Return top 5 most similar documents

        // Execute query and process results
        try (var rs = ps.executeQuery()) {
            while (rs.next()) {
                // Extract content and similarity score from result set
                // similarity: 0-1 range (0=not similar, 1=identical); higher is better
                System.out.printf("%s (%.3f)%n",
                    rs.getString("content"), rs.getDouble("similarity"));
            }
        }
    }
}
```

---

## 9.4 Indexing Algorithms

| Algorithm | Speed | Accuracy | Memory |
|---|---|---|---|
| **Flat (Brute Force)** | Slow | 100% | Low |
| **IVF (Inverted File)** | Fast | ~95% | Medium |
| **HNSW (Hierarchical NSW)** | Very Fast | ~98% | High |
| **PQ (Product Quantization)** | Fastest | ~90% | Very Low |

**HNSW** = default choice. Builds a multi-layer graph that searches coarse → fine.

---

## Interview Questions & Answers

**Tutor's framing:** Connect these answers to 2026 production reality — compound AI systems, eval gates, and observability — not just textbook definitions.

**Q: What is the difference between HNSW and IVF indexing?**
> **HNSW** (Hierarchical Navigable Small World) builds a multi-layer graph where each node connects to its nearest neighbors. Search starts from the top (sparse, long-range connections) and refines down through dense layers — like navigating from continent to city. Recall ~98%, no training needed, high memory use. **IVF** (Inverted File) clusters vectors into Voronoi cells, and searches only the nearest N cells. Lower memory, requires training on data. **HNSW is the default choice** for most production use cases. Use IVF when memory is a constraint.

**Q: When would you choose pgvector over Pinecone?**
> Use pgvector when: (1) you already have PostgreSQL infrastructure and want to avoid adding another service, (2) you need ACID transactions that span both vector and regular data (e.g., update a product record AND its embedding atomically), (3) your scale is under 1M vectors (pgvector performs well at this scale), (4) you need complex SQL joins between vector results and regular tables. Use Pinecone when: you need zero-ops management, are operating at billions of vectors, or need the highest QPS with simple queries.

**Q: How do you handle updating embeddings when your embedding model changes?**
> Re-embedding entire datasets is expensive. Strategy: (1) Version your embeddings — store which model was used in metadata. (2) Use a compatibility layer: run both models in parallel for new documents. (3) Lazy migration: when a document is accessed, re-embed it with the new model and update. (4) Background job: slowly migrate existing embeddings during off-peak hours. (5) For major model changes (different dimensions): create a new collection/index, migrate data, then switch traffic using feature flags.

**Q: What is cosine similarity vs. L2 distance and when do you use each?**
> **Cosine similarity** measures the angle between vectors (ignores magnitude). Best for text embeddings where length of content shouldn't affect similarity — "dog" and "dogs" should be very similar regardless of how many times the word appears. **L2 (Euclidean) distance** measures actual spatial distance (considers magnitude). Better for image embeddings, geospatial data, or when the scale/intensity of values matters. For text with OpenAI embeddings, always use cosine similarity.

<!-- interview-addendum-2026 -->
### 2026 interview addendum

**Q: How do you prevent cross-tenant leakage in a shared vector index?**
> Mandatory `tenant_id` filter in every vector query at the DB layer — never app-only filtering. Integration tests that query as tenant A must never return tenant B docs. Consider separate indexes for regulated tenants.

**Q: HNSW vs IVF — when do you pick each?**
> **HNSW:** higher recall, more RAM, default for &lt;10M vectors. **IVF:** lower memory, faster build, tunable `nprobe` — better for very large corpora when slight recall loss is acceptable.

---


**Next:** [Chapter 10 — Semantic Search & Document Retrieval →](10_semantic_search.md)
