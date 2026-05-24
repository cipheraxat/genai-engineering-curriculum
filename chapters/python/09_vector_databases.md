# Chapter 9: Vector Databases & Efficient Retrieval

> **Your tutor's note:** Vector databases are the memory of RAG. Choosing the right store (pgvector vs Pinecone vs Qdrant) and index type (HNSW vs IVF) affects latency, cost, and recall.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §9.1 | How Vector Search Works | Vector search finds nearest neighbors in embedding space — cosine similarity and approximate nearest neighbor algorithms make it fast at scale. |
| §9.2 | Database Comparison | ChromaDB, Pinecone, pgvector, Qdrant, Weaviate — each has different ops models. |
| §9.3 | Working Examples | Hands-on examples with real SDKs — copy these patterns into your RAG indexing pipeline. |
| §9.4 | Indexing Algorithms | HNSW, IVF, and Product Quantization trade memory, speed, and recall — tune indexes, don't use defaults blindly. |
| §9.5 | Filtering & Metadata | Metadata filtering (tenant_id, department, date) prevents cross-contamination — mandatory for multi-tenant RAG. |
| §9.6 | Production Considerations | Backup, replication, re-indexing strategy, and monitoring — vector DBs are production infrastructure, not notebooks. |

**Prerequisites:** Chapter 5 (embeddings). This chapter picks the store; Chapter 5 explains what you're storing.




**In production today:** Every serious RAG deployment needs a vector store with metadata filtering, hybrid search support, and production-grade scaling. pgvector is popular for Postgres shops; managed services win for fast time-to-market.

**Checkpoint:** Insert embeddings with metadata filters, run similarity search, and explain HNSW vs IVF trade-offs.

---

## 9.1 How Vector Search Works

**Tutor's framing:** Vector search finds nearest neighbors in embedding space — cosine similarity and approximate nearest neighbor algorithms make it fast at scale.

Traditional DB: `WHERE name = 'Alice'` — exact match, returns rows where condition is true.

Vector DB: `Find 5 most similar vectors to [0.1, 0.2, ...]` — approximate nearest neighbor (ANN) search.

```
Traditional SQL lookup:
index → exact key → row  (O(log n))

Vector similarity search:
query vector → compute distance to all stored vectors → return top-k closest
(naive: O(n × d) where d = dimensions)

With ANN index (HNSW):
query vector → search graph hierarchy → return approximate top-k
(O(log n) search, ~98% accuracy)
```

### Distance metrics

```python
import numpy as np

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Measure the ANGLE between two vectors (ignores magnitude).
    Range: -1 to 1. 1 = identical direction, 0 = 90° apart, -1 = opposite.
    Best for: text embeddings — "dog" and "dogs" are similar regardless of doc length.
    """
    # np.dot(a, b) = a·b = scalar dot product
    # np.linalg.norm(v) = ||v|| = magnitude (length) of vector
    # Dividing by magnitudes normalizes out vector length — only direction matters
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Measure actual DISTANCE between two points in space.
    Range: 0 to ∞. 0 = same point, larger = farther apart.
    Best for: image features, geospatial — when magnitude of values matters.
    """
    # a - b = element-wise difference vector
    # np.linalg.norm() of the difference = its length = Euclidean distance
    return np.linalg.norm(a - b)

def dot_product(a: np.ndarray, b: np.ndarray) -> float:
    """Raw dot product — considers both angle AND magnitude.
    Best for: normalized vectors (then it equals cosine similarity but faster).
    """
    return np.dot(a, b)   # sum(a[i] * b[i]) for all dimensions

# For text-embedding-3-small/large: OpenAI normalizes vectors to unit length
# So cosine_similarity == dot_product for these embeddings (but dot is faster computationally)
a = np.array([0.1, 0.2, 0.9])
b = np.array([0.1, 0.2, 0.8])
# Normalize: divide by magnitude to get unit vector (length = 1.0)
# np.linalg.norm(a) = sqrt(0.1² + 0.2² + 0.9²) ≈ 0.9274
a_norm = a / np.linalg.norm(a)
b_norm = b / np.linalg.norm(b)
print(f"Cosine: {cosine_similarity(a, b):.4f}")
print(f"Dot (normalized): {dot_product(a_norm, b_norm):.4f}")  # Equivalent for unit vectors

```

---

## 9.2 Database Comparison

**Tutor's framing:** ChromaDB, Pinecone, pgvector, Qdrant, Weaviate — each has different ops models. Pick based on team skills and scale.

| Database | Type | Hosted? | Best For | Weaknesses |
|---|---|---|---|---|
| **Pinecone** | Managed | Yes | Production, zero-ops | Vendor lock-in, cost |
| **Weaviate** | Hybrid | Both | Hybrid search (vector + keyword) | Complex setup |
| **ChromaDB** | Embedded | No | Prototyping, local dev | Not production-ready |
| **Qdrant** | Self-hosted | Both | High performance, rich filtering | Requires infra management |
| **pgvector** | Postgres ext | Both | Already using PostgreSQL | Slower than dedicated DBs |
| **FAISS** | Library | No | Research, offline benchmarking | No persistence, no filtering |
| **Milvus** | Distributed | Both | Massive scale (billions of vectors) | Complex deployment |

### Decision guide

```
< 1M vectors, prototyping → ChromaDB (no setup)
Already on PostgreSQL → pgvector (no new infrastructure)
Production, want managed → Pinecone or Qdrant Cloud
Need hybrid search → Weaviate
> 100M vectors → Milvus or Qdrant
On-premise, strict data control → Qdrant self-hosted
```

---

## 9.3 Working Examples

**Tutor's framing:** Hands-on examples with real SDKs — copy these patterns into your RAG indexing pipeline.

### ChromaDB — Simplest (Great for Dev/Prototyping)

```python
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

# PersistentClient stores data on disk — survives restarts
# chromadb.Client() would use in-memory only (lost when process ends)
client = chromadb.PersistentClient(path="./chroma_db")  # Data saved to ./chroma_db/ folder

# Configure which embedding model to use — ChromaDB calls this automatically on add/query
embedding_function = OpenAIEmbeddingFunction(
    api_key="your-openai-key",
    model_name="text-embedding-3-small"   # 1536-dim, cost-effective
)

# get_or_create_collection: return existing collection if it exists, create if it doesn't
# Idempotent — safe to call on startup without checking if collection exists
collection = client.get_or_create_collection(
    name="company_docs",
    embedding_function=embedding_function,
    metadata={"hnsw:space": "cosine"}   # cosine = measure angle similarity (best for text)
    # Other options: "l2" (Euclidean), "ip" (inner product)
)

# ChromaDB auto-embeds documents using the embedding_function — no manual embedding needed
collection.add(
    documents=[
        "Our refund policy allows returns within 30 days",
        "Premium members get 60-day return windows",
        "Digital products are non-refundable"
    ],
    metadatas=[
        # Arbitrary metadata — can be used for filtering at query time
        {"source": "policy.pdf", "page": 1, "category": "returns"},
        {"source": "policy.pdf", "page": 2, "category": "returns"},
        {"source": "policy.pdf", "page": 3, "category": "digital"},
    ],
    ids=["doc_001", "doc_002", "doc_003"]   # Must be unique strings — used for updates/deletes
)

# Query: auto-embeds the query text and finds nearest neighbors
results = collection.query(
    query_texts=["How long do I have to return something?"],   # Auto-embedded
    n_results=2,                                                # Return top-2 most similar
    where={"category": "returns"},   # Pre-filter BEFORE vector search (much faster!)
    # include: which fields to return — reduces response payload
    include=["documents", "metadatas", "distances"]
)
print(results["documents"][0])   # Outer list=query batch, inner list=results per query
print(results["distances"][0])   # [0.15, 0.22] — lower cosine distance = more similar

# Update: replace document content and/or metadata for existing IDs
collection.update(
    ids=["doc_001"],
    documents=["Our refund policy allows returns within 30 days with original receipt"],
    metadatas=[{"source": "policy.pdf", "page": 1, "category": "returns", "updated": True}]
)

# Delete by ID — does NOT automatically remove the associated vector
collection.delete(ids=["doc_003"])

print(f"Total documents: {collection.count()}")   # 2 (deleted doc_003)

```

### Pinecone — Production Managed Vector DB

```python
from pinecone import Pinecone, ServerlessSpec
import numpy as np

pc = Pinecone(api_key="YOUR_PINECONE_KEY")

# Create index only if it doesn't exist (idempotent setup)
# Creating an index that exists raises an error — hence the check
if "company-docs" not in pc.list_indexes().names():
    pc.create_index(
        name="company-docs",
        dimension=1536,          # MUST match your embedding model's output dimensions
                                  # text-embedding-3-small = 1536, large = 3072
        metric="cosine",          # Distance metric for similarity (cosine = best for text)
        spec=ServerlessSpec(      # Serverless: auto-scales, no capacity planning needed
            cloud="aws",
            region="us-east-1"
        )
    )

# Connect to the (now-existing) index
index = pc.Index("company-docs")

# "upsert" = INSERT or UPDATE (if ID already exists, replace the vector)
# Pinecone vectors need: id (unique string), values (float list), metadata (any dict)
vectors_to_upsert = [
    {
        "id": "doc_001",                      # Unique ID — used for updates/deletes
        "values": get_embedding("Our refund policy allows returns within 30 days"),
        # metadata is stored alongside the vector — returned in query results
        # metadata values must be strings, numbers, booleans, or lists thereof
        "metadata": {
            "text": "Our refund policy allows returns within 30 days",
            "source": "policy.pdf",
            "page": 1,
            "category": "returns"
        }
    },
    {
        "id": "doc_002",
        "values": get_embedding("Premium members get 60-day return windows"),
        "metadata": {
            "text": "Premium members get 60-day return windows",
            "source": "policy.pdf",
            "page": 2,
            "category": "premium"
        }
    }
]

# Pinecone recommends batches ≤ 100 vectors for optimal performance
# For large datasets: chunk your list and upsert in batches
batch_size = 100
for i in range(0, len(vectors_to_upsert), batch_size):
    # range(0, total, 100) → 0, 100, 200, ...
    # vectors_to_upsert[i:i+batch_size] → slice of 100 vectors
    index.upsert(vectors=vectors_to_upsert[i:i+batch_size])

# Semantic query with metadata pre-filtering
results = index.query(
    vector=get_embedding("return policy for premium users"),  # Query vector
    top_k=5,              # Return 5 most similar vectors
    filter={
        # Pinecone filter operators: $eq, $ne, $in, $nin, $gt, $gte, $lt, $lte
        "category": {"$in": ["returns", "premium"]},   # category must be one of these values
        "page": {"$gte": 1}                              # page number >= 1
    },
    include_metadata=True  # Include metadata in results (default: False, saves bandwidth)
)

for match in results["matches"]:
    # match["score"]: cosine similarity (0-1, higher = more similar)
    print(f"Score: {match['score']:.4f} | {match['metadata']['text']}")

# Check index stats (total vectors, namespaces, etc.)
stats = index.describe_index_stats()
print(f"Total vectors: {stats['total_vector_count']}")

```

### pgvector — PostgreSQL Extension

```sql
-- Enable the extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Create table with embedding column
CREATE TABLE documents (
    id SERIAL PRIMARY KEY,
    content TEXT NOT NULL,
    embedding vector(1536),          -- 1536-dim OpenAI embedding
    source VARCHAR(255),
    created_at TIMESTAMP DEFAULT NOW(),
    metadata JSONB DEFAULT '{}'
);

-- Insert a document with its embedding
INSERT INTO documents (content, embedding, source, metadata) 
VALUES (
    'Our refund policy allows returns within 30 days',
    '[0.1, 0.2, ...]',  -- actual embedding array
    'policy.pdf',
    '{"page": 1, "category": "returns"}'::jsonb
);

-- Cosine similarity search (faster than L2 for text)
SELECT 
    id,
    content,
    source,
    1 - (embedding <=> '[0.1, 0.2, ...]'::vector) AS similarity
FROM documents
WHERE 1 - (embedding <=> '[0.1, 0.2, ...]'::vector) > 0.7  -- Minimum similarity threshold
ORDER BY embedding <=> '[0.1, 0.2, ...]'  -- <=> operator = cosine distance
LIMIT 5;

-- L2 distance (Euclidean)
SELECT content, embedding <-> '[0.1, 0.2, ...]' AS l2_distance FROM documents ORDER BY l2_distance LIMIT 5;

-- Inner product (for dot product similarity on normalized vectors)
SELECT content, (embedding <#> '[0.1, 0.2, ...]') * -1 AS dot_product FROM documents ORDER BY embedding <#> '[0.1, 0.2, ...]' LIMIT 5;

-- HNSW index for fast ANN search (must choose metric at index creation time)
CREATE INDEX ON documents USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);
-- m: number of connections per node (higher = better recall, more memory)
-- ef_construction: search depth during build (higher = better index quality, slower build)

-- Hybrid search: combine vector similarity with keyword search
SELECT 
    id, content,
    1 - (embedding <=> query_embedding) AS vector_score,
    ts_rank(to_tsvector('english', content), query) AS text_score,
    (0.6 * (1 - (embedding <=> query_embedding)) + 0.4 * ts_rank(to_tsvector('english', content), query)) AS combined_score
FROM documents, to_tsquery('english', 'refund & policy') query
WHERE to_tsvector('english', content) @@ query
   OR 1 - (embedding <=> query_embedding) > 0.7
ORDER BY combined_score DESC
LIMIT 5;
```

### pgvector in Python

```python
import asyncpg
from openai import OpenAI

openai_client = OpenAI()

async def embed_and_store(text: str, source: str, conn: asyncpg.Connection) -> int:
    """Embed text using OpenAI and store the vector in PostgreSQL."""
    # Get the embedding vector (list of 1536 floats)
    embedding = openai_client.embeddings.create(
        model="text-embedding-3-small", input=[text]
    ).data[0].embedding

    # pgvector requires the vector as a string in format "[f1,f2,f3,...]"
    # (PostgreSQL's vector type doesn't accept Python lists directly)
    vector_str = "[" + ",".join(str(v) for v in embedding) + "]"

    # $2::vector casts the string to pgvector's 'vector' type
    # RETURNING id: get the auto-generated primary key of the inserted row
    row = await conn.fetchrow(
        "INSERT INTO documents (content, embedding, source) VALUES ($1, $2::vector, $3) RETURNING id",
        text, vector_str, source
    )
    return row["id"]   # Return the new document's ID

async def semantic_search(query: str, k: int = 5, conn: asyncpg.Connection = None) -> list[dict]:
    """Find the k most semantically similar documents to the query."""
    query_emb = openai_client.embeddings.create(
        model="text-embedding-3-small", input=[query]
    ).data[0].embedding

    vector_str = "[" + ",".join(str(v) for v in query_emb) + "]"

    rows = await conn.fetch("""
        SELECT id, content, source,
               -- <=> operator: cosine DISTANCE (0=identical, 2=opposite)
               -- 1 - distance = cosine SIMILARITY (1=identical, -1=opposite)
               1 - (embedding <=> $1::vector) AS similarity
        FROM documents
        -- ORDER BY the raw distance (ascending = most similar first)
        -- The HNSW index uses this for fast ANN search
        ORDER BY embedding <=> $1::vector
        LIMIT $2   -- $2 is parameterized to prevent SQL injection
    """, vector_str, k)

    # asyncpg rows are Record objects — dict(row) converts to regular Python dict
    return [dict(row) for row in rows]

```

---

## 9.4 Indexing Algorithms

**Tutor's framing:** HNSW, IVF, and Product Quantization trade memory, speed, and recall — tune indexes, don't use defaults blindly.

| Algorithm | Search Speed | Recall | Memory | Best For |
|---|---|---|---|---|
| **Flat (Brute Force)** | O(n) — slow | 100% (exact) | Low | Small datasets < 10K, testing |
| **IVF (Inverted File)** | Fast | ~95% | Medium | Large datasets with query time budget |
| **HNSW (Hierarchical NSW)** | Very Fast | ~98-99% | High | Production default — best recall/speed tradeoff |
| **PQ (Product Quantization)** | Fastest | ~85-90% | Very Low | Billions of vectors, memory-constrained |
| **ScaNN (Google)** | Very Fast | ~97% | Medium | Google-scale deployments |

### Understanding HNSW

```
HNSW (Hierarchical Navigable Small World) builds a multi-layered graph:

Layer 2 (sparse): A ──── E ──── I
                  │              │
Layer 1 (medium): A ── C ── E ── G ── I
                  │    │    │    │    │  
Layer 0 (dense):  A-B-C-D-E-F-G-H-I-J  (all nodes connected to neighbors)

Search: Start at top layer (few nodes, long jumps) → navigate down layers → 
        final answer from dense bottom layer.

Like finding a city: continent → country → state → city → street → house
```

```python
# FAISS (Facebook AI Similarity Search) — industry-standard ANN library
import faiss
import numpy as np

dimension = 1536  # Must match embedding model's output size

# ── HNSW Index ──────────────────────────────────────────────────────────────
# IndexHNSWFlat: HNSW graph, exact (not quantized) vectors
# Second arg M=32: each node connects to 32 neighbors in the graph
# Higher M = better recall + more memory usage + slower build
index = faiss.IndexHNSWFlat(dimension, 32)

# efConstruction: how deep to search during index BUILD (affects index quality)
# Higher = better recall at query time, but slower to build the index
index.hnsw.efConstruction = 200

# efSearch: how deep to search during QUERY time (affects query quality)
# Higher = better recall, slower queries — tune this for your latency budget
index.hnsw.efSearch = 64

# FAISS requires numpy float32 arrays — Python lists or float64 won't work
embeddings = np.array(your_embeddings, dtype=np.float32)
# index.add() adds ALL vectors at once — ID = sequential integer starting at 0
index.add(embeddings)

# Search: input must be 2D (batch of queries) even for a single query
query_vec = np.array([your_query_embedding], dtype=np.float32)  # Shape: (1, 1536)
# Returns: distances and indices — both shape (n_queries, k)
distances, indices = index.search(query_vec, k=5)

# distances[0] = distances for first (only) query; indices[0] = positions in the original array
print(f"Top-5 results: indices={indices[0]}, distances={distances[0]}")

# Persist the index to disk (includes all vectors and the graph structure)
faiss.write_index(index, "my_index.faiss")
loaded_index = faiss.read_index("my_index.faiss")  # Load later without re-indexing

# ── IVF (Inverted File) Index for Large Datasets (100K+ vectors) ─────────────
nlist = 100          # Number of Voronoi cells to partition the space into
quantizer = faiss.IndexHNSWFlat(dimension, 32)   # HNSW is used as the coarse quantizer
# faiss.METRIC_INNER_PRODUCT: use dot product similarity (for normalized vectors = cosine)
index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)
# IVF REQUIRES training: it learns where to place the Voronoi cell centroids
# Train on a representative sample of your data (ideally 10-100× nlist vectors)
index.train(embeddings)
index.add(embeddings)
# nprobe: how many Voronoi cells to search at query time
# nprobe=1: fastest, lowest recall. nprobe=nlist: exact, slowest. 10 is a good balance.
index.nprobe = 10

```

---

## 9.5 Filtering & Metadata

**Tutor's framing:** Metadata filtering (tenant_id, department, date) prevents cross-contamination — mandatory for multi-tenant RAG.

A key advantage of vector DBs over FAISS is **pre-filtering** by metadata before ANN search.

```python
# Qdrant — excels at rich metadata filtering COMBINED with vector search
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchValue, Range
)

client = QdrantClient(url="http://localhost:6333")

# Create the collection — define vector size and similarity metric
# size=1536 MUST match your embedding model's output dimensions
# Distance.COSINE: measure similarity by angle (best for text)
client.create_collection(
    collection_name="company_docs",
    vectors_config=VectorParams(size=1536, distance=Distance.COSINE)
)

# PointStruct = one item: id + vector + payload (metadata)
# payload can contain any nested data (unlike Pinecone which has restrictions)
client.upsert(
    collection_name="company_docs",
    points=[
        PointStruct(
            id=1,                                 # Unique integer or UUID
            vector=get_embedding("Premium refund policy"),
            payload={
                "text": "Premium members get 60-day returns",
                "department": "sales",            # Used for department-based filtering
                "access_level": 2,                # Used for access control filtering
                "created_year": 2024,
                "tags": ["premium", "returns"]    # Array field — can match any element
            }
        )
    ]
)

# Qdrant's filter system is more expressive than Pinecone's:
# must=[...]: ALL conditions must be true (like SQL AND)
# should=[...]: AT LEAST ONE condition must be true (like SQL OR)
# must_not=[...]: NONE of these conditions can be true (like SQL NOT)
results = client.search(
    collection_name="company_docs",
    query_vector=get_embedding("return policy"),   # Embed the query text
    limit=5,                                        # Return top-5 results
    query_filter=Filter(
        must=[
            # FieldCondition with MatchValue: exact equality match
            FieldCondition(key="department", match=MatchValue(value="sales")),
            # FieldCondition with Range: numeric range filter (like SQL BETWEEN)
            FieldCondition(key="access_level", range=Range(gte=1, lte=3)),
        ],
        should=[
            # Tags is an array — MatchValue checks if "premium" is ANY element in the array
            FieldCondition(key="tags", match=MatchValue(value="premium")),
        ]
    ),
    with_payload=True,        # Include payload (metadata) in results
    score_threshold=0.7       # Filter out results below 0.7 cosine similarity
)

for result in results:
    # result.score = cosine similarity (0-1 after normalization)
    # result.payload = the dict we stored as payload
    print(f"Score: {result.score:.3f} | {result.payload['text']}")

```

---

## 9.6 Production Considerations

**Tutor's framing:** Backup, replication, re-indexing strategy, and monitoring — vector DBs are production infrastructure, not notebooks.

### Batching for efficiency

```python
async def bulk_embed_and_upsert(
    texts: list[str],
    metadata: list[dict],
    collection,
    batch_size: int = 100
) -> int:
    """Efficiently embed and store large volumes of documents.

    Why batch? Calling embeddings.create() for each doc individually = N API calls.
    Calling with batch_size=100 = N/100 API calls. Same cost, 100x fewer round trips.
    """
    total_stored = 0

    # Process in chunks: range(0, total, 100) gives start indices: 0, 100, 200, ...
    for i in range(0, len(texts), batch_size):
        # Slice current batch from the full lists
        batch_texts = texts[i:i + batch_size]
        batch_metadata = metadata[i:i + batch_size]

        # ONE API call for up to 100 texts — OpenAI accepts up to 2048 inputs per call
        # This is the key optimization: batch requests save time and money
        response = openai_client.embeddings.create(
            model="text-embedding-3-small",
            input=batch_texts    # List of strings — all embedded in one request
        )
        # response.data is ordered same as input — data[0].embedding corresponds to batch_texts[0]
        embeddings = [item.embedding for item in response.data]

        # Store all batch vectors at once (also more efficient than one at a time)
        collection.add(
            documents=batch_texts,
            embeddings=embeddings,      # Pre-computed embeddings (skip re-embedding)
            metadatas=batch_metadata,
            # Generate unique IDs: doc_0, doc_1, ..., doc_99 for first batch
            # doc_100, doc_101, ... for second batch, etc.
            ids=[f"doc_{i+j}" for j in range(len(batch_texts))]
        )

        total_stored += len(batch_texts)
        print(f"Stored {total_stored}/{len(texts)} documents")   # Progress tracking

    return total_stored

```

### Deduplication before indexing

```python
import hashlib

def deduplicate_documents(documents: list[dict]) -> list[dict]:
    """Remove duplicate content before embedding (saves cost)."""
    seen_hashes = set()
    unique_docs = []
    
    for doc in documents:
        # Create hash of content for fast comparison
        content_hash = hashlib.sha256(doc["content"].encode()).hexdigest()
        
        if content_hash not in seen_hashes:
            seen_hashes.add(content_hash)
            doc["content_hash"] = content_hash
            unique_docs.append(doc)
    
    duplicates = len(documents) - len(unique_docs)
    print(f"Removed {duplicates} duplicates ({len(unique_docs)} unique)")
    return unique_docs

```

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


<!-- gap-section-2026 -->

## 9.7 Enterprise vector store patterns (2026 supplement)

**Tutor's framing:** At scale, isolation and migration matter as much as index type.

**Hybrid at scale:** OpenSearch and Elasticsearch now offer dense + BM25 hybrid in one cluster — popular when teams already run ELK.

**Multi-tenant isolation:** (1) separate index per tenant, (2) shared index + mandatory `tenant_id` metadata filter on every query, (3) separate collections in Qdrant/Pinecone namespaces. Option 2 is most common — never rely on app-layer filtering alone.

**Embedding dimension migration:** Create new collection with new dims → dual-write → backfill → compare recall → switch alias → delete old. Plan downtime-free migration; never in-place change vector dims.

**Next:** [Chapter 10 — Semantic Search & Document Retrieval →](10_semantic_search.md)