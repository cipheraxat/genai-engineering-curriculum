# Chapter 10: Semantic Search & Document Retrieval Systems

> **Your tutor's note:** Semantic search finds meaning; keyword search finds exact terms. Production systems combine both, then rerank — this chapter teaches the full retrieval stack.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §10.1 | Semantic vs. Keyword Search — When to Use Which | Know when semantic search wins (paraphrases) vs when keywords win (IDs, codes, names) — hybrid is usually correct. |
| §10.2 | BM25 — Understanding the Keyword Baseline | BM25 is the keyword baseline every retrieval engineer should understand and implement. |
| §10.3 | Full Document Retrieval System | A full document retrieval system: ingest, index, search, and return ranked results with metadata. |
| §10.4 | Retrieval Pipeline: Retrieve → Rerank → Generate | The three-stage pipeline — retrieve broadly, rerank precisely, generate with top context — is production RAG retrieval. |
| §10.5 | Commercial Reranker APIs | Cohere and Jina reranker APIs boost precision without running your own cross-encoder — good for MVP to mid-scale. |
| §10.6 | Query Expansion & Reformulation | Query expansion and reformulation combat vocabulary mismatch between users and documents. |
| §10.7 | Contextual Compression | Contextual compression strips irrelevant sentences from retrieved chunks — saves tokens and reduces noise. |
| §10.8 | Evaluating Retrieval Quality | Evaluate retrieval with MRR, nDCG, and human judgment — optimize retrieval before blaming the LLM. |

**Prerequisites:** Chapters 5 and 9. Search quality = retrieval algorithm + vector store + reranking.




**In production today:** Pure vector search misses SKUs and policy numbers; pure BM25 misses paraphrases. Hybrid retrieval + cross-encoder reranking is the 2026 best practice before context hits the LLM.

**Checkpoint:** Build retrieve → rerank → generate pipeline and measure precision@5 before and after reranking.

---

## 10.1 Semantic vs. Keyword Search — When to Use Which

**Tutor's framing:** Know when semantic search wins (paraphrases) vs when keywords win (IDs, codes, names) — hybrid is usually correct.

| Feature | Keyword (BM25/TF-IDF) | Semantic (Embeddings) | Hybrid |
|---|---|---|---|
| "car repair" matches "automobile fix" | ✗ | ✓ | ✓ |
| Exact phrase matching (SKUs, IDs) | ✓ | Weak | ✓ |
| Typo tolerance | Weak | ✓ | ✓ |
| Speed | Very fast | Fast (with ANN) | Slightly slower |
| New terminology / acronyms | ✗ | Often struggles | Better |
| Best for | Known terminology, codes | Natural language queries | Most production systems |

```python
# When keyword search wins:
# Query: "invoice INV-2024-0042"
# Semantic: might match "billing document" (wrong)
# BM25: exact match on "INV-2024-0042" (correct)

# When semantic search wins:
# Query: "my computer won't start"
# BM25: no match (document says "PC fails to boot")
# Semantic: matches! ("won't start" ≈ "fails to boot")

```

---

## 10.2 BM25 — Understanding the Keyword Baseline

**Tutor's framing:** BM25 is the keyword baseline every retrieval engineer should understand and implement.

BM25 is the gold standard keyword ranking algorithm (used by Elasticsearch, Lucene).

```
BM25 Score(doc, query) = Σ IDF(term) × (tf × (k1 + 1)) / (tf + k1 × (1 - b + b × dl/avgdl))

Where:
- IDF: Inverse Document Frequency — rare terms score higher
- tf: Term frequency in the document
- k1: Saturation parameter (default 1.2) — diminishing returns for repeated terms
- b: Length normalization (default 0.75) — penalize very long documents
- dl/avgdl: Document length / average document length
```

```python
# Using BM25 in Python
from rank_bm25 import BM25Okapi
import re

def tokenize(text: str) -> list[str]:
    """Normalize text to a list of word tokens.
    - Lowercase: "Returns" → "returns" (case-insensitive matching)
    - Remove punctuation: "30-day" → "30day" (handles hyphenated terms)
    - Split on whitespace: "return policy" → ["return", "policy"]
    """
    # re.sub: replace any non-alphanumeric character with empty string
    # [^a-zA-Z0-9\s] = NOT (letter OR digit OR whitespace)
    return re.sub(r'[^a-zA-Z0-9\s]', '', text.lower()).split()

corpus = [
    "Our refund policy allows returns within 30 days",
    "Premium members have 60-day return windows",
    "Digital products are non-refundable",
    "Standard shipping takes 5-7 business days",
]

# BM25 needs pre-tokenized corpus — it computes IDF at initialization time
# IDF (Inverse Document Frequency): rare words get higher weight
# "return" appears in 2/4 docs → medium IDF
# "premium" appears in 1/4 docs → high IDF
tokenized_corpus = [tokenize(doc) for doc in corpus]
bm25 = BM25Okapi(tokenized_corpus)

query = "how long do I have to return something"
# get_scores: computes BM25 score for each document given the query
# Score = sum of BM25(term, doc) for each term in the query
scores = bm25.get_scores(tokenize(query))

# zip(corpus, scores) pairs each doc with its score → sort descending by score
for doc, score in sorted(zip(corpus, scores), key=lambda x: x[1], reverse=True):
    print(f"Score: {score:.3f} | {doc}")
# "return" and "30 days" match the refund docs → high scores
# "non-refundable" doc has zero query terms → score 0.000

```

---

## 10.3 Full Document Retrieval System

**Tutor's framing:** A full document retrieval system: ingest, index, search, and return ranked results with metadata.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
    CSVLoader,
    WebBaseLoader
)
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Qdrant
import hashlib
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

class DocumentRetriever:
    """Production-ready document ingestion and retrieval with deduplication."""

    def __init__(self, vectorstore, embedding_model: str = "text-embedding-3-small"):
        self.vectorstore = vectorstore
        self.embeddings = OpenAIEmbeddings(model=embedding_model)
        # RecursiveCharacterTextSplitter: tries paragraph → line → sentence → word order
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,     # Max characters per chunk
            chunk_overlap=200,   # 200 chars of overlap prevents context loss at boundaries
            separators=["\n\n", "\n", ". ", " ", ""]  # Priority order for splitting
        )
        # Track content hashes to avoid indexing the same document twice
        # set: O(1) lookup — faster than checking the DB
        self.ingested_hashes: set[str] = set()

    def _get_loader(self, file_path: str):
        """Return the right loader class based on file extension."""
        path = Path(file_path)
        # dict of lambdas: the lambda is called when we need the loader instance
        # Using lambdas delays instantiation until we actually need the loader
        loaders = {
            ".pdf":  lambda: PyPDFLoader(file_path),
            ".docx": lambda: UnstructuredWordDocumentLoader(file_path),
            ".txt":  lambda: TextLoader(file_path, encoding="utf-8"),
            ".csv":  lambda: CSVLoader(file_path),
            ".md":   lambda: TextLoader(file_path, encoding="utf-8"),
        }
        # path.suffix.lower(): ".PDF" → ".pdf" (case-insensitive)
        loader_factory = loaders.get(path.suffix.lower())
        if not loader_factory:
            raise ValueError(f"Unsupported file type: {path.suffix}")
        return loader_factory()  # Call the lambda to create the loader instance

    def ingest(self, file_path: str, extra_metadata: dict = None) -> dict:
        """Full ingestion pipeline: load → deduplicate → chunk → embed → store."""
        loader = self._get_loader(file_path)
        docs = loader.load()  # Returns list of Document objects

        # Enrich each document with metadata for filtering and citation
        for doc in docs:
            doc.metadata.update({
                "source": file_path,
                "filename": Path(file_path).name,  # Just filename, not full path
                "file_type": Path(file_path).suffix,
                **(extra_metadata or {})  # Merge caller's extra metadata (if any)
            })
            # MD5 hash of content — fast fingerprint for deduplication
            # Same content = same hash → skip if already indexed
            doc.metadata["content_hash"] = hashlib.md5(
                doc.page_content.encode()   # .encode() converts str → bytes for hashing
            ).hexdigest()

        # Filter: keep only docs we haven't indexed before
        new_docs = [
            doc for doc in docs
            if doc.metadata["content_hash"] not in self.ingested_hashes
        ]

        if not new_docs:
            # All content was previously indexed — nothing to do
            return {"status": "skipped", "reason": "All chunks already indexed", "chunks": 0}

        # Split each document into chunks
        chunks = self.splitter.split_documents(new_docs)

        # Embed and store all chunks in one batch
        self.vectorstore.add_documents(chunks)

        # Remember what we've indexed (prevents re-indexing on app restart if using in-memory set)
        for doc in new_docs:
            self.ingested_hashes.add(doc.metadata["content_hash"])

        logger.info(f"Ingested {len(chunks)} chunks from {file_path}")
        return {
            "status": "success",
            "file": file_path,
            "documents": len(docs),
            "chunks": len(chunks)
        }

    def ingest_url(self, url: str) -> dict:
        """Fetch and index a web page."""
        loader = WebBaseLoader(url)   # Fetches and parses HTML
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = url
            doc.metadata["type"] = "web"
        chunks = self.splitter.split_documents(docs)
        self.vectorstore.add_documents(chunks)
        return {"status": "success", "url": url, "chunks": len(chunks)}

    def search(
        self,
        query: str,
        k: int = 10,
        filter_metadata: dict = None,
        score_threshold: float = 0.6   # Reject results below this cosine similarity
    ) -> list:
        """Retrieve documents with optional metadata filtering and score cutoff."""
        if filter_metadata:
            # Metadata pre-filter: only search among docs matching the filter
            results = self.vectorstore.similarity_search_with_score(
                query, k=k, filter=filter_metadata
            )
        else:
            results = self.vectorstore.similarity_search_with_score(query, k=k)

        # Post-filter: remove results that are too dissimilar (likely not relevant)
        # results is a list of (Document, float_score) tuples
        return [(doc, score) for doc, score in results if score >= score_threshold]

    def rerank(self, query: str, docs: list, top_n: int = 3) -> list:
        """Improve ranking precision using a cross-encoder (reads query+doc together)."""
        from sentence_transformers import CrossEncoder

        # Cross-encoder: takes (query, document) as a PAIR and scores them together
        # Much more accurate than bi-encoder similarity but cannot be pre-computed
        reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"   # Fast, good quality
            # For higher quality: "cross-encoder/ms-marco-electra-base" (2x slower)
        )

        # Create (query, document) pairs for the reranker
        pairs = [(query, doc.page_content) for doc in docs]
        # predict() scores all pairs at once — returns numpy array of relevance scores
        scores = reranker.predict(pairs)

        # Sort docs by cross-encoder score (ignore original embedding similarity scores)
        # reverse=True: highest score first (most relevant)
        ranked = sorted(
            zip(docs, scores),       # Pair each doc with its new cross-encoder score
            key=lambda x: x[1],      # Sort by the score (second element of each pair)
            reverse=True
        )

        # Return only the top N docs (discard the scores)
        return [doc for doc, score in ranked[:top_n]]

```

---

## 10.4 Retrieval Pipeline: Retrieve → Rerank → Generate

**Tutor's framing:** The three-stage pipeline — retrieve broadly, rerank precisely, generate with top context — is production RAG retrieval.

```
Query → [Embed] → [ANN Search: Top 20] → [Cross-Encoder Rerank: Top 3] → [LLM + Context] → Answer
```

**Why rerank?** ANN search is fast but imprecise — it measures embedding similarity, which isn't perfect for relevance. A cross-encoder reads BOTH the query and document together (like reading them side by side), giving much more accurate relevance scores.

```python
from sentence_transformers import CrossEncoder

class TwoStageRetriever:
    """
    Why two stages?

    Stage 1 (ANN search): Fast but imprecise.
    - Embeds query → finds 20 nearest neighbors in vector space
    - O(log n) search thanks to HNSW indexing
    - Downside: embedding similarity ≠ semantic relevance (approximation)

    Stage 2 (Cross-encoder reranking): Slow but precise.
    - Reads BOTH query and document together (not as separate vectors)
    - Like having someone carefully read both and score how well they match
    - O(20) cross-encoder calls (small fixed cost, not O(n))

    Combined result: O(log n) + O(20) = fast overall, high precision on final results.
    """

    def __init__(self, vectorstore, top_k_retrieve: int = 20, top_n_rerank: int = 5):
        self.vectorstore = vectorstore
        self.top_k_retrieve = top_k_retrieve   # Retrieve many candidates (cast wide net)
        self.top_n_rerank = top_n_rerank       # Return only the best N after reranking
        # Load the cross-encoder model (downloaded from HuggingFace on first use)
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def retrieve_and_rerank(self, query: str) -> list:
        # ── Stage 1: ANN search (fast, approximate) ──────────────────────
        # Get 20 candidates — more candidates = higher chance of finding the best docs
        # But too many (e.g., 200) makes Stage 2 slow and expensive
        candidates = self.vectorstore.similarity_search(query, k=self.top_k_retrieve)

        if not candidates:
            return []

        # ── Stage 2: Cross-encoder reranking (precise) ───────────────────
        # Create (query, document_text) pairs for the cross-encoder
        # Each pair is scored by the cross-encoder: higher score = more relevant
        pairs = [(query, doc.page_content) for doc in candidates]

        # predict() runs all 20 pairs through the cross-encoder in one batch
        # Returns a numpy array of relevance scores (one per pair)
        scores = self.reranker.predict(pairs)

        # Sort candidates by cross-encoder score (not by original embedding distance)
        # This re-orders the 20 candidates by true relevance
        ranked = sorted(
            zip(candidates, scores.tolist()),  # .tolist() converts numpy → Python list
            key=lambda x: x[1],               # Sort by the score
            reverse=True                       # Highest score first
        )

        # Keep only top N results, add their rerank scores to metadata for transparency
        result = []
        for doc, score in ranked[:self.top_n_rerank]:
            # Store the rerank score so callers can use it for confidence estimation
            doc.metadata["rerank_score"] = float(score)
            result.append(doc)

        return result

```

---

## 10.5 Commercial Reranker APIs

**Tutor's framing:** Cohere and Jina reranker APIs boost precision without running your own cross-encoder — good for MVP to mid-scale.

For production systems, commercial rerankers often outperform open-source ones:

```python
# Cohere Reranker — commercial API, often outperforms open-source cross-encoders
import cohere

co = cohere.Client("YOUR_COHERE_KEY")

def cohere_rerank(query: str, documents: list[str], top_n: int = 3) -> list[dict]:
    """Rerank documents using Cohere's specialized reranker model.
    Cohere's model is specifically trained for relevance — often better than generic cross-encoders.
    """
    # co.rerank: single API call that scores all documents against the query
    results = co.rerank(
        query=query,
        documents=documents,           # Raw text strings (not embedded vectors)
        model="rerank-english-v3.0",   # Cohere's state-of-the-art reranker
        top_n=top_n,                   # Return only top N results (API-side trimming)
        return_documents=True          # Include the document text in results (not just scores)
    )
    return [
        {
            "text": r.document["text"],       # The original document text
            "relevance_score": r.relevance_score,  # Cohere's relevance score (higher = better)
            "original_rank": r.index          # Position in the INPUT list (0-based)
            # If original_rank=15 and it's now top-1, the ANN search ranked it 15th!
        }
        for r in results.results   # results.results is the list of reranked items
    ]

# Full pipeline: ANN retrieval → Cohere reranking → top 3
candidates = vectorstore.similarity_search(query, k=20)  # Stage 1: fast retrieval
doc_texts = [d.page_content for d in candidates]         # Extract text for reranker

reranked = cohere_rerank(query, doc_texts, top_n=3)
for doc in reranked:
    # This shows where the ANN search had it vs. where the reranker put it
    print(f"Score: {doc['relevance_score']:.3f} | Original rank: {doc['original_rank']}")
    print(f"  {doc['text'][:100]}...")

```

---

## 10.6 Query Expansion & Reformulation

**Tutor's framing:** Query expansion and reformulation combat vocabulary mismatch between users and documents.

```python
from langchain_openai import ChatOpenAI

def expand_query(original_query: str, n_variants: int = 3) -> list[str]:
    """Use an LLM to generate alternative phrasings of the query.

    Why? Different users phrase the same question differently:
    "car repair" vs "fix my automobile" vs "vehicle maintenance"
    By searching all phrasings, we catch docs that only match some of them.
    """
    # temperature=0.7: enough creativity to generate meaningfully different phrasings
    # (temperature=0 would generate very similar variants)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

    response = llm.invoke(f"""Generate {n_variants} alternative phrasings of this search query.
Return ONLY the queries, one per line, no numbering.

Original query: {original_query}

Alternative phrasings:""")

    # Split response into individual lines, strip whitespace, filter empty lines
    variants = [line.strip() for line in response.content.strip().split('\n') if line.strip()]
    # Return original query FIRST (most important), then variants
    # [:n_variants] caps variants in case the LLM returned more than requested
    return [original_query] + variants[:n_variants]

def multi_query_search(query: str, vectorstore, k_per_query: int = 5) -> list:
    """Search with multiple query variants, deduplicate, return union of results."""
    queries = expand_query(query)  # [original, variant1, variant2, variant3]

    # Use a dict for deduplication — key = content hash, value = document
    # If the same doc is retrieved by multiple variants, it's stored once
    all_docs = {}
    for q in queries:
        results = vectorstore.similarity_search(q, k=k_per_query)
        for doc in results:
            # MD5 hash of content = fingerprint for deduplication
            # Same content from same doc won't be stored twice
            key = hashlib.md5(doc.page_content.encode()).hexdigest()
            if key not in all_docs:
                all_docs[key] = doc   # Only add if not seen before

    print(f"Found {len(all_docs)} unique docs across {len(queries)} queries")
    # dict.values() returns all stored docs — list() converts to a list
    return list(all_docs.values())

```

---

## 10.7 Contextual Compression

**Tutor's framing:** Contextual compression strips irrelevant sentences from retrieved chunks — saves tokens and reduces noise.

```python
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain.retrievers import ContextualCompressionRetriever

# Problem: Retrieved chunk might be 500 tokens but only 2 sentences are relevant
# Solution: Use LLM to extract only the relevant portion
compressor = LLMChainExtractor.from_llm(ChatOpenAI(model="gpt-4o-mini", temperature=0))

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectorstore.as_retriever(search_kwargs={"k": 5})
)

# Returns only the relevant sentences from each chunk (not full chunks)
compressed_docs = compression_retriever.invoke(
    "What is the return policy for premium members?"
)
for doc in compressed_docs:
    print(doc.page_content)
    # Instead of 500 tokens, you get: "Premium members have 60-day return windows."

```

---

## 10.8 Evaluating Retrieval Quality

**Tutor's framing:** Evaluate retrieval with MRR, nDCG, and human judgment — optimize retrieval before blaming the LLM.

```python
from sklearn.metrics import ndcg_score
import numpy as np

def evaluate_retrieval(
    queries: list[str],
    relevant_doc_ids: list[set[str]],   # Ground truth: which docs should be retrieved per query
    retriever,
    k: int = 10
) -> dict:
    """Evaluate retrieval quality using standard Information Retrieval metrics."""

    precision_scores = []
    recall_scores = []
    ndcg_scores = []

    # Evaluate each query independently, then average
    for query, relevant_ids in zip(queries, relevant_doc_ids):
        # Get top-k results from the retriever
        retrieved = retriever.invoke(query)
        # Use IDs from metadata, or fall back to sequential index string
        retrieved_ids = [d.metadata.get("id", str(i)) for i, d in enumerate(retrieved)][:k]

        # ── Precision@k ────────────────────────────────────────────────
        # Of the K documents we returned, how many were actually relevant?
        # set & set = intersection (docs that are in BOTH retrieved AND relevant)
        relevant_retrieved = set(retrieved_ids) & relevant_ids
        # Denominator is always k (not the intersection size)
        precision = len(relevant_retrieved) / k
        precision_scores.append(precision)

        # ── Recall@k ───────────────────────────────────────────────────
        # Of all relevant documents, what fraction did we retrieve?
        # Numerator: relevant docs we actually found
        # Denominator: ALL relevant docs that exist (the ground truth)
        recall = len(relevant_retrieved) / len(relevant_ids) if relevant_ids else 0
        recall_scores.append(recall)

        # ── NDCG@k ─────────────────────────────────────────────────────
        # Like precision but rewards finding relevant docs at the TOP of the ranking
        # Example: [relevant, irrelevant] scores HIGHER than [irrelevant, relevant]
        # Each position: relevance = 1 if relevant, 0 if not
        relevance_vector = [1 if doc_id in relevant_ids else 0 for doc_id in retrieved_ids]
        # ideal_vector = the best possible ranking (all relevant docs first)
        ideal_vector = sorted(relevance_vector, reverse=True)

        # Skip NDCG calculation if no relevant docs were retrieved at all
        if sum(ideal_vector) > 0:
            # ndcg_score expects 2D arrays: [[scores]] format
            # Compares actual ranking to ideal ranking
            ndcg = ndcg_score([ideal_vector], [relevance_vector])
            ndcg_scores.append(ndcg)

    return {
        f"precision@{k}": np.mean(precision_scores),   # Average over all queries
        f"recall@{k}":    np.mean(recall_scores),
        f"ndcg@{k}":      np.mean(ndcg_scores) if ndcg_scores else 0,
        "total_queries":  len(queries),
    }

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


<!-- gap-section-2026 -->

## 10.9 Next-generation retrieval (2026 supplement)

**Tutor's framing:** BM25 + bi-encoder dense search is the baseline; these improve hard cases.

| Technique | What it solves |
|-----------|----------------|
| **ColBERT / late interaction** | Token-level matching — better for legal/medical exact phrases |
| **SPLADE (learned sparse)** | Neural sparse vectors — hybrid without separate BM25 index |
| **nDCG@k** | Ranking metric for reranker tuning — tie to Chapter 7 eval pipeline |

```python
# nDCG@k — measure reranker quality (higher = better ranking)
import numpy as np
from sklearn.metrics import ndcg_score

true_relevance = [[3, 2, 1, 0, 0]]   # Graded relevance per retrieved doc
predicted_scores = [[0.9, 0.7, 0.5, 0.3, 0.1]]  # Reranker scores
print(f"nDCG@3: {ndcg_score(true_relevance, predicted_scores, k=3):.3f}")

```

**Next:** [Chapter 11 — Structured & Unstructured Data Processing →](11_data_processing.md)