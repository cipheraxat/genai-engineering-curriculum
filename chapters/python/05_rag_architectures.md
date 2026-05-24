# Chapter 5: RAG Architectures & Embedding Techniques

> **Your tutor's note:** RAG (Retrieval-Augmented Generation) is the backbone of enterprise GenAI in 2026. Instead of baking company knowledge into model weights, you retrieve fresh documents at query time and inject them into the prompt. This chapter teaches indexing, chunking, embeddings, advanced retrieval patterns, and the production issues that separate demos from shipped systems.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §5.1 | Why RAG? | The core problem RAG solves — and why fine-tuning is not the answer for company knowledge |
| §5.2 | RAG Pipeline Flow | Indexing vs query pipelines, reranking, and the production stages beyond basic vector search |
| §5.3 | Basic RAG Pipeline | End-to-end LangChain example — your first working RAG |
| §5.4 | Production RAG with Citations | Source citations and confidence scores for enterprise trust |
| §5.5 | Advanced RAG Patterns | Hybrid search, multi-query, parent-doc, CRAG, and agentic routing |
| §5.6 | Embedding Techniques | Models, cosine similarity, fine-tuning, and Matryoshka dimensions |
| §5.7 | Chunking Strategies | Fixed, recursive, semantic, and structure-aware splitting |
| §5.8 | RAG Evaluation Metrics | Precision@k, recall, and end-to-end accuracy before you ship |
| §5.9 | Production Issues | Stale indexes, bad retrieval, latency, security, and monitoring |

**Prerequisites:** Chapter 1 (Python async/Pydantic), Chapter 3 (LangChain LCEL), Chapter 4 (MCP for tool-connected RAG).




**In production today:** RAG is the default operating mode for enterprise AI — not an experiment. Teams combine hybrid retrieval (semantic + keyword), cross-encoder reranking, metadata ACL filters, and eval frameworks (RAGAS) before shipping. GraphRAG and agentic RAG extend the pattern for complex knowledge bases. Provenance and citations are table stakes, not premium features.

**Checkpoint:** Build a RAG pipeline that indexes 10 documents, retrieves with hybrid search, reranks to top-3, and returns an answer with source citations. Then break it on purpose — wrong chunk size, no reranking — and observe the quality drop.

---

## 5.1 Why RAG? (The Core Problem)

**Tutor's framing:** RAG is the default enterprise pattern in 2026 — not fine-tuning — because company knowledge changes daily and must be traceable. If the model wasn't trained on your data, retrieval is how you give it access.

```
Without RAG:
User: "What is our Q4 refund policy?"
LLM: "I don't have access to your company's refund policy." ✗

With RAG:
1. Embed "What is our Q4 refund policy?"
2. Search vector DB → finds your policy doc chunk
3. Send: "Context: [refund policy text]\n\nQuestion: What is the Q4 refund policy?"
4. LLM: "Based on your policy, refunds must be requested within 30 days..." ✓
```

## 5.2 RAG Pipeline Flow

**Tutor's framing:** Think of RAG as two pipelines sharing one vector store: indexing (offline, when docs change) and querying (online, every request). Production teams add hybrid search, reranking, and ACL filters after the basic loop works.

A production RAG system has **two pipelines** that share the same embedding model and metadata schema.

### Indexing pipeline (offline / on document change)

```
Raw sources (PDF, HTML, DB, Slack, …)
  → [Load & parse]        extract text; OCR for scans; preserve structure
  → [Clean & normalize]   strip boilerplate, fix encoding, dedupe near-identical pages
  → [Chunk]               split into retrieval units; attach metadata (source, page, ACL)
  → [Embed]               batch API calls; same model + dimensions as query time
  → [Upsert vector DB]    store vector + payload + metadata filters
  → [Optional: sparse index]  BM25 / Elasticsearch for hybrid search
```

Run indexing when documents are added, updated, or deleted. For large corpora, use **incremental updates** (hash each source file; re-embed only changed chunks) instead of full rebuilds.

### Query pipeline (every user request)

```
User question
  → [Optional: query rewrite]     Multi-Query, HyDE, or conversational history → standalone query
  → [Embed query]                 MUST use the same embedding model as indexing
  → [Retrieve Top-K]              dense, sparse, or hybrid; metadata filters (team, date, ACL)
  → [Optional: rerank]            cross-encoder scores query vs each candidate → keep top 3–5
  → [Optional: grade / CRAG]      LLM judges relevance; drop bad chunks or trigger web fallback
  → [Assemble context]            format chunks + citations; respect LLM context budget
  → [Generate answer]             grounded prompt, temperature=0, cite sources
  → [Optional: validate]          faithfulness check, block if answer not supported by context
```

```python
# Minimal mental model — two entry points, one vector store
INDEXING:  documents → chunk → embed → vectorstore.add()
QUERYING:  question → embed → vectorstore.search(k) → prompt(context, question) → LLM

```

**Production additions** most teams add after the basic loop: hybrid retrieval, reranking, access-control filters on metadata, and logging of query + retrieved chunk IDs for debugging.

### Reranking (recommended in production)

Vector search is fast but approximate. A **cross-encoder reranker** scores each `(query, chunk)` pair jointly and often improves precision@3 more than raising `k` alone.

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

# Step 1: retrieve more candidates than you will send to the LLM (recall)
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 20})

# Step 2: rerank down to the best few (precision)
reranker = CrossEncoderReranker(
    model=HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"),
    top_n=3,  # Only these 3 chunks go into the prompt
)
retriever = ContextualCompressionRetriever(
    base_compressor=reranker,
    base_retriever=base_retriever,
)
# Query "premium member return window" might rank a vague chunk at #8 in vector search
# but reranker pushes the exact "60-day returns" chunk into the top 3

```

---

## 5.3 Basic RAG Pipeline (End-to-End)

**Tutor's framing:** This is your first working RAG — index once, query many times. Study the LCEL pipe syntax (`retriever | format | prompt | llm`); you'll see this pattern everywhere in LangChain codebases.

```python
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ════════════════════════════════════════════════════════════════════
# STEP 1: INDEXING — happens ONCE when the app starts (or when docs change)
# ════════════════════════════════════════════════════════════════════

documents = [
    "Our Q4 refund policy allows returns within 30 days with receipt.",
    "Premium members get 60-day returns with no questions asked.",
    "Refunds are processed within 5-7 business days to original payment method.",
    "Items marked 'Final Sale' cannot be returned or exchanged.",
    "Digital products (software licenses, downloads) are non-refundable.",
]

# RecursiveCharacterTextSplitter splits text by trying paragraph breaks (\n\n)
# first, then sentence breaks (\n), then words — ensuring semantic coherence
# chunk_overlap=50: last 50 chars of one chunk repeat at the start of the next
# This prevents losing context that spans chunk boundaries
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=50)
# create_documents() wraps each text string in a Document object with metadata
chunks = splitter.create_documents(documents)
print(f"Created {len(chunks)} chunks")  # → 5 chunks (small docs = 1 chunk each)

# OpenAIEmbeddings calls the API to convert each chunk to a 1536-dim vector
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# FAISS.from_documents: embeds all chunks AND stores them in a FAISS index
# FAISS is a local in-memory vector store (no external DB needed for small datasets)
vectorstore = FAISS.from_documents(chunks, embeddings)

# as_retriever() wraps the vectorstore in LangChain's Retriever interface
# k=3: return the 3 most similar documents for each query
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ════════════════════════════════════════════════════════════════════
# STEP 2: QUERYING — happens for EVERY user request
# ════════════════════════════════════════════════════════════════════

# Grounding prompt: tells the LLM to ONLY use the retrieved context
# "I don't have that information" prevents hallucination when docs don't cover the topic
prompt = ChatPromptTemplate.from_template("""
You are a helpful customer service assistant. Answer based ONLY on the context below.
If the answer isn't in the context, say "I don't have that information."

Context:
{context}

Question: {question}

Answer:""")

def format_docs(docs):
    # Convert list of Document objects → a single formatted string
    # The LLM sees this as the "context" in the prompt
    return "\n".join(f"- {d.page_content}" for d in docs)

# Build the RAG chain using LCEL (pipe syntax):
# 1. Dict creates a RunnableParallel — both keys computed in parallel
#    "context": invoke() → retriever retrieves docs → format_docs formats them
#    "question": RunnablePassthrough() passes the original question through unchanged
# 2. | prompt — fills {context} and {question} in the template
# 3. | ChatOpenAI — sends filled prompt to GPT-4o
# 4. | StrOutputParser — extracts the text string from the response
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | ChatOpenAI(model="gpt-4o", temperature=0)  # temperature=0: deterministic answers
    | StrOutputParser()
)

# Test it — the question is embedded, matched to docs, injected into prompt, then answered
answer = rag_chain.invoke("How long do premium members have to return items?")
# Retrieval finds: "Premium members get 60-day returns with no questions asked."
# → "Premium members get 60 days to return items, with no questions asked."

answer2 = rag_chain.invoke("Can I return a software license?")
# Retrieval finds: "Digital products (software licenses, downloads) are non-refundable."
# → "No, digital products including software licenses are non-refundable."

answer3 = rag_chain.invoke("What's your shipping policy?")
# No relevant docs found (shipping not in our knowledge base)
# → "I don't have that information."  (Grounding prompt prevents hallucination)

```

---

## 5.4 Production RAG with Source Citations

**Tutor's framing:** Enterprise users and auditors ask "where did this answer come from?" Citations and confidence scores turn a demo chatbot into a trustworthy knowledge assistant.

```python
from langchain_core.documents import Document
from pydantic import BaseModel

# Structured response: makes it easy to display sources in the UI
class RagResponse(BaseModel):
    answer: str
    sources: list[str]           # List of document sources cited
    confidence: str              # "high" | "medium" | "low" based on retrieval score

def rag_with_citations(question: str, retriever) -> RagResponse:
    """RAG that returns answer WITH source citations."""
    # retriever.invoke() performs the embedding + vector search
    docs = retriever.invoke(question)

    # If no relevant documents found, return a safe "don't know" response
    # Never generate an answer without any grounding context
    if not docs:
        return RagResponse(
            answer="I couldn't find relevant information in the knowledge base.",
            sources=[],
            confidence="low"
        )

    # Build labeled context: tell the LLM which source each piece comes from
    context_parts = []
    sources = []
    for i, doc in enumerate(docs):
        # .get("source", f"Document {i+1}") — use fallback if metadata missing
        source = doc.metadata.get("source", f"Document {i+1}")
        # Label each chunk: [Source 1: policy.pdf]\nContent here...
        context_parts.append(f"[Source {i+1}: {source}]\n{doc.page_content}")
        sources.append(source)
    context = "\n\n".join(context_parts)  # Combine all labeled chunks

    # Generate the answer, instructing the LLM to cite source numbers
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    response = llm.invoke([{
        "role": "system",
        "content": "Answer the question based ONLY on the provided sources. Cite source numbers."
        # "Cite source numbers" → LLM will say "According to [Source 1]..." making it traceable
    }, {
        "role": "user",
        "content": f"Sources:\n{context}\n\nQuestion: {question}"
    }])

    # Assess confidence from retrieval similarity scores
    # doc.metadata["score"] = cosine similarity (0-1) from the vector search
    # .get("score", 0.5) uses 0.5 as default if score wasn't stored in metadata
    avg_score = sum(doc.metadata.get("score", 0.5) for doc in docs) / len(docs)
    confidence = "high" if avg_score > 0.8 else "medium" if avg_score > 0.6 else "low"

    return RagResponse(
        answer=response.content,
        sources=list(set(sources)),  # set() deduplicates — same doc cited twice → appears once
        confidence=confidence
    )

```

---

## 5.5 Advanced RAG Patterns

**Tutor's framing:** Basic vector search fails on real queries — ambiguous phrasing, exact SKU matches, or questions spanning multiple sections. These patterns (hybrid, multi-query, parent-doc, CRAG, agentic) are how teams fix that in production.

### a) Hybrid Search (Dense + Sparse) — Best of Both Worlds

```python
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

# Dense retriever: uses embedding similarity — understands meaning/semantics
# "car" and "automobile" are close in vector space even though they're different words
dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# BM25 (Sparse) retriever: classic keyword-based ranking
# Great for exact matches: product codes (LAP-001), names, technical terms
# Uses term frequency to score — how many times does "refund" appear in this doc?
bm25_retriever = BM25Retriever.from_documents(chunks, k=5)

# EnsembleRetriever: runs BOTH retrievers, then merges results using Reciprocal Rank Fusion
# weights=[0.4, 0.6] means: 40% contribution from BM25 + 60% from dense
# The final ranking combines both signals: exact keyword match AND semantic similarity
hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, dense_retriever],
    weights=[0.4, 0.6]  # Tune these based on your domain's needs
)

# Why hybrid beats either alone:
# Query: "Q4 2024 refund policy"
#   BM25: finds docs with "Q4", "2024", "refund", "policy" (exact words)
#   Dense: finds docs about "returns", "money back", "quarter 4" (semantic matches)
#   Hybrid: gets BOTH the exact-match AND the semantic results
docs = hybrid_retriever.invoke("Q4 refund policy for software products")

```

### b) Multi-Query RAG — Combat Query Ambiguity

```python
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_openai import ChatOpenAI

# Problem: A single query embedding may miss relevant documents that use different phrasing
# Example: "How do cells make energy?" vs "ATP synthesis in mitochondria" — same topic, different words
# Solution: Use an LLM to generate MULTIPLE phrasings of the query, search with all of them

multi_retriever = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    # temperature=0.5: some creativity to generate diverse query variants
    # (temperature=0 would generate nearly identical variants — defeats the purpose)
    llm=ChatOpenAI(model="gpt-4o-mini", temperature=0.5)
)

# When you invoke, MultiQueryRetriever:
# 1. Uses the LLM to rewrite "How do cells make energy?" into 3 variants
# 2. Runs each variant as a separate embedding search
# 3. Takes the UNION of all results (deduplicates by content)
# Generated variants for "How do cells make energy?":
# → "ATP production process in cells"
# → "cellular respiration and energy metabolism"
# → "mitochondria energy generation mechanism"
# Each searches k=3 docs → union → up to 9 unique docs (minus duplicates)

docs = multi_retriever.invoke("How do cells make energy?")
print(f"Found {len(docs)} unique documents across all query variants")
# Typically finds more relevant docs than a single query would

```

### c) Parent Document Retriever — Precise Search, Full Context

```python
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore

# Core insight: there's a tension between chunk size for search vs. chunk size for reading
# SMALL chunks: better embedding quality (focused meaning) → better search precision
# LARGE chunks: more context for the LLM → better answer quality
# ParentDocumentRetriever gives you BOTH by storing two sizes and linking them

# Large chunks (2000 chars): these become the "parents" — full context for the LLM
parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)
# Small chunks (400 chars): these are embedded and searched — more precise matching
child_splitter = RecursiveCharacterTextSplitter(chunk_size=400)

# docstore: separate key-value store for parent documents (the large chunks)
# InMemoryStore: dev only. Production: use RedisStore or MongoDBDocstore
docstore = InMemoryStore()
retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,         # Vector DB stores embeddings of SMALL child chunks
    docstore=docstore,               # Key-value store holds the LARGE parent chunks
    child_splitter=child_splitter,   # Used to create the searchable small chunks
    parent_splitter=parent_splitter  # Used to create the context-rich large chunks
)

# add_documents: automatically creates both parent and child chunks and stores them
retriever.add_documents(documents)

# When you invoke:
# 1. Query is embedded and matched against CHILD chunk vectors (precise)
# 2. LangChain looks up which PARENT document the matching child belongs to
# 3. Returns the PARENT document (large, context-rich) — not the child
results = retriever.invoke("Q4 refund policy")
# Returns 2000-char parent even though the 400-char child matched the query
# LLM gets much more context → better, more nuanced answers

```

### d) Corrective RAG (CRAG) — Validate Before Answering

```python
from langchain_openai import ChatOpenAI
from enum import Enum

# Enum: strongly-typed set of allowed values
# Prevents typos like "relevent" or comparing against wrong strings
# str + Enum: each value IS a string, so you can compare directly with string returns
class DocumentRelevance(str, Enum):
    RELEVANT = "relevant"
    IRRELEVANT = "irrelevant"
    AMBIGUOUS = "ambiguous"

def grade_document(question: str, document: str) -> DocumentRelevance:
    """Use LLM as a judge to score document relevance.
    Returns one of: RELEVANT, IRRELEVANT, AMBIGUOUS
    """
    # gpt-4o-mini: cheaper model for classification tasks (no need for gpt-4o quality)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)  # Deterministic: same input → same grade
    response = llm.invoke([{
        "role": "system",
        "content": """Grade if the document is relevant to the question.
        Return exactly one word: 'relevant', 'irrelevant', or 'ambiguous'"""
        # "exactly one word" minimizes parsing complexity — we just read the response directly
    }, {
        "role": "user",
        "content": f"Question: {question}\n\nDocument: {document}"
    }])
    # .strip() removes any trailing newlines; .lower() normalizes case
    return response.content.strip().lower()

def corrective_rag(question: str, retriever, web_search_tool) -> str:
    """CRAG: retrieve → grade each doc → fallback to web if none are relevant."""
    docs = retriever.invoke(question)  # Standard vector search

    relevant_docs = []
    needs_web_search = False

    # GRADE each retrieved doc individually — not all retrieved docs are actually relevant
    # This is the "corrective" part: we verify before generating
    for doc in docs:
        relevance = grade_document(question, doc.page_content)
        if relevance == DocumentRelevance.RELEVANT:
            relevant_docs.append(doc)  # Keep: this doc will ground the answer
        elif relevance == DocumentRelevance.IRRELEVANT:
            needs_web_search = True    # At least one irrelevant doc → our KB is insufficient

    # If our knowledge base doesn't have good answers, fall back to web search
    if needs_web_search or not relevant_docs:
        # Rewrite the query for web search (removes conversational tone)
        rewritten_query = rewrite_query_for_web(question)
        web_docs = web_search_tool.invoke(rewritten_query)   # Tavily, Bing, etc.
        relevant_docs.extend(web_docs)   # Add web results to the pool

    if not relevant_docs:
        # Even after web search, nothing useful found — don't hallucinate
        return "I couldn't find reliable information to answer this question."

    return generate_answer(question, relevant_docs)

def rewrite_query_for_web(question: str) -> str:
    """Transform conversational question → terse web search query."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return llm.invoke([{
        "role": "user",
        # "no question words" converts "How do I reset my password?" → "password reset steps"
        # Web search engines prefer keyword-style queries over natural questions
        "content": f"Convert to a web search query (no question words):\n\n{question}"
    }]).content

```

### e) Agentic RAG — Router Pattern

```python
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

# Different knowledge sources for different topics
tech_vectorstore = load_vectorstore("technical_docs")
hr_vectorstore = load_vectorstore("hr_policies")
finance_vectorstore = load_vectorstore("financial_reports")

@tool
def search_technical_docs(query: str) -> str:
    """Search technical documentation, API references, and engineering specs.
    Use for: API usage, implementation details, technical specifications."""
    docs = tech_vectorstore.similarity_search(query, k=3)
    return "\n\n".join(d.page_content for d in docs)

@tool
def search_hr_policies(query: str) -> str:
    """Search HR policies, benefits, and workplace guidelines.
    Use for: PTO, benefits, code of conduct, performance reviews."""
    docs = hr_vectorstore.similarity_search(query, k=3)
    return "\n\n".join(d.page_content for d in docs)

@tool
def search_financial_data(query: str) -> str:
    """Search financial reports, budgets, and forecasts.
    Use for: revenue, costs, budgets, financial KPIs."""
    docs = finance_vectorstore.similarity_search(query, k=3)
    return "\n\n".join(d.page_content for d in docs)

# Agent automatically routes to the right knowledge base
agent = create_react_agent(
    ChatOpenAI(model="gpt-4o"),
    [search_technical_docs, search_hr_policies, search_financial_data]
)

# "What's the API rate limit?" → agent calls search_technical_docs
# "How many vacation days do I get?" → agent calls search_hr_policies
# "What was Q3 revenue?" → agent calls search_financial_data

```

---

## 5.6 Embedding Techniques

**Tutor's framing:** Embeddings define what "similar" means in your search. Model choice, dimension size, and domain fine-tuning directly affect retrieval quality — often more than prompt tuning.

**What are embeddings?** Dense vector representations where similar meanings are close in vector space.

```python
from openai import OpenAI
import numpy as np

client = OpenAI()

def embed(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts — more efficient than embedding one by one."""
    # Pass the ENTIRE list as 'input' — OpenAI processes all in one API call
    # This is ~10x cheaper and faster than calling embeddings.create() for each text
    response = client.embeddings.create(
        model="text-embedding-3-small",   # 1536-dimensional embedding
        input=texts                        # List of strings → batch processing
    )
    # response.data is a list of Embedding objects, one per input text
    # Each .embedding is a list of 1536 floats (the actual vector)
    return [item.embedding for item in response.data]

def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Measure how similar two embedding vectors are.
    Returns: 1.0 = identical, 0.0 = unrelated, -1.0 = opposite
    """
    # np.array converts Python list → numpy array (required for math operations)
    a, b = np.array(a), np.array(b)
    # Cosine similarity formula: (A · B) / (||A|| × ||B||)
    # np.dot: dot product (sum of element-wise products)
    # np.linalg.norm: magnitude (length) of the vector
    # Dividing by magnitudes normalizes for vector length — only direction matters
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# Demonstrate semantic relationships in embedding space
vecs = embed(["king", "queen", "bicycle", "car"])
# In embedding space, similar concepts cluster together
print(f"king ↔ queen: {cosine_similarity(vecs[0], vecs[1]):.3f}")   # ~0.85 (both royalty)
print(f"king ↔ bicycle: {cosine_similarity(vecs[0], vecs[2]):.3f}") # ~0.15 (unrelated)
print(f"bicycle ↔ car: {cosine_similarity(vecs[2], vecs[3]):.3f}")  # ~0.75 (both vehicles)

# For semantic search: query and documents are embedded into the SAME space
# "find me information about refund policies" and "return policy allows 30-day returns"
# will have high cosine similarity even though they don't share many words
query_emb = embed(["find me information about refund policies"])
doc_emb = embed(["passage: Our return policy allows 30-day returns"])
# → Vector search finds this document because both embeddings are semantically close

```

### When embeddings fail

```python
# Problem 1: Mismatch between query and document style
# Query: "What's the timeout for API calls?" (casual)
# Doc: "The HTTP request timeout parameter is configurable" (formal)
# Solution: Use instruction-tuned embedding models (e.g., "text-embedding-3-large")

# Problem 2: Short queries vs. long documents
# Short query → very different vector from long doc
# Solution: Parent Document Retriever (search summaries, return full docs)

# Problem 3: Domain-specific terminology
# Medical: "MI" = myocardial infarction, "MI" = machine intelligence elsewhere
# Solution: Fine-tune embeddings on domain data using sentence-transformers

from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

# Fine-tune on domain pairs (label = 1 for similar, 0 for dissimilar)
model = SentenceTransformer("all-MiniLM-L6-v2")
train_examples = [
    InputExample(texts=["MI treatment", "myocardial infarction therapy"], label=1.0),
    InputExample(texts=["MI treatment", "machine intelligence training"], label=0.0),
]
train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)
train_loss = losses.CosineSimilarityLoss(model)
model.fit(train_objectives=[(train_dataloader, train_loss)], epochs=3)

```

**Model Comparison:**
| Model | Dims | Speed | Quality | Cost | Best For |
|---|---|---|---|---|---|
| `text-embedding-3-small` | 1536 | Fast | Good | $0.02/1M | General use, cost-conscious |
| `text-embedding-3-large` | 3072 | Slower | Best | $0.13/1M | Quality-critical apps |
| `all-MiniLM-L6-v2` (local) | 384 | Very fast | OK | Free | Dev/prototyping |
| `bge-large-en-v1.5` (local) | 1024 | Fast | Great | Free | Self-hosted production |
| Cohere `embed-v3` | 1024 | Fast | Great | $0.10/1M | Multilingual |

**Dimensionality Reduction (Matryoshka embeddings):**
```python
# text-embedding-3-large supports truncation without quality loss (Matryoshka training)
response = client.embeddings.create(
    model="text-embedding-3-large",
    input=["Hello world"],
    dimensions=256  # Reduce from 3072 → 256 (saves 12x storage, minimal quality loss)
)
# Use smaller dimensions for: faster search, less memory, cheaper storage
# Use full dimensions for: maximum quality on challenging semantic tasks

```

---

## 5.7 Chunking Strategies

**Tutor's framing:** Bad chunks = bad retrieval, no matter how good your LLM is. Chunk size, overlap, and structure-aware splitting are the highest-leverage RAG tuning knobs after embedding model selection.

The chunking strategy has a huge impact on retrieval quality. Poorly chunked docs = irrelevant results.

```python
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    TokenTextSplitter
)

# Strategy 1: Fixed-size character splits — simple but low quality
# Blindly splits every 500 characters regardless of sentence/paragraph boundaries
# Often cuts mid-sentence: "The return pol" / "icy allows 30 days" → broken context
splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50, separator="\n")

# Strategy 2: Recursive splits — ✅ RECOMMENDED default for most use cases
# Tries each separator in order until the chunk fits under chunk_size
# separators priority: paragraph break → line break → sentence → word → character
# This preserves natural text boundaries much better than fixed-size splits
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,   # Max characters per chunk
    chunk_overlap=200, # Last 200 chars of one chunk repeat at start of next (prevents context loss)
    separators=["\n\n", "\n", ". ", " ", ""]  # Try these in order
)

# Strategy 3: Token-based — use when you need EXACT token budgets
# Counts actual tokens (not characters) so you never accidentally exceed model limits
# Useful for: embedding models with 512-token limits, or LLM context management
splitter = TokenTextSplitter(
    model_name="gpt-4o",  # Use this model's tokenizer for counting
    chunk_size=512,        # Exactly 512 tokens per chunk (not characters)
    chunk_overlap=50       # 50 token overlap between adjacent chunks
)

# Strategy 4: Structure-aware — best for Markdown/HTML documentation
# Splits on header boundaries so each chunk represents one logical section
# Also stores the header hierarchy as metadata (useful for filtering later)
md_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[
        ("#", "h1"),    # H1 headers become metadata: doc.metadata["h1"] = "Chapter Title"
        ("##", "h2"),   # H2: doc.metadata["h2"] = "Section Name"
        ("###", "h3"),  # H3: doc.metadata["h3"] = "Subsection Name"
    ]
)
md_docs = md_splitter.split_text(markdown_content)
# Each chunk preserves header context in metadata:
# {"content": "Install with pip install...", "metadata": {"h1": "Installation", "h2": "Quick Start"}}
# → Allows filtering: "only search the Installation section"

# Strategy 5: Semantic chunking — highest quality, highest cost
# Uses embeddings to detect where the meaning changes significantly
# Each chunk is about ONE topic (no topic mixing within a chunk)
from langchain_experimental.text_splitter import SemanticChunker

semantic_splitter = SemanticChunker(
    OpenAIEmbeddings(),
    # "percentile" mode: compare each sentence's embedding to its neighbors
    # Split when the cosine distance exceeds the Nth percentile of all distances
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=95  # Split only at the top 5% most significant meaning shifts
)
# Most expensive (makes many embedding API calls) but produces the cleanest semantic chunks

# Strategy 6: Agentic chunking — LLM decides where to split
# Prompt: "Identify natural section boundaries in this document and split accordingly"
# Use when document structure is complex/unusual and other strategies fail

```

**Chunking Rule of Thumb:**
- Chunk size < 200 tokens → too fragmented, context is lost
- Chunk size > 2000 tokens → too large, precision suffers
- **Sweet spot: 500-1000 tokens** with 10-20% overlap
- Always inspect your chunks! Read the first and last few to verify quality

---

## 5.8 RAG Evaluation Metrics

**Tutor's framing:** Measure retrieval before you measure generation. Precision@k and recall tell you if the right docs reach the LLM — Chapter 7 goes deeper with RAGAS, but these basics are your first sanity check.

```python
# Before shipping a RAG system, measure ALL of these metrics

# 1. Retrieval Precision@K: "Of the top K results, what fraction are actually relevant?"
# Retrieved 5 docs, 3 are relevant → precision@5 = 3/5 = 0.6
# Higher precision = fewer irrelevant docs injected into the prompt
def precision_at_k(retrieved: list[str], relevant: set[str], k: int = 5) -> float:
    # set(retrieved[:k]): top-K retrieved doc IDs as a set
    # & operator: intersection — docs that appear in BOTH sets
    return len(set(retrieved[:k]) & relevant) / k  # Divide by K (not by intersection size)

# 2. Retrieval Recall@K: "Of all relevant docs, what fraction did we find?"
# 5 relevant docs exist, we retrieved 3 → recall = 3/5 = 0.6
# Higher recall = fewer relevant docs missed (less information the LLM might need)
def recall(retrieved: list[str], relevant: set[str]) -> float:
    # Numerator: how many of the relevant docs we found
    # Denominator: total number of relevant docs (the "ground truth")
    return len(set(retrieved) & relevant) / len(relevant)

# 3. Answer Faithfulness: does the LLM answer only use retrieved context?
# → Use RAGAS framework (covered in detail in Chapter 7)

# 4. End-to-end accuracy: simple but effective quick test
test_cases = [
    {"q": "How long for premium member returns?", "expected": "60 days"},
    {"q": "Are digital downloads refundable?", "expected": "no"},
    {"q": "Shipping policy?", "expected": "don't know"},   # Tests graceful "I don't know"
]

correct = 0
for case in test_cases:
    # .lower() for case-insensitive comparison
    answer = rag_chain.invoke(case["q"]).lower()
    # Substring check: expected phrase just needs to appear somewhere in the answer
    # "60 days" appearing in "Premium members get 60 days to return items" → correct
    if case["expected"].lower() in answer:
        correct += 1
print(f"Accuracy: {correct}/{len(test_cases)} = {correct/len(test_cases):.0%}")

```

---

## 5.9 Production Issues & How to Handle Them

**Tutor's framing:** This is where RAG demos die — stale indexes, wrong chunks retrieved, hallucinations despite context, and runaway API costs. Bookmark this section; you'll reference it on every production RAG project.

What works in a notebook often breaks in production. Below are the most common failure modes and practical fixes.

| Symptom | Likely cause | What to do |
|--------|--------------|------------|
| Answers are wrong but sound confident | Retrieved chunks are irrelevant; LLM fills gaps | Hybrid search + rerank; lower temperature; grounding + "I don't know"; CRAG grading |
| "I don't know" too often | Chunks too small, wrong overlap, or strict score threshold | Inspect chunks manually; tune chunk size/overlap; retrieve higher `k` then rerank |
| Same question, different answers | Non-deterministic LLM or unstable retrieval | `temperature=0`; fixed `k`; cache frequent queries |
| Slow responses (>3s) | Serial embed + LLM calls; huge context | Cache query embeddings; rerank top-20 not top-100; async indexing; smaller embed model |
| Stale answers after doc update | Index not refreshed | Event-driven re-index on publish; version metadata; TTL + nightly sync job |
| Works in dev, fails in prod | FAISS in memory vs managed DB; different embed model | Same vector DB + embed model in all envs; integration tests on retrieval |
| PII or wrong tenant data returned | No metadata filters on search | Store `tenant_id`, `acl` in chunk metadata; filter every query |
| Costs spike | Re-embedding full corpus; huge `k`; large context | Incremental index; Matryoshka dims; batch embed; cap context tokens |

### 1. Poor retrieval quality

**Signals:** low user thumbs-down, low precision@k on a golden set, answers that ignore obvious policy text.

**Fixes:**
- **Chunking:** use structure-aware splits for docs (Markdown/PDF headings); 500–1000 tokens with 10–20% overlap (see §5.7).
- **Hybrid search:** combine BM25 + dense when queries include SKUs, dates, or policy numbers (see §5.5a).
- **Reranking:** retrieve `k=15–20`, rerank to top 3–5 (see §5.2).
- **Metadata:** index `source`, `page`, `updated_at`, `product_line` — filter before or after vector search.

```python
# Metadata-filtered retrieval — only search HR docs for HR questions
retriever = vectorstore.as_retriever(
    search_kwargs={
        "k": 10,
        "filter": {"department": "hr", "status": "published"},
    }
)

```

### 2. Stale or inconsistent knowledge base

**Signals:** users cite outdated PDFs; answers contradict the live wiki.

**Fixes:**
- Store `content_hash` and `updated_at` on each chunk; on source change, delete old vectors for that `doc_id` and upsert new ones.
- Never mix embedding models in one index — plan a **full re-embed** when switching models.
- Expose document version or "last indexed" in the UI so support can explain mismatches.

```python
def upsert_document(doc_id: str, text: str, vectorstore, splitter, embeddings):
    """Replace all chunks for one logical document."""
    vectorstore.delete(filter={"doc_id": doc_id})  # API varies by vendor (Qdrant, Pinecone, pgvector)
    chunks = splitter.create_documents([text], metadatas=[{"doc_id": doc_id}] * 1)
    vectorstore.add_documents(chunks)  # Re-embed and insert fresh vectors

```

### 3. Latency and cost at scale

**Signals:** p95 latency grows with corpus size; embedding API bills dominate.

**Fixes:**
- **Batch indexing:** embed 64–256 chunks per API call, not one-by-one.
- **Query cache:** cache `(normalized_query → embedding)` for FAQ-style traffic.
- **Cheaper embed model** for first-stage retrieval; reserve large models for reranking or generation only.
- **Matryoshka dimensions:** store 256-dim vectors if quality holds (see §5.6).
- **Separate read path:** vector DB tuned for search; object store for full document text.

### 4. Hallucination and untraceable answers

**Signals:** numbers or policies not present in source docs; no citations in UI.

**Fixes:**
- Grounding prompt + refuse when context is empty (see §5.3).
- **Citations** in structured output (see §5.4).
- **CRAG:** grade chunks before generation (see §5.5d).
- Log `retrieved_chunk_ids` with every answer for audit.

### 5. Document ingestion failures

**Signals:** tables become gibberish; footers repeated in every chunk; scanned PDFs empty.

**Fixes:**
- Use layout-aware parsers (Unstructured, Docling, Azure Document Intelligence) for PDFs.
- OCR for scanned pages; strip headers/footers in a clean step before chunking.
- Validate: reject chunks under 50 chars or over max token limit; sample 1% for human QA.

### 6. Security, compliance, and multi-tenancy

**Signals:** user A sees user B's uploads; regulated data in logs.

**Fixes:**
- Enforce **ACL filters** on every retrieval query, not only at upload time.
- Redact PII before embedding if policy requires; never log full retrieved text in production.
- Separate indexes per tenant for strict isolation, or shared index with mandatory `tenant_id` filter.

### 7. Monitoring and continuous improvement

Log per request (avoid logging secrets/PII):

```python
def log_rag_request(question: str, docs: list, answer: str, latency_ms: float):
    record = {
        "question": question[:500],
        "chunk_ids": [d.metadata.get("chunk_id") for d in docs],
        "scores": [d.metadata.get("score") for d in docs],
        "answer_len": len(answer),
        "latency_ms": latency_ms,
        "had_context": len(docs) > 0,
    }
    # Ship to your observability stack; review low-score / no-context queries weekly

```

Build a **golden dataset** (50–200 question–answer–source triples). On each pipeline change, re-run precision@k and end-to-end accuracy (§5.8) before deploy.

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

```python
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
