"""Minimal RAG pipeline for interview portfolio — maps to course chapters 5, 9, 10, 15."""

from __future__ import annotations

import time
from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI

from src.config import (
    CHAT_MODEL,
    CHROMA_DIR,
    COLLECTION_NAME,
    DOCS_DIR,
    EMBED_MODEL,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    SIMILARITY_THRESHOLD,
)


def _client() -> OpenAI:
    if not OPENROUTER_API_KEY:
        raise RuntimeError("Set OPENROUTER_API_KEY in labs/golden-rag/.env")
    return OpenAI(base_url=OPENROUTER_BASE_URL, api_key=OPENROUTER_API_KEY)


def embed_texts(texts: list[str]) -> list[list[float]]:
    response = _client().embeddings.create(model=EMBED_MODEL, input=texts)
    return [row.embedding for row in response.data]


def load_documents(docs_dir: Path = DOCS_DIR) -> list[dict]:
    docs: list[dict] = []
    for path in sorted(docs_dir.glob("*.txt")):
        docs.append({"id": path.stem, "source": path.name, "text": path.read_text(encoding="utf-8")})
    return docs


def chunk_documents(documents: list[dict]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=80)
    chunks: list[dict] = []
    for doc in documents:
        for i, text in enumerate(splitter.split_text(doc["text"])):
            chunks.append(
                {
                    "id": f"{doc['id']}_{i}",
                    "source": doc["source"],
                    "text": text,
                }
            )
    return chunks


def get_collection() -> chromadb.Collection:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def build_index(docs_dir: Path = DOCS_DIR) -> int:
    documents = load_documents(docs_dir)
    chunks = chunk_documents(documents)
    if not chunks:
        return 0

    embeddings = embed_texts([c["text"] for c in chunks])
    collection = get_collection()
    collection.upsert(
        ids=[c["id"] for c in chunks],
        embeddings=embeddings,
        documents=[c["text"] for c in chunks],
        metadatas=[{"source": c["source"]} for c in chunks],
    )
    return len(chunks)


def retrieve(question: str, k: int = 4) -> list[dict]:
    query_embedding = embed_texts([question])[0]
    collection = get_collection()
    result = collection.query(query_embeddings=[query_embedding], n_results=k)

    hits: list[dict] = []
    for doc_id, doc, meta, distance in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        if distance is not None and distance > SIMILARITY_THRESHOLD:
            continue
        hits.append(
            {
                "chunk_id": doc_id,
                "source": meta.get("source", "unknown"),
                "text": doc,
                "distance": distance,
            }
        )
    return hits


def rag_query(question: str) -> dict:
    t0 = time.perf_counter()
    chunks = retrieve(question)
    retrieve_ms = (time.perf_counter() - t0) * 1000

    if not chunks:
        return {
            "answer": "I don't have enough information in the knowledge base to answer that.",
            "sources": [],
            "retrieve_ms": retrieve_ms,
            "generate_ms": 0.0,
        }

    context = "\n\n".join(
        f"[{h['source']} | {h['chunk_id']}]\n{h['text']}" for h in chunks
    )
    system = (
        "Answer ONLY using the context below. Cite sources by filename. "
        "If the context is insufficient, say you don't know."
    )
    user = f"Context:\n{context}\n\nQuestion: {question}"

    t1 = time.perf_counter()
    completion = _client().chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    generate_ms = (time.perf_counter() - t1) * 1000

    return {
        "answer": completion.choices[0].message.content or "",
        "sources": [{"chunk_id": h["chunk_id"], "source": h["source"]} for h in chunks],
        "retrieve_ms": round(retrieve_ms, 1),
        "generate_ms": round(generate_ms, 1),
    }
