# Golden RAG lab

End-to-end portfolio project aligned with the [Golden RAG lab path](../../chapters/index.html#golden-rag-path) and interview capstone in [Chapter 21 §21.6](../../chapters/python/21_enterprise_usecases.md#216-system-design-capstone-multi-tenant-rag-at-10m-documents).

Build this once; reuse the narrative in system design and RAG deep-dive interviews.

## Chapter map

| Step | Course chapter | This repo |
|------|----------------|-----------|
| Ingest | Ch 11 | `data/sample_docs/` |
| Chunk + embed | Ch 5 | `src/pipeline.py` → `build_index()` |
| Store | Ch 9 | ChromaDB under `storage/chroma/` |
| Hybrid + rerank | Ch 10 | Keyword boost in `retrieve()` (starter); extend with BM25 |
| Eval | Ch 7 | `eval/golden.jsonl` + `scripts/03_eval.py` |
| CI gate | Ch 16 | Add GitHub Action that runs `03_eval.py` on PRs |
| Trace | Ch 17 | Log `retrieved_ids` + latency in `rag_query()` |
| API | Ch 15 | `api/main.py` |
| Citations UI | Ch 12 | Return `sources` from `/ask` |

## Setup

```bash
cd labs/golden-rag
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add OPENROUTER_API_KEY from https://openrouter.ai/keys
```

## Run (happy path)

```bash
# 1) Build vector index from sample docs
python scripts/01_build_index.py

# 2) Ask a question (CLI)
python scripts/02_ask.py "What is our refund policy?"

# 3) Run golden-set smoke eval
python scripts/03_eval.py

# 4) Optional: FastAPI server
uvicorn api.main:app --reload --port 8000
curl -s -X POST http://localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"What is our refund policy?"}' | python -m json.tool
```

## Interview checklist (README in your portfolio)

- [ ] Hybrid or rerank step documented with before/after recall on golden set
- [ ] Citations: every answer lists `source` + `chunk_id`
- [ ] Refusal when no chunk passes similarity threshold
- [ ] Screenshot or link: trace/log showing retrieve vs generate latency
- [ ] `eval/golden.jsonl` committed; CI fails if faithfulness drops (Ch 16 pattern)
- [ ] One paragraph: multi-tenant filter at retrieval (Ch 21 §21.6)

## Extend (senior tier)

- Add `tenant_id` metadata on ingest and filter in `retrieve()`
- Swap Chroma for pgvector or Qdrant (Ch 9)
- Wire Langfuse `@observe` on `rag_query()` (Ch 17)
- Promote `03_eval.py` to RAGAS in CI (Ch 7)
