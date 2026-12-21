# ragstack architecture

Permission-aware hybrid RAG whose every design choice is tied to a measurement. This document is
the contract; the README is the tour.

## 1. Goals

1. **Correct under access control.** A user never sees, and the LLM never reads, a chunk the user
   is not entitled to. Enforced inside the retrieval SQL, not by filtering afterwards.
2. **Measured.** Every retrieval and generation knob (hybrid weights, reranker, contextual chunks,
   query rewriting, agentic retry) is a config value, and the eval harness reports what it buys.
3. **Grounded.** Answers cite chunk ids that were actually shown to the model; citations resolve
   to document, page and bounding box (provenance comes from docparse). Weak evidence → refusal.
4. **Boring infrastructure.** One Postgres (pgvector + ParadeDB `pg_search`) holds chunks, vectors, the BM25 index,
   ACLs, audit log and eval runs. No second datastore until a measurement says so.

## 2. Pipeline

```
ingest:  file ─docparse─▶ blocks+provenance ─chunker─▶ chunks ─contextualizer(LLM, optional)─▶
         contextual chunks ─embedder─▶ vectors ─▶ Postgres (chunks + BM25 index + vector + ACL)

ask:     question ─query planner─▶ {rewritten, sub-queries, hyde?}
         ─hybrid search (per query; SQL CTE: ACL ∩ (dense top-N ∪ sparse top-N))─▶ candidates
         ─RRF (k=60)─▶ fused ─reranker (top 150 → 20)─▶ evidence
         ─evidence grader─▶ enough? ──no──▶ rewrite & retry (≤ N) ──┐
                             │yes                                   │
         ─grounded answerer (citations [n])─▶ check each [n] names a shown passage ─▶ Answer | Refusal
         ─audit (who saw which chunk) ─trace (timings, tokens, cost)
```

## 3. Layers (dependency arrows point inward)

| layer | contents | may import |
|---|---|---|
| `domain` | models (Document, Chunk, AccessGrant, Principal, RetrievedChunk, Answer, Citation, Trace, eval cases), ports (Embedder, Reranker, LLM, DocumentParser, repositories, SearchIndex), pure services (RRF fusion, citation parsing and reference checks, text normalisation) | stdlib, pydantic |
| `application` | use cases (IngestDocument, Ask, Search, RunEval), pipeline stages (ingestion, retrieval, generation, agent loop), evaluation metrics and runner, `RetrievalConfig` | domain |
| `infrastructure` | Postgres repositories + the hybrid search CTE, migrations, embedders (fastembed, OpenAI, hashing fake), rerankers (fastembed cross-encoder, Cohere, none), LLMs (Anthropic, OpenAI, Google Gemini, scripted fake), docparse parser adapter, settings, DI container | application, domain |
| `interfaces` | FastAPI routers + schemas + dependencies, Typer commands | application via container |

## 4. Data model (Postgres)

Tenants and groups are implicit: a tenant is the `tenant_id` value, a group exists while it has
members. Only migrations under `infrastructure/db/migrations` define the schema; this list mirrors them.

```
users(tenant_id, id)                         group_members(tenant_id, group_id, user_id)
documents(id, tenant_id, source_name, media_type, metadata jsonb, created_at, deleted_at)
access_grants(document_id, principal_type user|group|everyone, principal_id)   -- deny by default
chunks(id, document_id, idx, section_path text[], page, bbox jsonb, context, text, token_count,
       metadata jsonb)                        -- BM25 on (context || ' ' || text)
embedding_models(id, name, dimension, status building|active|retired)   -- which model made the vectors
chunk_emb_<id>(chunk_id, embedding vector(D))   -- one table per model, HNSW on embedding
queries(id, tenant_id, user_id, question, trace jsonb, created_at)    -- trace holds config + scores
retrievals(query_id, chunk_id, rank)                     -- audit: who was shown what
eval_runs(id, name, config jsonb, metrics jsonb, per_case jsonb, created_at)
```

Hybrid search is one statement: resolve the caller's principals → `visible` CTE of document ids →
dense top-N and sparse top-N restricted to `visible` → returned together with both ranks. RRF
happens in the application layer so the fusion rule is unit-testable and swappable.

The sparse branch is BM25 from ParadeDB `pg_search` (Tantivy inside Postgres), matched with
`|||` so raw user text is tokenized, never parsed as query syntax. Known limit: BM25 corpus
statistics (IDF) are computed over the whole `chunks` table, not per tenant. Rankings stay
correct, but one tenant's documents nudge another's scores. Partition `chunks` by tenant if
that matters.

## 5. Retrieval config (what the evals vary)

```yaml
chunking:        {max_tokens: 400, overlap_tokens: 40, contextual: true}
embedding:       {model: BAAI/bge-small-en-v1.5}
retrieval:       {dense_k: 100, sparse_k: 100, rrf_k: 60, rerank: true, rerank_top_n: 150, final_k: 20}
query:           {rewrite: true, multi_query: 2, hyde: false}
agent:           {grade: true, max_retries: 2, min_evidence_score: 0.35}
generation:      {model: claude-sonnet-5-5, refuse_below: 0.35, max_citations: 8}
```

## 6. Evaluation

`evals/golden/*.jsonl`: `{id, question, principal, expected_answer?, relevant_chunk_ids?, relevant_document_ids?, should_refuse?, forbidden_document_ids?}`.

| metric | needs | how |
|---|---|---|
| recall@k, MRR, nDCG@k | relevant ids | deterministic |
| leak rate | forbidden ids | deterministic, any leak fails CI |
| citation precision | nothing | each citation must be in evidence and judged to support its sentence |
| faithfulness | nothing | LLM judge: every claim supported by cited chunks (NLI-style prompt) |
| answer correctness | expected answer | LLM judge, 0–1, calibrated on a labelled subset (Cohen's κ reported) |
| refusal correctness | should_refuse | deterministic |
| latency p50/p95, tokens, cost | nothing | from traces |

`ragstack eval --config evals/configs/*.yaml` runs every config over the golden set and writes a
markdown comparison table; the README table is generated from it, never typed by hand.

## 7. Graph retrieval (HippoRAG 2, opt-in)

`graph.enabled: true` swaps the `SearchIndex` for `GraphSearchIndex`, which wraps hybrid search; nothing
downstream changes. Indexing adds an OpenIE step per chunk (two LLM calls) and stores facts, phrases and
synonym edges (`0005_graph.sql`). Retrieval: top facts, an LLM filter, seed weights, Personalized PageRank,
ranked chunks (paper arXiv 2502.14802, defaults in `GraphConfig`).

The ACL rule: a fact belongs to one chunk and is visible exactly when its chunk is. Every read in
`PostgresGraph` starts from the same `visible` CTE as hybrid search (`VISIBLE_CTE`), so the facts, the phrase
and mention counts, the edge weights and the synonym edges PageRank walks are the user's own subgraph, not
a global graph filtered afterwards. Phrases merge by identity only; synonym edges are stored without an
ACL and used only when both ends are visible. Known limits: the subgraph is loaded per query (fine for
thousands of chunks, not millions); a synonym neighbour list may be filled by phrases a user cannot see, so
a low-access user can have fewer synonym edges than a graph built only from their documents; vectors are
tied to the active embedding model, so switching models means re-indexing the graph.

## 8. Non-goals (v0.1)

Streaming answers, UI, multi-vector/ColPali, Redis cache, OpenTelemetry
export. Each has a port or a config slot ready; none is built until a measurement asks for it.
