# ragstack

**A measured, permission-aware RAG reference implementation** for experimenting with retrieval
strategies under real document-level access control.

Every design knob is a config value and every config gets a number. One Postgres (pgvector +
ParadeDB `pg_search` for BM25), nothing else. Access control is enforced inside the retrieval SQL,
so a document a user cannot open is never retrieved, ranked or shown. Answers cite the chunks they
were built from, down to page and, where the parser provides it, bounding box (via
[docparse](https://github.com/Yassine-64/docparse)). Weak evidence refuses instead of guessing. On
six real 10-K filings ([FinanceBench](#financebench-real-company-10-ks-through-docparse-with-permissions))
the best config answers 66% correctly with zero cross-company leaks.

```
$ ragstack ask "What command rolls back a service deployment?" --user alice
Rollback is performed with `deployctl rollback <service> --to <previous-tag>`. [1]
  [1] deployment-runbook.md: 'Rollback is performed with `deployctl rollback <service> --to <previous-tag>`…'
  evidence=0.92 attempts=1 212 ms tokens=1611+30

$ ragstack ask "What command rolls back a service deployment?" --user bob      # bob ∉ engineering
I can't answer that from the documents I have access to.
(refused: evidence score 0.00 < 0.35)
```

The second answer is the point: bob never had the runbook in his candidate set. It was not
filtered out after retrieval, it was never retrieved, never ranked, never logged.

## What is in the box

| capability | how |
|---|---|
| hybrid retrieval | pgvector cosine top-N ∪ BM25 top-N (ParadeDB `pg_search`, English stemming + stopwords) in **one SQL statement**, fused with Reciprocal Rank Fusion (k=60) in the domain layer |
| ACL inside the query | `visible` CTE: tenant ∩ not-deleted ∩ grant to user, group or everyone. Deny by default. Groups resolved from the database, never from the request |
| reranking | cross-encoder top 150 → 20 (fastembed `ms-marco-MiniLM` on CPU, or Cohere) |
| contextual chunks | optional LLM-written situating sentence prepended before embedding and indexing (Anthropic's contextual retrieval) |
| query planning | optional rewrite, multi-query paraphrases, HyDE, each a flag |
| agentic loop | retrieve → grade evidence → rewrite → retry (bounded), then answer; explicit state machine, no framework |
| grounded generation | every `[n]` must name a passage the model was actually shown, else it is dropped; an answer left with no valid citation is refused, as is weak evidence or `NOT_IN_DOCS`. Whether the cited passage *supports* the sentence is measured by the eval judge (citation precision), not checked at runtime |
| audit | every question and every chunk shown to whom; `GET /v1/documents/{id}/exposures` |
| evals | recall@k, MRR, nDCG, faithfulness, citation precision, correctness, refusal correctness, **leak rate**, latency, cost; configs compared in one table; any leak fails CI |
| graph retrieval | optional HippoRAG 2 (`graph.enabled`): an LLM extracts facts at ingest, and Personalized PageRank walks only the facts the asking user may read |
| provenance | ingestion through docparse: each chunk keeps page + normalized bbox, so a citation points at a rectangle on a page |

## Architecture

```
src/ragstack/
├── domain/            models (Document, Chunk, AccessGrant, Principal, RetrievedChunk, Answer, Trace, EvalCase)
│                      ports (Embedder, Reranker, LLM, SearchIndex, repositories, DocumentParser)
│                      services (RRF fusion, citation reference checks)       ← pure, no I/O
├── application/       config (RetrievalConfig = the experiment), ingestion, retrieval, generation,
│                      agent loop, evaluation (metrics, judge, runner, report), use cases
├── infrastructure/    db (schema, pool, migrations), repositories (Postgres + the hybrid CTE),
│                      embeddings (fastembed, OpenAI, hashing), rerankers (fastembed, Cohere, lexical),
│                      llm (Anthropic, OpenAI, Google, Claude Code, scripted), parsers (docparse, text), di container
└── interfaces/        FastAPI (documents, ask, search, health) · Typer CLI (ingest, ask, search, eval, user, models, graph)
```

Dependency rule: arrows point inward. The domain imports nothing from the project. Every engine
is a port; the test doubles (`HashingEmbedder`, `LexicalReranker`, `ScriptedLLM`) implement the
same ports, so the whole pipeline including the agent loop runs in CI with no API key and no
model download. Design notes and the data model: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```mermaid
flowchart TB
    subgraph ingest["Ingestion (once per document)"]
        direction LR
        F["file<br/>pdf · docx · xlsx · md"] --> DP["docparse<br/>blocks + page + bbox"]
        DP --> CH["chunker<br/>section-aware"] --> CX["contextualizer<br/>LLM prefix (optional)"] --> EMB["embedder"]
    end

    subgraph store["Postgres + pgvector (the only datastore)"]
        direction LR
        T[("chunks<br/>text · context · vector · BM25 index")]
        G[("access_grants<br/>user · group · everyone")]
        AUD[("queries · retrievals<br/>audit trail")]
        EV[("eval_runs")]
    end

    subgraph ask["Query (per question)"]
        direction LR
        Q["question<br/>+ X-User-Id"] --> PL["query planner<br/>rewrite · multi-query · HyDE"]
        PL --> HS["hybrid search<br/>one SQL: visible CTE ∩ (dense ∪ sparse)"]
        HS --> RRF["RRF k=60"] --> RR["rerank<br/>150 → 20"] --> GR{"grade<br/>enough evidence?"}
        GR -- "no, retry left" --> RW["rewrite"] --> HS
        GR -- yes --> GEN["grounded answer<br/>cite with [n]"] --> VF["check citations<br/>name shown passages"] --> OUT["answer<br/>or refusal"]
    end

    EMB --> T
    HS -. "ACL resolved<br/>server-side" .-> G
    HS --> T
    OUT --> AUD
    EVAL["ragstack eval<br/>recall · nDCG · faithfulness · leak rate"] --> ask
    EVAL --> EV
```

## Quick start

```bash
make db           # Postgres (ParadeDB image: pgvector + pg_search) on :5433
uv sync --all-extras
cp .env.example .env            # defaults: fastembed embeddings + reranker, no LLM key → scripted LLM
make seed         # 4 users in 3 groups, 6 documents with ACLs (evals/corpus)
uv run ragstack ask "Who approves an expense of 20,000 EUR?" --user bob
uv run ragstack ask "Who approves an expense of 20,000 EUR?" --user alice     # refused: finance-only
make eval         # every config in evals/configs over evals/golden → comparison table
```

Set `RAGSTACK_ANTHROPIC_API_KEY` (or OpenAI, or `RAGSTACK_LLM=google` with `RAGSTACK_GOOGLE_API_KEY`) for
real answers. With no key, `RAGSTACK_LLM=claude-code` uses the login of a local Claude Code, a second or two
slower per call. The scripted LLM is a test double that answers from lexical overlap, so the control flow
stays testable offline.

HTTP: `ragstack serve` → `POST /v1/documents` (multipart + `users`/`groups`/`everyone`),
`POST /v1/ask`, `GET /v1/search?q=`, `GET /v1/documents/{id}/exposures`. Identity arrives as
`X-User-Id` / `X-Tenant-Id` from whatever sits in front (gateway, SSO); groups never do.

## Switching the embedding model

The database records which model made its vectors, and each model keeps its vectors in its own table.
Starting with another model configured is refused with `EmbeddingModelMismatch`. To change model
without wiping the database, re-embed the stored chunks with `ragstack models`:

```bash
ragstack models list            # every model: id, status, name, and how many of the chunks it has embedded
ragstack models reembed         # embed every chunk the configured model has no vector for yet
ragstack models activate        # make the configured model the active one
ragstack models drop <name>     # delete a retired model's vectors
```

1. Configure the new model in the shell that runs these commands (`RAGSTACK_EMBEDDER`, then
   `RAGSTACK_FASTEMBED_MODEL`, or `RAGSTACK_OPENAI_EMBEDDING_MODEL` with
   `RAGSTACK_EMBEDDING_DIMENSION`). Leave the running API on the old model.
2. `ragstack models reembed` fills the new model's table from the stored `context` and `text`, so
   it needs no original files. It commits per batch: if it stops, run it again and it resumes.
   Search keeps using the old model the whole time.
3. `ragstack models activate` blocks writes to `chunks`, checks that every chunk has a vector from
   the new model, and switches. If documents were ingested since step 2 it refuses with
   `EmbeddingModelNotReady` and changes nothing: run `reembed` again, then `activate`.
4. Restart the API with the new model configured. Until then it still searches the old model's
   vectors, and its ingests are refused with `EmbeddingModelSwitched` (nothing is saved) instead of
   storing vectors the new model would never see.
5. `ragstack models drop <old name>`, with the name as `models list` prints it, once you no longer
   need a rollback. The active model cannot be dropped.

Rollback, before the drop: configure the old model again, `reembed` (it embeds what was ingested
since the switch), `activate`, restart the API.

If startup logs that some chunks have no vector from the active model, run `ragstack models reembed`
with the active model configured. It embeds only the missing ones and the model stays active.

## Graph retrieval

[`evals/configs/graph/hipporag2.yaml`](evals/configs/graph/hipporag2.yaml) turns on HippoRAG 2
([paper](https://arxiv.org/abs/2502.14802)): facts extracted from each chunk form a graph, and a question is
answered from the passages that a walk over that graph ranks highest. It is meant for questions that need
facts from several passages. It has not been measured here yet.

```bash
ragstack ingest docs/*.md --everyone --config evals/configs/graph/hipporag2.yaml   # new documents
ragstack graph build --tenant default                  # documents that are already stored
ragstack ask "..." --user alice --config evals/configs/graph/hipporag2.yaml
```

Extraction costs two LLM calls per chunk, and each search one more. `graph build` only does chunks that have
no graph, so running it again finishes a stopped run and retries the chunks that failed.

## The retrieval lab

`make web && uv run ragstack viz` opens a local page that shows, for any user, the documents and the graph they
can see, and runs a question step by step: candidates, facts, ranking, answer, and a check that nothing the user
may not read was touched. It has no login and shows every document to whoever opens it, so it answers this
machine only and refuses other websites. Guide, with a 23-page sample: [docs/hipporag2-sample.md](docs/hipporag2-sample.md).

## Upgrading an existing database

Migrations run on startup and with `ragstack migrate`. Two of them change how vectors are stored
and have no down migration:

- `0003_embedding_models` adopts the existing vectors as the model you have configured. It only
  checks the dimension, and fails without changing anything if that differs.
- `0004_chunk_embeddings` moves the vectors from `chunks.embedding` into `chunk_emb_1` and drops
  the column.

So before the first start of this version on a database created by an older one:

1. Back it up: `pg_dump --format=custom --file=ragstack-before-upgrade.dump "$RAGSTACK_DATABASE_URL"`.
2. Keep the embedder that created the stored vectors configured. A different model of the same
   dimension would be recorded as their source and search would compare unrelated vectors.

To go back, restore the dump with `pg_restore` and run the older version.

## Evaluation

Golden set: [`evals/golden/handbook.jsonl`](evals/golden/handbook.jsonl), 15 cases over the demo
corpus: 11 answerable questions with expected answers and relevant documents, 3 ACL cases where
the asking user must be refused and the document must never appear, 1 out-of-domain question.

`ragstack eval` runs each config and prints (generation `claude-sonnet-5-5`, judge
`claude-opus-5-5`, embeddings `bge-small-en-v1.5`, BM25 via pg_search, laptop CPU):

| config | recall@10 | faithfulness | citation precision | correctness | refusal correct | leak rate | p50 ms | $/query |
|---|---|---|---|---|---|---|---|---|
| dense-only | 1.000 | 1.000 | 1.000 | 0.989 | 1.000 | **0.000** | 3035 | $0.0054 |
| bm25-only | 1.000 | 1.000 | 1.000 | 0.989 | 1.000 | **0.000** | 2949 | $0.0033 |
| hybrid-rrf | 1.000 | 1.000 | 1.000 | 0.986 | 1.000 | **0.000** | 2879 | $0.0054 |
| hybrid-rerank | 1.000 | 1.000 | 1.000 | 0.980 | 1.000 | **0.000** | 3347 | $0.0055 |
| hybrid-rerank-agentic | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | **0.000** | 5364 | $0.0089 |

Read it honestly: six short documents saturate retrieval, so every config finds the right chunk
and the generation columns only say that Claude, given the right passage, answers from it and
cites it. What this table does prove is the safety property (every ACL case refused, zero leaks,
enforced by CI) and that the harness runs end to end with a real model and a real judge. The
retrieval columns separate on the two harder corpora below. Tables are generated from
`evals/runs*/latest.md`, never typed by hand.

Offline (CI): the hashing embedder and the scripted LLM run the same 15 cases with zero keys;
that run is the leak gate, not a quality claim.

### BEIR SciFact: where the configs separate

`make beir` downloads [SciFact](https://github.com/beir-cellar/beir) (5,183 abstracts, 300 test
claims with expert relevance labels), ingests it, and runs the configs. Retrieval only:

| config | recall@10 | MRR | nDCG@10 | p50 ms |
|---|---|---|---|---|
| dense-only (bge-small) | 0.835 | 0.669 | 0.706 | 50 |
| bm25-only (pg_search) | 0.799 | 0.638 | 0.672 | 37 |
| **hybrid-rrf** | 0.828 | **0.683** | **0.714** | 206 |

Both single retrievers land where published numbers say they should: BM25 0.665 in the
[BEIR paper](https://arxiv.org/abs/2104.08663), bge-small-en-v1.5 0.713 in
[this BEIR comparison](https://arxiv.org/abs/2510.14880). Fusion adds about one point of nDCG
and 1.4 of MRR.

Two things this benchmark caught that the demo corpus could not:

- **Sparse search was silently empty.** The first version used Postgres `websearch_to_tsquery`,
  which ANDs every word, so a 15-word claim matched no abstract and "hybrid" equalled dense to
  three decimals. ORing the terms fixed recall but `ts_rank_cd` has no IDF, and hybrid dropped
  to 0.581. Real BM25 (ParadeDB `pg_search`) is what made fusion pay. A regression test pins it.
- **The reranker hurts here.** On a 20-claim probe, hybrid scores 0.804 nDCG and hybrid +
  `ms-marco-MiniLM-L-6` scores 0.732, at about 5 s per query on a laptop CPU. A cross-encoder
  trained on web search does not transfer to scientific claims. Reranking stays a measured
  option, off for this kind of corpus, and a domain reranker is an open item below.

### FinanceBench: real company 10-Ks, through docparse, with permissions

`make financebench` downloads six annual reports from
[FinanceBench](https://github.com/patronus-ai/financebench) (AMD, American Express, Boeing,
PepsiCo, Amcor, 3M: 1,482 pages, 5,911 chunks after docparse), gives each filing to that
company's analyst group only, and asks the 33 FinanceBench questions about them. Seven more cases
ask the same questions as another company's analyst, who must be refused. Recall is scored at
**page** level against the pages FinanceBench cites as evidence. Generation `claude-sonnet-5-5`,
judge `claude-opus-5-5`:

| config | page recall@k | MRR | correct | refused | ACL refused | leak rate | p50 ms | $/query |
|---|---|---|---|---|---|---|---|---|
| dense-only (k=10) | 0.227 | 0.120 | 0.103 | 79% | 7/7 | **0.000** | 1942 | $0.009 |
| bm25-only (k=10) | 0.273 | 0.158 | 0.000 | 88% | 7/7 | **0.000** | 1983 | $0.010 |
| hybrid-rrf (k=10) | 0.212 | 0.101 | 0.113 | 73% | 7/7 | **0.000** | 2035 | $0.013 |
| hybrid-rerank (k=10) | 0.364 | 0.194 | 0.191 | 64% | 7/7 | **0.000** | 6956 | $0.013 |
| hybrid, k=30 | 0.652 | 0.232 | 0.529 | 27% | 7/7 | **0.000** | 5026 | $0.060 |
| **claude-retrieval (k=20)** | **0.838** | **0.406** | **0.660** | 21% | 7/7 | **0.000** | 17589 | $0.102¹ |

¹ Excludes the Haiku reranking tokens (about 10k per retrieval attempt), which this column does not
yet count. `claude-retrieval` = Haiku listwise rerank of 60 candidates, query rewrite, two
paraphrases, HyDE, neighbouring chunks, up to two retries.

What it says:

- **Permissions hold on real filings.** Every cross-company question was refused and no filing
  ever reached the wrong analyst, in every config.
- **Claude inside retrieval is what moves it.** An LLM reranker that knows "purchases of property
  and equipment" is capital expenditure finds the right page 84% of the time and lifts correct
  answers to 66%, against 53% for simply widening the window. It costs 3.5x the latency of the
  k=30 config. Which of its five parts earns that is not measured yet: the next step is an
  ablation that switches each one off, and whatever does not pay for its latency gets cut.
- **Ten chunks is too few for a 10-K.** With ten chunks the grader correctly finds the needed
  table missing and the system refuses rather than invent a number. Thirty chunks lifts the
  right page into the window 65% of the time and correct answers to 53%. For scale, the
  FinanceBench paper reports 19% correct and 68% refused for GPT-4 Turbo over a shared index
  ([Islam et al., 2023](https://arxiv.org/abs/2311.11944)). The comparison is indicative only:
  that run used the full 150-question sample over many more filings; this one uses 33 over six.
- **Refusal beats hallucination.** Most wrong rows are refusals, not invented figures.
- **It found a real ingestion bug first.** The first 10-K crashed docparse: SEC filings render
  checkboxes as NUL characters, which collided with an internal marker. Fixed with a regression
  test in docparse.

Open: the faithfulness judge returned no parseable score on these long-evidence cases, so that
column is left out here rather than guessed.

### Multi-hop and simple QA with permissions (MuSiQue, 2Wiki, HotpotQA, NQ, PopQA)

Five public QA sets, in the slices HippoRAG 2 reports on (its
[Hugging Face dataset](https://huggingface.co/datasets/osunlp/HippoRAG_2)). They test whether
retrieval can chain facts across passages, and, with the access layer below, what permissions do to
those chains. The [graph retriever](#graph-retrieval) is compared on them like any other config, as shown below.

```bash
make hotpotqa SIZE=smoke      # 50 questions, quick check
make musique  SIZE=sample     # 200 questions (default)
make popqa    SIZE=full       # every question in the slice, the full corpus
```

`make 2wiki`, `make nq` and `make musique` work the same way. Each target downloads the data once
into `.data/multihop/raw`, builds `.data/multihop/<dataset>-<size>/`, seeds a tenant of its own
(`mh-<dataset>-<size>-s<seed>-p<public share>`) and runs every config in `evals/configs`. Ingest always
adds documents, so running a target twice on one database stores its corpus twice and lowers recall. To
try another config on a seeded corpus, run only the target's last two commands, `ragstack eval`.

Mind the bill: `sample` is 400 cases for each of the 7 configs, and a case costs a grading call, an
answer and the judge's calls. Start with `smoke`, or run `ragstack eval` with one `--config`.

| size | questions | corpus | same data as the paper? |
|---|---|---|---|
| `full` | all in the slice | the full corpus | yes, for the `baseline` cases |
| `sample` | 200, chosen by the seed | passages of those questions | no, fewer distractors |
| `smoke` | 50, a subset of `sample` | passages of those questions | no, fewer distractors |

**Access layer.** These sets have no users, so a seed adds them. Each passage is one document and
goes to one of four groups (`g1` to `g4`) or to everyone (40% by default; `--public-share`). Each
question becomes two cases: one for `all-access`, who reads everything, and one for a seeded
restricted user (`user-g1` to `user-g4`, or `user-public`). The two kinds are run and reported apart
(`--tag baseline`, `--tag restricted`).

For the restricted user, every passage of the question's context they cannot read counts toward the leak
rate, not only the supporting ones. If a supporting passage is locked the chain is broken and the case
expects a refusal. If a passage of the context they can read still states the answer word for word, the
case is tagged `answer_readable` and refusal is not scored, because both outcomes are fair. Answers the
question itself names ("A or B?") and yes/no answers never count as stated. A user in one group reads
about 55% of passages, so most restricted multi-hop cases have a locked hop by design. Each result row
keeps the case's tags, with `n_support=<k>` and `n_locked=<k>`, for splitting further.

**Graph retrieval and indexing cost.** The graph config is not in `evals/configs`, because every config there
runs on an index without a graph. To compare it, build the graph of a seeded tenant, then run it alone:

```bash
ragstack graph build --tenant mh-musique-smoke-s7-p0.4 --index-stats .data/musique-graph.json
ragstack eval .data/multihop/musique-smoke/golden.jsonl --tag baseline \
  --config evals/configs/graph/hipporag2.yaml --index-stats .data/musique-graph.json
```

`--index-stats` on `graph build` and `ingest` adds up the cost, time and tokens of indexing in a JSON file
(`index_cost_usd`, `index_seconds`, `index_tokens_in`, `index_tokens_out`). With it, `ragstack eval` shows
index cost and time next to the cost and latency per query, which are always reported.

**Not measured here yet:** NQ and PopQA beyond the unit tests, token F1 and exact match (correctness uses the LLM judge), and any
result numbers. Check each source dataset's licence before redistributing data. Only the lab's
23 MuSiQue passages are committed here, with their source in `evals/graph-sample/manifest.json`.

## Status

- [x] hybrid search with ACL in the statement, RRF, reranking, sibling expansion
- [x] contextual chunks, query rewrite / multi-query / HyDE, agentic grade-rewrite-retry
- [x] grounded answers, citation references checked against shown evidence, refusal, audit trail
- [x] eval harness with leak gate in CI; integration tests against real pgvector and BM25
- [x] BEIR adapter (`make beir`), SciFact table above; real BM25 via ParadeDB `pg_search`
- [ ] reranker that helps on SciFact (bge-reranker on a GPU, or Cohere), full 300-claim run
- [x] FinanceBench: six real 10-Ks via docparse, page-level recall, cross-company ACL cases
- [x] `claude-retrieval` (LLM rerank + HyDE + siblings) on FinanceBench: 66% correct, 0 leaks
- [ ] ablation of `claude-retrieval`: drop each part, keep only what pays for its latency
- [ ] scale benchmark: millions of synthetic chunks, many tenants, ACL selectivity vs HNSW plans
- [ ] judge calibration: 50 human-labelled cases, Cohen's κ against the LLM judge
- [x] graph retrieval (HippoRAG 2) behind the same `SearchIndex` port, walking only what the user may read
- [ ] HippoRAG 2 measured on the multi-hop sets against `hybrid-rerank`
- [ ] streaming answers, Redis cache for repeated questions

## Development

```bash
make check        # ruff + mypy --strict + pytest (integration tests use testcontainers or RAGSTACK_TEST_DATABASE_URL)
```

[MIT](LICENSE).
