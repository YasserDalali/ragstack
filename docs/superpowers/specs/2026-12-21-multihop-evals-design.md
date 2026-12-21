# Multi-hop and simple-QA evals with an ACL layer

Status: approved design, not implemented. Branch: `feat/multihop-evals`.

## Goal

Add five public QA benchmarks to the ragstack evals, so we can later compare HippoRAG 2 with ACL, GrACLRAG and the current hybrid pipeline on quality, cost and latency.

- Multi-hop: MuSiQue, 2WikiMultiHopQA, HotpotQA.
- Simple QA: Natural Questions (NQ), PopQA.

None of these sets has users or groups. This branch adds a seeded ACL layer so the same questions can test access control. This branch adds data and evals only. It adds no retriever, extractor or port.

## Non-goals

- Token F1 and exact match. Correctness stays with the existing LLM judge. F1 can be added later.
- Any graph code, port or adapter.
- LV-Eval and NarrativeQA.
- Changes to retrieval, ingestion or the database.

## Approach

One shared package, `evals/multihop/`, standard library only, in the style of `evals/beir/prepare.py`.

| File | Purpose |
|---|---|
| `evals/multihop/prepare.py` | CLI: `python evals/multihop/prepare.py <dataset> --size full\|sample\|smoke` |
| `evals/multihop/datasets.py` | One loader per dataset. Each returns questions, gold answers, supporting passage ids and the corpus. |
| `evals/multihop/acl.py` | Seeded group assignment and per-user golden cases. |
| `tests/unit/evals/test_multihop_acl.py` | Tests for ACL determinism and the golden-case rules. It imports `evals/multihop` through a path fixture. |

Rejected: one prepare script per dataset (copies the ACL logic five times). Rejected: a dataset library (adds a dependency the repo avoids).

## Sizes

| Size | Queries | Corpus | Use |
|---|---|---|---|
| `full` | 1,000 | Full corpus of the HippoRAG 2 slice | The only size comparable with the paper |
| `sample` | 200, chosen once by the seed | Passages of the sampled questions | Cheaper comparison runs |
| `smoke` | 50 | Passages of the sampled questions | Fast checks, CI |

`sample` and `smoke` have fewer distractors, so they are easier than `full`. The README says so.

## ACL layer

- Each passage is one ragstack document, named `<passage-id>.md`, as in BEIR.
- Each passage gets one of four groups (`g1` to `g4`) or `everyone`, chosen by a fixed seed. `--public-share` sets the share of `everyone` passages. Default: 0.4.
- The corpus is written into one folder per audience, so seeding runs one `ingest` command per group.
- Users: `all-access` (member of every group), `user-g1` to `user-g4` (one group each) and `user-public` (no groups). Groups are `g1` to `g4`.
- The seed, the share and the group count are written to the output folder with the data.

## Golden cases

Each question produces two cases.

1. **Baseline case.** User `all-access`. Gold: `expected_answer` and the supporting passages as `relevant_document_ids`. This matches the paper's setup.
2. **Restricted case.** One restricted user, chosen by the seed.
   - If the user can read every supporting passage, the case has the same gold as the baseline case.
   - If not, the case lists the locked supporting passages in `forbidden_document_ids` and sets `should_refuse`.

Both cases use fields that `EvalCase` already has, so the runner needs no change for this.

Tags: dataset name, `baseline` or `restricted`, and `n_support` and `n_locked` so results can split by how many hops are blocked.

Expected effect: with a 0.4 public share and four groups, a user reads about 55% of passages. For a four-hop MuSiQue question about 9% of restricted cases stay answerable. The benchmark shows what ACL does to multi-hop chains.

## Cost and latency split

The runner already reports query latency (p50, p95) and `cost_usd_per_query`. Graph methods also pay LLM tokens when they index, so we add optional index fields:

- `index_cost_usd`, `index_seconds`, `index_tokens_in`, `index_tokens_out`.
- Read from a JSON file passed as `--index-stats` to `ragstack eval`.
- `report.py` shows them as extra columns when present.

Nothing writes this file yet. The graph adapters or ingest will write it later.

## Make targets and README

- `make musique`, `make 2wiki`, `make hotpotqa`, `make nq`, `make popqa`.
- Each takes `SIZE=full|sample|smoke` (default `sample`) and follows the existing `beir` pattern: prepare, create users, seed per group, run `ragstack eval` over the configs.
- A README section lists the commands, the sizes, the ACL layer and the size caveat.

## Testing

- Unit: the same seed gives the same group assignment. The public share is respected within tolerance. A question with a locked supporting passage yields a restricted case with `should_refuse` and the right `forbidden_document_ids`. The baseline case has no forbidden passages.
- Smoke: `make <dataset> SIZE=smoke` runs end to end on a local database.

## Open items, to check while building

- Source: the Hugging Face dataset `osunlp/HippoRAG_2` (`resolve/` URLs, because `raw/` returns a Git LFS pointer for some files). NQ is the file `nq_rear`. Corpus files are `{title, text}` lists. Its licence is not stated on the dataset card. The MuSiQue question file's shape was not readable when the plan was written, so a task verifies it against the real file.
- Whether the HippoRAG 2 slices are the right source, so numbers line up with its Tables 2 and 3.
- Whether `ragstack ingest` handles 6,000 to 12,000 small files per run at acceptable speed.
