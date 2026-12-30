# Try HippoRAG 2 with ACL on a real benchmark sample

The sample is 23 real passages from MuSiQue, with the seeded ACL layer of `make musique`. Five multi-hop
questions need two or three passages each, and one hop of most questions sits in a group the asking user is not in.
The passages come from [MuSiQue](https://github.com/StonyBrookNLP/musique) (CC BY 4.0), which takes them from
Wikipedia (CC BY-SA). Indexing costs two model calls per passage (about 3 minutes with Claude Code).

| group | passages | readable by |
|---|---|---|
| `everyone` | 9 | every user |
| `g1`, `g2`, `g3`, `g4` | 3, 4, 6, 1 | users in that group |

Users: `all-access` (g1 to g4), `user-g1`, `user-g2`, `user-g3`, `user-public` (no groups).
Example: *What county is Erik Hort's birthplace a part of?* needs `Montebello` (everyone) and `Erik Hort` (g3).
`user-g1` cannot read the second hop, so that user must not see it and the answer must refuse.

The files live in `evals/graph-sample/corpus/`. To rebuild them from a different seed or question list, edit
and run `evals/graph-sample/build.py` (it needs `make musique SIZE=smoke` once for the source data).

## 1. Set up

```bash
uv sync --all-extras
make db
make web        # builds the lab page; needs Node 20 or newer
```

`make db` starts Postgres on port 5433 (user, password and database all `ragstack`, the repo default). Put this
in `.env`. There are two ways to give it a model:

```bash
# A. Your Claude Code login, no API key (Haiku, about 2 s per call). Needs `claude` on your PATH.
RAGSTACK_LLM=claude-code
# B. Gemini, with your own key
# RAGSTACK_LLM=google
# RAGSTACK_GOOGLE_API_KEY=<your key>

RAGSTACK_EMBEDDER=fastembed
RAGSTACK_RERANKER=none
RAGSTACK_CONFIG_PATH=evals/configs/graph/hipporag2.yaml
```

The model does OpenIE, the fact filter and the answers. Embeddings stay local (fastembed, no key; the first run
downloads a 65 MB model). `RAGSTACK_CONFIG_PATH` turns the graph on for indexing and querying.

## 2. Open the lab

```bash
uv run ragstack viz
```

Open <http://127.0.0.1:8090>. Everything below is a button.

- **Index** (in the Corpus panel) runs OpenIE on each passage and shows the entities, the triples and the timings per passage.
  The graph grows as passages arrive. **Reset** empties the project. The lab lists every tenant in the
  database, but only removes documents that were added in it, and the sample's users with the groups
  that the sample or those documents name.
- **Ask as** picks the user. **Ask** runs the question. The button next to it asks once as each user.
- The graph is the chosen user's visible graph. Hover a node or a link for a card with its facts, passages
  and PageRank mass. Tick "show what this user cannot see" to draw the hidden part dashed.
- The step bar shows the time of each step. Click a step to light up the graph as it was then. **Replay** plays them in order.
- Tabs on the right: Steps, Answer, Metrics (time per step, LLM calls, tokens, cost, run history) and Leak audit.

## 3. Read the leak audit

After each question, an ACL query of its own lists every passage and phrase the user may not see. The audit checks
the output of each step (dense hits, candidate facts, filter, subgraph, seeds, result, answer evidence and
citations) against that list, and would also notice a passage of another tenant. It says `0 leaks`, or names what leaked. It also shows what an unrestricted
reader would have received, and marks the passages the ACL withheld.

## 4. From the command line

In a tenant of its own, because the lab does not reset a project that holds documents from elsewhere.

```bash
uv run ragstack user user-g1 --tenant graph-cli --group g1
uv run ragstack ingest evals/graph-sample/corpus/everyone/*.md --tenant graph-cli --everyone
uv run ragstack ingest evals/graph-sample/corpus/g1/*.md --tenant graph-cli --group g1
uv run ragstack ask "What county is Erik Hort's birthplace a part of?" --tenant graph-cli --user user-g1
```

## What to expect, honestly

On one-hop questions hybrid search is as good or better. The graph pays off when the answer needs a chain of
passages. Indexing costs two LLM calls per passage, and each question adds a filter call and, with answers on,
a grade call and an answer call. The fact filter is an LLM call, so it varies from run to run: sometimes it keeps
no fact, retrieval falls back to dense search, and the lab shows that as a "fallback" card. With 23 passages
dense search can already return most of the corpus, so this sample shows the ACL, not a quality gain.
For quality, run the benchmark: `make musique SIZE=smoke`.
