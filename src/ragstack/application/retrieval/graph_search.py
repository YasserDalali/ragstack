"""HippoRAG 2 retrieval as a SearchIndex, so RRF, the reranker and the agent loop are untouched.

query → top facts (visible only) → LLM filter → seed phrases + dense-scored passages →
PPR over the principal's visible subgraph → ranked chunks.
The graph rank replaces the dense rank; keyword hits keep theirs, so `sparse_k > 0` fuses graph and BM25.
Nothing here reads outside what the store returns for this principal. With no surviving fact the
result is the wrapped index's own result, as in the paper."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from dataclasses import replace
from typing import Any

from ragstack.application.config import GraphConfig
from ragstack.application.ingestion.openie import json_object
from ragstack.application.observer import Observer
from ragstack.domain.models import Principal, Trace
from ragstack.domain.ports import LLM, ChatMessage, FactHit, GraphStore, SearchHit, SearchIndex, SubGraph
from ragstack.domain.services.graph import normalize_phrase, passage_seeds, phrase_seeds

from .pagerank import rank_nodes

_FILTER_SYSTEM = (
    "You are a filter in a question-answering system. Select the facts that are relevant to the question, "
    "keeping facts that could be one step of a multi-hop chain. "
    "You must select up to {n} relevant facts from the provided candidate list. "
    'Respond with JSON like {{"fact": [["s1", "p1", "o1"], ["s2", "p2", "o2"]]}}. '
    'If no facts are relevant, return {{"fact": []}}. '
    "You must only use facts from the candidate list and not generate new facts."
)


def _fact(h: FactHit) -> dict[str, Any]:
    t = h.triple
    return {
        "s": t.subject,
        "p": t.predicate,
        "o": t.object,
        "score": h.score,
        "chunk": h.chunk_id,
        "s_id": h.subject_id,
        "o_id": h.object_id,
    }


def _key(s: str, p: str, o: str) -> tuple[str, str, str]:
    return normalize_phrase(s), normalize_phrase(p), normalize_phrase(o)


class FactFilter:
    """The paper's "recognition memory": an LLM keeps the candidate facts that fit the question."""

    def __init__(self, llm: LLM, config: GraphConfig) -> None:
        self.llm = llm
        self.config = config

    async def keep(self, question: str, hits: list[FactHit]) -> tuple[list[FactHit], int, int]:
        """The kept facts, and the call's input and output tokens."""
        if not hits:
            return [], 0, 0
        candidates = json.dumps(
            {"fact": [[h.triple.subject, h.triple.predicate, h.triple.object] for h in hits]}
        )
        reply = await self.llm.complete(
            [
                ChatMessage("system", _FILTER_SYSTEM.format(n=self.config.filter_max)),
                ChatMessage("user", f"Question: {question}\n\nCandidate facts:\n{candidates}"),
            ],
            max_tokens=512,
        )
        rows = json_object(reply.text).get("fact", [])
        wanted = {
            _key(*(str(x) for x in r))
            for r in (rows if isinstance(rows, list) else [])
            if isinstance(r, list) and len(r) == 3
        }
        kept = [h for h in hits if _key(h.triple.subject, h.triple.predicate, h.triple.object) in wanted]
        return kept[: self.config.filter_max], reply.input_tokens, reply.output_tokens


class GraphSearchIndex:
    def __init__(
        self,
        base: SearchIndex,
        store: GraphStore,
        llm: LLM,
        config: GraphConfig,
        observer: Observer | None = None,
    ) -> None:
        self.base = base
        self.observer = observer
        self.store = store
        self.filter = FactFilter(llm, config)
        self.config = config

    async def search(
        self,
        principal: Principal,
        query_text: str,
        query_vector: list[float] | None,
        dense_k: int,
        sparse_k: int,
        trace: Trace | None = None,
    ) -> list[SearchHit]:
        base = await self.base.search(principal, query_text, query_vector, dense_k, sparse_k)
        if query_vector is None or dense_k == 0:
            return base
        dense = {h.chunk.id: h.dense_score for h in base if h.dense_score is not None}
        self._emit("query", text=query_text, user=principal.user_id)
        self._emit("dense", hits=[{"chunk": c, "score": s} for c, s in dense.items()])
        facts = await self.store.top_facts(principal, query_vector, self.config.linking_top_k)
        self._emit("facts", candidates=[_fact(h) for h in facts])
        kept, tokens_in, tokens_out = await self.filter.keep(query_text, facts)
        if trace is not None:
            trace.input_tokens += tokens_in
            trace.output_tokens += tokens_out
        self._emit("filter", kept=[_fact(h) for h in kept], tokens_in=tokens_in, tokens_out=tokens_out)
        if not kept:
            self._emit("fallback", reason="no fact survived the filter; returning dense results")
            return self._result(base)

        sub = await self.store.subgraph(principal)
        edges = len(sub.fact_edges) + len(sub.synonym_edges) + len(sub.mentions)
        self._emit(
            "subgraph",
            chunks=sorted({c for c, _ in sub.mentions}),
            phrases=sorted(
                {p for _, p in sub.mentions}
                | {p for a, b, _ in [*sub.fact_edges, *sub.synonym_edges] for p in (a, b)}
            ),
            edges=edges,
        )
        reset = self._seeds(sub, kept, dense)
        self._emit("seeds", weights=reset)
        # numpy work, off the event loop
        scores = await asyncio.to_thread(rank_nodes, sub, reset, self.config.damping)
        top = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:60]
        self._emit("ppr", scores=dict(top), nodes=len(scores), edges=edges)
        chunk_ids = {c for c, _ in sub.mentions} | dense.keys()
        ranked = sorted(  # ties by id, so equal scores always come out in the same order
            (c for c in chunk_ids if c in scores), key=lambda c: (-round(scores[c], 12), c)
        )
        # a dense hit the walk gave nothing (the weakest one, with no graph) still ranks, after the others
        ranked = (ranked + [c for c in dense if c not in scores])[:dense_k]

        known = {h.chunk.id: h for h in base}
        missing = [c for c in ranked if c not in known]
        for chunk, source in await self.store.chunks(principal, missing):
            known[chunk.id] = SearchHit(chunk, source, None, None, None, None)
        found = [c for c in ranked if c in known]
        hits = [
            replace(known[c], dense_rank=i, dense_score=scores.get(c, 0.0)) for i, c in enumerate(found, 1)
        ]
        rest = [h for h in base if h.sparse_rank is not None and h.chunk.id not in set(found)]
        return self._result(hits + [replace(h, dense_rank=None, dense_score=None) for h in rest])

    def _result(self, hits: list[SearchHit]) -> list[SearchHit]:
        self._emit(
            "result",
            chunks=[
                {
                    "chunk": h.chunk.id,
                    "rank": h.dense_rank,
                    "score": h.dense_score,
                    "source": h.source_name,
                    "text": h.chunk.text[:200],
                }
                for h in hits
            ],
        )
        return hits

    def _emit(self, step: str, **payload: Any) -> None:
        if self.observer is not None:
            self.observer(step, payload)

    def _seeds(self, sub: SubGraph, kept: list[FactHit], dense: dict[str, float]) -> dict[str, float]:
        chunks_per_phrase = Counter(p for _, p in sub.mentions)
        reset = phrase_seeds(
            [(h.subject_id, h.object_id, h.score) for h in kept], chunks_per_phrase, self.config.linking_top_k
        )
        reset.update(passage_seeds(dense, self.config.passage_weight))
        return reset
