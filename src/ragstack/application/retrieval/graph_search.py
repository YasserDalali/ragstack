"""HippoRAG 2 retrieval as a SearchIndex, so the pipeline, RRF, reranker and agent loop are untouched.

query → top facts (visible only) → LLM filter → seed phrases + dense-scored passages →
PPR over the principal's visible subgraph → ranked chunks.
Nothing here reads outside what the store returns for this principal. With no surviving fact the
result is the wrapped index's own (dense) result, as in the paper."""

from __future__ import annotations

import json
import logging
from typing import Any

from ragstack.application.config import GraphConfig
from ragstack.application.ingestion.openie import json_object
from ragstack.application.observer import Observer, usage
from ragstack.domain.models import Principal
from ragstack.domain.ports import LLM, ChatMessage, FactHit, GraphStore, SearchHit, SearchIndex
from ragstack.domain.services.graph import (
    graph_edges,
    normalize_phrase,
    passage_seeds,
    personalized_pagerank,
    phrase_seeds,
)

log = logging.getLogger(__name__)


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
        self.usage: dict[str, Any] = {}  # tokens and cost of the last call

    async def keep(self, question: str, hits: list[FactHit]) -> list[FactHit]:
        if not hits:
            return []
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
        self.usage = usage(reply)
        rows = json_object(reply.text).get("fact", [])
        wanted = {
            _key(*(str(x) for x in r))
            for r in rows
            if isinstance(rows, list) and isinstance(r, list) and len(r) == 3
        }
        kept = [h for h in hits if _key(h.triple.subject, h.triple.predicate, h.triple.object) in wanted]
        return kept[: self.config.filter_max]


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
    ) -> list[SearchHit]:
        if query_vector is None:
            return await self.base.search(principal, query_text, None, dense_k, sparse_k)
        self._emit("query", text=query_text, user=principal.user_id)
        dense = await self.base.search(principal, query_text, query_vector, dense_k, 0)
        self._emit("dense", hits=[{"chunk": h.chunk.id, "score": h.dense_score} for h in dense])
        facts = await self.store.top_facts(principal, query_vector, self.config.linking_top_k)
        self._emit("facts", candidates=[_fact(h) for h in facts])
        kept = await self.filter.keep(query_text, facts)
        self._emit("filter", kept=[_fact(h) for h in kept], **self.filter.usage)
        if not kept:
            self._emit("fallback", reason="no fact survived the filter; returning dense results")
            return dense

        sub = await self.store.subgraph(principal)
        chunks_per_phrase: dict[str, int] = {}
        for _, p in sub.mentions:
            chunks_per_phrase[p] = chunks_per_phrase.get(p, 0) + 1
        reset = phrase_seeds(
            [(h.subject_id, h.object_id, h.score) for h in kept], chunks_per_phrase, self.config.linking_top_k
        )
        reset.update(
            passage_seeds(
                {h.chunk.id: h.dense_score for h in dense if h.dense_score is not None},
                self.config.passage_weight,
            )
        )
        edges = graph_edges(sub)
        self._emit(
            "subgraph",
            chunks=sorted({c for c, _ in sub.mentions}),
            phrases=sorted({p for _, p in sub.mentions}),
            edges=len(edges),
        )
        self._emit("seeds", weights=reset)
        scores = personalized_pagerank(edges, reset, self.config.damping)
        top = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:60]
        self._emit("ppr", scores=dict(top), nodes=len(scores), edges=len(edges))

        chunk_ids = {c for c, _ in sub.mentions} | {h.chunk.id for h in dense}
        ranked = sorted((c for c in chunk_ids if c in scores), key=lambda c: scores[c], reverse=True)[
            :dense_k
        ]
        found = {c.id: (c, src) for c, src in await self.store.chunks(principal, ranked)}
        hits: list[SearchHit] = []
        for cid in ranked:
            if cid in found:
                chunk, source = found[cid]
                hits.append(
                    SearchHit(
                        chunk=chunk,
                        source_name=source,
                        dense_rank=len(hits) + 1,  # the graph rank takes the dense slot RRF reads
                        sparse_rank=None,
                        dense_score=scores[cid],
                        sparse_score=None,
                    )
                )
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
