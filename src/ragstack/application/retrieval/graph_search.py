"""HippoRAG 2 retrieval as a SearchIndex, so the pipeline, RRF, reranker and agent loop are untouched.

query → top facts (visible only) → LLM filter → seed phrases + dense-scored passages →
PPR over the principal's visible subgraph → ranked chunks.
Nothing here reads outside what the store returns for this principal. With no surviving fact the
result is the wrapped index's own (dense) result, as in the paper."""

from __future__ import annotations

import json
import logging

from ragstack.application.config import GraphConfig
from ragstack.application.ingestion.openie import json_object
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


def _key(s: str, p: str, o: str) -> tuple[str, str, str]:
    return normalize_phrase(s), normalize_phrase(p), normalize_phrase(o)


class FactFilter:
    """The paper's "recognition memory": an LLM keeps the candidate facts that fit the question."""

    def __init__(self, llm: LLM, config: GraphConfig) -> None:
        self.llm = llm
        self.config = config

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
        rows = json_object(reply.text).get("fact", [])
        wanted = {
            _key(*(str(x) for x in r))
            for r in rows
            if isinstance(rows, list) and isinstance(r, list) and len(r) == 3
        }
        kept = [h for h in hits if _key(h.triple.subject, h.triple.predicate, h.triple.object) in wanted]
        return kept[: self.config.filter_max]


class GraphSearchIndex:
    def __init__(self, base: SearchIndex, store: GraphStore, llm: LLM, config: GraphConfig) -> None:
        self.base = base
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
            log.warning("no query vector: %r is answered by dense search alone", query_text)
            return await self.base.search(principal, query_text, None, dense_k, sparse_k)
        dense = await self.base.search(principal, query_text, query_vector, dense_k, 0)
        facts = await self.store.top_facts(principal, query_vector, self.config.linking_top_k)
        kept = await self.filter.keep(query_text, facts)
        if not kept:
            log.warning(
                "no graph fact kept for %r (%d candidates): the answer falls back to dense search",
                query_text,
                len(facts),
            )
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
        scores = personalized_pagerank(graph_edges(sub), reset, self.config.damping)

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
        return hits
