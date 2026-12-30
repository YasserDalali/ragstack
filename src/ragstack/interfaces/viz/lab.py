"""What the lab's buttons do, as async generators of (event, payload). No web framework in here.
Every event carries `t_ms` (since the job started) and `dt_ms` (since the previous event)."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from psycopg.errors import LockNotAvailable
from psycopg.rows import dict_row

from ragstack.application.generation import EvidenceGrader, GroundedAnswerer
from ragstack.application.ingestion import GraphIndexer, IngestionPipeline, OpenIE
from ragstack.application.metering import MeteredLLM
from ragstack.application.retrieval import GraphSearchIndex
from ragstack.domain.models import Principal, RetrievedChunk, Scores
from ragstack.domain.ports import LLM, ChatMessage, Completion, SearchHit, SubGraph
from ragstack.infrastructure.di.container import Container
from ragstack.infrastructure.repositories.graph import PostgresGraph
from ragstack.infrastructure.repositories.search import VISIBLE_CTE, PostgresHybridSearch

from .audit import Event, audit, touched
from .sample import Sample

QA_K = 5  # passages the model reads, as in the paper
LAB = {"lab": True}  # metadata of every document the lab stores: it deletes no other
LOCK_WAIT = "5s"  # how long a reset waits for documents that are being written
_MAX_NODES = 400

Emit = Callable[[str, dict[str, Any]], dict[str, Any]]

_COUNTS = """
SELECT
 (SELECT count(*) FROM documents WHERE tenant_id = %(t)s AND deleted_at IS NULL) AS documents,
 (SELECT count(*) FROM chunks c JOIN documents d ON d.id = c.document_id
   WHERE d.tenant_id = %(t)s AND d.deleted_at IS NULL) AS chunks,
 (SELECT count(*) FROM graph_facts f JOIN chunks c ON c.id = f.chunk_id
   JOIN documents d ON d.id = c.document_id WHERE d.tenant_id = %(t)s AND d.deleted_at IS NULL) AS facts,
 (SELECT count(*) FROM graph_phrases WHERE tenant_id = %(t)s) AS phrases,
 (SELECT count(*) FROM graph_synonyms___M__ y JOIN graph_phrases p ON p.id = y.a
   WHERE p.tenant_id = %(t)s) AS synonyms,
 (SELECT count(*) FROM users WHERE tenant_id = %(t)s) AS users
"""
_DELETED = """
SELECT source_name AS name FROM documents WHERE tenant_id = %(t)s GROUP BY source_name
HAVING bool_and(deleted_at IS NOT NULL)
"""
_DOCS = """
SELECT d.source_name AS name, count(f.id) AS facts,
       count(DISTINCT c.id) = count(DISTINCT g.chunk_id) AS graph
FROM documents d LEFT JOIN chunks c ON c.document_id = d.id LEFT JOIN graph_facts f ON f.chunk_id = c.id
LEFT JOIN graph_chunks g ON g.chunk_id = c.id
WHERE d.tenant_id = %(t)s AND d.deleted_at IS NULL GROUP BY d.source_name
"""
# The access rule written a second time, on purpose: the audit must not trust the retrieval SQL. Covers the
# tenant's chunks and the ones the run touched, which would be another tenant's if the retrieval were wrong.
_CHUNKS_AUDIT = """
SELECT c.id, d.id AS doc, d.source_name, d.deleted_at IS NULL AS live,
  d.tenant_id = %(t)s AND d.deleted_at IS NULL AND EXISTS (
    SELECT 1 FROM access_grants g WHERE g.document_id = d.id AND (
        g.principal_type = 'everyone'
        OR (g.principal_type = 'user' AND g.principal_id = %(user)s)
        OR (g.principal_type = 'group' AND g.principal_id = ANY(%(groups)s)))) AS readable
FROM chunks c JOIN documents d ON d.id = c.document_id
WHERE d.tenant_id = %(t)s OR c.id = ANY(%(touched)s)
"""
# A phrase is hidden when no fact in a readable chunk mentions it.
_HIDDEN_PHRASES = """
SELECT p.id, p.text FROM graph_phrases p
WHERE (p.id = ANY(%(touched)s) OR (p.tenant_id = %(t)s AND EXISTS (
      SELECT 1 FROM graph_facts f WHERE f.subject_id = p.id OR f.object_id = p.id)))
  AND NOT EXISTS (SELECT 1 FROM graph_facts f WHERE (f.subject_id = p.id OR f.object_id = p.id)
                  AND f.chunk_id = ANY(%(readable)s))
"""
_EVERYTHING = """visible AS (
    SELECT d.id, d.source_name FROM documents d WHERE d.tenant_id = %(tenant)s AND d.deleted_at IS NULL
)"""


@dataclass(frozen=True)
class Hidden:
    """What one user may not read."""

    chunks: dict[str, str]  # id -> source
    phrases: dict[str, str]  # id -> text
    documents: int  # stored, not deleted, and not readable


class _AllChunks(PostgresHybridSearch):
    """The production search without the access rule, to show what the rule withholds. Lab only."""

    def __init__(self, c: Container) -> None:
        super().__init__(c._pool(), c.embedder.dimension, c.embedding_table)
        self.sql = self.sql.replace(VISIBLE_CTE, _EVERYTHING)


class _AllGraph(PostgresGraph):
    def _sql(self, statement: str) -> str:
        return super()._sql(statement).replace(VISIBLE_CTE, _EVERYTHING)


def _pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


class Busy(RuntimeError):
    pass


def graph_edges(sub: SubGraph) -> list[tuple[str, str, float]]:
    """One undirected edge per node pair, with the largest weight it is seen with, as the ranking uses it."""
    best: dict[tuple[str, str], float] = {}
    for a, b, w in [*sub.fact_edges, *sub.synonym_edges, *((c, p, 1.0) for c, p in sub.mentions)]:
        if a != b:
            best[_pair(a, b)] = max(best.get(_pair(a, b), 0.0), w)
    return [(a, b, w) for (a, b), w in best.items()]


class Meter(MeteredLLM):
    """Also keeps the raw text of the latest reply, to show it."""

    def __init__(self, llm: LLM) -> None:
        super().__init__(llm)
        self.last = ""

    async def complete(
        self, messages: list[ChatMessage], max_tokens: int = 1024, temperature: float = 0.0
    ) -> Completion:
        reply = await super().complete(messages, max_tokens, temperature)
        self.last = reply.text
        return reply

    def snapshot(self) -> dict[str, Any]:
        return {
            "llm_calls": self.calls,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost_usd": round(self.cost_usd, 6),
        }


def _evidence(h: SearchHit) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=h.chunk, source_name=h.source_name, scores=Scores(dense=h.dense_score, dense_rank=h.dense_rank)
    )


async def grade_and_answer(
    c: Container,
    meter: Meter,
    question: str,
    evidence: list[RetrievedChunk],
    observe: Callable[[str, dict[str, Any]], Any],
) -> None:
    """Grade the evidence, then write a cited answer. Both methods end the same way."""
    score, reason, _, _ = await EvidenceGrader(meter).grade(question, evidence)
    observe("grade", {"score": score, "reason": reason, "raw": meter.last})
    ans, _, _ = await GroundedAnswerer(meter, c.config.generation).answer(question, evidence, score)
    observe(
        "answer",
        {
            "text": ans.text,
            "refused": ans.refused,
            "reason": ans.refusal_reason,
            "evidence": ans.evidence,
            "citations": [
                {"index": x.index, "chunk_id": x.chunk_id, "source": x.source_name} for x in ans.citations
            ],
        },
    )


class Lab:
    def __init__(self, container: Container, sample: Sample, busy: asyncio.Lock | None = None) -> None:
        self.c = container
        self.sample = sample
        self._busy = busy or asyncio.Lock()  # shared by every request for this tenant that writes

    # ---- plumbing ----------------------------------------------------------------------------
    async def rows(self, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        assert self.c.pool is not None
        async with self.c.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sql, params)
            return list(await cur.fetchall())

    async def _stream(
        self, work: Callable[[Emit], Awaitable[None]], writes: bool = False
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        if writes and self._busy.locked():
            yield "error", {"message": "another job is still running"}
            return
        if writes:
            await self._busy.acquire()  # free, as checked just above, so this does not wait
        queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
        t0 = last = time.perf_counter()

        def emit(step: str, payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal last
            now = time.perf_counter()
            out = {**payload, "t_ms": round((now - t0) * 1000), "dt_ms": round((now - last) * 1000)}
            last = now
            queue.put_nowait((step, out))
            return out

        async def run() -> None:
            try:
                await work(emit)
                emit("done", {})
            except Exception as e:  # shown in the UI instead of a dropped stream
                queue.put_nowait(("error", {"message": f"{type(e).__name__}: {e}"}))
            finally:
                queue.put_nowait(None)

        task = asyncio.create_task(run())
        if writes:  # with the job, not with this stream: a closed page ends the stream first
            task.add_done_callback(lambda _: self._busy.release())
        try:
            while (item := await queue.get()) is not None:
                yield item
            await asyncio.wait({task})  # the project is free again before the last event is out
        finally:
            task.cancel()

    # ---- state and reset ---------------------------------------------------------------------
    async def state(self) -> dict[str, Any]:
        t = {"t": self.sample.tenant}
        counts = (await self.rows(_COUNTS.replace("__M__", str(self.c.model_id)), t))[0]
        indexed = {r["name"]: r for r in await self.rows(_DOCS, t)}
        deleted = {r["name"] for r in await self.rows(_DELETED, t)}  # by hand, so indexing leaves them out
        docs = [
            {
                "name": d.name,
                "title": d.title,
                "acl": d.acl,
                "indexed": d.name in indexed,
                "graph": d.name in indexed and indexed[d.name]["graph"],
                "facts": indexed[d.name]["facts"] if d.name in indexed else 0,
            }
            for d in self.sample.docs
            if d.name not in deleted
        ]
        return {**counts, "docs": docs}

    async def clear(self) -> None:
        """Delete everything the lab stored for this project. The caller holds the project's lock."""
        t = self.sample.tenant
        assert self.c.pool is not None
        try:
            async with self.c.pool.connection() as conn:  # one transaction: all of it or nothing
                # No document may arrive in between. Writes of every tenant queue behind this lock, so it
                # does not wait for long.
                await conn.execute("SELECT set_config('lock_timeout', %s, true)", (LOCK_WAIT,))
                await conn.execute("LOCK TABLE documents IN SHARE ROW EXCLUSIVE MODE")
                cur = await conn.execute(
                    "SELECT 1 FROM documents WHERE tenant_id = %s AND NOT metadata @> %s::jsonb LIMIT 1",
                    (t, json.dumps(LAB)),
                )
                if await cur.fetchone() is not None:
                    raise PermissionError(
                        f"{t} holds documents that were not added in the lab, so it is left alone"
                    )
                cur = await conn.execute(  # an older version of the sample may have given these groups
                    "SELECT DISTINCT g.principal_id FROM access_grants g JOIN documents d "
                    "ON d.id = g.document_id WHERE d.tenant_id = %s AND g.principal_type = 'group'",
                    (t,),
                )
                granted = [group for (group,) in await cur.fetchall()]
                # chunks, grants and facts go with their document
                await conn.execute("DELETE FROM documents WHERE tenant_id = %s", (t,))
                await conn.execute("DELETE FROM graph_phrases WHERE tenant_id = %s", (t,))
                for u in self.sample.users:  # only what the sample gave them
                    await conn.execute(
                        "DELETE FROM group_members WHERE tenant_id = %s AND user_id = %s "
                        "AND group_id = ANY(%s)",
                        (t, u.id, [*u.groups, *granted]),
                    )
                    await conn.execute(
                        "DELETE FROM users u WHERE tenant_id = %s AND id = %s AND NOT EXISTS (SELECT 1 FROM "
                        "group_members g WHERE g.tenant_id = u.tenant_id AND g.user_id = u.id)",
                        (t, u.id),
                    )
        except LockNotAvailable as e:
            raise Busy("documents are being written elsewhere, try again in a moment") from e

    @property
    def lock(self) -> asyncio.Lock:
        """The project's writing lock, for a caller that must not run beside a job. Raises when one runs."""
        if self._busy.locked():
            raise Busy("another job is still running")
        return self._busy

    # ---- indexing ----------------------------------------------------------------------------
    async def _backfill(self, name: str, indexer: GraphIndexer) -> int:
        """Adds the graph to a stored document, for the chunks that have none."""
        rows = await self.rows(
            "SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id WHERE d.tenant_id = %(t)s "
            "AND d.source_name = %(n)s AND d.deleted_at IS NULL "
            "AND NOT EXISTS (SELECT 1 FROM graph_chunks g WHERE g.chunk_id = c.id)",
            {"t": self.sample.tenant, "n": name},
        )
        chunks = await self.c.chunks.get_many([r["id"] for r in rows])
        await indexer.save(self.sample.tenant, await indexer.prepare(self.sample.tenant, chunks))
        return len(chunks)

    def index(
        self, acls: set[str] | None = None, graph: bool = True
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Index the sample. `acls` (e.g. {"everyone", "group:g1"}) limits it to those access groups.
        `graph=False` embeds and stores chunks only, which is quick and needs no LLM."""

        async def work(emit: Emit) -> None:
            s, c = self.sample, self.c
            meter = Meter(c.llm)
            current = {"doc": ""}

            def tag(step: str, payload: dict[str, Any]) -> None:
                emit(step, {**payload, "doc": current["doc"]})

            indexer = GraphIndexer(OpenIE(meter, observer=tag), c.embedder, c.graph_store, observer=tag)
            pipeline = IngestionPipeline(
                c.parsers,
                c.embedder,
                c.documents,
                c.chunks,
                None,
                c.config.chunking,
                graph=indexer if graph else None,
            )
            before = await self.state()
            kept = {d["name"] for d in before["docs"]}
            docs = [d for d in s.docs if d.name in kept and (acls is None or d.acl in acls)]
            emit("start", {"docs": len(docs), "state": before})
            for u in s.users:
                await c.access.ensure_user(s.tenant, u.id, list(u.groups))
            emit("users", {"users": [u.id for u in s.users]})
            done = {d["name"]: d for d in before["docs"] if d["indexed"]}
            for d in docs:
                current["doc"] = d.name
                if d.name in done and (not graph or done[d.name]["graph"]):
                    emit("doc_skip", {"doc": d.name})
                    continue
                if d.name in done:  # stored for hybrid search, graph still missing
                    emit("doc_start", {"doc": d.name, "acl": d.acl, "text": d.text})
                    n = await self._backfill(d.name, indexer)
                    emit("doc_done", {"doc": d.name, "chunks": n, "state": await self.state()})
                    continue
                emit("doc_start", {"doc": d.name, "acl": d.acl, "text": d.text})
                _, chunks = await pipeline.ingest(d.path, s.tenant, d.grants(), dict(LAB))
                emit("doc_done", {"doc": d.name, "chunks": chunks, "state": await self.state()})
            emit("summary", {"state": await self.state(), **meter.snapshot()})

        return self._stream(work, writes=True)

    # ---- querying ----------------------------------------------------------------------------
    async def hidden_from(self, principal: Principal, events: list[Event]) -> Hidden:
        """Everything this principal may NOT see: in this project, and among what the run touched."""
        ids = touched(events)
        p = {
            "t": principal.tenant_id,
            "user": principal.user_id,
            "groups": sorted(principal.group_ids),
            "touched": ids,
        }
        rows = await self.rows(_CHUNKS_AUDIT, p)
        p["readable"] = [r["id"] for r in rows if r["readable"]]
        return Hidden(
            chunks={r["id"]: r["source_name"] for r in rows if not r["readable"]},
            phrases={r["id"]: r["text"] for r in await self.rows(_HIDDEN_PHRASES, p)},
            documents=len({r["doc"] for r in rows if r["live"] and not r["readable"]}),
        )

    async def unrestricted(self) -> tuple[Principal, PostgresHybridSearch, PostgresGraph]:
        """A reader of every document in the project, and the stores that serve them."""
        g = self.c.config.graph
        assert self.c.model_id is not None
        return (
            Principal(tenant_id=self.sample.tenant, user_id="unrestricted"),
            _AllChunks(self.c),
            _AllGraph(self.c._pool(), self.c.model_id, g.synonym_threshold, g.synonym_k),
        )

    def query(
        self, user: str, question: str, answer: bool = True, compare: bool = True
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        async def work(emit: Emit) -> None:
            c, t = self.c, self.sample.tenant
            principal = await c.access.resolve(t, user)
            emit("start", {"user": user, "groups": sorted(principal.group_ids), "question": question})
            meter = Meter(c.llm)
            vector = await c.embedder.embed_query(question)
            emit("embed", {"dim": len(vector)})
            events: list[Event] = []

            def observe(step: str, payload: dict[str, Any]) -> None:
                events.append((step, emit(step, payload)))

            index = GraphSearchIndex(c.hybrid, c.graph_store, meter, c.config.graph, observe)
            hits = await index.search(principal, question, vector, c.config.search.dense_k, 0)
            if answer:
                evidence = [_evidence(h) for h in hits[:QA_K]]
                await grade_and_answer(c, meter, question, evidence, observe)
            run_ms = events[-1][1]["t_ms"] if events else 0
            hidden = await self.hidden_from(principal, events)
            checks = audit(events, hidden.chunks, hidden.phrases)
            emit(
                "audit",
                {
                    "checks": checks,
                    "leaks": sum(x["count"] for x in checks),
                    "hidden_documents": hidden.documents,
                    "hidden_phrases": len(hidden.phrases),
                },
            )
            steps = {s: p["dt_ms"] for s, p in events}
            emit(
                "summary",
                {
                    "total_ms": run_ms,
                    "steps": {"embed": 0, **steps},
                    "fell_back": any(s == "fallback" for s, _ in events),
                    **meter.snapshot(),
                },
            )
            if compare:
                await self._compare(emit, question, vector, hidden)

        return self._stream(work)

    async def _compare(self, emit: Emit, question: str, vector: list[float], hidden: Hidden) -> None:
        """Run the same question as an unrestricted reader to show what the ACL withheld."""
        if not hidden.documents:
            emit("compare", {"same_as_all": True, "withheld": [], "oracle": []})
            return
        c = self.c
        reader, chunks, graph = await self.unrestricted()
        meter = Meter(c.llm)
        idx = GraphSearchIndex(chunks, graph, meter, c.config.graph)
        full = (await idx.search(reader, question, vector, c.config.search.dense_k, 0))[:QA_K]
        rows = [
            {"chunk": h.chunk.id, "source": h.source_name, "rank": i, "text": h.chunk.text[:200]}
            for i, h in enumerate(full, 1)
        ]
        withheld = [r for r in rows if r["chunk"] in hidden.chunks]
        emit("compare", {"same_as_all": False, "oracle": rows, "withheld": withheld, **meter.snapshot()})

    # ---- graph -------------------------------------------------------------------------------
    async def _graph_of(self, principal: Principal, store: PostgresGraph) -> dict[str, Any]:
        """The user's visible graph. Nodes and edges carry the facts and passages a hover card shows."""
        sub = await store.subgraph(principal)
        edges = graph_edges(sub)
        degree: dict[str, int] = {}
        for a, b, _ in edges:
            degree[a] = degree.get(a, 0) + 1
            degree[b] = degree.get(b, 0) + 1
        chunk_ids = {cid for cid, _ in sub.mentions}
        keep = set(sorted(degree, key=lambda n: degree[n], reverse=True)[:_MAX_NODES])
        synonyms = {_pair(a, b): w for a, b, w in sub.synonym_edges}
        phrase_ids = [n for n in keep if n not in chunk_ids]
        chunks = {ch.id: (ch, src) for ch, src in await store.chunks(principal, list(keep & chunk_ids))}
        title = {d.name: d.title for d in self.sample.docs}
        label = {cid: title.get(src, src) for cid, (_, src) in chunks.items()}
        by_pair: dict[tuple[str, str], list[dict[str, str]]] = {}
        by_node: dict[str, list[str]] = {}
        names: dict[str, set[str]] = {}  # as the documents this user can read spell them
        for f in await store.visible_facts(principal):
            names.setdefault(f.subject_id, set()).add(f.triple.subject)
            names.setdefault(f.object_id, set()).add(f.triple.object)
            t = f"{f.triple.subject} {f.triple.predicate} {f.triple.object}"
            by_pair.setdefault(_pair(f.subject_id, f.object_id), []).append(
                {"fact": t, "from": label.get(f.chunk_id, f.chunk_id[:6])}
            )
            for n in (f.subject_id, f.object_id, f.chunk_id):
                by_node.setdefault(n, []).append(t)
        seen_in: dict[str, list[str]] = {}
        for cid, pid in sub.mentions:
            seen_in.setdefault(pid, []).append(label.get(cid, cid[:6]))
        nodes: list[dict[str, Any]] = [
            {
                "id": p,
                "kind": "phrase",
                "label": min(names[p]),
                "degree": degree.get(p, 0),
                "facts": by_node.get(p, [])[:8],
                "passages": sorted(set(seen_in.get(p, []))),
            }
            for p in phrase_ids
        ]
        nodes += [
            {
                "id": cid,
                "kind": "chunk",
                "label": label[cid],
                "text": ch.text[:420],
                "degree": degree.get(cid, 0),
                "facts": by_node.get(cid, [])[:8],
            }
            for cid, (ch, _) in chunks.items()
        ]
        out_edges = []
        for a, b, w in edges:
            if a not in keep or b not in keep:
                continue
            k = _pair(a, b)
            kind = "synonym" if k in synonyms else "fact" if k in by_pair else "mention"
            e: dict[str, Any] = {"a": a, "b": b, "w": w, "kind": kind}
            if kind == "fact":
                e["facts"] = by_pair[k]
            if kind == "synonym":
                e["score"] = round(synonyms[k], 3)
            out_edges.append(e)
        return {"nodes": nodes, "edges": out_edges, "truncated": len(degree) > _MAX_NODES}

    async def graph(self, user: str, ghosts: bool = False) -> dict[str, Any]:
        principal = await self.c.access.resolve(self.sample.tenant, user)
        view = await self._graph_of(principal, self.c.graph_store)
        if not ghosts:
            return view
        reader, _, graph = await self.unrestricted()
        full = await self._graph_of(reader, graph)
        seen = {n["id"] for n in view["nodes"]}
        seen_edges = {(min(e["a"], e["b"]), max(e["a"], e["b"])) for e in view["edges"]}
        for n in full["nodes"]:
            n["hidden"] = n["id"] not in seen
        for e in full["edges"]:
            e["hidden"] = (min(e["a"], e["b"]), max(e["a"], e["b"])) not in seen_edges
        return full
