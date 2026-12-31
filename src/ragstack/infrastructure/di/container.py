"""Composition root: Settings + RetrievalConfig → adapters → use cases."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from uuid import uuid4

import yaml
from psycopg_pool import AsyncConnectionPool

from ragstack.application.agent import AgenticRag
from ragstack.application.config import RetrievalConfig
from ragstack.application.evaluation import EvalRunner
from ragstack.application.evaluation.judge import Judge
from ragstack.application.generation import EvidenceGrader, GroundedAnswerer
from ragstack.application.ingestion import Contextualizer, GraphIndexer, IngestionPipeline, OpenIE
from ragstack.application.jobs import GraphJob, IngestJob
from ragstack.application.metering import MeteredLLM
from ragstack.application.retrieval import GraphSearchIndex, QueryPlanner, RetrievalPipeline
from ragstack.application.use_cases import Ask, IngestDocument, Search
from ragstack.application.use_cases.ingest_document import grants_for
from ragstack.domain.models import Job, Lane
from ragstack.domain.ports import LLM, DocumentParser, Embedder, Reranker, SearchIndex
from ragstack.infrastructure.config.settings import Settings
from ragstack.infrastructure.db.engine import active_model_id, embedding_table, make_pool, migrate
from ragstack.infrastructure.db.models import embedded_chunks
from ragstack.infrastructure.queue import Handler, PostgresQueue, Workers
from ragstack.infrastructure.repositories.graph import PostgresGraph
from ragstack.infrastructure.repositories.postgres import (
    PostgresAccess,
    PostgresAudit,
    PostgresChunks,
    PostgresDocuments,
    PostgresEvals,
)
from ragstack.infrastructure.repositories.search import PostgresHybridSearch

log = logging.getLogger(__name__)


def load_config(path: str | Path | None) -> RetrievalConfig:
    if not path:
        return RetrievalConfig()
    data = yaml.safe_load(Path(path).read_text()) or {}
    return RetrievalConfig.model_validate(data)


@dataclass
class Container:
    settings: Settings
    config: RetrievalConfig = field(default_factory=RetrievalConfig)
    pool: AsyncConnectionPool | None = None
    model_id: int | None = None  # the active embedding model, set by start()
    workers: Workers | None = None  # set by start_workers()

    async def start(self, check_model: bool = True) -> None:
        if self.pool is None:
            self.pool = make_pool(self.settings.database_url)
        await self.pool.open()
        applied = await migrate(self.pool, self.embedder.dimension, self.embedder.name)
        if applied:
            log.info("applied migrations: %s", applied)
        if check_model:  # refuses a model other than the stored vectors' own
            self.model_id = await active_model_id(self.pool, self.embedder)
            vectors, chunks = await embedded_chunks(self.pool, self.model_id)
            if vectors < chunks:  # e.g. ingested by an API that was not restarted after a switch
                log.warning(
                    "%d of %d chunks have no vector from the active model %s, so dense search cannot find "
                    "them. Run `ragstack models reembed` to fill them in.",
                    chunks - vectors,
                    chunks,
                    self.embedder.name,
                )
            if self.config.graph.enabled and (pending := await self.graph_store.count_pending()):
                log.warning(
                    "%d chunks have no graph, so graph retrieval finds them only through dense search. "
                    "Run `ragstack graph build` for their tenants.",
                    pending,
                )

    async def stop(self) -> None:
        if self.pool is not None:
            await self.pool.close()

    async def start_workers(self) -> None:
        lanes: dict[Lane, tuple[Handler, int]] = {"ingest": (self.ingest_job, self.settings.ingest_workers)}
        if self.config.graph.enabled:
            lanes["graph"] = (self.graph_job, self.settings.graph_workers)
        self.workers = Workers(self._pool(), lanes)
        await self.workers.start()

    async def stop_workers(self) -> None:
        if self.workers is not None:
            await self.workers.stop()

    async def enqueue_ingest(
        self,
        tenant_id: str,
        source_name: str,
        suffix: str,
        body: bytes,
        users: list[str],
        groups: list[str],
        everyone: bool,
    ) -> Job:
        job = Job(
            lane="ingest",
            tenant_id=tenant_id,
            document_id=uuid4().hex,
            source_name=source_name,
            grants=grants_for(users, groups, everyone),
        )
        path = Path(self.settings.spool_dir) / f"{job.id}{suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        job.path = str(path)
        await self.jobs.add(job)
        return job

    @property
    def embedding_table(self) -> str:
        assert self.model_id is not None, "call Container.start() first"
        return embedding_table(self.model_id)

    def _pool(self) -> AsyncConnectionPool:
        assert self.pool is not None, "call Container.start() first"
        return self.pool

    # ---- engines -------------------------------------------------------------------------
    @cached_property
    def embedder(self) -> Embedder:
        s = self.settings
        if s.embedder == "openai" and s.openai_api_key:
            from ragstack.infrastructure.embeddings.openai import OpenAiEmbedder

            return OpenAiEmbedder(s.openai_api_key, s.openai_embedding_model, s.embedding_dimension)
        if s.embedder == "fastembed":
            from ragstack.infrastructure.embeddings.fastembed import FastembedEmbedder

            return FastembedEmbedder(s.fastembed_model)
        from ragstack.infrastructure.embeddings.hashing import HashingEmbedder

        return HashingEmbedder(s.embedding_dimension)

    @cached_property
    def reranker(self) -> Reranker | None:
        s = self.settings
        if s.reranker == "cohere" and s.cohere_api_key:
            from ragstack.infrastructure.rerankers.cohere import CohereReranker

            return CohereReranker(s.cohere_api_key)
        if s.reranker == "fastembed":
            from ragstack.infrastructure.rerankers.fastembed import FastembedReranker

            return FastembedReranker(s.fastembed_reranker_model)
        if s.reranker == "llm":
            from ragstack.infrastructure.rerankers.llm import LlmReranker

            if s.llm == "google" and s.google_api_key:  # flash is already the small, fast tier
                return LlmReranker(self.llm)
            if s.anthropic_api_key:
                from ragstack.infrastructure.llm.anthropic import AnthropicLLM

                return LlmReranker(AnthropicLLM(s.anthropic_api_key, s.rerank_model))
            return LlmReranker(self.llm)
        if s.reranker == "lexical":
            from ragstack.infrastructure.rerankers.lexical import LexicalReranker

            return LexicalReranker()
        return None

    @cached_property
    def llm(self) -> LLM:
        s = self.settings
        if s.llm == "anthropic" and s.anthropic_api_key:
            from ragstack.infrastructure.llm.anthropic import AnthropicLLM

            return AnthropicLLM(s.anthropic_api_key, s.anthropic_model)
        if s.llm == "openai" and s.openai_api_key:
            from ragstack.infrastructure.llm.openai import OpenAiLLM

            return OpenAiLLM(s.openai_api_key, s.openai_chat_model)
        if s.llm == "google" and s.google_api_key:
            from ragstack.infrastructure.llm.google import GoogleAiLLM

            return GoogleAiLLM(s.google_api_key, s.google_model)
        if s.llm == "claude-code":
            from ragstack.infrastructure.llm.claude_code import ClaudeCodeLLM

            return ClaudeCodeLLM(s.claude_code_model, s.claude_code_bin)
        if s.llm not in {"scripted", "anthropic", "openai", "google", "claude-code"}:
            log.warning("unknown llm %r, using scripted", s.llm)
        elif s.llm != "scripted":
            log.warning("no API key for llm=%s, using the scripted offline LLM", s.llm)
        from ragstack.infrastructure.llm.scripted import ScriptedLLM

        return ScriptedLLM()

    @cached_property
    def judge_llm(self) -> LLM:
        s = self.settings
        if s.judge_model and s.llm == "google" and s.google_api_key:
            from ragstack.infrastructure.llm.google import GoogleAiLLM

            return GoogleAiLLM(s.google_api_key, s.judge_model)
        if s.judge_model and s.llm == "claude-code":
            from ragstack.infrastructure.llm.claude_code import ClaudeCodeLLM

            return ClaudeCodeLLM(s.judge_model, s.claude_code_bin)
        if s.judge_model and s.anthropic_api_key:
            from ragstack.infrastructure.llm.anthropic import AnthropicLLM

            return AnthropicLLM(s.anthropic_api_key, s.judge_model)
        return self.llm

    @cached_property
    def parsers(self) -> list[DocumentParser]:
        from ragstack.infrastructure.parsers.text import TextParser

        parsers: list[DocumentParser] = [TextParser(max_chars=self.config.chunking.max_tokens * 4)]
        try:
            from docparse.infrastructure.config.settings import Settings as DocparseSettings
            from docparse.infrastructure.di.container import build_container as build_docparse

            from ragstack.infrastructure.parsers.docparse_adapter import DocparseParser

            parsers.append(
                DocparseParser(
                    build_docparse(DocparseSettings(_env_file=None)),
                    max_chars=self.config.chunking.max_tokens * 4,
                    overlap_blocks=self.config.chunking.overlap_blocks,
                )
            )
        except ImportError:
            log.warning("docparse not installed: only .txt/.md ingestion available")
        return parsers

    # ---- repositories --------------------------------------------------------------------
    @cached_property
    def documents(self) -> PostgresDocuments:
        assert self.model_id is not None, "call Container.start() first"
        return PostgresDocuments(self._pool(), self.model_id)

    @cached_property
    def chunks(self) -> PostgresChunks:
        return PostgresChunks(self._pool())

    @cached_property
    def access(self) -> PostgresAccess:
        return PostgresAccess(self._pool())

    @cached_property
    def audit(self) -> PostgresAudit:
        return PostgresAudit(self._pool())

    @cached_property
    def evals(self) -> PostgresEvals:
        return PostgresEvals(self._pool())

    @cached_property
    def jobs(self) -> PostgresQueue:
        return PostgresQueue(self._pool())

    @cached_property
    def graph_store(self) -> PostgresGraph:
        assert self.model_id is not None, "call Container.start() first"
        g = self.config.graph
        return PostgresGraph(self._pool(), self.model_id, g.synonym_threshold, g.synonym_k)

    @cached_property
    def hybrid(self) -> PostgresHybridSearch:
        return PostgresHybridSearch(self._pool(), self.embedder.dimension, self.embedding_table)

    @cached_property
    def index(self) -> SearchIndex:
        """Hybrid search, or HippoRAG 2 over it when `graph.enabled`."""
        if self.config.graph.enabled:
            return GraphSearchIndex(self.hybrid, self.graph_store, self.llm, self.config.graph)
        return self.hybrid

    # ---- pipelines & use cases -----------------------------------------------------------
    @cached_property
    def index_llm(self) -> MeteredLLM:
        """The LLM as indexing uses it: its totals are what this process spent on building the index."""
        return MeteredLLM(self.llm)

    @cached_property
    def graph_indexer(self) -> GraphIndexer:
        return GraphIndexer(OpenIE(self.index_llm), self.embedder, self.graph_store)

    @cached_property
    def ingestion(self) -> IngestionPipeline:
        ctx = Contextualizer(self.index_llm) if self.config.chunking.contextual else None
        graph = self.graph_indexer if self.config.graph.enabled else None
        return IngestionPipeline(
            self.parsers, self.embedder, self.documents, self.chunks, ctx, self.config.chunking, graph=graph
        )

    @cached_property
    def retrieval(self) -> RetrievalPipeline:
        return RetrievalPipeline(self.index, self.embedder, self.config.search, self.reranker, self.chunks)

    @cached_property
    def agent(self) -> AgenticRag:
        return AgenticRag(
            planner=QueryPlanner(self.llm, self.config.query),
            retrieval=self.retrieval,
            answerer=GroundedAnswerer(self.llm, self.config.generation),
            grader=EvidenceGrader(self.llm),
            config=self.config.agent,
            llm=self.llm,
        )

    @cached_property
    def ingest_document(self) -> IngestDocument:
        return IngestDocument(self.ingestion)

    @cached_property
    def ingest_job(self) -> IngestJob:
        return IngestJob(self.ingestion, self.config.graph.enabled)

    @cached_property
    def graph_job(self) -> GraphJob:
        return GraphJob(self.chunks, self.graph_indexer)

    @cached_property
    def ask(self) -> Ask:
        return Ask(self.access, self.agent, self.audit)

    @cached_property
    def search(self) -> Search:
        return Search(self.access, self.retrieval)

    def eval_runner(self) -> EvalRunner:
        return EvalRunner(lambda: self.ask, Judge(self.judge_llm), self.evals, k=self.config.search.final_k)

    def with_config(self, config: RetrievalConfig) -> Container:
        """A sibling container sharing pool and engines but with another retrieval config (for evals)."""
        c = Container(self.settings, config, self.pool, self.model_id)
        for name in ("embedder", "reranker", "llm", "judge_llm", "parsers"):
            if name in self.__dict__:
                c.__dict__[name] = self.__dict__[name]
        return c


def build_container(settings: Settings | None = None, config: RetrievalConfig | None = None) -> Container:
    s = settings or Settings()
    return Container(s, config or load_config(s.config_path))
