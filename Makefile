.PHONY: install lint fmt type test check db seed eval beir financebench musique 2wiki hotpotqa nq popqa run
install: ; uv sync --all-extras
lint:    ; uv run ruff check . && uv run ruff format --check .
fmt:     ; uv run ruff format . && uv run ruff check --fix .
type:    ; uv run mypy
test:    ; uv run pytest -q
check:   lint type test
db:      ; docker compose -f docker/docker-compose.yml up -d postgres
# GRAPH=1 ingests with the graph config, records what the ingest cost, and adds that config to the run
GRAPH ?= 0
GRAPH_CONFIG = evals/configs/graph/hipporag2.yaml
CONFIGS = $(foreach c,$(wildcard evals/configs/*.yaml),--config $(c))$(if $(filter 1,$(GRAPH)), --config $(GRAPH_CONFIG))
graph_env = $(if $(filter 1,$(GRAPH)),RAGSTACK_CONFIG_PATH=$(GRAPH_CONFIG) RAGSTACK_INDEX_STATS=$(1))
graph_stats = $(if $(filter 1,$(GRAPH)),--index-stats $(1))
seed:    ; $(call graph_env,evals/runs/index.json) bash evals/seed.sh
eval:    ; uv run ragstack eval evals/golden/handbook.jsonl --out evals/runs $(CONFIGS) $(call graph_stats,evals/runs/index.json)
# BEIR benchmark (needs real embeddings: RAGSTACK_EMBEDDER=fastembed RAGSTACK_RERANKER=fastembed)
BEIR ?= scifact
beir:
	python3 evals/beir/prepare.py $(BEIR)
	uv run ragstack user reader --tenant beir
	uv run ragstack ingest .data/beir/$(BEIR)/corpus/*.md --tenant beir --everyone > /dev/null
	uv run ragstack eval .data/beir/$(BEIR)/golden.jsonl --out evals/runs-$(BEIR) $(foreach c,$(wildcard evals/configs/*.yaml),--config $(c))
# Company 10-K PDFs through docparse (FinanceBench subset, page-level evidence + ACL cases)
financebench:
	python3 evals/financebench/prepare.py
	$(call graph_env,evals/runs-financebench/index.json) bash .data/financebench/seed.sh
	uv run ragstack eval .data/financebench/golden.jsonl --out evals/runs-financebench $(CONFIGS) $(call graph_stats,evals/runs-financebench/index.json)
# Multi-hop and simple-QA benchmarks with a seeded ACL layer: make musique SIZE=smoke
# (needs real embeddings: RAGSTACK_EMBEDDER=fastembed RAGSTACK_RERANKER=fastembed)
SIZE ?= sample
define MULTIHOP
$(1):
	python3 -m evals.multihop.prepare $(1) --size $(SIZE)
	$(call graph_env,evals/runs-$(1)-$(SIZE)/index.json) bash .data/multihop/$(1)-$(SIZE)/seed.sh
	uv run ragstack eval .data/multihop/$(1)-$(SIZE)/golden.jsonl --out evals/runs-$(1)-$(SIZE) $(CONFIGS) $(call graph_stats,evals/runs-$(1)-$(SIZE)/index.json)
endef
$(foreach d,musique 2wiki hotpotqa nq popqa,$(eval $(call MULTIHOP,$(d))))
run:     ; uv run ragstack serve --reload
