.PHONY: web web-dev install lint fmt type test check db seed eval beir financebench musique 2wiki hotpotqa nq popqa run
install: ; uv sync --all-extras
# The retrieval lab UI is a React app in frontend/. `make web` builds it into src/ragstack/interfaces/viz/web, which `ragstack viz` serves.
web:     ; cd frontend && npm ci --no-audit --no-fund && npm run build
web-dev: ; cd frontend && npm ci --no-audit --no-fund && npm run dev  # hot reload; proxies /api to `ragstack viz` on :8090
lint:    ; uv run ruff check . && uv run ruff format --check .
fmt:     ; uv run ruff format . && uv run ruff check --fix .
type:    ; uv run mypy
test:    ; uv run pytest -q
check:   lint type test
db:      ; docker compose -f docker/docker-compose.yml up -d postgres
seed:    ; bash evals/seed.sh
eval:    ; uv run ragstack eval evals/golden/handbook.jsonl $(foreach c,$(wildcard evals/configs/*.yaml),--config $(c))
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
	bash .data/financebench/seed.sh
	uv run ragstack eval .data/financebench/golden.jsonl --out evals/runs-financebench $(foreach c,$(wildcard evals/configs/*.yaml),--config $(c))
# Multi-hop and simple-QA benchmarks with a seeded ACL layer: make musique SIZE=smoke
# (needs real embeddings: RAGSTACK_EMBEDDER=fastembed RAGSTACK_RERANKER=fastembed)
SIZE ?= sample
MULTIHOP_CONFIGS = $(foreach c,$(wildcard evals/configs/*.yaml),--config $(c))
define MULTIHOP
$(1):
	python3 -m evals.multihop.prepare $(1) --size $(SIZE)
	bash .data/multihop/$(1)-$(SIZE)/seed.sh
	uv run ragstack eval .data/multihop/$(1)-$(SIZE)/golden.jsonl --tag baseline --out evals/runs-$(1)-$(SIZE)/baseline $(MULTIHOP_CONFIGS)
	uv run ragstack eval .data/multihop/$(1)-$(SIZE)/golden.jsonl --tag restricted --out evals/runs-$(1)-$(SIZE)/restricted $(MULTIHOP_CONFIGS)
endef
$(foreach d,musique 2wiki hotpotqa nq popqa,$(eval $(call MULTIHOP,$(d))))
run:     ; uv run ragstack serve --reload
