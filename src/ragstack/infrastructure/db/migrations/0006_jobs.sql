CREATE TABLE IF NOT EXISTS ingest_jobs (
    id             text PRIMARY KEY,
    tenant_id      text NOT NULL,
    document_id    text NOT NULL,
    source_name    text NOT NULL DEFAULT '',
    path           text NOT NULL DEFAULT '',
    grants         jsonb NOT NULL DEFAULT '[]',
    status         text NOT NULL DEFAULT 'queued'
                   CHECK (status IN ('queued', 'running', 'succeeded', 'dead')),
    attempts       int NOT NULL DEFAULT 0,
    run_after      timestamptz NOT NULL DEFAULT now(),
    worker_id      text,
    last_heartbeat timestamptz,
    error          text,
    created_at     timestamptz NOT NULL DEFAULT now(),
    updated_at     timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ingest_jobs_lane_idx ON ingest_jobs (status, run_after, created_at);

CREATE TABLE IF NOT EXISTS graph_jobs (
    id             text PRIMARY KEY,
    tenant_id      text NOT NULL,
    document_id    text NOT NULL,
    source_name    text NOT NULL DEFAULT '',
    path           text NOT NULL DEFAULT '',
    grants         jsonb NOT NULL DEFAULT '[]',
    status         text NOT NULL DEFAULT 'queued'
                   CHECK (status IN ('queued', 'running', 'succeeded', 'dead')),
    attempts       int NOT NULL DEFAULT 0,
    run_after      timestamptz NOT NULL DEFAULT now(),
    worker_id      text,
    last_heartbeat timestamptz,
    error          text,
    created_at     timestamptz NOT NULL DEFAULT now(),
    updated_at     timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS graph_jobs_lane_idx ON graph_jobs (status, run_after, created_at);
