-- HippoRAG 2 graph. A phrase is shared (identity merge) but a fact belongs to exactly one chunk, so deleting
-- a chunk deletes its facts and visibility of a fact is the visibility of its chunk. Phrases and synonym
-- edges carry no access rule of their own: queries reach them only through visible facts.
-- {DIM} is the active embedding dimension; switching models needs the graph re-indexed.
CREATE TABLE graph_phrases (
    id        text PRIMARY KEY,           -- hash of tenant + normalised text
    tenant_id text NOT NULL,
    text      text NOT NULL,
    embedding vector({DIM}) NOT NULL
);
CREATE INDEX graph_phrases_tenant_idx ON graph_phrases (tenant_id);
CREATE INDEX graph_phrases_hnsw ON graph_phrases USING hnsw (embedding vector_cosine_ops);

CREATE TABLE graph_facts (
    id         bigserial PRIMARY KEY,
    chunk_id   text NOT NULL REFERENCES chunks (id) ON DELETE CASCADE,
    subject_id text NOT NULL REFERENCES graph_phrases (id),
    predicate  text NOT NULL,
    object_id  text NOT NULL REFERENCES graph_phrases (id),
    embedding  vector({DIM}) NOT NULL
);
CREATE INDEX graph_facts_chunk_idx ON graph_facts (chunk_id);
CREATE INDEX graph_facts_hnsw ON graph_facts USING hnsw (embedding vector_cosine_ops);

CREATE TABLE graph_synonyms (
    a     text NOT NULL REFERENCES graph_phrases (id) ON DELETE CASCADE,
    b     text NOT NULL REFERENCES graph_phrases (id) ON DELETE CASCADE,
    score real NOT NULL,
    PRIMARY KEY (a, b),
    CHECK (a < b)
);
CREATE INDEX graph_synonyms_b_idx ON graph_synonyms (b);
