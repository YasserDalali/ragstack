-- HippoRAG 2 graph. A phrase is shared (identity merge) but a fact belongs to exactly one chunk, so deleting
-- a chunk deletes its facts, and a fact is visible exactly when its chunk is. Phrases and synonym edges carry
-- no access rule of their own: queries reach them only through visible facts, and a fact keeps its own wording
-- so that a shared phrase never shows how a hidden document spells it.
CREATE TABLE graph_phrases (
    id        text PRIMARY KEY,           -- hash of tenant + normalised text
    tenant_id text NOT NULL,
    text      text NOT NULL             -- normalised, so it shows no document's spelling
);
CREATE INDEX graph_phrases_tenant_idx ON graph_phrases (tenant_id);

CREATE TABLE graph_facts (
    id         text PRIMARY KEY,
    chunk_id   text NOT NULL REFERENCES chunks (id) ON DELETE CASCADE,
    subject_id text NOT NULL REFERENCES graph_phrases (id),
    subject    text NOT NULL,
    predicate  text NOT NULL,
    object_id  text NOT NULL REFERENCES graph_phrases (id),
    object     text NOT NULL
);
CREATE INDEX graph_facts_chunk_idx ON graph_facts (chunk_id);
CREATE INDEX graph_facts_subject_idx ON graph_facts (subject_id);
CREATE INDEX graph_facts_object_idx ON graph_facts (object_id);

-- chunks the extraction has read, with or without finding a fact; `ragstack graph build` does the others
CREATE TABLE graph_chunks (chunk_id text PRIMARY KEY REFERENCES chunks (id) ON DELETE CASCADE);

-- Vectors live in tables per embedding model, like chunk_emb_<id>, so a model switch covers the graph too.
-- `linked` is false until the phrase's synonym edges for that model are stored.
CREATE FUNCTION create_graph_vectors(model integer, dimension integer) RETURNS void LANGUAGE plpgsql AS $$
BEGIN
    EXECUTE format('CREATE TABLE graph_phrase_emb_%s (
        phrase_id text PRIMARY KEY REFERENCES graph_phrases (id) ON DELETE CASCADE,
        embedding vector(%s) NOT NULL,
        linked    boolean NOT NULL DEFAULT false)', model, dimension);
    EXECUTE format('CREATE INDEX ON graph_phrase_emb_%s (phrase_id) WHERE NOT linked', model);
    EXECUTE format('CREATE TABLE graph_fact_emb_%s (
        fact_id   text PRIMARY KEY REFERENCES graph_facts (id) ON DELETE CASCADE,
        embedding vector(%s) NOT NULL)', model, dimension);
    EXECUTE format('CREATE TABLE graph_synonyms_%s (
        a     text NOT NULL REFERENCES graph_phrases (id) ON DELETE CASCADE,
        b     text NOT NULL REFERENCES graph_phrases (id) ON DELETE CASCADE,
        score real NOT NULL,
        PRIMARY KEY (a, b),
        CHECK (a < b))', model);
    EXECUTE format('CREATE INDEX ON graph_synonyms_%s (b)', model);
    IF dimension <= 2000 THEN  -- the most that HNSW can index; a larger model is searched without
        EXECUTE format('CREATE INDEX ON graph_phrase_emb_%s USING hnsw (embedding vector_cosine_ops)', model);
        EXECUTE format('CREATE INDEX ON graph_fact_emb_%s USING hnsw (embedding vector_cosine_ops)', model);
    END IF;
END $$;
SELECT create_graph_vectors(id, dimension) FROM embedding_models;
