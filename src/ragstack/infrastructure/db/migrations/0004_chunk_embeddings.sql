-- One embeddings table per model (chunk_emb_<id>): a correctly typed vector(dim) column and its own HNSW
-- index, so models of different dimensions never share a column. chunks keeps text and provenance only.
-- Model 1 is the one adopted by 0003. {DIM} is its dimension.
CREATE TABLE chunk_emb_1 (
    chunk_id  text PRIMARY KEY REFERENCES chunks (id) ON DELETE CASCADE,
    embedding vector({DIM}) NOT NULL
);
INSERT INTO chunk_emb_1 (chunk_id, embedding) SELECT id, embedding FROM chunks;
CREATE INDEX chunk_emb_1_hnsw ON chunk_emb_1 USING hnsw (embedding vector_cosine_ops);
ALTER TABLE chunks DROP COLUMN embedding;
