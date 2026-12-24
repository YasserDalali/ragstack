-- The embedder that built the graph. The vector columns are created at one dimension, so switching models
-- cannot re-embed the graph in place: the search refuses to compare vectors from two models.
CREATE TABLE graph_embedder (
    id    int PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    model text NOT NULL
);
