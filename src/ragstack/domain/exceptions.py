class RagstackError(Exception):
    """Base class for every error raised by ragstack."""


class DocumentNotFound(RagstackError):
    pass


class Forbidden(RagstackError):
    pass


class EmbeddingDimensionMismatch(RagstackError):
    def __init__(self, expected: int, got: int) -> None:
        super().__init__(f"embedding dimension mismatch: index has {expected}, embedder gave {got}")


class EmbeddingModelMismatch(RagstackError):
    def __init__(self, stored_name: str, stored_dim: int, configured_name: str, configured_dim: int) -> None:
        super().__init__(
            f"this database holds vectors from {stored_name} ({stored_dim} dims) but the configured "
            f"embedder is {configured_name} ({configured_dim} dims). Configure {stored_name}, or "
            f"re-embed into the new model first."
        )


class EmbeddingModelNotReady(RagstackError):
    pass


class EmbeddingModelSwitched(RagstackError):
    def __init__(self) -> None:
        super().__init__(
            "the embedding model was switched after this process started, so it can no longer ingest "
            "and nothing was saved. Restart it with the active model configured."
        )


class GenerationFailed(RagstackError):
    pass


class PermanentJobError(RagstackError):
    """A job that cannot work however often it is tried: it goes straight to the dead letter queue."""


class JobLost(RagstackError):
    """Another claim took this job over, so this run must not record anything for it."""
