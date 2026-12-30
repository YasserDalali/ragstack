"""A 2D map of embeddings, so semantic closeness becomes distance on a page.

UMAP when there are enough points and umap-learn is installed, PCA otherwise. Both can place a new point
(the question) on the map they fitted. Pure numpy: no I/O, no database."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

MIN_UMAP = 12  # UMAP's neighbour graph is meaningless below this
_EDGE = 1.25  # a question far from every document may sit slightly outside the unit square


@dataclass
class Projection:
    method: str  # "umap" or "pca"
    coords: np.ndarray  # (n, 2), scaled to [-1, 1]
    _model: Any
    _mean: np.ndarray
    _basis: np.ndarray
    _lo: np.ndarray
    _span: np.ndarray

    def _scale(self, raw: np.ndarray) -> np.ndarray:
        return np.asarray(np.clip(2 * (raw - self._lo) / self._span - 1, -_EDGE, _EDGE))

    def place(self, vector: list[float] | np.ndarray) -> list[float]:
        """Where a new vector lands on this map."""
        v = np.asarray(vector, dtype=np.float32)[None, :]
        raw = self._model.transform(v) if self.method == "umap" else (v - self._mean) @ self._basis.T
        return [float(x) for x in self._scale(np.asarray(raw))[0]]


def _pca(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    if len(x) < 2:
        return np.zeros((len(x), 2)), mean, np.zeros((2, x.shape[1]))
    _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
    basis = vt[:2] if len(vt) >= 2 else np.vstack([vt[0], np.zeros_like(vt[0])])
    return (x - mean) @ basis.T, mean, basis


def _umap(x: np.ndarray) -> Any:
    from umap import UMAP  # type: ignore[attr-defined,unused-ignore]  # optional: ragstack[viz]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return UMAP(  # type: ignore[no-untyped-call,unused-ignore]
            n_components=2,
            n_neighbors=min(15, len(x) - 1),
            min_dist=0.25,
            metric="cosine",
            random_state=42,  # the same corpus gives the same map
        ).fit(x)  # type: ignore[no-untyped-call,unused-ignore]


def fit(vectors: list[Any]) -> Projection:
    x = np.asarray(vectors, dtype=np.float32)
    if x.ndim != 2 or len(x) == 0:
        raise ValueError("need at least one vector")
    _, mean, basis = _pca(x)
    model: Any = None
    method = "pca"
    if len(x) >= MIN_UMAP:
        try:
            model = _umap(x)
            raw = np.asarray(model.embedding_)
            method = "umap"
        except ImportError:
            pass
    if model is None:
        raw = (x - mean) @ basis.T
    lo, hi = raw.min(axis=0), raw.max(axis=0)
    span = np.where(hi - lo > 1e-9, hi - lo, 1.0)
    p = Projection(method, np.zeros_like(raw), model, mean, basis, lo, span)
    p.coords = p._scale(raw) if len(x) > 1 else np.zeros_like(raw)
    return p
