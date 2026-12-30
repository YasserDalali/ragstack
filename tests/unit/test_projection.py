import numpy as np

from ragstack.interfaces.viz.projection import MIN_UMAP, fit


def clusters(n_each: int = 8, dim: int = 24) -> np.ndarray:
    rng = np.random.default_rng(1)
    return np.vstack([rng.normal(c, 0.05, (n_each, dim)) for c in (0.0, 1.0, -1.0)])


def test_small_sets_use_pca_and_fit_the_unit_square():
    x = clusters(2)
    assert len(x) < MIN_UMAP
    p = fit(list(x))
    assert p.method == "pca" and p.coords.shape == (6, 2)
    assert np.abs(p.coords).max() <= 1.0001


def test_a_question_lands_near_the_cluster_it_resembles():
    x = clusters(2)
    p = fit(list(x))
    q = np.array(p.place(x[0] + 0.01))
    nearest = int(np.argmin(np.linalg.norm(p.coords - q, axis=1)))
    assert nearest in (0, 1)  # the two points of its own cluster


def test_one_point_and_empty_input():
    assert fit([np.ones(8)]).coords.tolist() == [[0.0, 0.0]]
    try:
        fit([])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_larger_sets_use_umap_and_are_repeatable():
    x = clusters(8)
    a, b = fit(list(x)), fit(list(x))
    assert a.method == "umap"
    assert np.allclose(a.coords, b.coords)
