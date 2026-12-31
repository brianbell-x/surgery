"""Internal float64 linear algebra routines for probes, manifold filtering, and controls."""

from microscope.linalg.manifold_math import (
    calibrate_manifold_thresholds,
    fit_layer_manifold_stats,
    score_layer_manifold,
    stable_top_svd,
)
from microscope.linalg.orthogonal import (
    is_sparse_row_key,
    make_sparse_row_delta,
    orthogonal_control_deltas,
    orthogonal_random_vector,
)
from microscope.linalg.ridge import (
    compute_protected_subspaces,
    l2_normalize_rows,
    solve_protected_ridge,
    solve_whitened_direction,
    to_numpy_f64,
)

__all__ = [
    "calibrate_manifold_thresholds",
    "compute_protected_subspaces",
    "fit_layer_manifold_stats",
    "is_sparse_row_key",
    "l2_normalize_rows",
    "make_sparse_row_delta",
    "orthogonal_control_deltas",
    "orthogonal_random_vector",
    "score_layer_manifold",
    "solve_protected_ridge",
    "solve_whitened_direction",
    "stable_top_svd",
    "to_numpy_f64",
]
