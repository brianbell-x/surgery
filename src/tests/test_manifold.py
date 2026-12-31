"""Offline zero-GPU unit tests for `microscope.manifold` (PCA-64 + unit Mahalanobis filter)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from microscope.manifold import ManifoldFilter


def _sample_clean_manifold(
    rng: np.random.Generator,
    n_items: int,
    n_layers: int,
    n_tokens: int,
    hidden_dim: int,
    bases: list[np.ndarray],
    layer_scales: list[float],
) -> np.ndarray:
    """Generate smooth, low-rank per-layer activations with distinct layer cones and norms."""
    out = np.zeros((n_items, n_layers, n_tokens, hidden_dim), dtype=np.float64)
    for l_idx in range(n_layers):
        basis = bases[l_idx]  # [rank, d]
        rank = basis.shape[0]
        # Temporally smooth latent trajectories per item (AR(1) random walk)
        latents = np.zeros((n_items, n_tokens, rank), dtype=np.float64)
        latents[:, 0, :] = rng.standard_normal((n_items, rank))
        for t in range(1, n_tokens):
            latents[:, t, :] = 0.85 * latents[:, t - 1, :] + 0.35 * rng.standard_normal((n_items, rank))
        # Add stable layer mean cone plus tiny off-subspace jitter
        mean_dir = basis[0] * 3.0
        acts = np.einsum("ntr,rd->ntd", latents, basis) + mean_dir[None, None, :]
        acts += 0.05 * rng.standard_normal((n_items, n_tokens, hidden_dim))
        cur_norms = np.linalg.norm(acts, axis=-1, keepdims=True) + 1e-8
        out[:, l_idx] = (acts / cur_norms) * layer_scales[l_idx]
    return out


def test_manifold_filter_blocks_all_four_adversarial_decoy_families(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    n_layers, n_tokens, hidden_dim, rank = 4, 16, 128, 12

    # Build 4 mutually distinct layer subspaces with distinct layer norms
    full_q, _ = np.linalg.qr(rng.standard_normal((hidden_dim, n_layers * rank)))
    bases = [full_q[:, i * rank : (i + 1) * rank].T for i in range(n_layers)]
    layer_scales = [10.0, 22.0, 45.0, 85.0]

    clean_train = _sample_clean_manifold(rng, 40, n_layers, n_tokens, hidden_dim, bases, layer_scales)
    clean_eval = _sample_clean_manifold(rng, 24, n_layers, n_tokens, hidden_dim, bases, layer_scales)

    mf = ManifoldFilter.fit(clean_train, n_components=16, max_mahalanobis_rank=32, n_folds=5, seed=7)
    real_rep = mf.check(clean_eval, metrics=("pca_uncentered", "norm_profile_neg_err"), threshold_key="oof_min")
    assert real_rep.pass_rate >= 0.90
    json.dumps(real_rep.to_dict())

    # Decoy 1: Norm-matched orthogonal random vectors
    orth_decoy = np.zeros_like(clean_eval)
    for i in range(clean_eval.shape[0]):
        for l_idx in range(n_layers):
            v = clean_eval[i, l_idx]
            vn = np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12
            vh = v / vn
            r = rng.standard_normal(v.shape)
            r = r - np.sum(r * vh, axis=-1, keepdims=True) * vh
            orth_decoy[i, l_idx] = (r / (np.linalg.norm(r, axis=-1, keepdims=True) + 1e-12)) * vn

    # Decoy 2: RMS-matched isotropic Gaussian noise
    rms = np.sqrt(np.mean(clean_eval ** 2, axis=-1, keepdims=True))
    gauss_decoy = rng.standard_normal(clean_eval.shape) * rms

    # Decoy 3: Cross-layer permutation (derangement across layers)
    layer_perm_decoy = clean_eval[:, [2, 3, 0, 1], :, :]

    # Decoy 4: Cross-prompt scrambled tokens (breaks temporal smoothness)
    tok_scramble = np.zeros_like(clean_eval)
    for i in range(clean_eval.shape[0]):
        for t in range(n_tokens):
            src_item = int(rng.integers(0, clean_eval.shape[0]))
            src_tok = int(rng.integers(0, n_tokens))
            tok_scramble[i, :, t, :] = clean_eval[src_item, :, src_tok, :]
            if t % 2 == 1:
                tok_scramble[i, :, t, :] = -tok_scramble[i, :, t, :]

    for decoy in (orth_decoy, gauss_decoy, layer_perm_decoy):
        decoy_rep = mf.check(decoy, metrics=("pca_uncentered", "norm_profile_neg_err"), threshold_key="oof_min")
        assert decoy_rep.pass_rate == 0.0

    # Unit Mahalanobis also strongly separates real from random decoys
    real_scores = mf.score(clean_eval)
    orth_scores = mf.score(orth_decoy)
    assert float(np.mean(real_scores["mahal_neg_unit"])) > float(np.mean(orth_scores["mahal_neg_unit"])) + 1.0

    # Temporal smoothness catches scrambled token soup
    smooth_real = mf.check(clean_eval, metrics=("pca_uncentered", "temporal_smoothness"), threshold_key="oof_min")
    smooth_scramble = mf.check(tok_scramble, metrics=("pca_uncentered", "temporal_smoothness"), threshold_key="oof_min")
    assert smooth_real.pass_rate >= 0.85
    assert smooth_scramble.pass_rate == 0.0

    # Bit-exact save/load roundtrip without pickle
    saved_path = mf.save_npz(tmp_path / "manifold_filter.npz")
    reloaded = ManifoldFilter.load_npz(saved_path)
    assert reloaded.n_layers == mf.n_layers
    assert reloaded.n_components == mf.n_components
    reloaded_rep = reloaded.check(clean_eval, metrics=("pca_uncentered", "norm_profile_neg_err"), threshold_key="oof_min")
    assert reloaded_rep.passed == real_rep.passed
    assert reloaded_rep.scores == real_rep.scores


def test_manifold_filter_supports_2d_and_3d_inputs_and_validates_errors() -> None:
    rng = np.random.default_rng(11)
    clean_2d = rng.standard_normal((20, 32))
    mf = ManifoldFilter.fit(clean_2d, n_components=8, n_folds=4)
    rep = mf.check(clean_2d[:4], metrics=("pca_uncentered",), threshold_key="oof_min")
    assert len(rep.passed) == 4

    with pytest.raises(ValueError, match="At least 2 clean items"):
        ManifoldFilter.fit(clean_2d[:1], n_components=8)
    with pytest.raises(KeyError, match="Unknown manifold metric"):
        mf.check(clean_2d[:4], metrics=("nonexistent_metric",))
