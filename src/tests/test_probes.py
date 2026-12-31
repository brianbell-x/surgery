"""Offline zero-GPU unit tests for `microscope.probes`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from microscope.probes import (
    CovarianceRidgeProbe,
    evaluate_patch_collateral,
    fit_collateral_monitor,
    fit_covariance_ridge_probe,
    fit_direction_ranker,
    solve_protected_ridge,
    stack_layer_features,
)


def test_dual_woodbury_matches_exact_primal_normal_equations() -> None:
    rng = np.random.default_rng(7)
    n_cal, n_prot, d, m = 24, 30, 64, 3
    xc = rng.standard_normal((n_cal, d))
    xp = rng.standard_normal((n_prot, d))
    yc = rng.standard_normal((n_cal, m))
    alpha, lam = 4.0, 1.5

    w_dual = solve_protected_ridge(xc, yc, xp, alpha_protected=alpha, ridge_lambda=lam)
    c_cal = (xc.T @ xc) / n_cal
    c_protected = (xp.T @ xp) / n_prot
    rhs = (xc.T @ yc) / n_cal
    w_primal = np.linalg.solve(c_cal + alpha * c_protected + lam * np.eye(d), rhs)

    assert w_dual.shape == (d, m)
    assert float(np.max(np.abs(w_dual - w_primal))) < 1e-10


def test_covariance_ridge_probe_suppresses_protected_nuisance_and_roundtrips(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    d = 128
    u_true = np.eye(d)[0]
    u_nuisance = np.eye(d)[1]

    n_cal = 40
    y_cal = np.array([1] * 20 + [0] * 20, dtype=np.int64)
    sign = 2.0 * y_cal - 1.0
    x_cal = (
        0.15 * rng.standard_normal((n_cal, d))
        + 1.0 * sign[:, None] * u_true[None, :]
        + 3.0 * sign[:, None] * u_nuisance[None, :]
    )
    x_prot = (
        0.15 * rng.standard_normal((60, d))
        + 6.0 * rng.standard_normal((60, 1)) * u_nuisance[None, :]
    )
    # Disjoint eval flips nuisance opposite to the true defect
    y_eval = np.array([1] * 20 + [0] * 20, dtype=np.int64)
    sign_ev = 2.0 * y_eval - 1.0
    x_eval = (
        0.15 * rng.standard_normal((40, d))
        + 1.0 * sign_ev[:, None] * u_true[None, :]
        - 3.0 * sign_ev[:, None] * u_nuisance[None, :]
    )

    naive = fit_covariance_ridge_probe(x_cal, y_cal, x_prot, alpha_protected=0.0, ridge_lambda=0.5)
    reg = fit_covariance_ridge_probe(
        torch.from_numpy(x_cal),
        y_cal,
        torch.from_numpy(x_prot),
        alpha_protected=20.0,
        ridge_lambda=0.5,
        layers=(4, 16, 28),
    )

    naive_acc = float(np.mean((np.array(naive.score(x_eval).probabilities) >= 0.5) == (y_eval == 1)))
    reg_rep = reg.score(x_eval)
    reg_acc = float(np.mean((np.array(reg_rep.probabilities) >= 0.5) == (y_eval == 1)))

    assert reg_acc >= 0.95
    assert reg_acc > naive_acc + 0.50
    assert reg_rep.advisory_only is True
    json.dumps(reg_rep.to_dict())

    npz_path = reg.save_npz(tmp_path / "ridge_probe.npz")
    reloaded = CovarianceRidgeProbe.load_npz(npz_path)
    assert reloaded.layers == (4, 16, 28)
    assert reloaded.score(x_eval).probabilities == reg_rep.probabilities


def test_direction_ranker_ranks_causal_direction_above_decoy_and_noise() -> None:
    rng = np.random.default_rng(123)
    d = 256
    u_defect = np.eye(d)[0]
    u_nuisance = np.eye(d)[1]

    pos_l16 = 0.2 * rng.standard_normal((32, d)) + 1.2 * u_defect + 3.5 * u_nuisance
    neg_l16 = 0.2 * rng.standard_normal((32, d))
    prot_l16 = 0.2 * rng.standard_normal((64, d)) + 8.0 * rng.standard_normal((64, 1)) * u_nuisance

    ranker = fit_direction_ranker(
        pos_by_layer={16: pos_l16},
        neg_by_layer={16: neg_l16},
        protected_by_layer={16: prot_l16},
        ridge_lambda=1.0,
    )
    candidates = [
        {"id": "true_causal_defect", "layer": 15, "vec": u_defect + 0.05 * rng.standard_normal(d), "kind": "defect"},
        {"id": "protected_nuisance_decoy", "layer": 16, "vec": u_nuisance, "kind": "confound"},
        *[
            {"id": f"orth_rand_{i:02d}", "layer": 16, "vec": rng.standard_normal(d), "kind": "random"}
            for i in range(20)
        ],
    ]

    rep = ranker.rank(candidates, top_k=3)
    assert rep.advisory_only is True
    assert rep.ranked_candidates[0]["id"] == "true_causal_defect"
    assert rep.ranked_candidates[0]["matched_calibrated_layer"] == 16
    assert rep.recommended_ids[0] == "true_causal_defect"
    top_score = rep.ranked_candidates[0]["whitened_alignment"]
    decoy_score = next(r["whitened_alignment"] for r in rep.ranked_candidates if r["id"] == "protected_nuisance_decoy")
    max_rand = max(r["whitened_alignment"] for r in rep.ranked_candidates if r["kind"] == "random")
    assert top_score > 0.65
    assert top_score > 3.0 * decoy_score
    assert top_score > 3.0 * max_rand
    json.dumps(rep.to_dict())


def test_collateral_monitor_separates_structured_damage_from_clean_and_random_noise() -> None:
    rng = np.random.default_rng(999)
    n, n_layers, d = 40, 3, 512

    q, _ = np.linalg.qr(rng.standard_normal((d, 8)))
    u_prot = q.T
    base_pools, clean_diffs, unprot_diffs, rand_diffs = {}, {}, {}, {}

    for pool in ("reasoning", "general"):
        coeffs = 4.0 * rng.standard_normal((n, n_layers, 8))
        base_pools[pool] = np.einsum("nlk,kd->nld", coeffs, u_prot) + 0.1 * rng.standard_normal((n, n_layers, d))

        raw_clean = rng.standard_normal((n, n_layers, d))
        raw_clean -= np.einsum("nld,kd,kj->nlj", raw_clean, u_prot, u_prot)
        clean_diffs[pool] = raw_clean / (np.linalg.norm(raw_clean, axis=-1, keepdims=True) + 1e-12) * 0.05

        unprot = np.einsum("nlk,kd->nld", rng.standard_normal((n, n_layers, 8)), u_prot)
        unprot_diffs[pool] = unprot / (np.linalg.norm(unprot, axis=-1, keepdims=True) + 1e-12) * 4.0

        rnd = rng.standard_normal((n, n_layers, d))
        rand_diffs[pool] = rnd / (np.linalg.norm(rnd, axis=-1, keepdims=True) + 1e-12) * 4.0

    monitor = fit_collateral_monitor(base_pools, top_k_subspace=8)
    rep_clean = monitor.score_diffs(clean_diffs, patch_name="clean", damage_threshold=0.08)
    rep_unprot = monitor.score_diffs(unprot_diffs, patch_name="unprotected", damage_threshold=0.08)
    rep_rand = monitor.score_diffs(rand_diffs, patch_name="random_matched", damage_threshold=0.08)

    assert rep_clean.rejected is False
    assert rep_unprot.rejected is True
    assert rep_unprot.mean_protected_subspace_energy > 20.0 * rep_rand.mean_protected_subspace_energy
    assert rep_unprot.combined_damage_index > 40.0 * rep_clean.combined_damage_index

    summary = evaluate_patch_collateral(
        base_protected_by_pool=base_pools,
        patch_diffs={"clean": clean_diffs, "unprotected": unprot_diffs},
        damage_threshold=0.08,
    )
    assert summary["passed"] == ["clean"]
    assert summary["rejected"] == ["unprotected"]
    assert summary["norm_matched_random_control"] is not None
    assert summary["advisory_only"] is True
    json.dumps(summary)

    stacked = stack_layer_features(base_pools["reasoning"][:8], logit_lens=rng.standard_normal((8, 2, d)))
    assert stacked.shape == (8, 4 * d)
