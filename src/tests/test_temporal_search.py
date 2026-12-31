"""Offline zero-GPU unit tests for `microscope.temporal_search`."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from microscope.temporal_search import coarse_to_fine_search, strided_window_indices


def _spike_scorer(window: np.ndarray | torch.Tensor) -> float:
    arr = window.detach().cpu().numpy() if isinstance(window, torch.Tensor) else np.asarray(window)
    return float(np.max(arr[..., 0]))


@pytest.mark.parametrize("offset", (0, 56, 136, 240))
def test_coarse_to_fine_search_localizes_16tok_anomaly_in_8_calls(offset: int) -> None:
    rng = np.random.default_rng(100 + offset)
    traj = 0.05 * rng.standard_normal((8, 256, 16))
    traj[:, offset : offset + 16, 0] += 3.0

    result = coarse_to_fine_search(traj, _spike_scorer, n_quadrants=4, n_subwindows=4, window_size=16)
    true_center = offset + 8.0
    assert result.n_calls == 8
    assert result.stopped_early is False
    assert abs(result.estimated_center - true_center) <= 16.0
    assert result.peak_score > 2.5
    json.dumps(result.to_dict())


def test_coarse_to_fine_search_early_stop_and_torch_input() -> None:
    clean_traj = torch.zeros((256, 8), dtype=torch.float32)
    early = coarse_to_fine_search(
        clean_traj,
        _spike_scorer,
        early_stop_threshold=0.35,
    )
    assert early.stopped_early is True
    assert early.n_calls == 4
    assert early.fine_scores is None

    spiked_traj = clean_traj.clone()
    spiked_traj[176:192, 0] = 2.5
    zoomed = coarse_to_fine_search(
        spiked_traj,
        _spike_scorer,
        early_stop_threshold=0.35,
    )
    assert zoomed.stopped_early is False
    assert zoomed.n_calls == 8
    assert zoomed.best_window == (176, 192)
    assert zoomed.estimated_center == 184.0


def test_temporal_search_validates_inputs() -> None:
    assert len(strided_window_indices(0, 64, window_size=16)) == 16
    with pytest.raises(ValueError):
        strided_window_indices(0, 0, window_size=16)
    with pytest.raises(ValueError):
        coarse_to_fine_search(np.zeros((16,)), _spike_scorer)
