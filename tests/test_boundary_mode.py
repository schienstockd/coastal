"""`boundary_mode='watershed'` keeps the grown extent but splits touching cells along the image's dark
valley instead of where embedding growth from the two seeds happens to meet.

Setup: two seeds (prob peaks at x=36 and x=76) inside one connected foreground, a uniform embedding
(so growth is a pure race between seeds), and a frame with a dark valley at x=64 — off the midpoint
the race picks. The first test is the load-bearing one: the default must reproduce previous output.
"""
import numpy as np
import pytest
import torch

from coastal.segment import LearnedAffinityInference, TwoPassSegmentationInference

H, W = 48, 112
VALLEY = 64


class _TwoSeedModel(torch.nn.Module):
    def __init__(self, D=8):
        super().__init__()
        self.num_metrics = 0
        yy, xx = np.ogrid[:H, :W]
        g = lambda cx, s: np.exp(-((yy - 24) ** 2) / (2 * 8 ** 2) - (xx - cx) ** 2 / (2 * s ** 2))  # noqa: E731
        prob = np.clip(0.9 * np.maximum(g(36, 14), g(76, 14)), 1e-4, 1 - 1e-4)
        self._logit = np.log(prob / (1 - prob)).astype(np.float32)
        emb = np.zeros((D, H, W), np.float32)
        emb[0] = 1.0
        self._emb = emb
        self._dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b = x.shape[0]
        return (torch.from_numpy(self._logit)[None, None].repeat(b, 1, 1, 1),
                torch.from_numpy(self._emb)[None].repeat(b, 1, 1, 1))


def _frame():
    f = np.ones((H, W), np.float32)
    f[:, VALLEY - 1:VALLEY + 2] = 0.1
    return f


BASE = dict(device="cpu", seed_size=15, prob_threshold=0.2, affinity_threshold=0.3,
            prob_weight=0.0, merge_max_distance=0.0, min_component_size=5, max_iter=200)


def _run(**kw):
    inf = LearnedAffinityInference(model=_TwoSeedModel().eval(), **{**BASE, **kw})
    return np.asarray(inf.predict_frame(_frame(), {})[1])


def test_default_is_affinity_and_unchanged():
    assert np.array_equal(_run(), _run(boundary_mode='affinity'))


def test_affinity_split_misses_the_valley():
    """The failure the option exists for; if this stops holding, the next test proves nothing."""
    inst = _run()
    assert len(np.unique(inst)) - 1 == 2
    assert inst[24, VALLEY - 4] != inst[24, 36]


def test_watershed_splits_at_the_valley_and_keeps_the_extent():
    aff, ws = _run(), _run(boundary_mode='watershed')
    assert len(np.unique(ws)) - 1 == 2
    assert ws[24, VALLEY - 4] == ws[24, 36] != 0
    assert ws[24, VALLEY + 4] == ws[24, 76] != 0
    assert ws[24, 36] != ws[24, 76]
    assert np.array_equal(ws > 0, aff > 0)


def test_unknown_boundary_mode_is_refused():
    with pytest.raises(ValueError):
        _run(boundary_mode='valley')


def test_two_pass_passes_boundary_mode_to_both_passes():
    inf = TwoPassSegmentationInference(model=_TwoSeedModel().eval(), device="cpu",
                                       boundary_mode='watershed', boundary_sigma=2.0)
    assert inf.pass1.boundary_mode == inf.pass2.boundary_mode == 'watershed'
    assert inf.pass1.boundary_sigma == inf.pass2.boundary_sigma == 2.0
