"""`outline_threshold` splits the outline from seeding and growing, which used to share `prob_threshold`.

Why the parameter exists: one `prob_threshold` decides where seeds may sit, what may be grown into,
and the final outline. A tight outline needs a high cutoff, but a dim cell touching a bright one then
has no seed above it, and the bright cell's seed grows over both. Seeding low and trimming the grown
cells to a high cutoff keeps both cells and the tight outline.

The first test is the load-bearing one: the default None must reproduce the previous behaviour
exactly, because every tuned parameter set was found against it.
"""
import numpy as np
import pytest
import torch

from coastal.segment import LearnedAffinityInference, TwoPassSegmentationInference

H, W = 64, 96


class _TouchingCellsModel(torch.nn.Module):
    """Returns a fixed prob map + one uniform embedding, so the test exercises inference only.

    A bright, large cell touching a dim, small one; the model returns logits (inference applies
    the sigmoid).
    """

    def __init__(self, D=8):
        super().__init__()
        self.num_metrics = 0
        yy, xx = np.ogrid[:H, :W]
        g = lambda cy, cx, s, pk: pk * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s ** 2))  # noqa: E731
        prob = np.clip(g(32, 40, 6, 0.95) + g(32, 56, 3, 0.4), 1e-4, 1 - 1e-4)
        self.prob = prob
        self._logit = np.log(prob / (1 - prob)).astype(np.float32)
        emb = np.zeros((D, H, W), np.float32)
        emb[0] = 1.0                       # uniform embedding -> growing is unconstrained
        self._emb = emb
        self._dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b = x.shape[0]
        p = torch.from_numpy(self._logit)[None, None].repeat(b, 1, 1, 1)
        e = torch.from_numpy(self._emb)[None].repeat(b, 1, 1, 1)
        return p, e


@pytest.fixture
def model():
    return _TouchingCellsModel().eval()


BASE = dict(device="cpu", seed_size=7, seed_blur_sigma=2.0, affinity_threshold=0.3,
            prob_weight=0.0, merge_max_distance=0.0, min_component_size=5, max_iter=80)


def _run(model, **kw):
    inf = LearnedAffinityInference(model=model, **{**BASE, **kw})
    _, instances, _ = inf.predict_frame(np.zeros((H, W), np.float32), {})
    return np.asarray(instances)


def _n(inst):
    return len(np.unique(inst)) - 1


def test_default_is_bit_identical_to_previous_behaviour(model):
    for pt in (0.05, 0.35):
        assert np.array_equal(_run(model, prob_threshold=pt),
                              _run(model, prob_threshold=pt, outline_threshold=None))


def test_a_high_prob_threshold_alone_merges_the_touching_cells(model):
    """The failure the parameter exists for; if this stops holding, the next test proves nothing."""
    assert _n(_run(model, prob_threshold=0.35)) == 1
    assert _n(_run(model, prob_threshold=0.05)) == 2


def test_outline_threshold_keeps_both_cells_with_the_tight_outline(model):
    loose = _run(model, prob_threshold=0.05)
    tight = _run(model, prob_threshold=0.35)
    both = _run(model, prob_threshold=0.05, outline_threshold=0.35)
    assert _n(both) == 2
    # The outline is the 0.35 one: every labelled pixel clears it, the area matches 0.35 alone.
    assert (model.prob[both > 0] > 0.35).all()
    assert (both > 0).sum() == pytest.approx((tight > 0).sum(), rel=0.1)
    assert (both > 0).sum() < 0.5 * (loose > 0).sum()


def test_two_pass_does_not_relabel_the_trimmed_rim(model):
    """Pass 2 searches where pass 1 left foreground, which includes the rim trimmed off a pass-1
    cell; pass 2 trims to the same outline, so the rim must stay unlabelled."""
    kw = dict(device="cpu", prob_threshold=0.05, outline_threshold=0.35,
              seed_size_large=7, seed_blur_sigma_large=2.0, affinity_threshold_large=0.3,
              prob_weight_large=0.0, merge_max_distance_large=0.0,
              seed_size_small=7, affinity_threshold_small=0.3, prob_weight_small=0.0,
              merge_max_distance_small=0.0, min_component_size=5, max_iter=80)
    inf = TwoPassSegmentationInference(model=model, **kw)
    _, inst, _, prov = inf.predict_frame(np.zeros((H, W), np.float32), {}, return_provenance=True)
    assert (prov == 2).sum() == 0
    assert (model.prob[np.asarray(inst) > 0] > 0.35).all()


def test_two_pass_update_params_reaches_the_pass2_mask(model):
    inf = TwoPassSegmentationInference(model=model, device="cpu", prob_threshold=0.05)
    inf.update_params(outline_threshold=0.35)
    assert inf.outline_threshold == 0.35
    assert inf.pass1.outline_threshold == inf.pass2.outline_threshold == 0.35
