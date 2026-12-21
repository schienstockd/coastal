"""Tests for the shared plane-joining rule (`coastal.utils.link_planes`) and its use in
`match_masks_3d` / `_bridge_label_gaps`. See docs/SEGMENTATION.md → 3D stitching."""

import numpy as np

from coastal.utils import _bridge_label_gaps, link_planes, match_masks_3d


def test_best_iou_wins_over_first_touching_partner():
    # Below: one cell. Above: a sliver (id 1) grazing the cell and the cell's real continuation
    # (id 2). The old rule took the FIRST partner over the threshold — at 0.0 any touch — so the
    # sliver got the cell's label and the continuation became a new object.
    m = np.zeros((2, 12, 12), dtype=np.int32)
    m[0, 2:10, 2:10] = 5
    m[1, 2:10, 3:10] = 2
    m[1, 2:10, 1:3] = 1          # overlaps the cell in one column only
    out = match_masks_3d(m, stitch_threshold=0.0, gap_tolerance=0)
    assert out[1, 5, 6] == out[0, 5, 6]
    assert out[1, 5, 1] != out[0, 5, 6]


def _cap_on_section(cap_rows=slice(4, 7), cap_cols=slice(4, 7)):
    """A 10x10 section with a 3x3 cap fully inside it on the next plane (IoU 0.09)."""
    m = np.zeros((2, 14, 14), dtype=np.int32)
    m[0, 1:11, 1:11] = 1
    m[1, cap_rows, cap_cols] = 1
    return m


def test_cap_stays_separate_without_cover():
    out = match_masks_3d(_cap_on_section(), stitch_threshold=0.2, gap_tolerance=0)
    assert out[1, 5, 5] != out[0, 5, 5]


def test_cover_joins_a_small_cap_down():
    out = match_masks_3d(_cap_on_section(), stitch_threshold=0.2, gap_tolerance=0,
                         stitch_cover=0.5)
    assert out[1, 5, 5] == out[0, 5, 5]


def test_cover_respects_the_area_cap():
    out = match_masks_3d(_cap_on_section(), stitch_threshold=0.2, gap_tolerance=0,
                         stitch_cover=0.5, stitch_cover_max_area=8)     # cap is 9 px
    assert out[1, 5, 5] != out[0, 5, 5]


def test_cover_respects_the_fraction_cap():
    # 6x6 = 36 px inside 100 px: more than a third, so it is not a "small piece".
    m = _cap_on_section(slice(2, 8), slice(2, 8))
    out = match_masks_3d(m, stitch_threshold=0.5, gap_tolerance=0, stitch_cover=0.5)
    assert out[1, 4, 4] != out[0, 4, 4]


def test_cover_joins_a_section_up_onto_a_cap():
    # The cap is the FIRST plane of its chain, so the section above may take its label.
    m = _cap_on_section()[::-1].copy()
    out = match_masks_3d(m, stitch_threshold=0.2, gap_tolerance=0, stitch_cover=0.5)
    assert out[1, 5, 5] == out[0, 5, 5]


def test_cover_does_not_chain_two_cells_through_a_small_piece():
    # Cell A (plane 0), a small piece inside it (plane 1, joins A by the down rule), then cell B
    # over the piece (plane 2). The piece is not a cap — its chain started at plane 0 — so B must
    # not take A's label through it.
    m = np.zeros((3, 14, 14), dtype=np.int32)
    m[0, 1:11, 1:11] = 1
    m[1, 4:7, 4:7] = 1
    m[2, 2:12, 2:12] = 1
    out = match_masks_3d(m, stitch_threshold=0.2, gap_tolerance=0, stitch_cover=0.5)
    assert out[1, 5, 5] == out[0, 5, 5]
    assert out[2, 10, 10] != out[0, 5, 5]


def test_link_planes_is_one_to_one_for_like_sized_objects():
    below = np.zeros((10, 10), dtype=np.int32)
    below[2:8, 2:8] = 1
    above = np.zeros((10, 10), dtype=np.int32)
    above[2:8, 2:5] = 1
    above[2:8, 5:8] = 2
    lut = link_planes(below, above, stitch_threshold=0.0)
    assert sorted(lut[1:].tolist()) in ([0, 1], [1, 0])     # one half continues, one starts


def test_bridge_claims_go_to_the_best_iou_not_the_iteration_order():
    # Labels 1 and 2 both end at plane 0 and both overlap label 3, which starts at plane 2.
    # Label 2 overlaps it far better, so 2 must win whatever order the labels are visited in.
    p0 = np.zeros((10, 10), dtype=np.int32)
    p0[0:10, 0:2] = 1
    p0[0:10, 2:10] = 2
    p1 = np.zeros_like(p0)
    p2 = np.zeros_like(p0)
    p2[0:10, 1:10] = 3
    out = _bridge_label_gaps([p0.copy(), p1, p2.copy()], gap_tolerance=1, iou_threshold=0.3)
    assert out[2][5, 5] == 2
