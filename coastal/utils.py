"""Utilities for 3D mask matching and IOU computation."""

import numpy as np
from scipy.sparse import coo_array


def filter_small_cells(instances_4d: np.ndarray, min_voxels: int = 200) -> np.ndarray:
    """Remove cells smaller than min_voxels from each timepoint.

    Args:
        instances_4d: [T, Z, H, W] integer label array
        min_voxels:   minimum 3D voxel count to keep a cell

    Returns:
        filtered copy of instances_4d with small labels set to 0
    """
    out = instances_4d.copy()
    for t in range(out.shape[0]):
        flat = out[t].ravel()
        if flat.max() == 0:
            continue
        counts = np.bincount(flat)                                    # index = label
        small  = np.where((counts < min_voxels) & (np.arange(len(counts)) > 0))[0]
        if small.size:
            out[t][np.isin(out[t], small)] = 0
    return out


def label_overlap(x, y, dtype=np.uint16):
    """Compute overlap matrix between two label maps (sparse)."""
    x = x.ravel()
    y = y.ravel()
    z = [1] * len(x)
    return coo_array((z, (x, y)), shape=(int(x.max()) + 1, int(y.max()) + 1), dtype=dtype)


def intersection_over_union(x, y, dtype=np.uint16):
    """True IOU (Jaccard) between label maps x and y, as a sparse [n_x, n_y] matrix.

    iou[i, j] = |x==i ∩ y==j| / |x==i ∪ y==j|, matching the cellpose stitch3D
    definition (Stringer et al. 2021, Cellpose ``metrics._intersection_over_union``).
    Row 0 / column 0 are the background labels; callers slice them off (``[1:, 1:]``).
    Returns a CSR matrix so downstream ``.argmax``/``.max``/``.toarray`` still work.
    """
    overlap = label_overlap(x, y, dtype=dtype).tocsr()
    area_x = np.asarray(overlap.sum(axis=1)).ravel()   # pixels per x-label (over all y incl. bg)
    area_y = np.asarray(overlap.sum(axis=0)).ravel()   # pixels per y-label (over all x incl. bg)
    coo = overlap.tocoo()
    union = area_x[coo.row] + area_y[coo.col] - coo.data
    iou_data = coo.data / union
    return coo_array((iou_data, (coo.row, coo.col)), shape=overlap.shape).tocsr().astype(np.float32)


def _overlap_pairs(a, b):
    """Every (label in a, label in b) pair that shares pixels, with the counts needed to score it.

    Background (0) is left out. Sparse: only pairs that actually touch are returned, so the cost is
    one pass over the pixels both planes label, not an [n_a, n_b] matrix.

    Returns ``(ia, ib, inter, area_a, area_b)``: 1-D arrays, one entry per pair, sorted by
    ``(ia, ib)``. ``area_*`` is each label's full pixel count (not just the overlapping part).
    """
    a = np.asarray(a).ravel().astype(np.int64)
    b = np.asarray(b).ravel().astype(np.int64)
    both = (a > 0) & (b > 0)
    if not both.any():
        e = np.zeros(0, dtype=np.int64)
        return e, e, e, e, e
    nb = int(b.max()) + 1
    keys, inter = np.unique(a[both] * nb + b[both], return_counts=True)
    ia, ib = keys // nb, keys % nb
    area_a = np.bincount(a, minlength=int(a.max()) + 1)[ia]
    area_b = np.bincount(b, minlength=nb)[ib]
    return ia, ib, inter, area_a, area_b


def link_planes(below, above, stitch_threshold=0.0, cover=0.0, cover_max_frac=1 / 3,
                cover_max_area=None, below_first_here=None):
    """Decide which label on ``above`` continues which label on ``below`` (the shared joining rule).

    Returns ``lut`` of length ``above.max() + 1``: ``lut[a]`` is the ``below`` label that ``a``
    continues, 0 when it continues nothing (a new object starts).

    1. **Best IoU, one-to-one** (the cellpose ``stitch3D`` rule; Stringer et al. 2021): pairs with
       IoU > ``stitch_threshold``; each ``below`` object keeps only its best partner, then each
       ``above`` object takes its best remaining one. Ties go to the lowest label, so the result
       does not depend on iteration order.
    2. **Small-piece rule** (``cover`` > 0, off by default). IoU cannot link a small piece to a big
       section: a cell's end cap lying wholly inside the next slice has IoU = its area ratio, e.g.
       0.1. Coverage (overlap / the SMALLER object's area) can. Only objects step 1 left unmatched,
       and only when the small piece is at most ``cover_max_frac`` of the big one's area and at
       most ``cover_max_area`` pixels — without the cap, mid-sized pieces next to oversized
       (multi-cell) objects were joined and separate cell columns got stacked.
       - Down: a small ``above`` piece with >= ``cover`` of it inside a ``below`` object joins it.
         Several pieces may join one object.
       - Up: an unmatched big ``above`` object may take the label of a small ``below`` piece lying
         >= ``cover`` inside it, but only when that piece is a cap — the FIRST plane of its own
         chain (``below_first_here[label]`` True) — and step 1 left it unclaimed. Without the cap
         guard two stacked cells were chained through a small piece between them.

    ``below_first_here``: boolean array indexed by ``below`` label; needed only for the upward
    rule (no array = no upward joins).
    """
    above = np.asarray(above)
    lut = np.zeros(int(above.max()) + 1 if above.size else 1, dtype=np.int64)
    ia, ib, inter, area_a, area_b = _overlap_pairs(above, below)
    if not ia.size:
        return lut
    iou = inter / (area_a + area_b - inter)

    # 1. best IoU, one-to-one
    cand = iou > stitch_threshold
    if cand.any():
        ca, cb, ci = ia[cand], ib[cand], iou[cand]
        best_for_b = np.zeros(int(cb.max()) + 1)
        np.maximum.at(best_for_b, cb, ci)
        keep = ci >= best_for_b[cb]
        ca, cb, ci = ca[keep], cb[keep], ci[keep]
        # an exact tie for one `below` object goes to the lowest `above` label: one-to-one
        order = np.lexsort((ca, cb))
        ca, cb, ci = ca[order], cb[order], ci[order]
        first = np.r_[True, cb[1:] != cb[:-1]]
        ca, cb, ci = ca[first], cb[first], ci[first]
        order = np.lexsort((cb, -ci, ca))          # per a: highest IoU first, then lowest b
        ca, cb = ca[order], cb[order]
        first = np.r_[True, ca[1:] != ca[:-1]]
        lut[ca[first]] = cb[first]
    claimed = np.zeros(int(ib.max()) + 1, dtype=bool)
    claimed[lut[lut > 0]] = True

    if cover <= 0:
        return lut

    max_area = np.inf if cover_max_area is None else cover_max_area
    # 2a. down: small unmatched piece above -> the object below it
    cov_a = inter / area_a
    down = ((lut[ia] == 0) & (cov_a >= cover)
            & (area_a <= cover_max_frac * area_b) & (area_a <= max_area))
    if down.any():
        da, db, dc = ia[down], ib[down], cov_a[down]
        order = np.lexsort((db, -dc, da))
        da, db = da[order], db[order]
        first = np.r_[True, da[1:] != da[:-1]]
        lut[da[first]] = db[first]

    # 2b. up: unmatched object above <- a small cap below it
    if below_first_here is not None:
        cov_b = inter / area_b
        is_cap = np.zeros(ib.shape, dtype=bool)
        inside = ib < len(below_first_here)
        is_cap[inside] = np.asarray(below_first_here, dtype=bool)[ib[inside]]
        up = ((lut[ia] == 0) & (cov_b >= cover) & is_cap & ~claimed[ib]
              & (area_b <= cover_max_frac * area_a) & (area_b <= max_area))
        if up.any():
            ua, ub, uc = ia[up], ib[up], cov_b[up]
            # each cap goes to one object (its best cover), then each object takes one cap
            order = np.lexsort((ua, -uc, ub))
            ua, ub, uc = ua[order], ub[order], uc[order]
            first = np.r_[True, ub[1:] != ub[:-1]]
            ua, ub, uc = ua[first], ub[first], uc[first]
            order = np.lexsort((ub, -uc, ua))
            ua, ub = ua[order], ub[order]
            first = np.r_[True, ua[1:] != ua[:-1]]
            lut[ua[first]] = ub[first]
    return lut


def _bridge_label_gaps(masks_list, gap_tolerance, iou_threshold):
    """Reconnect label chains broken by at most gap_tolerance bad slices.

    Leaves gap slices untouched — only renames the label that resumes after
    the gap so it matches the label that ended before it.

    Pairs are scored sparsely (`_overlap_pairs`) and claimed best-IoU first, ties to the lowest
    labels, so the result does not depend on set iteration order (it used to).
    """
    Z = len(masks_list)

    # First and last Z-slice for each label
    label_first_z, label_last_z = {}, {}
    for z, mask in enumerate(masks_list):
        for lbl in np.unique(mask):
            if lbl == 0:
                continue
            label_first_z.setdefault(int(lbl), z)
            label_last_z[int(lbl)] = z

    # Group labels by their last z (only those ending before the final slice)
    ending_at = {}
    for lbl, z in label_last_z.items():
        if z < Z - 1:
            ending_at.setdefault(z, []).append(lbl)

    for z_last in sorted(ending_at.keys()):
        remaining = set(ending_at[z_last])

        for skip in range(1, gap_tolerance + 1):
            if not remaining:
                break
            z_target = z_last + skip + 1
            if z_target >= Z:
                break

            ref = masks_list[z_last]
            tgt = masks_list[z_target]
            if ref.max() == 0 or tgt.max() == 0:
                continue

            ia, ib, inter, area_a, area_b = _overlap_pairs(ref, tgt)
            iou = inter / (area_a + area_b - inter) if ia.size else inter
            # Only a chain that STARTS at z_target can resume the broken one. A chain already
            # running through the gap is its own object; renaming its tail split it in two and
            # glued the tail onto the label that ended.
            ok = np.array([int(a) in remaining and label_first_z.get(int(b)) == z_target
                           for a, b in zip(ia, ib)], dtype=bool)
            ia, ib, iou = ia[ok], ib[ok], iou[ok]

            # Each ending label considers only its best candidate (as before); if that one is
            # taken it is not bridged. Claims go best IoU first.
            order = np.lexsort((ib, -iou, ia))
            ia, ib, iou = ia[order], ib[order], iou[order]
            first = np.r_[True, ia[1:] != ia[:-1]] if ia.size else np.zeros(0, bool)
            ia, ib, iou = ia[first], ib[first], iou[first]
            order = np.lexsort((ib, ia, -iou))

            claimed = set()
            bridged = set()
            for lbl, col, v in zip(ia[order], ib[order], iou[order]):
                if v <= iou_threshold or col in claimed:
                    continue
                claimed.add(int(col))
                bridged.add(int(lbl))
                for z in range(z_target, Z):
                    masks_list[z][masks_list[z] == col] = lbl

            remaining -= bridged

    return masks_list


def match_masks_3d(masks_3d, stitch_threshold=0.0, gap_tolerance=1, gap_iou_threshold=0.3, dtype=None,
                   stitch_cover=0.0, stitch_cover_max_frac=1 / 3, stitch_cover_max_area=None):
    """
    Match labels across Z dimension: join each plane's objects to the plane below.

    The joining rule is `link_planes` (best IoU one-to-one, plus the optional small-piece rule),
    then single-slice gap bridging.

    Args:
        masks_3d:              [Z, H, W] array or list of [H, W] arrays
        stitch_threshold:      IoU must exceed this to join consecutive slices (default 0.0)
        gap_tolerance:         bridge chains broken by up to this many bad slices (default 1, 0 to disable)
        gap_iou_threshold:     min IOU to accept a gap bridge (default 0.3)
        dtype:                 output dtype
        stitch_cover:          small-piece rule: min fraction of a small piece inside the object in
                               the next slice for it to join (0 = off, the default; 0.5 tested)
        stitch_cover_max_frac: the small piece may be at most this fraction of that object's area
        stitch_cover_max_area: ... and at most this many pixels (None = no cap; one is advised —
                               see `link_planes`)

    Returns:
        masks_3d_matched: [Z, H, W] with consistent labels across Z
    """
    if not isinstance(masks_3d, np.ndarray):
        masks_3d = np.stack(masks_3d, axis=0)
    Z = masks_3d.shape[0]
    masks_list = [masks_3d[z].copy() for z in range(Z)]

    if dtype is None:
        dtype = masks_3d.dtype

    # Normalize labels to be contiguous from 1
    mmin = min([x[x > 0].min() - 1 if np.any(x) else 0 for x in masks_list])
    for i in range(len(masks_list)):
        masks_list[i][masks_list[i] > 0] = masks_list[i][masks_list[i] > 0] - mmin

    mmax = max([x.max() for x in masks_list if x.size > 0])

    # Pass 1: join each slice to the one below. Labels no object continues get fresh ids above
    # every input id, so they never collide with a raw per-plane id further up.
    first_z = {int(i): 0 for i in np.unique(masks_list[0]) if i > 0}   # first slice of each label
    for i in range(len(masks_list) - 1):
        below, above = masks_list[i], masks_list[i + 1]
        first_here = None
        if stitch_cover > 0 and below.max() > 0:
            first_here = np.zeros(int(below.max()) + 1, dtype=bool)
            for lbl in np.unique(below[below > 0]):
                first_here[lbl] = first_z.get(int(lbl)) == i
        lut = link_planes(below, above, stitch_threshold=stitch_threshold, cover=stitch_cover,
                          cover_max_frac=stitch_cover_max_frac,
                          cover_max_area=stitch_cover_max_area, below_first_here=first_here)
        fresh = np.unique(above[above > 0])
        fresh = fresh[lut[fresh] == 0]
        lut[fresh] = np.arange(mmax + 1, mmax + fresh.size + 1)
        mmax += fresh.size
        masks_list[i + 1] = lut[above].astype(above.dtype)
        if stitch_cover > 0:
            for lbl in fresh:                 # a fresh id starts its chain on this slice
                first_z[int(lut[lbl])] = i + 1

    # Pass 2: bridge single-slice gaps
    if gap_tolerance > 0:
        masks_list = _bridge_label_gaps(masks_list, gap_tolerance, gap_iou_threshold)

    # Restore original label range
    for i in range(len(masks_list)):
        masks_list[i][masks_list[i] > 0] = masks_list[i][masks_list[i] > 0] + mmin

    masks_3d_matched = np.stack(masks_list, axis=0)
    return masks_3d_matched.astype(dtype)
