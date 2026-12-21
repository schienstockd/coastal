"""Reference prototypes for the coastal / Cecelia segmentation changes in SEG_BOUNDARIES_SESSION_SUMMARY.md.

REFERENCE, NOT GOSPEL. This is scratch code written to test ideas on one 320x320 crop (3SK9EL, project KiTRYL),
patched into coastal from a notebook-style kernel. It was never run inside coastal or Cecelia, has no tests,
and its thresholds were picked by looking at one crop. Re-derive, test and tune before relying on any of it.

Contents
  1. watershed_boundaries      - redraw boundaries between touching grown regions along image valleys
  2. stitch_planes_v2          - z-linking: best-IoU one-to-one + small-piece rule (+ coastal's gap bridging)
  3. diagnostics               - boundary contrast, small in-plane pieces, single-plane z pieces, z-link jumps
All lengths here are in pixels; the crop was 0.3315 um/px in xy and 2 um in z.
"""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter
from skimage.segmentation import watershed
from skimage.measure import label as sklabel


# ---------------------------------------------------------------------------------------------------------------
# 1. Boundaries along image valleys (inside coastal's grown area)
# ---------------------------------------------------------------------------------------------------------------
# Where it went: LearnedAffinityInference.predict_frame (coastal/segment.py), directly after
#     instances = self._grow_regions_fast(emb_smoothed, seeds, binary, prob_map)
# and before the outline_threshold trim -> _fill_holes -> _remove_small_components -> merge.
# In the prototype the whole tail of predict_frame was exec'd from a patched copy of its source; the patched path
# with the change switched off reproduced coastal's own output voxel for voxel.

def watershed_boundaries(grown, seeds, frame, sigma=1.0, remove_small=None):
    """Keep coastal's grown extent (WHAT is cell); move only WHERE touching regions split.

    grown : int [H, W]  output of _grow_regions_fast (0 = background)
    seeds : int [H, W]  the seed markers predict_frame grew from (same ids as grown)
    frame : float [H, W] the projected input frame predict_frame segments
    sigma : smoothing of the frame in px (1.0 tested)
    remove_small : callable, e.g. self._remove_small_components
    """
    f = (frame - frame.min()) / (frame.max() - frame.min() + 1e-6)
    surf = -gaussian_filter(f, sigma)                     # bright membrane/cytoplasm = basins, dark junctions = ridges
    mask = grown > 0
    inst = watershed(surf, markers=np.where(mask, seeds, 0), mask=mask).astype(np.int32)
    if remove_small is not None:
        inst = remove_small(inst)
    return inst
# Rejected variants (tested): watershed over the whole foreground mask `binary` (on -prob or on the frame) instead of
# inside `grown` - an unseeded dim cell gets swallowed by its neighbour (missed cells 10% -> 20% vs the reference).


# ---------------------------------------------------------------------------------------------------------------
# 2. z-linking (stitching per-plane labels into 3D objects)
# ---------------------------------------------------------------------------------------------------------------
# Today, coastal.utils.match_masks_3d:
#   iou = iou > stitch_threshold            # boolean
#   x = iou.argmax(axis=0)                  # -> FIRST partner above threshold, not the best one
# and IoU cannot link a small piece (a cell's top/bottom slice) to a big section: a 10 um2 cap fully inside a
# 100 um2 section has IoU 0.1 < 0.2. Cecelia's cellpose_utils.stitch_planes already picks the best IoU (cellpose
# stitch3D rule) but has the same small-piece limit. Proposed shared rule below; cover=0 gives best-IoU only.

def stitch_planes_v2(planes, thr=0.2, cover=0.5, frac=1/3, max_px=None, up_from_caps=True,
                     gap=1, gap_iou=0.3, log=None):
    """planes: [Z, H, W] per-plane labels (ids unique within a plane). Returns int64 [Z, H, W] 3D ids.

    Step A  one-to-one by best IoU >= thr: each object below keeps only its best partner(s) above; each object above
            takes its best remaining partner (ties -> lowest id). Same as Cecelia's stitch_planes.
    Step B  (cover > 0) an UNMATCHED object above joins an object below if >= `cover` of it lies inside that object,
            it is <= frac x that object's area and <= max_px. Many-to-one allowed (cap + main section).
    Step C  (cover > 0) an UNMATCHED object above takes the id of a small object below that lies >= `cover` inside it
            (same size limits), if that small object was not claimed in step A and - with up_from_caps - is the
            FIRST plane of its own chain (a true cap). Without that guard two stacked cells got chained through a
            small piece between them.
    Then coastal's single-gap bridging (_bridge_label_gaps, IoU 0.3) as today.
    On 3SK9EL the size cap max_px (25 um2 = ~227 px at 0.3315 um/px) was needed: without it, pieces of 50-90 um2
    next to oversized (multi-cell) objects were joined and stacked separate columns.
    """
    from coastal.utils import _bridge_label_gaps
    mp = np.inf if max_px is None else max_px
    masks = [planes[0].astype(np.int64)]
    nid = int(planes[0].max()) + 1
    first = {int(i): 0 for i in np.unique(masks[0]) if i > 0}          # first plane of each 3D id
    for z in range(1, len(planes)):
        below, above = masks[-1], planes[z].astype(np.int64)
        na = int(above.max())
        lut = np.zeros(na + 1, np.int64)
        if na == 0:
            masks.append(above); continue
        both = (below > 0) & (above > 0)
        claimed = set()
        if both.any():
            pr, inter = np.unique(np.stack([above[both], below[both]]), axis=1, return_counts=True)
            a, b = pr[0], pr[1]
            aA = np.bincount(above.ravel(), minlength=na + 1)[a]
            bi, bc = np.unique(below[below > 0], return_counts=True)
            aB = bc[np.searchsorted(bi, b)]
            D = pd.DataFrame(dict(a=a, b=b, iou=inter / (aA + aB - inter), cvA=inter / aA, cvB=inter / aB, aA=aA, aB=aB))
            # A: best IoU, one-to-one
            k = D[D.iou >= thr].copy()
            if len(k):
                k = k[k.iou >= k.groupby('b').iou.transform('max')]
                k = k.sort_values(['a', 'iou', 'b'], ascending=[True, False, True]).drop_duplicates('a')
                lut[k.a.values] = k.b.values
                claimed = set(k.b.values)
            if cover > 0:
                # B: small piece above -> bigger object below
                u = D[(lut[D.a.values] == 0) & (D.cvA >= cover) & (D.aA <= frac * D.aB) & (D.aA <= mp)]
                if len(u):
                    u = u.sort_values(['a', 'cvA', 'b'], ascending=[True, False, True]).drop_duplicates('a')
                    lut[u.a.values] = u.b.values
                    if log is not None: log += [('down', z, int(r.a), int(r.b)) for r in u.itertuples()]
                # C: bigger object above <- small cap below
                ok = D.b.map(lambda q: first.get(int(q), -1) == z - 1) if up_from_caps else True
                v = D[(lut[D.a.values] == 0) & (D.cvB >= cover) & (D.aB <= frac * D.aA) & (D.aB <= mp)
                      & (~D.b.isin(claimed)) & ok]
                if len(v):
                    v = v.sort_values(['b', 'cvB', 'a'], ascending=[True, False, True]).drop_duplicates('b')
                    v = v.sort_values(['a', 'cvB'], ascending=[True, False]).drop_duplicates('a')
                    lut[v.a.values] = v.b.values
                    if log is not None: log += [('up', z, int(r.a), int(r.b)) for r in v.itertuples()]
        fresh = np.unique(above[above > 0])
        fresh = fresh[lut[fresh] == 0]
        lut[fresh] = np.arange(nid, nid + len(fresh)); nid += len(fresh)
        masks.append(lut[above])
        for i in np.unique(masks[-1]):
            if i > 0: first.setdefault(int(i), z)
    if gap > 0:
        masks = _bridge_label_gaps(masks, gap, gap_iou)   # unchanged coastal helper (IoU-only; same small-piece limit)
    return np.stack(masks)


def planes_from_stitched(L3):
    """Recover per-plane labels (ids 1..n per plane) from a stitched [Z, H, W] label volume - how the prototype
    re-linked existing stores without re-segmenting. Re-linking with match_masks_3d(stitch 0.2) reproduced the
    stored volume up to 1 object in the frame checked."""
    out = []
    for z in range(L3.shape[0]):
        P = L3[z].astype(np.int64); ids = np.unique(P[P > 0])
        lut = np.zeros(int(P.max()) + 1, np.int64); lut[ids] = np.arange(1, len(ids) + 1); out.append(lut[P])
    return np.stack(out).astype(np.uint32)


# ---------------------------------------------------------------------------------------------------------------
# 3. Diagnostics used to judge the changes (reference-free; judge with images too - these can mislead)
# ---------------------------------------------------------------------------------------------------------------

def boundary_contrast(L, im):
    """One plane. For each pair of touching objects: median image value along the shared edge / the dimmer object's
    75th percentile. > 0.9 = the cut runs through bright cell, not along a dark junction."""
    vals, p75 = [], {}
    for A, B, IA, IB in ((L[:, :-1], L[:, 1:], im[:, :-1], im[:, 1:]), (L[:-1], L[1:], im[:-1], im[1:])):
        m = (A > 0) & (B > 0) & (A != B)
        if not m.any(): continue
        key = np.minimum(A[m], B[m]).astype(np.int64) * 2**32 + np.maximum(A[m], B[m])
        df = pd.DataFrame(dict(k=key, v=(IA[m] + IB[m]) / 2))
        for k, v in df.groupby('k').v.median().items():
            i, j = int(k // 2**32), int(k % 2**32)
            for q in (i, j):
                if q not in p75: p75[q] = np.percentile(im[L == q], 75)
            vals.append(v / max(min(p75[i], p75[j]), 1e-6))
    return np.array(vals)


def small_inplane_pieces(L, im, px_area, small_um2=25., big_um2=25., minface=4):
    """One plane. Split labels into connected pieces first (coastal growth can give one id to disconnected bits).
    Returns pieces < small_um2 not on the border that share >= minface pixel edges with a piece >= big_um2 of another
    label, with the boundary contrast of that edge (piece's 75th percentile as denominator)."""
    C = sklabel(L, background=0, connectivity=1)
    ids, cnt = np.unique(C[C > 0], return_counts=True); ar = dict(zip(ids, cnt * px_area))
    edge = set(np.unique(np.r_[C[0], C[-1], C[:, 0], C[:, -1]]))
    ks, vs = [], []
    for A, B, IA, IB in ((C[:, :-1], C[:, 1:], im[:, :-1], im[:, 1:]), (C[:-1], C[1:], im[:-1], im[1:])):
        m = (A > 0) & (B > 0) & (A != B)
        ks.append(np.stack([A[m], B[m]], 1).astype(np.int64)); vs.append((IA[m] + IB[m]) / 2)
    K, V = np.concatenate(ks), np.concatenate(vs)
    if not len(K): return pd.DataFrame()
    df = pd.DataFrame(dict(a=np.r_[K[:, 0], K[:, 1]], b=np.r_[K[:, 1], K[:, 0]], v=np.r_[V, V]))
    g = df.groupby(['a', 'b']).v.agg(['median', 'size']).reset_index()
    g['aa'], g['ab'] = g.a.map(ar), g.b.map(ar)
    g = g[(g.aa < small_um2) & (g.ab >= big_um2) & (g['size'] >= minface) & (~g.a.isin(edge))]
    rows = []
    for a, h in g.groupby('a'):
        r = h.sort_values('size').iloc[-1]
        rows.append(dict(piece=int(a), area=r.aa, face=int(r['size']),
                         contrast=r['median'] / max(np.percentile(im[C == a], 75), 1e-6)))
    return pd.DataFrame(rows)


def single_plane_z_pieces(L3, vox_vol, small_um3=50., big_um3=100., min_faces=10):
    """One frame [Z, H, W] of 3D ids. Counts 3D objects < small_um3 that exist in ONE z-plane and share >= min_faces
    z-faces with an object >= big_um3 (i.e. a slice stacked on a cell under its own id). Not on the xy border."""
    ids, cnt = np.unique(L3[L3 > 0], return_counts=True); vol = dict(zip(ids, cnt * vox_vol))
    edge = set(np.unique(np.concatenate([L3[:, 0].ravel(), L3[:, -1].ravel(), L3[:, :, 0].ravel(), L3[:, :, -1].ravel()])))
    A, B = L3[:-1], L3[1:]; m = (A > 0) & (B > 0) & (A != B)
    p = pd.DataFrame(dict(a=np.r_[A[m], B[m]], b=np.r_[B[m], A[m]])).value_counts().reset_index(name='n')
    p['va'], p['vb'] = p.a.map(vol), p.b.map(vol)
    p = p[(p.va < small_um3) & (p.vb >= big_um3) & (p.n >= min_faces) & (~p.a.isin(edge))]
    return [int(a) for a in p.a.unique() if (L3 == a).any(axis=(1, 2)).sum() == 1]


def z_link_jumps(L3, um_per_px):
    """Plane-to-plane centroid shift (um) of every 3D object - a crude flag for links to a neighbouring cell."""
    yy, xx = np.mgrid[:L3.shape[1], :L3.shape[2]]; prev, out = None, []
    for z in range(L3.shape[0]):
        L = L3[z]; ids = np.unique(L[L > 0])
        if len(ids) == 0: prev = None; continue
        n = ndi.sum(np.ones_like(L), L, ids)
        cur = dict(zip(ids, zip(ndi.sum(yy, L, ids) / n, ndi.sum(xx, L, ids) / n)))
        if prev is not None:
            out += [np.hypot(cur[i][0] - prev[i][0], cur[i][1] - prev[i][1]) * um_per_px for i in set(cur) & set(prev)]
        prev = cur
    return np.array(out)


# ---------------------------------------------------------------------------------------------------------------
# Merge step (_merge_split_instances) - NOT changed; recommendation is merge off. For the record, the rule tested
# and rejected ("dip"): join a touching pair only if median prob in the contact band / min(75th pct prob of each
# piece) >= 0.85 and mean-embedding cosine >= 0.65. It was no better than the existing rule.
# ---------------------------------------------------------------------------------------------------------------
