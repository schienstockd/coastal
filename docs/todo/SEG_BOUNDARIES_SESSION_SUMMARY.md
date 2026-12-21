# Segmentation boundaries + z-linking — session summary (2026-12-21)

> **Status.** Built in coastal: §2 as `boundary_mode='watershed'` / `boundary_sigma`
> (`LearnedAffinityInference`), §5 as `utils.link_planes` (best IoU one-to-one, now the default, and
> the opt-in small-piece rule `stitch_cover`), used by `match_masks_3d` and `_bridge_label_gaps`.
> How they work now: `docs/SEGMENTATION.md` §5–6. This file is the evidence and the experiment
> log behind them, kept as written by the session that ran the experiments (an observer session
> on the lab box); `seg_boundaries_proto.py` next to it is that session's prototype code.
> **Reference, not gospel**: scratch code tested on one crop. Still open: §7.
> The prototype's `stitch_planes_v2` used IoU **≥** threshold; coastal keeps its strict **>**.


Written 2026-12-21 from a Claude Code session on the Cecelia project KiTRYL (intravital B cells), set NcLzEi,
segmentation "Bcells". Channels: 0 SHG, 1 nuc-GFP, 2 mem-TOM, 3 CD169-Kat. Pixel size 0.3315 µm in xy, 2 µm in z.

Prototype code: `seg_boundaries_proto.py` next to this file. `stitch_planes_v2` in it was checked against the
version behind the kept numbers and gives identical linking on 3 frames. **It is reference, not gospel.** It is scratch
code tested on one crop. It was patched into coastal from a kernel and never run inside coastal or Cecelia. It has
no tests, and its thresholds were picked by looking at one crop.

> "This folder" / "scratch" below = the project's Cecelia scratch folder on the lab box
> (`<project>/scratch/20261220-1709-pld3`, label stores in `scratch/20261216-1412-8aen`). It is deleted about
> 2027-01-20 and is not part of an export. The kept analyses named below live in `<project>/analyses/` and stay.

---

## 0. Goal and setup

- **Goal:** segment whole B cells snugly on mem-TOM with coastal (optical-flow segmentation). Then detect blebbing
  and fragmentation from the raw channels inside and around those cells. The segmentation should not create the
  events.
- **Test crops:** 320×320 px × 56 frames, scored on frames 8–47, from 5 movies (tCyE8b, 3SK9EL, asfDQA, dy42Nl,
  YY8Hei). Most of the detailed work is on **3SK9EL** (dense).
- **Label stores:** in `scratch/20261216-1412-8aen/segtune/labels/` as `<uid>_<name>.zarr`.
  - `o_s5_p05_out30/35/40`: outline threshold sweep.
  - `p_out30_*`: the patched-coastal prototypes on 3SK9EL.
- **Lesson learned: look at the images.** The scoring "reference" (`REFS`, a TOM-trimmed version of a coastal
  segmentation) inherits coastal's own straight cuts. It is therefore biased against any change that moves
  boundaries. Use it for gross errors only. Judge boundaries visually and with the reference-free metrics in
  section 6.

## 1. Outline threshold (already in coastal; Cecelia `outlineThreshold`, 0 = off)

- **What it does:** trims each grown region to where the foreground probability is above the threshold, after
  growing. That makes cells snug to the membrane signal.
- **Evidence:** `analysis.coastalOutlineThresholdTest` run1, `outline_scores_5crops.csv`. With pass 1 only, seed 5 µm,
  foreground 0.05 and outline 0.30–0.40, the mean IoU against the reference beats the current Bcells settings on all
  5 crops:

  | Crop | Current Bcells | Outline 0.30 |
  |---|---|---|
  | 3SK9EL | 0.38 | 0.51 |
  | tCyE8b | 0.39 | 0.60–0.66 |
  | asfDQA | 0.39 | 0.48 |
  | dy42Nl | 0.33 | 0.42 |
  | YY8Hei | 0.34 | 0.39 |

- **Remaining problem:** on dense crops, 38–62% of reference cells end up inside merged objects. The causes are the
  boundary placement (section 2) and the merge step (section 3), not the trim.
- One run hung: YY8Hei with 2 passes plus outline (overnight, killed). It is not investigated.

## 2. Boundaries between touching cells: follow image valleys (proposed coastal change)

**Problem.** `LearnedAffinityInference.predict_frame` (`coastal/segment.py`) grows seeds by embedding affinity
(`_grow_regions_fast`).
- Neighbouring B cells have near-identical embeddings: the median cosine for pairs of two *different* cells is 0.97.
- So the place where two grown regions meet is set by the race between seeds, not by the image. Boundaries are often
  straight lines through a bright cell, while the dark junction between two cells is left uncut.

**Change** (prototype `watershed_boundaries`). Keep coastal's grown extent, which decides *what* is cell. Redraw only
*where* touching regions split:
1. Run a seeded watershed on the smoothed, inverted projected frame (sigma 1 px).
2. Restrict it to `grown > 0`, using coastal's own seeds as markers.
3. Leave the tail of `predict_frame` unchanged: outline trim, then `_fill_holes`, then `_remove_small_components`,
   then merge (run with **merge off**, see section 3).

**Parameters.**
- `boundary_mode`: 'affinity', which is today's behaviour and the default, or 'watershed'.
- `boundary_sigma` in px.
- In Cecelia, expose them as e.g. "Cell boundaries: follow growth / follow image valleys" and
  "Boundary smoothing (µm)", converted with `px_from_um` like the other lengths.

**Evidence (3SK9EL).**
- **Visual:** on the Workbench, "merge off vs watershed inside coastal growth" and `ws_vs_mergeoff_gallery.png`.
  Coastal growth gives straight or rectangular cuts and slivers. The watershed gives curved boundaries at the necks.
- **Reference-free:** `analysis.coastalBoundaryNoRef` run1, `noref_metrics_3SK9EL.csv`. Boundary TOM ÷ the dimmer
  cell's 75th percentile:

  | Setting | Median ratio | Cuts through bright cell (> 0.9) |
  |---|---|---|
  | Merge off (coastal growth) | 0.78 | 31% |
  | Watershed inside growth | 0.61 | 5% |

- **Reference-based** (biased, see section 0), `analysis.coastalMergeProto` run1:

  | Setting | IoU | Missed | Split | Merged |
  |---|---|---|---|---|
  | Merge off | 0.52 | 10% | 10% | 29% |
  | Watershed inside growth | 0.48 | 12% | 13% | 36% |

- **Equivalence:** the patched `predict_frame` with the change off reproduced coastal's output voxel for voxel.
- **Cost:** 4 ms per 320² plane and about 40 ms per 1024² plane, roughly +4 min per full movie single-threaded. The
  whole-crop run took 279 s, against 304 s with the old merge.

**Rejected variant.** A watershed over the whole foreground mask (on −prob or on the frame), not restricted to
`grown`. An unseeded dim cell gets swallowed by its neighbour: missed cells go from 10% to 20%.

## 3. The in-plane merge step (`_merge_split_instances`): recommend off (merge distance 0)

**What it does.**
- It joins touching pieces when contact prob ≥ `merge_contact_brightness_threshold` (0.6, not exposed in Cecelia) and
  mean-embedding cosine ≥ `merge_affinity_threshold` (0.65).
- It computes `has_gap` but never uses it.
- It runs after the outline trim.

**Why off.**
- **Embeddings can't tell the cases apart:** two-cell pairs have a median cosine of 0.97.
- **Logged pairs:** on 3SK9EL, two-cell pairs outnumber split-cell pairs about 9:1. The old rule made 683 right joins
  and 782 wrong ones against the reference (`merge_rules_3SK9EL.csv`). Every contact-dip rule tried was no better.
  The "dip" rule: contact-band median prob ÷ min(75th percentile prob of each piece) ≥ 0.85, plus affinity ≥ 0.65.
- **Where it acts** (`analysis.coastalMergeJoins` run1, 700 planes; joins = touching merge-off pieces that became one
  object):

  | Setting | Joins per plane | Planes with at least one join |
  |---|---|---|
  | Coastal growth + merge (today) | 1.93 | 70% |
  | Watershed + old merge | 0.45 | 31% |
  | Watershed + dip merge | 0.40 | 31% |

- **By eye** (12 random joins per setting; Workbench "Where merge acts" map, t17 z11, and three join galleries):
  - Today, about 3–4 of 12 are right. Those mostly undo a straight cut through one cell. The rest join two
    separate cells.
  - With watershed boundaries, about 3 of 12 are right (an elongated cell, a crescent, a tail at t9 z24). The rest
    join two cells.
- **Conclusion:** the merge step mainly patches the straight cuts from affinity growth, and gets it wrong more often
  than right. With watershed boundaries there is little left for it to do.

## 4. Phantom pieces in-plane (would look like fragments or blebs)

**How they were counted.** In each z-plane, split labels into connected pieces (coastal growth can give one id to
disconnected bits; 1.35 pieces per id). Count pieces under 25 µm² that touch a piece of another label of at least
25 µm² by at least 4 pixel edges. A typical B-cell cross-section is about 70 µm². Source:
`analysis.coastalPhantomBlebs` run3, `phantom_pieces_3SK9EL.csv`; frames 8–47.

| Setting | Pieces per frame | Per 1000 cell cross-sections | No dark gap (contrast > 0.9) |
|---|---|---|---|
| Today (coastal growth + old merge) | 76 | 128 | 91% |
| Coastal growth, merge off | 87 | 135 | 92% |
| **Watershed, merge off** | **1.75** | **2.8** | **14%** |
| Watershed + old merge | 1.65 | 2.7 | 9% |
| Watershed + dip merge | 1.55 | 2.5 | 6% |

**By eye** (Workbench galleries, 24 random each):
- **Today:** almost all are slivers or corners of a cell handed to the neighbouring label by affinity growth.
- **Watershed:** about 8 of 24 look like a tail or protrusion cut off its cell, which is the real "phantom bleb"
  risk. About 10 are a separate small blob behind a dim gap (likely another cell's top or bottom), and a few are
  2–3 µm² slivers.
- So the true phantom-bleb rate with the watershed is about 0.5–1 per frame on the whole crop.

## 5. z-linking (stitching planes into 3D objects): proposed shared matching function

### 5a. Single-plane pieces under their own id

**What they are.** In *every* setting, about 21 objects per frame are one z-plane stacked on a cell under a different
3D id. That is roughly 1 per 4 cells. Source: `analysis.coastalPhantomBlebs` run3, `zsplit_pieces_3SK9EL.csv`, with
watershed + merge off.
- 98% have IoU ≤ 0.2 with the cell in the next plane, so `stitchThreshold` 0.2 rejects them.
- Their median IoU is 0.10, but a median 79% of the piece lies inside that cell's outline.
- 62% sit at the top or bottom end of the cell's column. The median area is 11 µm².
- 81% exist for one frame only; 11% are seen again in the next frame and 0.3% in the 3 next frames. A track-length
  gate removes most of them, but per-frame fragment counts see them.
- By eye (Workbench `zcaps_ws_mergeoff.png`, side views), they are cell end caps, not blebs.

### 5b. Code problems found (coastal `coastal/utils.py`)

- **`match_masks_3d` takes the first partner, not the best.** It does `iou = iou > stitch_threshold` (boolean) and
  then `argmax`. That picks the first partner over the threshold, not the best, although the docstring says
  "optimal matching". It disagrees with a best-IoU pick in about 44 plane links per frame on 3SK9EL. Plane-to-plane
  jumps over 5 µm fall from 2248 to 1783 with best-IoU. By eye the differences are mixed
  (`zlink_first_vs_best.png`), because the in-plane objects are often blobs of several cells. Fix it for
  correctness; don't expect a visible win.
- **IoU-only matching can't link a small piece to a big section.** A 10 µm² cap fully inside a 100 µm² section has
  IoU 0.1. The same limit applies in `_bridge_label_gaps` (fixed IoU 0.3, which also iterates a `set`, so the claim
  order is not deterministic).

### 5c. Proposed rule (prototype `stitch_planes_v2`; one function for every place that joins labels)

1. Compute the overlapping pixels for each pair once, sparsely (Cecelia's `segmentation_utils.overlap_counts` already
   does this). Derive both the IoU and the coverage = overlap ÷ the smaller object's area.
2. **Best IoU, one-to-one** for like-sized pieces, IoU ≥ `stitchThreshold`. This is the cellpose rule, as in Cecelia's
   `stitch_planes`.
3. **Small-piece rule** (new, e.g. `stitchCover`, 0 = off):
   - who can join: an unmatched piece with ≥ 0.5 of its area inside an object in the next plane;
   - size limits: at most 1/3 of that object's area and at most 25 µm²;
   - many-to-one is allowed.
4. **Upward direction:** an unmatched big object may take the id of a small piece below it only if that piece is the
   **first plane of its own chain** (a true cap). Without this guard two stacked cells were chained through a small
   piece (t24 z12).
5. Use a deterministic order (sort pairs) and keep the single-plane gap bridging.

**Result on 3SK9EL** (`analysis.coastalZLinkProto` run1, `zlink_rules_3SK9EL.csv`; the planes of the watershed +
merge-off store re-linked, no re-segmentation):

| Rule | Objects per frame | Single-plane pieces per frame | Jumps > 5 µm |
|---|---|---|---|
| Coastal today (first IoU > 0.2) | 208 | 22.1 | 2248 |
| Best IoU > 0.2 | 206 | 22.0 | 1783 |
| Best IoU + small piece, no size cap | 171 | 8.6 | 1891 |
| **Best IoU + small piece < 25 µm², upward only from caps** | **185** | **8.5** | **1873** |

- **The 25 µm² cap is needed.** Without it, pieces of 50–90 µm² next to oversized multi-cell objects were joined,
  stacking separate columns.
- **By eye** (Workbench `zlink_new_links.png`, 16 random new links, side views before and after): about 14 of 16 look
  right, putting caps and small bits back onto their column. Two may be separate cells stacked in z (t47 z26,
  t40 z11).
- **The remaining 8.5 pieces per frame** mostly lie less than half inside a cell (offset to the side). They are left
  alone on purpose.
- **Trade-off:** a real bleb sitting directly above or below a cell is absorbed. At 2 µm z-steps it can't be told
  apart from a cap, so blebs should be detected in-plane from the raw channels.

### 5d. Where the shared function would apply

| Place | Repo | Joins | Today |
|---|---|---|---|
| `match_masks_3d` pass 1 | coastal (`utils.py`) | planes into 3D (all coastal runs; `predict_stack` / `predict_movie` call it with stitch 0.0) | first IoU over the threshold |
| `_bridge_label_gaps` | coastal (`utils.py`) | across one bad plane | IoU > 0.3, set-iteration order |
| `stitch_planes` | Cecelia (`utils/cellpose_utils.py`) | planes into 3D for cellpose | best IoU (correct), small-piece limit |
| `_stitch_tile_seams` | Cecelia (`utils/segmentation_utils.py`, `labelOverlap` 0.25) | cells cut by a tile edge | IoU; **not read yet** |

Precedent in Cecelia: `_match_nuc_cyto` already uses coverage of the smaller object instead of IoU, and its docstring
explains why.

Defaults: `stitchCover` = 0 reproduces today apart from the best-vs-first fix, which could get its own switch for
exact backward compatibility. Cecelia should expose `stitchCover` and possibly the size cap in µm².

## 6. Reference-free diagnostics (prototype section 3)

- **`boundary_contrast`:** edge brightness ÷ the dimmer object's 75th percentile. Above 0.9 the cut runs through
  bright cell.
- **`small_inplane_pieces`:** the phantom pieces of section 4.
- **`single_plane_z_pieces`:** the z-split pieces of section 5a.
- **`z_link_jumps`:** a crude flag for links to the wrong cell. It is noisy because caps are off-centre and objects
  are large.
- **`evalseg.flicker`** (in the scratch folder): frame-to-frame split and merge rates.

## 7. Still open / to check

1. **Other 4 crops** (tCyE8b, asfDQA, dy42Nl, YY8Hei): watershed + merge off, then the new z-linking. Check visually
   and with the section 6 metrics.
2. **Oversized objects:** median 3D cell objects are about 1200 µm³ and cross-sections reach 120–170 µm². That is
   large for single B cells (about 270 µm³ for an 8 µm sphere), so some objects are probably multi-cell. Not
   investigated. It limits how well any z-linking can do.
3. **Tile seams:** read `_stitch_tile_seams` and check whether it has the same small-piece and first-vs-best issues.
4. **Ordering:** run the full chain on the real movies only after 1, then redo the event detection (gating plus
   raw-channel bleb detection).
5. **Cecelia side:** changes to Cecelia code (`stitch_planes`, tile seams, parameter exposure) should be filed as
   Cecelia issues or done by its maintainers; the observer session was not allowed to edit Cecelia code.

## 8. Index of evidence

**Kept analyses** (`<project>/analyses/<name>/<run>/`):

| Analysis | Run | File |
|---|---|---|
| coastalOutlineThresholdTest | run1 | outline_scores_5crops.csv |
| coastalMergeProto | run1 | merge_proto_scores_3SK9EL.csv, merge_rules_3SK9EL.csv |
| coastalBoundaryNoRef | run1 | noref_metrics_3SK9EL.csv |
| coastalMergeJoins | run1 | merge_joins_3SK9EL.csv |
| coastalPhantomBlebs | run3 | phantom_pieces_3SK9EL.csv, phantom_pieces_list_3SK9EL.csv, zsplit_pieces_3SK9EL.csv, zsplit_pieces_list_3SK9EL.csv |
| coastalZLinkProto | run1 | zlink_rules_3SK9EL.csv |

**Scratch figures** (this folder, also on the set's Workbench):
- outline_compare.png
- merge_zoom_3SK9EL.png, merge_where_map.png
- joins_coastalgrowth_oldmerge.png, joins_watershed_oldmerge.png, joins_watershed_dipmerge.png
- proto_ws_zoom.png, proto_ws_full.png, ws_vs_mergeoff_gallery.png
- phantom_today.png, phantom_ws_mergeoff.png
- zcaps_ws_mergeoff.png
- zlink_new_links.png, zlink_first_vs_best.png

**Scratch code used for the kept runs:**
- `proto_predict_frame_harness.py` (scratch only, not copied here: superseded by `boundary_mode`) is the runtime
  patch of `predict_frame` used to segment the prototype stores.
- `kept_mergeproto.py`, `kept_noref.py`, `kept_phantom.py` and `kept_zlink.py` hold the analysis code behind the
  kept runs.
- `segsetup.py` and `evalseg.py` hold crop setup and metrics.
- `seg_boundaries_proto.py` is the cleaned-up reference extract.
