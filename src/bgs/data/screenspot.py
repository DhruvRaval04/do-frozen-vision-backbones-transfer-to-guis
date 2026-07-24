"""ScreenSpot-v2 GUI grounding data (Block 6) — the GUI dense task, the study's payoff cell.

Same (images, examples) shape as refcoco.py so train_grounding() runs unchanged:
the ONLY thing that varies between Block 5 and Block 6 is the domain. That is
the point — dense ranking on natural (corrected Block 5: MAE > DINOv2 > SigLIP >
ConvNeXt) vs dense ranking on GUI, same head, same text encoder, same protocol.

Source: lmms-lab/ScreenSpot-v2 parquet mirror, PINNED revision (same dataset +
revision as Block 4's element crops and the canonical GUI sample — samples.py).
1272 rows, each: screenshot + instruction ("close this window") + bbox.
⚠ bbox is [x, y, WIDTH, HEIGHT] in native px, NOT xyxy — verified on row 0
(samples.py: [910, 78, 44, 34] = the 44x34 close button at (910, 78)).

Split BY SCREENSHOT via the SAME md5(img_filename) hash as Block 4 (ui_cls.py),
so (a) no screenshot leaks between train/test (crops of one screenshot share
background/style — pointing could memorize layouts), and (b) the test
screenshots are the SAME ones Block 4 held out — cross-block consistency for
the writeup.

GUI-specific reality check the notebook must report: GUI targets are TINY
relative to a patch cell. A 44px icon on a 1920px-wide screenshot squashed to
224 is ~5px ≈ sub-patch for every backbone (DINOv2 cell = 14px, ConvNeXt cell
= 32px). So argmax-patch-center pointing has a GEOMETRIC ceiling well below
100% — compute it (grid_oracle_points) and report it next to the head's score,
or "features are bad on GUIs" and "the grid cannot express the answer" get
conflated (exactly the ConvNeXt lesson from Block 5).
"""

import hashlib

DATASET = "lmms-lab/ScreenSpot-v2"
REVISION = "e585981517e2a2ef3ec4ab6a0668008baca24137"  # pinned (matches ui_cls/samples)


def _split_of(img_filename: str, test_frac: float = 0.2) -> str:
    """Identical to ui_cls._split_of — SAME partition as Block 4 on purpose."""
    h = int(hashlib.md5(img_filename.encode()).hexdigest(), 16) % 1000
    return "test" if h < test_frac * 1000 else "train"


def load_screenspot_grounding(limit_images: int | None = None):
    """Return (images, examples) — the refcoco.py contract.

    images:   list of (img_filename, PIL.Image) — UNIQUE screenshots, fixed
              order; row index = dense-cache row.
    examples: list of dicts {img_row, text, target_xy, box_xyxy, split,
              data_type}. Coords normalized to [0,1] of the ORIGINAL screenshot
              (preprocess_aligned squashes, so fractions stay valid — the
              Block 5 lesson, baked in from the start here). data_type
              ({icon,text}) is carried through for post-hoc slicing (does
              SigLIP's caption exposure help text targets? Block 4 sub-Q,
              dense edition).
    """
    from datasets import load_dataset

    ds = load_dataset(DATASET, split="train", revision=REVISION)  # all 1272 rows

    img_row = {}        # img_filename -> row index in `images`
    images = []
    examples = []
    for r in ds:
        fn = r["img_filename"]
        if fn not in img_row:
            if limit_images is not None and len(images) >= limit_images:
                continue  # cap unique screenshots (smoke); skip their examples
            img_row[fn] = len(images)
            images.append((fn, r["image"].convert("RGB")))
        row = img_row[fn]
        W, H = images[row][1].size
        x, y, w, h = r["bbox"]                        # xywh, native px (verified)
        x1, y1, x2, y2 = x, y, x + w, y + h
        box = [x1 / W, y1 / H, x2 / W, y2 / H]         # -> [0,1] xyxy
        target = [(x1 + x2) / 2 / W, (y1 + y2) / 2 / H]  # box center in [0,1]
        examples.append({"img_row": row, "text": r["instruction"],
                         "target_xy": target, "box_xyxy": box,
                         "split": _split_of(fn), "data_type": r["data_type"]})
    return images, examples


# The AUTHOR's repo (likaixin/ScreenSpot-Pro) is raw annotations/*.json + image
# files — load_dataset can't build it (DataFilesNotFoundError, learned v24
# 2026-07-21; same layout gotcha samples.py records for ScreenSpot-v2). Use the
# lmms-lab parquet mirror, PINNED — mirrors can re-upload/reshuffle, and our
# split hashes img_filename, so a silent content change would silently change
# the partition.
DATASET_PRO = "lmms-lab/ScreenSpot-Pro"
PRO_REVISION = "0c83dace0e63832b4b582aeca60310c877b742b9"  # fetched 2026-07-21, 1581 rows


class _LazyScreens:
    """List-like of (img_filename, PIL) that DECODES ON ACCESS.

    Why: ScreenSpot-Pro screenshots run up to 3840x2160; 1581 of them decoded
    is ~38 GB of RAM — the eager list refcoco/v2 use would OOM the kernel.
    cache_dense only ever touches images[i0:i0+batch], so decoding per-slice
    keeps peak RAM at O(batch). Each image is decoded once per caching pass —
    a few extra seconds total, traded for not dying.
    """

    def __init__(self, ds, row_of, ids):
        self._ds = ds          # HF dataset with DECODED image column
        self._row_of = row_of  # cache row k -> dataset row index
        self._ids = ids

    def __len__(self):
        return len(self._row_of)

    def __getitem__(self, k):
        if isinstance(k, slice):
            return [self[i] for i in range(*k.indices(len(self)))]
        return (self._ids[k], self._ds[self._row_of[k]]["image"].convert("RGB"))


def load_screenspot_pro(limit_images: int | None = None):
    """ScreenSpot-Pro -> (lazy images, examples), same contract as v2's loader.

    Pro is an EVAL-ONLY benchmark (no canonical train split), so we apply the
    study's controlled-probe protocol unchanged: split BY SCREENSHOT with the
    same md5 hash. Consequence stated honestly: our numbers are a same-
    distribution frozen-feature probe, NOT comparable to the zero-shot
    ScreenSpot-Pro leaderboard (different protocol on the same images).

    ⚠ BBOX FORMAT IS VERIFIED AT RUNTIME, not assumed. The lmms-lab
    ScreenSpot-v2 mirror ships [x, y, w, h]; ScreenSpot-Pro's original JSON
    ships [x1, y1, x2, y2] — and a silent mix-up here reproduces the exact
    class of bug Block 5's crop confound was (coordinates that don't mean what
    the code thinks). Detection: under xyxy, bbox[2] (x2) can never be <=
    bbox[0] (x1); under xywh, bbox[2] (a width) usually is smaller than
    bbox[0] for anything right of the left edge. Whichever interpretation is
    consistent with EVERY row's image bounds wins; anything ambiguous or
    inconsistent is a hard error, printed with sample boxes.
    """
    import io

    from PIL import Image as PILImage
    from datasets import get_dataset_split_names, load_dataset
    from datasets import Image as HFImage

    splits = get_dataset_split_names(DATASET_PRO, revision=PRO_REVISION)
    split = "test" if "test" in splits else splits[0]   # mirror ships everything as 'train'
    ds = load_dataset(DATASET_PRO, split=split, revision=PRO_REVISION)

    # Pass 1 — metadata only, no pixel decoding. Coordinate space = the
    # `img_size` COLUMN ([W, H], verified against the whole mirror via duckdb
    # 2026-07-21), NOT the stored image header: the bbox was drawn in the
    # ORIGINAL screenshot's frame, and normalizing by that frame keeps the
    # fractions valid even if the mirror ever re-encodes/resizes the pixels
    # (fractions survive any aspect-preserving resize; the aspect check below
    # guards the non-preserving case).
    nod = ds.cast_column("image", HFImage(decode=False))
    rows = []
    for i, r in enumerate(nod):
        W, H = r["img_size"]
        rows.append((i, r["img_filename"], r["instruction"], list(r["bbox"]),
                     r.get("ui_type", "unknown"), W, H))

    # Tolerance: real benchmarks contain annotator noise — exactly ONE of
    # Pro's 1581 boxes is [135, -1, 151, 19] (y1 = -1, a 1px overshoot above
    # the screen edge; found 2026-07-21 when a strict >= 0 check nuked run
    # v25). A few px of overshoot must not flip the FORMAT verdict; gross
    # violations still must. tol = max(4px, 0.5% of the dimension).
    def _fits(x1, y1, x2, y2, W, H):
        tx, ty = max(4, 0.005 * W), max(4, 0.005 * H)
        return (x2 > x1 and y2 > y1 and x1 >= -tx and y1 >= -ty
                and x2 <= W + tx and y2 <= H + ty)

    bad_xyxy = sum(0 if _fits(*b, W, H) else 1 for _, _, _, b, _, W, H in rows)
    bad_xywh = sum(0 if _fits(b[0], b[1], b[0] + b[2], b[1] + b[3], W, H) else 1
                   for _, _, _, b, _, W, H in rows)
    assert (bad_xyxy == 0) != (bad_xywh == 0), (
        f"bbox format ambiguous/inconsistent (violations: xyxy={bad_xyxy}, xywh={bad_xywh}); "
        f"first 3 boxes: {[r[3] for r in rows[:3]]} — inspect before trusting any number")
    fmt = "xyxy" if bad_xyxy == 0 else "xywh"

    # Aspect guard: decode ONE stored image and require its aspect ratio to
    # match img_size within 1% — catches a padded/cropped mirror, the one case
    # where img_size-normalized fractions would silently break.
    r0 = nod[0]
    sw, sh = PILImage.open(io.BytesIO(r0["image"]["bytes"])).size
    W0, H0 = r0["img_size"]
    assert abs(sw / sh - W0 / H0) < 0.01 * (W0 / H0), (
        f"stored image aspect {sw}x{sh} != annotated frame {W0}x{H0} — mirror "
        "pads or crops; img_size normalization would be wrong")
    print(f"ScreenSpot-Pro: split='{split}', {len(rows)} rows, bbox format verified: {fmt}; "
          f"sample {rows[0][3]} in {rows[0][5]}x{rows[0][6]}; stored row0 {sw}x{sh}")

    img_row, row_of, ids, examples = {}, [], [], []
    n_clamped = 0
    for i, fn, instr, b, ui, W, H in rows:
        if fn not in img_row:
            if limit_images is not None and len(row_of) >= limit_images:
                continue
            img_row[fn] = len(row_of)
            row_of.append(i)
            ids.append(fn)
        row = img_row[fn]
        if fmt == "xyxy":
            x1, y1, x2, y2 = b
        else:
            x, y, w, h = b
            x1, y1, x2, y2 = x, y, x + w, y + h
        box = [x1 / W, y1 / H, x2 / W, y2 / H]
        if any(v < 0 or v > 1 for v in box):
            n_clamped += 1                      # tolerated annotator overshoot
            box = [min(1.0, max(0.0, v)) for v in box]
        target = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
        examples.append({"img_row": row, "text": instr,
                         "target_xy": target, "box_xyxy": box,
                         "split": _split_of(fn), "data_type": ui})
    if n_clamped:
        print(f"ScreenSpot-Pro: clamped {n_clamped} box(es) with out-of-frame "
              "annotator overshoot into [0,1] (no silent caps rule)")
    return _LazyScreens(ds, row_of, ids), examples


def grid_oracle_points(examples, grid, split="test"):
    """Geometric ceiling of argmax-patch pointing: for each example, the CENTER
    of the patch cell CONTAINING the GT target — i.e. a perfect head that
    always argmaxes the right cell. click_accuracy(these, boxes) is the best
    any (backbone, head) can do at this grid resolution; the gap to 100% is
    pure grid granularity, not feature quality. Returns (points, boxes) tensors
    for the split, ready for click_accuracy()."""
    import torch

    Hp, Wp = grid
    ex = [e for e in examples if e["split"] == split]
    tgt = torch.tensor([e["target_xy"] for e in ex], dtype=torch.float32)
    box = torch.tensor([e["box_xyxy"] for e in ex], dtype=torch.float32)
    # cell index of the target, then that cell's center, clamped into the grid
    cx = (tgt[:, 0] * Wp).floor().clamp(0, Wp - 1)
    cy = (tgt[:, 1] * Hp).floor().clamp(0, Hp - 1)
    pts = torch.stack([(cx + 0.5) / Wp, (cy + 0.5) / Hp], dim=1)
    return pts, box
