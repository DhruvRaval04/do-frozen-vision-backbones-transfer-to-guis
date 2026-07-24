"""WaveUI-25k GUI element-type classification (Block 8) — the REPLACEMENT global×GUI cell.

Why this exists (2026-07-22): the Block-4 cell (ui_cls.py) is binary icon-vs-text
on 1272 ScreenSpot-v2 crops — majority baseline 55.1%, n_test=265, and all four
backbones landed 86.0-88.6%. That is a CEILING EFFECT: the task is too easy and
the test set too small for the probe to resolve backbone differences (the bottom
three sit within 0.5pt, ~1 std apart — statistically tied). ScreenSpot itself
cannot be upgraded in place: its schema carries ONLY data_type ∈ {icon, text}
(verified against the raw parquet, 2026-07-22).

Replacement: agentsea/wave-ui-25k (2024) — one UI element per row, full
screenshot + xyxy bbox + a free-text `type` label. We keep the TOP-8 types
(89.6% of raw rows; 92.5% of rows surviving leak-removal — measured
2026-07-23 over the pinned revision) as an 8-way classification task: majority baseline drops to
~36% ("link"), test n rises to ~4-5k crops, so a 2-point backbone gap becomes
many-sigma instead of noise. Domain bonus: the set is web-dominant, matching
the dense GUI cells (ScreenSpot-v2/Pro are web/desktop-heavy) — the GUI column
of the 2x2 becomes MORE internally consistent than a RICO/mobile source would
have made it.

Dataset-construction decisions (same two lessons as ui_cls.py, plus one new):

  1. SPLIT BY SCREENSHOT, not by crop. WaveUI rows are elements, and many rows
     share one screenshot (a WebUI page contributes many elements). Two crops
     of the same page in train AND test would let the probe exploit shared
     page style/background = leakage that inflates test accuracy. WaveUI has
     no screenshot-id column, so the screenshot's IDENTITY IS ITS BYTES: we
     md5 the stored (encoded) image bytes — byte-identical screenshot => same
     hash => same split, deterministically, for every backbone. (Limitation,
     documented not hidden: two *re-encodes* of the same page would hash apart;
     within one pinned revision each page is stored once, so this is the right
     cheap invariant. Same md5-bucket mechanism as ui_cls._split_of.)

  2. CROP = element bbox + context padding (pad_frac of the box per side,
     clamped to the image). Same 0.2 padding as Block 4 — held constant across
     cells and backbones, a fairness control, and honest to how an element
     actually appears (a 20px icon with zero context is unrecognizable even
     to a human).

  3. DROP LEAKING SOURCES. WaveUI is an AGGREGATE, and its `source` column
     shows it contains ScreenSpot rows (407) and Mind2Web test rows (2,724:
     domain 1,696 / task 621 / website 407) — data that overlaps this study's
     own dense-cell test sets. (Counts measured 2026-07-23 over the pinned
     revision; an earlier "211" stated here was a survey-era error.) Any train/test
     contact across cells poisons cross-cell claims, so those sources are
     removed entirely (train AND test) rather than just kept out of train.

Format facts (verified via datasets-server first-rows, 2026-07-22, and
re-verified at runtime by the Block-8 audit cell — the ScreenSpot-Pro lesson:
formats differ between mirrors, never trust a README):
  bbox = [x1, y1, x2, y2] in ABSOLUTE PIXELS of the stored image.
  `resolution` = [W, H] of the stored image (matches the decoded PIL size).
"""

import hashlib
from functools import lru_cache

import torch

# Fixed order => stable integer labels forever (metrics.jsonl records depend on
# it). These are the top-8 of WaveUI's 120 raw `type` strings — every one has
# >= ~540 examples full-split; together 89.6% of raw rows (measured 2026-07-23). The tail is DROPPED, not
# bucketed: an "other" class spanning 110 rare types is semantically incoherent
# and would pollute the confusion structure we want to read (text-defined vs
# shape-defined classes — the SigLIP text-exposure subquestion).
CLASSES = ["link", "button", "image", "text", "tab", "header", "icon", "dropdown"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

DATASET = "agentsea/wave-ui-25k"
# Pinned (2026-07-22, lastModified 2024-07-03): the split hashes image BYTES,
# so a silent re-upload/re-encode would reshuffle train/test — same reason
# ui_cls.py pins ScreenSpot-v2.
REVISION = "1b77b749cb4c9936f35838ed8cb0f1b69957ad08"

# Aggregate provenance that collides with this study's own eval sets (see
# docstring point 3). Values verified against the `source` column's actual
# vocabulary: {webui, roboflow, omniact, motif, screenspot, mind2web_test_domain,
# mind2web_test_website, mind2web_test_task, agent_studio}.
DROP_SOURCES = {
    "screenspot",
    "mind2web_test_domain",
    "mind2web_test_website",
    "mind2web_test_task",
}


def _split_of(screenshot_bytes: bytes, test_frac: float = 0.2) -> str:
    """Deterministic screenshot -> {'train','test'} by hashing the ENCODED image
    bytes (the screenshot's identity — no id column exists, see docstring #1).
    md5, not Python's salted hash(): stable across runs/machines, so every
    backbone sees the identical partition — a fairness control."""
    h = int(hashlib.md5(screenshot_bytes).hexdigest(), 16) % 1000
    return "test" if h < test_frac * 1000 else "train"


@lru_cache(maxsize=1)
def _load_raw():
    """The full 25k-row dataset, downloaded once per process (~11.5 GB parquet
    with embedded screenshots; on a fresh Kaggle VM this is the one big
    download the whole Block-8 session pays — all 4 backbones reuse it)."""
    from datasets import load_dataset

    return load_dataset(DATASET, split="train", revision=REVISION)


@lru_cache(maxsize=1)
def _build_index() -> tuple:
    """One pass over the rows WITHOUT decoding pixels -> ((row_idx, label, split), ...).

    Filtering (drop sources, keep top-8 types) and splitting (bytes-hash) need
    only metadata + raw bytes, so we cast the image column to decode=False:
    PIL decoding 25k full screenshots here would waste minutes for nothing —
    crops are decoded lazily in __getitem__, and only for the rows that
    survive the filter. lru_cache: 4 backbones x 2 splits all share one pass."""
    from datasets import Image as HFImage

    ds = _load_raw().cast_column("image", HFImage(decode=False))
    items = []
    for i, row in enumerate(ds):
        if row["source"] in DROP_SOURCES:
            continue
        label = CLASS_TO_IDX.get(row["type"])
        if label is None:  # tail type — dropped (see CLASSES comment)
            continue
        img = row["image"]
        # Embedded parquet stores bytes; a path-only row (shouldn't happen at
        # this revision) still gets a deterministic identity via its path.
        key = img["bytes"] if img["bytes"] is not None else str(img["path"]).encode()
        items.append((i, label, _split_of(key)))
    return tuple(items)


def _crop(pil_img, bbox_xyxy, pad_frac: float):
    """bbox = [x1, y1, x2, y2] absolute px (verified format — see module
    docstring). Expand by pad_frac of the box's w/h per side, clamp to the
    image, crop. Degenerate boxes (x2<=x1 after int-clamping) fall back to the
    raw box clamped in-bounds — real aggregates contain a few noisy labels
    (ScreenSpot-Pro had exactly 1/1581; budget for it, print nothing here, the
    audit cell counts and reports them)."""
    x1, y1, x2, y2 = bbox_xyxy
    w, h = x2 - x1, y2 - y1
    px, py = pad_frac * w, pad_frac * h
    W, H = pil_img.size
    left = max(0, int(x1 - px))
    top = max(0, int(y1 - py))
    right = min(W, int(x2 + px))
    bottom = min(H, int(y2 + py))
    if right <= left or bottom <= top:
        left = max(0, min(W - 1, int(x1)))
        top = max(0, min(H - 1, int(y1)))
        right = min(W, left + max(1, int(w)))
        bottom = min(H, top + max(1, int(h)))
    return pil_img.crop((left, top, right, bottom)).convert("RGB")


class WaveUICrops(torch.utils.data.Dataset):
    """Yields (transform(element_crop), label) for one split. The item list
    (row_idx, label) is materialized at init from the shared index — cheap —
    while pixels stay in the arrow file until __getitem__ decodes exactly one
    screenshot per crop (25k full screenshots would not fit in RAM; the arrow
    memmap + per-item decode keeps RAM O(1), and the dataset object stays
    picklable for DataLoader workers)."""

    def __init__(self, split: str, transform, pad_frac: float = 0.2):
        self.transform = transform
        self._pad = pad_frac
        self._ds = _load_raw()
        self.items = [(i, lbl) for i, lbl, s in _build_index() if s == split]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        idx, label = self.items[k]
        row = self._ds[idx]
        crop = _crop(row["image"], row["bbox"], self._pad)
        return self.transform(crop), label


def build_waveui_crops(split: str, transform, pad_frac: float = 0.2):
    return WaveUICrops(split, transform, pad_frac)
