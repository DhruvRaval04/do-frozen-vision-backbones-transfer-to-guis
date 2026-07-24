"""GUI element-type classification dataset (Block 4) — the domain-shifted global task.

This is the top-right cell of the 2x2: the SAME linear-probe machinery as the
natural-image classification (Block 2/3), but on GUI element crops instead of
photos. The question it answers is H2: does the natural-image backbone ranking
survive the jump to screenshots?

Source: ScreenSpot-v2 (lmms-lab parquet mirror, PINNED revision — same dataset
whose row 0 is our canonical GUI sample). Each of 1272 instances is a screenshot
+ an element bbox + a data_type in {icon, text}. So the honest v1 label is
BINARY icon-vs-text (chance = 56%, the 'text' majority). Richer element types
(button/field/checkbox/link) would need OS-Atlas or VLM labeling — a v2, noted
so we don't overclaim.

Two honest-dataset-construction decisions (this is the block's real lesson):

  1. SPLIT BY SCREENSHOT, not by crop. 1.7 elements share each screenshot; if
     two crops from the same screenshot landed in train and test, the probe
     could exploit shared background/style = leakage that inflates test acc.
     We hash img_filename to a bucket so ALL crops of a screenshot go to the
     same split. Deterministic (stable hash), so every backbone sees the exact
     same train/test partition — a fairness control.

  2. CROP = element bbox + context padding. A pure-tight crop of a 44x34 icon
     upscaled to 224 loses all surroundings; a little context (pad frac of the
     box on each side, clamped to image bounds) is closer to how the element
     actually appears. Same pad for every backbone (another fairness control).
"""

import hashlib
from pathlib import Path

import torch

CLASSES = ["icon", "text"]           # label 0 = icon, 1 = text
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

DATASET = "lmms-lab/ScreenSpot-v2"
REVISION = "e585981517e2a2ef3ec4ab6a0668008baca24137"  # pinned (matches samples.py)


def _split_of(img_filename: str, test_frac: float = 0.2) -> str:
    """Deterministic screenshot -> {'train','test'} by hashing the filename.
    Stable across runs/machines (md5, not Python's salted hash), so the
    partition is identical for every backbone. ~test_frac of screenshots (and
    hence roughly that fraction of crops) go to test."""
    h = int(hashlib.md5(img_filename.encode()).hexdigest(), 16) % 1000
    return "test" if h < test_frac * 1000 else "train"


def _crop(pil_img, bbox, pad_frac: float):
    """bbox = [x, y, w, h] (xywh, native px — verified format). Expand by
    pad_frac of w/h on each side, clamp to image, crop."""
    x, y, w, h = bbox
    px, py = pad_frac * w, pad_frac * h
    W, H = pil_img.size
    left = max(0, int(x - px)); top = max(0, int(y - py))
    right = min(W, int(x + w + px)); bottom = min(H, int(y + h + py))
    # guard degenerate boxes (right<=left) -> fall back to the raw box
    if right <= left or bottom <= top:
        left, top, right, bottom = int(x), int(y), int(x + max(1, w)), int(y + max(1, h))
    return pil_img.crop((left, top, right, bottom)).convert("RGB")


class UIElementCrops(torch.utils.data.Dataset):
    """Yields (transform(element_crop), label) for one split. Materializes the
    crop list at init (1272 rows is tiny) so __len__/__getitem__ are trivial and
    the split is fixed before caching."""

    def __init__(self, split: str, transform, pad_frac: float = 0.2):
        from datasets import load_dataset

        ds = load_dataset(DATASET, split="train", revision=REVISION)  # all 1272
        self.transform = transform
        self.items = []  # (row_index, label)
        self._ds = ds
        self._pad = pad_frac
        for i, row in enumerate(ds):
            if _split_of(row["img_filename"]) != split:
                continue
            self.items.append((i, CLASS_TO_IDX[row["data_type"]]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        idx, label = self.items[k]
        row = self._ds[idx]
        crop = _crop(row["image"], row["bbox"], self._pad)
        return self.transform(crop), label


def build_ui_crops(split: str, transform, pad_frac: float = 0.2):
    return UIElementCrops(split, transform, pad_frac)
