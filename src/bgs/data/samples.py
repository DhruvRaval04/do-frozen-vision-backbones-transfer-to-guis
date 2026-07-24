"""Canonical qualitative-check images — the study-wide convention (2026-07-20).

Every backbone's patch-feature figure (Block 1 style) uses this SAME pair, so
figures stay comparable across the whole roster. The instrument for judging
dense-feature quality is *relative* (SigLIP vs DINOv2 vs MAE side by side),
which only works if the inputs are held constant.

  natural : COCO val2017 #39769 ("two cats on a couch" — the HF-docs standard).
            Committed at assets/natural_cats.jpg so no network is needed;
            falls back to the COCO URL on a fresh checkout without assets.
  gui     : ScreenSpot-v2 (lmms-lab parquet mirror), row 0 — a Windows File
            Explorer screenshot with a context menu open. Fetched at runtime
            with streaming=True (reads ~one row over HTTP instead of pulling
            the full ~1.3 GB zip onto Kaggle's scratch disk). Row 0 of a fixed
            dataset revision is deterministic. Comes with its grounding
            annotation (instruction + bbox) — the same (text, target) pair the
            Block 5/6 heads train on, free for qualitative overlays.

Provenance note: the official OS-Copilot/ScreenSpot-v2 repo is raw JSON + an
image zip; Block 6 evals should use THAT (canonical files). This mirror is for
grabbing single samples cheaply.
"""

import io
from pathlib import Path

import requests
from PIL import Image

# src/bgs/data/samples.py -> parents[3] = repo root (works both for a normal
# checkout and for Kaggle's clone-to-/tmp + sys.path pattern from Block 0)
_REPO_ROOT = Path(__file__).resolve().parents[3]

NATURAL_ASSET = _REPO_ROOT / "assets" / "natural_cats.jpg"
NATURAL_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"

GUI_DATASET = "lmms-lab/ScreenSpot-v2"  # parquet mirror; loads via load_dataset
# Pinned dataset revision (repo commit sha, fetched 2026-07-20; upstream last
# modified 2025-07-25). "Row 0" is only deterministic AT a fixed revision — if
# the mirror ever re-uploads/reshuffles, an unpinned load would silently swap
# our canonical GUI image and make every cross-backbone figure incomparable.
GUI_REVISION = "e585981517e2a2ef3ec4ab6a0668008baca24137"
GUI_ROW = 0


def natural_sample() -> tuple[Image.Image, dict]:
    """The COCO cats. Returns (PIL image, metadata)."""
    if NATURAL_ASSET.exists():
        img = Image.open(NATURAL_ASSET).convert("RGB")
    else:  # fresh clone without assets — fetch in code (idempotent-notebook rule)
        img = Image.open(io.BytesIO(requests.get(NATURAL_URL, timeout=30).content)).convert("RGB")
    return img, {"source": "coco-val2017/000000039769", "domain": "natural"}


GUI_ASSET = _REPO_ROOT / "assets" / "gui_screenspot_row0.png"

# Row 0's annotation, copied verbatim from the pinned revision (2026-07-20) so
# the asset path needs no network. If GUI_ROW/GUI_REVISION ever change, this
# dict AND the asset PNG must be refreshed together.
# ⚠ bbox is [x, y, WIDTH, HEIGHT] in native pixels — NOT xyxy. Verified on
# row 0: [910, 78, 44, 34] = the 44x34 window-close button at (910, 78) in the
# 960x540 screenshot; as xyxy it would be degenerate (x2 < x1). Click-accuracy
# evals (Block 6) must convert accordingly, and MUST re-verify against
# whatever format the official OS-Copilot JSON uses — mirrors can differ.
_GUI_META = {
    "source": f"{GUI_DATASET}[{GUI_ROW}]@{GUI_REVISION[:8]}",
    "domain": "gui",
    "instruction": "close this window",
    "bbox": [910, 78, 44, 34],
    "data_type": "icon",
    "img_filename": "pc_ede36f9b-1154-4f76-b7f8-c15d7d3f9b6e.png",
}


def gui_sample() -> tuple[Image.Image, dict]:
    """ScreenSpot-v2 row 0 at native resolution, plus its grounding annotation.

    Asset-first (committed PNG: offline, fast, deterministic by construction),
    streaming fetch from the pinned revision as fallback for checkouts without
    assets — the same pattern as natural_sample().
    """
    if GUI_ASSET.exists():
        return Image.open(GUI_ASSET).convert("RGB"), dict(_GUI_META)

    from datasets import load_dataset  # deferred: keeps import cheap on the asset path

    ds = load_dataset(GUI_DATASET, split="train", streaming=True, revision=GUI_REVISION)
    row = next(iter(ds))  # row 0 — deterministic because the revision is pinned
    meta = dict(_GUI_META, instruction=row["instruction"], bbox=row["bbox"],
                data_type=row["data_type"], img_filename=row["img_filename"])
    return row["image"].convert("RGB"), meta


def sample_pair() -> dict:
    """{'natural': (img, meta), 'gui': (img, meta)} — the standard order."""
    return {"natural": natural_sample(), "gui": gui_sample()}
