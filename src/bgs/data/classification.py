"""Classification datasets for the global-axis probes (Block 2+).

torchvision datasets, auto-download, wrapped behind one constructor so the
caching/orchestration code is dataset-agnostic. CIFAR-100 first (small, fast,
published anchors), Food-101 second (real-resolution photos, ~5 GB tarball).
ImageNet-1k arrives in Block 3 via the Kaggle mount, not a download.

Domain note (why these datasets): this is the NATURAL-image global axis of the
2x2 — the classic frozen-feature linear-probe eval (CLIP section 3.2, the MAE
probe-weak metric). The GUI counterpart (UI-element-type crops) is Block 4.

CIFAR caveat for anchor reconciliation: images are 32x32 and get bicubic-
upsampled to the backbone's 384 — standard practice (CLIP's probe suite did
this) but it drags numbers a few points below what the backbone does on
real-resolution images; reconcile predictions accordingly.
"""

from pathlib import Path

import torch
from torchvision import datasets

# /tmp, NOT /kaggle/working: working is captured as version Output (Block-0
# lesson), and raw dataset downloads are neither ours to publish nor small.
DEFAULT_ROOT = "/tmp/datasets"

NUM_CLASSES = {"cifar100": 100, "food101": 101, "screenspot_uielem": 2,
               "waveui_cls": 8}


class _HFImageDataset(torch.utils.data.Dataset):
    """Wrap a HuggingFace image dataset so DataLoader sees (tensor, label) —
    the same interface torchvision datasets give, so cache_pooled is agnostic."""

    def __init__(self, hf_ds, transform, img_key: str, label_key: str):
        self.ds, self.transform = hf_ds, transform
        self.img_key, self.label_key = img_key, label_key

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        row = self.ds[i]
        img = row[self.img_key].convert("RGB")  # PIL; CIFAR rows are RGB already but be explicit
        return self.transform(img), row[self.label_key]


def get_dataset(name: str, split: str, transform, root: str | Path = DEFAULT_ROOT):
    """name in NUM_CLASSES, split in {'train', 'test'}; transform = the
    backbone's eval_transform() so DataLoader workers preprocess in parallel."""
    root = str(root)
    if name == "cifar100":
        # Via the HF CDN, NOT torchvision. Measured on smoke run v8
        # (2026-07-20): torchvision pulls cifar-100-python.tar.gz from the
        # U-of-Toronto server at ~73 kB/s — 36 minutes for 169 MB, paid again
        # by every fresh Kaggle VM. The HF parquet mirror downloads in ~1-2
        # min. Labels: 'fine_label' = the 100 classes (coarse_label is the
        # 20 superclasses — wrong axis for our probe).
        from datasets import load_dataset

        hf = load_dataset("uoft-cs/cifar100", split=split)
        return _HFImageDataset(hf, transform, img_key="img", label_key="fine_label")
    if name == "food101":
        # torchvision is fine here — its Food-101 host delivered 5 GB in
        # ~4.6 min on the same VM. Official train/test split files.
        return datasets.Food101(root, split=split, transform=transform,
                                download=True)
    if name == "screenspot_uielem":
        # GUI element-type crops (Block 4). Split is BY SCREENSHOT (anti-leak),
        # done inside build_ui_crops — the domain-shifted global task.
        from .ui_cls import build_ui_crops
        return build_ui_crops(split, transform)
    if name == "waveui_cls":
        # Block 8: the REPLACEMENT global×GUI cell — 8-way element-type crops
        # from WaveUI-25k (the Block-4 binary cell ceilinged at 86-88.6% over a
        # 55.1% baseline with n_test=265; see waveui_cls.py docstring). Split
        # is BY SCREENSHOT via image-bytes hash, leaking sources dropped.
        from .waveui_cls import build_waveui_crops
        return build_waveui_crops(split, transform)
    raise ValueError(f"unknown dataset {name!r}; known: {sorted(NUM_CLASSES)}")
