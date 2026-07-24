"""Linear probe on cached pooled features (Block 2) + the experiment orchestrator.

The probe IS the global-axis measurement (study plan section 5.1): a single
nn.Linear on frozen features — deliberately the weakest possible head, so
credit for accuracy belongs to the backbone's feature geometry, not the
readout. Geometrically, probe accuracy asks: how linearly separable are the
classes in R^D? That's the number CLIP/MAE/DINO report as "linear probe".

Protocol decisions, fixed ONCE here and applied to every backbone forever
(fairness control, study plan section 8.1):
  - per-dim standardization (train-fit mean0/std1), applied to EVERY backbone.
    (Originally "raw features, matching CLIP's logistic-regression protocol" —
    changed 2026-07-20 when MAE's 370x per-dim scale spread stalled the Adam
    probe to near-chance; see train_probe() docstring for the measurements.);
  - AdamW, constant lr, cross-entropy; identical epochs/batch/lr per config
    for all backbones;
  - mean +/- std over seeds {0,1,2} (heads are cheap; report honest error bars).

Where cache_pooled() gets used: run_config() below — the single entry point a
notebook work cell calls with a config path. It caches (only if missing),
trains all seeds, logs metrics, returns a summary dict. Block 3 = same call,
different config. If a cache exists but was built with a smoke `limit`, it is
rebuilt rather than silently reused (no silent caps, section 8.6).
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from bgs.backbones import REGISTRY
from bgs.data.classification import NUM_CLASSES, get_dataset
from bgs.features.cache import cache_pooled, load_cache
from bgs.utils.runlog import log_metrics


def train_probe(
    Xtr: torch.Tensor, ytr: torch.Tensor,
    Xev: torch.Tensor, yev: torch.Tensor,
    num_classes: int,
    *,
    epochs: int = 20,
    batch_size: int = 1024,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    standardize: bool = True,
    seed: int = 0,
    device: str = "cuda",
) -> float:
    """One probe run -> top-1 eval accuracy.

    Note what is ABSENT: images, the backbone, any preprocessing. The entire
    dataset is a (N, D) matrix that fits on the GPU whole (CIFAR-100 train
    ~230 MB), so an epoch is ~50 tiny matmuls — seconds. This cheapness is
    what caching bought; it's why 3 seeds x many backbones is affordable.

    standardize: per-feature (mean 0, std 1), stats fit on TRAIN only. This is
    the MAE paper's "BatchNorm without affine" and sklearn's StandardScaler —
    the standard linear-probe protocol. It's LOAD-BEARING for MAE, whose raw
    per-dim std spans 370x (0.033..12.2); the Adam probe stalls on that scale
    imbalance (measured 2026-07-20: MAE raw 22.6% vs standardized 38.2% on a
    500-img cache; DINOv2 essentially unchanged 76.8->78.0). Applied uniformly
    to every backbone so it stays a fair control, not an MAE-only crutch.
    Fitting stats on train and applying to eval is NOT a leak (no eval label or
    eval feature touches the stats).
    """
    torch.manual_seed(seed)  # head init + shuffling both keyed off the seed
    Xtr, ytr = Xtr.to(device), ytr.to(device)
    Xev, yev = Xev.to(device), yev.to(device)

    if standardize:
        mu = Xtr.mean(0, keepdim=True)             # fit on TRAIN features only
        sd = Xtr.std(0, keepdim=True) + 1e-6       # +eps: some MAE dims ~0 std
        Xtr = (Xtr - mu) / sd
        Xev = (Xev - mu) / sd                      # apply train stats to eval

    head = nn.Linear(Xtr.shape[1], num_classes, device=device)  # the ONLY trainable params
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)

    n = len(Xtr)
    for _ in range(epochs):
        # Shuffling is REQUIRED here (SGD wants i.i.d.-ish batches) and was
        # FORBIDDEN at cache time (row alignment). Same word, two different
        # invariants — rows stay paired because we permute indices, not files.
        perm = torch.randperm(n, device=device)
        for i0 in range(0, n, batch_size):
            idx = perm[i0 : i0 + batch_size]
            loss = F.cross_entropy(head(Xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        acc = (head(Xev).argmax(dim=1) == yev).float().mean().item()
    return acc


def _cache_dir(art_dir, backbone_name, ds_name, split, resolution) -> Path:
    # Layout mirrors the HF artifact repo verbatim; the persist cell uploads
    # ART_DIR as-is, so future sessions rebuild state by downloading this tree.
    return Path(art_dir) / "caches" / backbone_name / f"{ds_name}_{split}_{resolution}"


def run_config(cfg_path: str, art_dir: str, *, limit: int | None = None,
               device: str = "cuda", force_recache: bool = False) -> dict:
    """The Block-2 entry point: config file -> cached features -> 3-seed probe.

    Idempotent per cache: meta.json's existence certifies completeness (it is
    written last), so a re-run after session death re-caches only what's
    missing. A `limit`-capped cache never masquerades as a full one: n is
    checked against the actual dataset size and mismatches trigger a rebuild.
    """
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    bb_name = cfg["backbone"]["name"]
    res = cfg["backbone"]["resolution"]
    ds_name = cfg["dataset"]["name"]

    # No-leak guard: train and eval MUST be different splits. The realistic
    # failure is a config typo (copy a config, forget to change split_eval) —
    # if eval==train the probe reports ~99% meaningless accuracy with no error.
    # Fail loudly instead. (The deeper invariant — no gradient from test — is
    # structural: train_probe() only ever backprops Xtr; Xev is read once under
    # torch.no_grad().)
    assert cfg["dataset"]["split_train"] != cfg["dataset"]["split_eval"], (
        f"train/eval leak: split_train == split_eval == "
        f"{cfg['dataset']['split_train']!r} in {cfg_path}"
    )

    backbone = REGISTRY[bb_name]().to(device)
    tfm = backbone.eval_transform()

    dirs = {}
    for split_key in ("split_train", "split_eval"):
        split = cfg["dataset"][split_key]
        cdir = _cache_dir(art_dir, bb_name, ds_name, split, res)
        ds = get_dataset(ds_name, split, tfm)
        expected_n = len(ds) if limit is None else min(limit, len(ds))
        meta_file = cdir / "meta.json"
        # force_recache: ignore an existing cache and rebuild (used when the
        # cache's provenance is suspect — e.g. built by buggy preprocessing).
        if not force_recache and meta_file.exists() and json.loads(meta_file.read_text())["n"] == expected_n:
            print(f"cache hit: {cdir}")
        else:
            print(f"caching {expected_n} x {backbone.dim} -> {cdir}")
            cache_pooled(backbone, ds, cdir, device=device, limit=limit,
                         meta={"backbone": bb_name, "dataset": ds_name,
                               "split": split, "resolution": res})
        dirs[split_key] = cdir

    Xtr, ytr, _ = load_cache(dirs["split_train"])
    Xev, yev, _ = load_cache(dirs["split_eval"])

    head_cfg = cfg["head"]
    accs = []
    for seed in cfg.get("seeds", [0, 1, 2]):
        acc = train_probe(
            Xtr, ytr, Xev, yev, NUM_CLASSES[ds_name],
            epochs=head_cfg["epochs"], batch_size=head_cfg["batch_size"],
            lr=float(head_cfg["lr"]), weight_decay=float(head_cfg["weight_decay"]),
            standardize=head_cfg.get("standardize", True),  # default on (see train_probe)
            seed=seed, device=device,
        )
        accs.append(acc)
        print(f"seed {seed}: top-1 = {acc:.4f}")

    summary = {
        "experiment": cfg["experiment"],
        "accs": accs,
        "mean": float(np.mean(accs)),
        "std": float(np.std(accs)),
        "limit": limit,
    }
    log_metrics(Path(art_dir) / "metrics" / "metrics.jsonl", cfg, **summary)
    print(f"{cfg['experiment']}: {summary['mean']:.4f} +/- {summary['std']:.4f}"
          + (f"  [SMOKE limit={limit} — not a real number]" if limit else ""))
    return summary
