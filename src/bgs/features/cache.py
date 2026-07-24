"""Feature cache (Block 2) — run a frozen backbone over a dataset ONCE, memmap to disk.

The engineering move the whole study stands on (study plan section 14): the
backbone is frozen, so image -> feature is a PURE FUNCTION — same input, same
output, forever. Cache it once and "an experiment" stops meaning GPU-hours of
forward passes and starts meaning seconds of nn.Linear training on a matrix.
After this file works, adding a backbone costs one caching pass and every
probe/sweep after that is nearly free.

Format (kept deliberately dumb — it propagates everywhere, roadmap warning):
    <out_dir>/pooled.npy    float32 memmap, shape (N, D), row i = sample i
    <out_dir>/labels.npy    int64, shape (N,)
    <out_dir>/meta.json     self-description: backbone, dataset, split,
                            resolution, n, dim, limit. Written LAST, so its
                            existence certifies the cache is complete (a
                            session dying mid-loop leaves no meta.json and the
                            orchestrator re-caches).

Sizes for intuition: CIFAR-100 train = 50_000 x 1152 x 4 B ~= 230 MB.
ImageNet-1k = 1.28M rows ~= 5.9 GB. Dense grids (Block 5) are x729 per image
— which is why THIS file only does pooled; the dense variant will be its own
function with its own layout decisions.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


def cache_pooled(
    backbone,
    dataset,
    out_dir: str | Path,
    *,
    batch_size: int = 128,
    num_workers: int = 4,
    device: str = "cuda",
    limit: int | None = None,
    meta: dict | None = None,
) -> Path:
    """Iterate `dataset` once through `backbone`, memmap pooled features.

    `dataset` must yield (preprocessed_image_tensor, int_label) — i.e. it was
    built with the backbone's eval_transform(). Preprocessing then happens in
    DataLoader worker PROCESSES (CPU), in parallel with the GPU forward pass —
    the fix for Block 0's CPU-bound 18 img/s.

    `limit` caps N for smoke tests. Silent caps are forbidden (study plan
    section 8.6): the cap is recorded in meta.json, and the orchestrator
    refuses to reuse a capped cache for a full run.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    N = len(dataset) if limit is None else min(limit, len(dataset))
    D = backbone.dim

    if limit is not None and N < len(dataset):
        # EVENLY-SPACED indices, not the first N. Learned the hard way (smoke
        # run v8, 2026-07-20): torchvision's Food-101 is sorted BY CLASS
        # (750/class), so "first 500" = 500 apple pies -> the probe learns
        # "always apple_pie" and scores exactly 0.5000 on a test prefix that
        # contains two classes. Striding covers every class for any sorted
        # dataset. Deterministic (no RNG), so row i <-> sample idxs[i] is
        # still reproducible.
        idxs = np.linspace(0, len(dataset) - 1, N).astype(np.int64)
        dataset = torch.utils.data.Subset(dataset, idxs.tolist())

    # A memmap is a file pretending to be a numpy array: writes stream to disk,
    # RAM stays O(batch) no matter how big N gets. Same code must survive
    # ImageNet in Block 3, so no "just hold it in a list" shortcuts here.
    feats = np.lib.format.open_memmap(
        out_dir / "pooled.npy", mode="w+", dtype=np.float32, shape=(N, D)
    )
    labels = np.zeros(N, dtype=np.int64)

    # shuffle=False is LOAD-BEARING: row i of pooled.npy must be sample i of
    # the dataset forever — features and labels are only paired by position.
    # A shuffled cache trains a probe to ~chance accuracy with no error
    # message (the classic silent bug of this pipeline).
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    # Progress logging: a 100k-image pass is otherwise a silent black box for
    # 30+ min (learned on v10, 2026-07-20 — it ran 7h with zero visible output,
    # so we couldn't tell "slow" from "stuck"). time.monotonic() is fine here
    # (the ban on Date.now()/new Date() is a Workflow-script rule, not Python).
    import time
    t0 = time.monotonic()
    log_every = max(1, (N // batch_size) // 20)  # ~20 progress lines per cache

    # fp16 for the forward pass — the throughput fix (v10, 2026-07-20, ran the
    # SO400M forward in fp32 on a T4 and was ~2-3x too slow, effectively
    # stalling a 161k-image run near the 9h wall). Block 0 always used fp16.
    # autocast casts matmuls to half on-the-fly WITHOUT changing the stored
    # weights, so the frozen model is untouched; features are cast back to
    # float32 before hitting the memmap (the cache dtype stays fp32 for the
    # probe). Only on CUDA — autocast on CPU has no benefit.
    use_amp = str(device).startswith("cuda")

    i = 0
    for b, (images, y) in enumerate(loader):
        if i >= N:
            break
        take = min(len(y), N - i)  # last batch may overshoot a `limit`
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            out = backbone(images[:take].to(device, non_blocking=True))
        feats[i : i + take] = out["pooled"].float().cpu().numpy()
        labels[i : i + take] = y[:take].numpy()
        i += take
        if b % log_every == 0:
            rate = i / max(1e-6, time.monotonic() - t0)
            eta = (N - i) / max(1e-6, rate)
            print(f"  cache {i}/{N}  {rate:.0f} img/s  eta {eta/60:.1f} min",
                  flush=True)  # flush: Kaggle buffers stdout; without it the
                               # progress only appears after the cell finishes

    print(f"  cached {i} in {(time.monotonic()-t0)/60:.1f} min "
          f"({i/max(1e-6, time.monotonic()-t0):.0f} img/s)", flush=True)
    feats.flush()
    np.save(out_dir / "labels.npy", labels)

    # meta.json LAST — its presence is the "cache is complete" certificate.
    sidecar = {"n": int(N), "dim": int(D), "dtype": "float32", "limit": limit,
               **(meta or {})}
    (out_dir / "meta.json").write_text(json.dumps(sidecar, indent=2))
    return out_dir


def cache_dense(
    backbone,
    images: list,
    out_dir: str | Path,
    *,
    batch_size: int = 32,
    device: str = "cuda",
    meta: dict | None = None,
) -> Path:
    """Cache the PATCH GRID (dense features) for a list of (id, PIL) images.

    Unlike cache_pooled (one vector/image), this saves the full (Hp, Wp, D) grid
    the grounding head needs. Stored as float16 to halve disk — dense is ~Hp*Wp x
    bigger than pooled (SigLIP: 27*27=729x). Layout:
        dense.npy  float16 memmap (N, Hp, Wp, D), row i = images[i]
        ids.json   [coco_id, ...] aligned to rows (so examples can index by image)
        meta.json  grid + dim + provenance (incl. which preprocess path ran)
    fp16 is fine for FROZEN features fed to a light head; the head trains in fp32.

    Uses preprocess_aligned(), NOT preprocess(): every consumer of a dense grid
    pairs it with coordinates in ORIGINAL-image fractions (RefCOCO boxes,
    ScreenSpot clicks), so the grid must cover the WHOLE image with no crop.
    Using the checkpoint processors here was the Block 5 bug (2026-07-20):
    DINOv2/ConvNeXt center-crop, so their grounding scores were structurally
    depressed vs squash backbones MAE/SigLIP — see base.preprocess_aligned.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    N, D = len(images), backbone.dim
    Hp, Wp = backbone.grid

    dense = np.lib.format.open_memmap(
        out_dir / "dense.npy", mode="w+", dtype=np.float16, shape=(N, Hp, Wp, D)
    )
    import time
    t0 = time.monotonic()
    for i0 in range(0, N, batch_size):
        chunk = [im for _, im in images[i0:i0 + batch_size]]
        # aligned = whole-image squash; fraction-of-image coords stay valid
        px = backbone.preprocess_aligned(chunk).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=str(device).startswith("cuda")):
            out = backbone(px)
        dense[i0:i0 + len(chunk)] = out["patches"].float().cpu().numpy().astype(np.float16)
        if (i0 // batch_size) % 10 == 0:
            rate = (i0 + len(chunk)) / max(1e-6, time.monotonic() - t0)
            print(f"  dense {i0+len(chunk)}/{N}  {rate:.0f} img/s", flush=True)
    dense.flush()

    (out_dir / "ids.json").write_text(json.dumps([cid for cid, _ in images]))
    (out_dir / "meta.json").write_text(json.dumps(
        {"n": N, "grid": [Hp, Wp], "dim": D, "dtype": "float16",
         # provenance: distinguishes these caches from pre-fix (cropped) ones
         "preprocess": "aligned-squash", **(meta or {})}))
    return out_dir


def load_dense(cache_dir: str | Path):
    """-> (dense float16 memmap (N,Hp,Wp,D), ids list, meta). Kept as a memmap
    (dense is big); the training loop indexes rows by image on demand."""
    cache_dir = Path(cache_dir)
    meta = json.loads((cache_dir / "meta.json").read_text())
    ids = json.loads((cache_dir / "ids.json").read_text())
    dense = np.load(cache_dir / "dense.npy", mmap_mode="r")
    return dense, ids, meta


def load_cache(cache_dir: str | Path) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """-> (X (N, D) float32, y (N,) int64, meta). Copies into RAM: pooled
    caches are small (CIFAR-100 ~230 MB); the memmap-stays-on-disk trick is
    for WRITING at scale, reading small caches wants plain fast tensors."""
    cache_dir = Path(cache_dir)
    meta = json.loads((cache_dir / "meta.json").read_text())
    X = torch.from_numpy(np.array(np.load(cache_dir / "pooled.npy", mmap_mode="r")))
    y = torch.from_numpy(np.load(cache_dir / "labels.npy"))
    return X, y, meta
