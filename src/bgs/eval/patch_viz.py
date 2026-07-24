"""Qualitative patch-feature visualizations (Block 1; reused for every new backbone).

These are the ZERO-TRAINING dense-feature diagnostics. The quantitative heads
(linear probe, grounding head) come later; this module answers "does the patch
grid visibly contain structure worth training a head on?" — and, run through
the identical pipeline for each new backbone, it is the sanity anchor: DINOv2
(Block 3) is expected to be dramatically crisper than SigLIP here (its iBOT
loss supervises patch tokens directly; SigLIP's sigmoid loss only ever touched
the pooled MAP-head output). If it isn't crisper, suspect the pipeline first.

Block-1 empirical notes (SigLIP SO400M/14@384, 2026-07-20; REVISED 2026-07-22):
  - PCA showed coarse structure (cat silhouettes discernible) but noisy on
    both domains; GUI blobbier than natural.
  - The original note here claimed register artifacts "observed firsthand" —
    RETRACTED (OBS-13/14): these figures visualize the POST-final-LayerNorm
    output, where token-norm spread is strongly compressed (our roster: ≤~2×
    the median post-LN, vs up to 25.8× in the pre-LN residual stream at
    DINOv2's native 518 — OBS-15). Canonical register detection (Darcet et
    al., ICLR 2024) uses ABSOLUTE norms and mid/late-layer or output tokens
    where anisotropic LN gain preserves part of the signal; this panel is a
    what-the-model-exports view and can neither confirm nor refute registers.
    Use the `layers` tensors (pre-final-LN) for that question.
  - ALSO NOTE: ConvNeXt's "patches" come from timm forward_features, which is
    PRE its final norm (the norm sits in the head, post-pool) — so its norm
    panel is not the same measurement point as the ViTs' (audit 2026-07-22).
  - cosine_sim_map is the robust cross-check: single-image PCA is a blunt
    instrument (top-3 variance directions may hide real semantic structure);
    same-object patch similarity is much harder to fool. The PCA here is also
    deliberately simpler than the DINOv2 paper's (no foreground threshold, no
    joint multi-image fit, per-image color scales) — colors are NOT comparable
    across images or backbones; only within-panel spatial coherence is.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F


def _grid(patches: torch.Tensor) -> torch.Tensor:
    """Accept (1, Hp, Wp, D) or (Hp, Wp, D); return (Hp, Wp, D) float32 on CPU."""
    if patches.dim() == 4:
        patches = patches[0]
    return patches.detach().float().cpu()


def pca_rgb(patches: torch.Tensor, drop_outlier_quantile: float | None = None) -> torch.Tensor:
    """Patch grid -> (Hp, Wp, 3) image: the DINOv2-Fig.1 visualization.

    The Hp*Wp tokens are points in R^D. PCA finds the 3 directions of maximum
    variance across THIS image's patches; each token's 3 coordinates along
    them are rendered as RGB. Semantic organization (same object -> nearby in
    R^D) shows up as coherent color regions; featureless noise shows confetti.

    drop_outlier_quantile (e.g. 0.98): fit the PCA directions EXCLUDING the
    top-(1-q) highest-norm tokens (registers-paper artifacts), then project
    ALL tokens. If the image develops structure only with this on, the
    artifact tokens were steering the components — itself a finding.
    """
    p = _grid(patches)
    Hp, Wp, D = p.shape
    X = p.reshape(Hp * Wp, D)
    X = X - X.mean(0)  # center: PCA is variance around the mean, not the origin
    if drop_outlier_quantile is not None:
        norms = X.norm(dim=-1)
        keep = norms < norms.quantile(drop_outlier_quantile)
        Xfit = X[keep]
    else:
        Xfit = X
    # Exact SVD, not pca_lowrank (audit 2026-07-22): pca_lowrank is randomized
    # and unseeded, so regenerated figures were not bit-reproducible (cross-run
    # |cos| of PC0 as low as 0.97). Full SVD on a ~729xD matrix is cheap.
    # Sign convention: flip each component so its largest-|loading| entry is
    # positive — kills the arbitrary per-run color-polarity flip.
    _, _, Vh = torch.linalg.svd(Xfit, full_matrices=False)
    V = Vh[:3].T                                          # (D, 3)
    signs = torch.sign(V[V.abs().argmax(dim=0), torch.arange(3)])
    V = V * signs
    rgb = (X @ V).reshape(Hp, Wp, 3)  # project every token onto the 3 axes
    # per-channel min-max purely for display ([0,1] for imshow)
    rgb = (rgb - rgb.amin((0, 1))) / (rgb.amax((0, 1)) - rgb.amin((0, 1)) + 1e-8)
    return rgb


def token_norms(patches: torch.Tensor) -> torch.Tensor:
    """(Hp, Wp) L2 norms. Bright isolated pixels in flat regions = artifact
    tokens (registers paper). Track how these differ across backbones — the
    DINOv2 vs DINOv2-with-registers delta is a v2 roster question."""
    return _grid(patches).norm(dim=-1)


def cosine_sim_map(patches: torch.Tensor, row: int, col: int) -> torch.Tensor:
    """Similarity of the token at (row, col) to every token: (Hp, Wp) in [-1, 1].

    Pick a query patch ON an object; if the same object elsewhere lights up,
    per-location semantics exist even when PCA looks noisy. Cosine = dot of
    unit vectors, so normalize first.
    """
    p = _grid(patches)
    Hp, Wp, D = p.shape
    X = F.normalize(p.reshape(Hp * Wp, D), dim=-1)
    q = X[row * Wp + col]
    return (X @ q).reshape(Hp, Wp)


def save_patch_figure(
    name: str,
    pil_img,
    patches: torch.Tensor,
    out_dir: str | Path = "results/figures",
    drop_outlier_quantile: float | None = None,
) -> Path:
    """The standard 3-panel Block-1 figure: input | patch PCA | token norms.

    `name` should encode backbone + domain (e.g. "siglip-so400m-384_gui") so
    the roster's figures sort into comparable pairs.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(pil_img)   # caller passes the MODEL'S ACTUAL INPUT (2026-07-22
    axes[0].set_title("model input (as preprocessed)")   # fix: panel 1 must be
    # the view the grid was computed from — full image for squash backbones,
    # center crop for crop backbones — never a full image the model didn't see
    grid = _grid(patches).shape[:2]
    axes[1].imshow(pca_rgb(patches, drop_outlier_quantile))
    axes[1].set_title(
        f"patch PCA → RGB ({grid[0]}×{grid[1]})"
        + (f" (norms<q{drop_outlier_quantile})" if drop_outlier_quantile else "")
    )
    # Norm panel FIX (2026-07-22, OBS-13 lesson): render norm / image-median on
    # a FIXED [0, 4] scale with a colorbar, never autoscaled absolutes. An
    # autoscaled panel stretches ANY spread — even ±5% — across the full
    # colormap, which is how mild variation got read as "register artifacts"
    # (OBS-1 → OBS-13). On this scale, panels are comparable across backbones
    # and a 2× outlier actually looks different from a 1.05× ripple.
    norms = token_norms(patches)
    ratio = norms / norms.median()
    im = axes[2].imshow(ratio, vmin=0, vmax=4)
    axes[2].set_title(f"token norm / median (fixed 0–4 scale, {grid[0]}×{grid[1]})")
    plt.colorbar(im, ax=axes[2], fraction=0.046)
    for ax in axes:
        ax.set_xticks([]), ax.set_yticks([])

    # Encode the PCA variant in the filename — plain and outlier-dropped
    # figures must coexist (the delta between them is itself a finding).
    suffix = f"_q{drop_outlier_quantile}" if drop_outlier_quantile else ""
    path = out_dir / f"patchviz_{name}{suffix}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
