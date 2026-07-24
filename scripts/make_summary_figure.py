"""Block 7 — the headline figure: the 2x2 (global|dense) x (natural|GUI) summary.

One panel per cell of the study's 2x2, horizontal bars, FIXED backbone order and
FIXED per-backbone color across panels (color follows the entity, so a backbone
can be tracked across cells — the whole point is watching the ranking reshuffle).
Absolute scales differ wildly per cell (100-class probe vs binary probe vs click
accuracy), so each panel keeps its own honest baseline (chance / center) as a
dashed line instead of pretending the columns are comparable; compare RANKINGS
across panels, magnitudes only within one.

Numbers are read from metrics.jsonl (the append-only run log mirrored on HF) —
NOT hardcoded — so the figure is reproducible from logged artifacts:
  global x natural : probe_*_cifar100            (Blocks 2-3)
  global x GUI     : probe_*_uielem              (Block 4)
  dense  x natural : ground_*_refcoco[_aligned]  (Block 5; _aligned preferred —
                     the crop-bug correction — falling back to the original
                     entry for the squash backbones whose pixels were identical)
  dense  x GUI     : ground_*_screenspot         (Block 6; also reads the
                     grid_oracle field -> tick marks = geometric ceiling)
Fails loudly if any of the 16 (backbone, cell) numbers is missing.

Usage: python scripts/make_summary_figure.py --metrics metrics.jsonl --out summary_2x2.png
"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Fixed roster order + palette (validated 4-slot categorical set, dataviz skill:
# all-pairs CVD dE >= 13, normal-vision dE >= 19.6 on the light surface; the
# below-3:1 contrast WARN for magenta/yellow is relieved by direct value labels).
BACKBONES = [
    ("siglip",   "SigLIP SO400M/14", "contrastive",     "#2a78d6"),
    ("dinov2",   "DINOv2-L/14",      "self-distill",    "#008300"),
    ("mae",      "MAE-L/16",         "reconstruction",  "#e87ba4"),
    ("convnext", "ConvNeXt-L",       "supervised CNN",  "#eda100"),
]

SURFACE, INK, INK2, GRID = "#fcfcfb", "#1a1a19", "#5f5e56", "#e4e3db"


def load_metrics(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8").read().splitlines() if l.strip()]
    # The 2x2 shows each checkpoint at its NATIVE eval config only. Resolution-
    # study variants (e.g. ground_dinov2-large-518_*) share the backbone
    # substring and would otherwise win the newest-ts tiebreak and silently
    # swap a cell — exclude anything carrying a resolution suffix.
    # (explicit list, NOT a generic \d{3} pattern — the canonical SigLIP name
    # legitimately contains "-384")
    return [r for r in rows if "experiment" in r and "mean" in r
            and "-518" not in r["experiment"] and "-448" not in r["experiment"]]


def pct(v):
    """Probes logged mean on 0-100, grounding on 0-1 — normalize to percent."""
    return v * 100 if v <= 1.0 else v


def find(rows, substr_all, key="mean"):
    """Newest row whose experiment contains ALL substrings; None if absent."""
    hits = [r for r in rows if all(s in r["experiment"] for s in substr_all)]
    if not hits:
        return None
    r = max(hits, key=lambda r: r.get("ts", ""))
    return r.get(key)


def resolve(rows):
    """-> {cell: {bk: value}} for the 4 cells (+ oracle for screenspot)."""
    out = {"global_nat": {}, "global_gui": {}, "dense_nat": {}, "dense_gui": {}, "oracle": {}}
    for bk, *_ in BACKBONES:
        out["global_nat"][bk] = pct(find(rows, ["probe_", bk, "cifar100"]))
        # Block 8 (2026-07-22): global×GUI = the WaveUI-25k 8-way element-type
        # probe. The Block-4 binary cell (probe_*_uielem) ceilinged — majority
        # 55.1, n_test=265, all backbones 86-88.6, bottom three tied — so it
        # was retired to a README footnote; its metrics rows remain for
        # provenance. FOV-matched preference (2026-07-23, OBS-18, mirrors the
        # refcoco_aligned pattern): prefer the full-FOV squash entries
        # (probe_*_waveui_fullfov) where they exist — DINOv2/ConvNeXt's stock
        # center-crop transforms never showed them 100% of any element, and
        # the ablation put ~half the apparent tier gap on FOV, not features.
        # SigLIP/MAE have no fullfov rows (already full-FOV) -> fall through
        # to their canonical waveui entries. (Note the fallback substring
        # "waveui" also matches fullfov rows; harmless, since the preferred
        # branch already caught those.)
        v = find(rows, ["probe_", bk, "waveui_fullfov"]) or find(rows, ["probe_", bk, "waveui"])
        out["global_gui"][bk] = pct(v)
        # aligned entry (crop-bug fix) preferred; original is valid for squash backbones
        v = find(rows, ["ground_", bk, "refcoco_aligned"]) or find(rows, ["ground_", bk, "refcoco"])
        out["dense_nat"][bk] = pct(v)
        out["dense_gui"][bk] = pct(find(rows, ["ground_", bk, "screenspot"]))
        oc = find(rows, ["ground_", bk, "screenspot"], key="grid_oracle")
        out["oracle"][bk] = pct(oc) if oc is not None else None
    missing = [(c, b) for c in ("global_nat", "global_gui", "dense_nat", "dense_gui")
               for b, v in out[c].items() if v is None]
    assert not missing, f"metrics.jsonl is missing cells: {missing}"
    return out


PANELS = [  # (cell key, title, baseline value, baseline label)
    ("global_nat", "GLOBAL × natural — CIFAR-100 linear probe", 1.0, "chance 1"),
    # majority baseline 39.13 measured in-kernel (block8 audit cell, v31/v32)
    ("global_gui", "GLOBAL × GUI — element-type probe (WaveUI-25k crops)", 39.1, "majority 39"),
    ("dense_nat",  "DENSE × natural — RefCOCO click accuracy", 35.8, "center 36"),
    ("dense_gui",  "DENSE × GUI — ScreenSpot-v2 click accuracy", 3.0, "center 3"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cells = resolve(load_metrics(args.metrics))

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.2), facecolor=SURFACE)
    ys = range(len(BACKBONES) - 1, -1, -1)          # roster order top -> bottom

    for ax, (cell, title, base, base_lbl) in zip(axes.flat, PANELS):
        ax.set_facecolor(SURFACE)
        vals = [cells[cell][bk] for bk, *_ in BACKBONES]
        best = max(vals)
        for y, (bk, name, obj, color), v in zip(ys, BACKBONES, vals):
            ax.barh(y, v, height=0.55, color=color, zorder=3)
            # direct value label (text ink, never series color); bold the panel winner
            ax.text(v + 1.2, y, f"{v:.1f}", va="center", fontsize=9, color=INK,
                    fontweight="bold" if v == best else "normal", zorder=4)
        # chance / center baseline — the honest floor of THIS panel's metric
        ax.axvline(base, color=INK2, lw=1, ls=(0, (4, 3)), zorder=2)
        ax.text(base + 0.8, -0.62, base_lbl, fontsize=7.5, color=INK2)
        if cell == "dense_gui":  # grid-oracle ceilings: geometry vs features
            for y, (bk, *_r) in zip(ys, BACKBONES):
                oc = cells["oracle"][bk]
                if oc is not None:
                    ax.plot([oc, oc], [y - 0.28, y + 0.28], color=INK, lw=1.6, zorder=4)
            ax.text(cells["oracle"]["siglip"] - 1.5, len(BACKBONES) - 0.45,
                    "grid-oracle ceiling", fontsize=7.5, color=INK, ha="right")
        ax.set_yticks(list(ys))
        ax.set_yticklabels([f"{n}\n{o}" for _, n, o, _ in BACKBONES], fontsize=8.5)
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.75, len(BACKBONES) - 0.25)
        ax.set_title(title, fontsize=10, color=INK, loc="left", pad=6)
        ax.tick_params(colors=INK2, labelsize=8)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)

    fig.suptitle("Frozen-backbone quality is a (tensor, domain) property — four cells, "
                 "four different hierarchies", fontsize=12, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.002,
             "Top-1 % (global) / point-in-box click % (dense), mean of 3 seeds; std ≤ 1.3 everywhere. "
             "Dashed line = chance or center baseline.\n"
             "Ticks (bottom-right panel) = grid-oracle ceiling: best possible argmax-patch score at "
             "that backbone's grid resolution.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.045, 1, 0.95))
    fig.savefig(args.out, dpi=200, facecolor=SURFACE)
    print(f"wrote {args.out}")
    for cell, *_ in PANELS:
        print(cell, {bk: round(cells[cell][bk], 1) for bk, *_ in BACKBONES})


if __name__ == "__main__":
    main()
