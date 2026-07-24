"""v2 figure: the resolution study — native vs high-res per backbone, v2 vs Pro.

Two panels sharing one x-axis (click accuracy 0-100):
  left  = ScreenSpot-v2  (≤1920px screenshots)
  right = ScreenSpot-Pro (professional software, up to 3840x2160)
Per backbone family, a PAIR of bars: native eval resolution above, high-res
variant below. Same hue within a family (color follows the entity, resolution
is labeled on the bar, not encoded in hue); oracle ceilings as ticks; per-panel
center baseline dashed. The story the layout is built to show: where the pair
of bars is ~equal, resolution was not the bottleneck (SigLIP on v2); where the
lower bar pulls ahead, the model was resolution-starved.

Numbers come from metrics.jsonl (ground_*_screenspot / ground_*_sspro
experiments incl. the -518/-448 variants). Fails loudly on any missing config.

Usage: python scripts/make_resolution_figure.py --metrics metrics.jsonl --out resolution_study.png
"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (family label, [(config suffix used in experiment names, bar label)], hue)
FAMILIES = [
    ("SigLIP",  [("siglip-so400m-384", "@384 (native)"), ("siglip-so400m-518", "@518")], "#2a78d6"),
    ("DINOv2",  [("dinov2-large",      "@224 (native)"), ("dinov2-large-518",  "@518")], "#008300"),
    ("MAE",     [("mae-large",         "@224 (native)"), ("mae-large-448",     "@448")], "#e87ba4"),
]
DATASETS = [("screenspot", "ScreenSpot-v2 (≤1920px)", 3.0),
            ("sspro",      "ScreenSpot-Pro (≤3840px)", None)]  # Pro center read from metrics

SURFACE, INK, INK2, GRID = "#fcfcfb", "#1a1a19", "#5f5e56", "#e4e3db"


def load(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8").read().splitlines() if l.strip()]
    return [r for r in rows if "experiment" in r and "mean" in r]


def pick(rows, name, ds_key, field="mean"):
    exp = f"ground_{name}_{ds_key}"
    hits = [r for r in rows if r["experiment"] == exp]
    assert hits, f"metrics.jsonl has no experiment '{exp}'"
    v = max(hits, key=lambda r: r.get("ts", "")).get(field)
    return None if v is None else (v * 100 if v <= 1.0 else v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = load(args.metrics)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=SURFACE, sharex=True)
    for ax, (ds_key, title, center) in zip(axes, DATASETS):
        ax.set_facecolor(SURFACE)
        if center is None:
            center = pick(rows, FAMILIES[0][1][0][0], ds_key, "center_baseline")
        y = 0
        yticks, ylabels = [], []
        for fam, cfgs, color in reversed(FAMILIES):
            for (name, lbl), alpha in zip(reversed(cfgs), (1.0, 0.45)):
                v = pick(rows, name, ds_key)
                oc = pick(rows, name, ds_key, "grid_oracle")
                ax.barh(y, v, height=0.62, color=color, alpha=alpha, zorder=3)
                ax.text(v + 1.0, y, f"{v:.1f}", va="center", fontsize=9, color=INK, zorder=4)
                if oc is not None:
                    ax.plot([oc, oc], [y - 0.31, y + 0.31], color=INK, lw=1.5, zorder=4)
                yticks.append(y); ylabels.append(f"{fam} {lbl}")
                y += 1
            y += 0.55  # gap between families
        ax.axvline(center, color=INK2, lw=1, ls=(0, (4, 3)), zorder=2)
        ax.text(center + 0.8, -0.68, f"center {center:.1f}", fontsize=7.5, color=INK2)
        ax.set_yticks(yticks); ax.set_yticklabels(ylabels, fontsize=8.5)
        ax.set_xlim(0, 100)
        ax.set_title(title, fontsize=10, color=INK, loc="left", pad=6)
        ax.tick_params(colors=INK2, labelsize=8)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)

    fig.suptitle("Resolution moves the floor only where legibility was the bottleneck — "
                 "the language gap survives at every scale", fontsize=11.5, color=INK,
                 x=0.01, ha="left")
    fig.text(0.01, 0.004,
             "GUI grounding click accuracy, mean of 3 seeds. Faded bar = checkpoint's native eval "
             "resolution, solid = high-res variant\n(same frozen weights, interpolated pos-embeds). "
             "Ticks = grid-oracle ceiling (perfect argmax at that grid). Dashed = center baseline.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.055, 1, 0.93))
    fig.savefig(args.out, dpi=200, facecolor=SURFACE)
    print(f"wrote {args.out}")
    for ds_key, *_ in DATASETS:
        print(ds_key, {n: round(pick(rows, n, ds_key), 1)
                       for _, cfgs, _ in FAMILIES for n, _ in cfgs})


if __name__ == "__main__":
    main()
