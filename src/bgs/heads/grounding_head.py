"""Grounding heads (Block 5) — the DENSE-axis readout.

The whole study's dense claim gets tested here: given a text phrase and a
backbone's PATCH GRID, can a light head point at the right location? Two heads:

  GroundingHead  — text-conditioned per-patch scorer → heatmap → point.
                   This is the real dense probe (reads the (Hp,Wp,D) grid).
  RegressionHead — pool the patches to one vector + MLP → (x,y). The ABLATION:
                   it throws the spatial grid away, so it should be clearly
                   WORSE. If it isn't, the dense grid didn't matter and the
                   whole dense axis is in question. (Study plan §5.2.)

Only these heads train. The backbone and the text encoder are frozen, so
grounding accuracy credits the backbone's DENSE feature quality (plus the
shared text encoder, held identical across backbones — fairness control §8.1).
"""

import torch
import torch.nn.functional as F
from torch import nn


class GroundingHead(nn.Module):
    """Text-conditioned patch scorer. patches (B,Hp,Wp,Dimg) + text (B,Dtxt) → heatmap (B,Hp,Wp).

    Mechanism = the HEART of attention, made concrete. We project each patch and
    the text phrase into a shared space, then score every patch by how well it
    matches the text via a SCALED DOT PRODUCT — exactly the QK^T/√d term inside
    a transformer's attention, but here the "query" is the text phrase and the
    "keys" are the patches. High score = "this location is what the text refers
    to." The grid of scores IS the localization heatmap.
    """

    def __init__(self, img_dim: int, txt_dim: int, hidden: int = 512):
        super().__init__()
        # Two projections into a common `hidden` space so image-feature space
        # (Dimg, differs per backbone: 1152/1024/1536) and text-feature space
        # (Dtxt) can be compared. These two projections are the ONLY trainable
        # params (the 1/sqrt(hidden) scale below is a constant, not learned) —
        # deliberately tiny, so credit goes to the frozen features.
        self.img_proj = nn.Linear(img_dim, hidden)
        self.txt_proj = nn.Linear(txt_dim, hidden)
        # No MLP, no cross-patch attention — the head is projections + dot
        # product ONLY. Deliberate: the less machinery here, the more the
        # click accuracy credits the frozen patch features themselves.
        self.hidden = hidden

    def forward(self, patches: torch.Tensor, text_vec: torch.Tensor) -> torch.Tensor:
        B, Hp, Wp, D = patches.shape
        p = self.img_proj(patches.reshape(B, Hp * Wp, D))   # (B, N, H)  patch "keys"
        t = self.txt_proj(text_vec)                          # (B, H)     text "query"

        # Scaled dot product: score[b,i] = <p[b,i], t[b]> / sqrt(H).
        # This is attention's QK^T/sqrt(d_k) with a single query (the phrase).
        # sqrt(H) keeps logits in a sane range so the softmax-CE isn't saturated.
        heat = (p * t.unsqueeze(1)).sum(-1) / (self.hidden ** 0.5)   # (B, N)
        return heat.reshape(B, Hp, Wp)                                # (B, Hp, Wp)


class RegressionHead(nn.Module):
    """ABLATION: mean-pool the patch grid to ONE vector, concat text, MLP → (x,y)
    in [0,1]. Discards WHERE information on purpose — expected to lose to
    GroundingHead, which is the proof that the dense grid carries the signal."""

    def __init__(self, img_dim: int, txt_dim: int, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(img_dim + txt_dim, hidden), nn.GELU(),
            nn.Linear(hidden, 2),                  # (x, y) normalized
        )

    def forward(self, patches: torch.Tensor, text_vec: torch.Tensor) -> torch.Tensor:
        pooled = patches.mean(dim=(1, 2))                    # (B, Dimg) — grid GONE
        xy = self.net(torch.cat([pooled, text_vec], dim=-1))
        return xy.sigmoid()                                  # (B, 2) in [0,1]


# ── Targets & loss ───────────────────────────────────────────────────────────

def gaussian_target(gt_xy: torch.Tensor, grid: tuple[int, int], sigma: float = 1.0) -> torch.Tensor:
    """Soft label: a Gaussian bump on the patch grid centered at the GT point.

    gt_xy: (B, 2) target point in [0,1] (fraction of image W,H).
    Why soft, not one-hot: the target box spans several patches and the exact
    center patch is arbitrary at the patch scale; a Gaussian says "here, and
    nearby is almost right", which trains far better than a single hot cell
    (study plan §5.2). Returns a (B, Hp*Wp) distribution (sums to 1 per item).
    """
    Hp, Wp = grid
    B = gt_xy.shape[0]
    device = gt_xy.device
    # patch-grid coordinates of the GT point (continuous)
    cx = gt_xy[:, 0] * Wp - 0.5      # (B,)
    cy = gt_xy[:, 1] * Hp - 0.5
    ys = torch.arange(Hp, device=device).view(1, Hp, 1)
    xs = torch.arange(Wp, device=device).view(1, 1, Wp)
    d2 = (xs - cx.view(B, 1, 1)) ** 2 + (ys - cy.view(B, 1, 1)) ** 2
    t = torch.exp(-d2 / (2 * sigma ** 2)).reshape(B, Hp * Wp)
    return t / t.sum(dim=1, keepdim=True).clamp_min(1e-8)


def grounding_loss(heat: torch.Tensor, gt_xy: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """Cross-entropy of the predicted heatmap against the soft Gaussian target.
    heat: (B,Hp,Wp) logits. Softmax over the flattened grid = a distribution
    over patches; KL/CE to the target pulls mass onto the right location."""
    B, Hp, Wp = heat.shape
    logp = F.log_softmax(heat.reshape(B, Hp * Wp), dim=1)
    target = gaussian_target(gt_xy, (Hp, Wp), sigma)
    return -(target * logp).sum(dim=1).mean()               # soft-label cross-entropy


def heat_to_point(heat: torch.Tensor) -> torch.Tensor:
    """Inference: argmax patch → its center as a point in [0,1]. (B,Hp,Wp)→(B,2)."""
    B, Hp, Wp = heat.shape
    idx = heat.reshape(B, -1).argmax(dim=1)                 # (B,)
    row, col = idx // Wp, idx % Wp
    x = (col + 0.5) / Wp
    y = (row + 0.5) / Hp
    return torch.stack([x, y], dim=1)                        # (B, 2) patch-center point
