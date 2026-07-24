"""Grounding head training + eval (Block 5).

Ties together: RefCOCO examples, cached DENSE features (per image), the frozen
shared text encoder, and the GroundingHead. Only the head trains. Reports:
  - click accuracy (head)        — the number
  - center-baseline accuracy     — the floor the head must beat
  - regression-ablation accuracy — should be clearly WORSE (proves the grid matters)
"""

import numpy as np
import torch

from bgs.eval.click_accuracy import click_accuracy, center_baseline_accuracy
from bgs.heads.grounding_head import GroundingHead, RegressionHead, grounding_loss, heat_to_point


def _encode_texts(text_encoder, texts, device, batch=256):
    """All example phrases -> (N, txt_dim), computed once (frozen encoder)."""
    embs = []
    for i in range(0, len(texts), batch):
        embs.append(text_encoder(texts[i:i + batch], device=device).float().cpu())
    return torch.cat(embs)


def _batches(n, bs, shuffle, seed=0):
    idx = torch.randperm(n) if shuffle else torch.arange(n)
    if shuffle:
        g = torch.Generator().manual_seed(seed); idx = torch.randperm(n, generator=g)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def train_grounding(dense, examples, text_emb, grid, img_dim, txt_dim, *,
                    head_type="grounding", epochs=15, bs=128, lr=1e-3,
                    sigma=1.0, seed=0, device="cuda"):
    """dense: (N_img,Hp,Wp,D) memmap. examples: list of dicts w/ img_row,
    target_xy, box_xyxy, split. text_emb: (N_ex, txt_dim) aligned to examples."""
    torch.manual_seed(seed)
    tr = [i for i, e in enumerate(examples) if e["split"] == "train"]
    te = [i for i, e in enumerate(examples) if e["split"] == "test"]
    Hp, Wp = grid

    Head = GroundingHead if head_type == "grounding" else RegressionHead
    head = Head(img_dim, txt_dim).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr)

    tgt = torch.tensor([e["target_xy"] for e in examples], dtype=torch.float32)
    box = torch.tensor([e["box_xyxy"] for e in examples], dtype=torch.float32)
    img_row = np.array([e["img_row"] for e in examples])

    def grids_for(example_ids):
        rows = img_row[example_ids.numpy()]
        g = torch.from_numpy(np.ascontiguousarray(dense[rows])).float()  # (B,Hp,Wp,D)
        return g.to(device)

    for ep in range(epochs):
        head.train()
        tr_t = torch.tensor(tr)
        for b in _batches(len(tr), bs, shuffle=True, seed=seed * 100 + ep):
            ex = tr_t[b]
            g = grids_for(ex); t = text_emb[ex].to(device); y = tgt[ex].to(device)
            if head_type == "grounding":
                heat = head(g, t)
                loss = grounding_loss(heat, y, sigma)
            else:  # regression: MSE to the target point
                pred = head(g, t)
                loss = torch.nn.functional.mse_loss(pred, y)
            opt.zero_grad(); loss.backward(); opt.step()

    # ── eval: click accuracy on the held-out test split ──
    # Also a SHUFFLED-TEXT control: re-pair each test image with a DIFFERENT
    # test example's phrase. If the head truly conditions on text, accuracy
    # must CRATER toward the center baseline; if it stays high, the head is
    # doing image saliency, not text grounding, and the number is not what we
    # claim. This is the rigor check for the whole dense-axis result.
    head.eval()
    te_t = torch.tensor(te)
    # a derangement-ish permutation of the test text (fixed seed, reproducible)
    perm = torch.randperm(len(te), generator=torch.Generator().manual_seed(1234))
    te_text = text_emb[te_t]                 # (n_te, txt_dim) correct order
    te_text_shuf = te_text[perm]             # wrong phrase per image

    def _eval(text_for_test):
        preds = []
        with torch.no_grad():
            for b in _batches(len(te), 256, shuffle=False):
                ex = te_t[b]; g = grids_for(ex); t = text_for_test[b].to(device)
                out = heat_to_point(head(g, t)) if head_type == "grounding" else head(g, t)
                preds.append(out.cpu())
        return click_accuracy(torch.cat(preds), box[te_t])

    return {
        "acc": _eval(te_text),
        "acc_shuffled_text": _eval(te_text_shuf),   # control — should ≈ center
        "center_baseline": center_baseline_accuracy(box[te_t]),
        "n_train": len(tr), "n_test": len(te),
    }
