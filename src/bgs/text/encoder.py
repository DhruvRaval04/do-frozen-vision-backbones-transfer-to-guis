"""Shared frozen text encoder (Block 5) — the fairness control for grounding.

CRITICAL to the study (§5.2, §8.1): grounding is text-conditioned, but DINOv2/
MAE/ConvNeXt have NO text tower. To compare IMAGE backbones fairly, every
backbone's grounding head reads text from the SAME frozen text encoder, so the
only thing that varies across the sweep is the image backbone.

Choice: a NEUTRAL sentence encoder (all-MiniLM-L6-v2, 384-dim), NOT SigLIP's own
text tower. Using SigLIP's text tower would advantage SigLIP (its image+text are
co-trained/aligned), confounding the comparison. all-MiniLM is aligned to no
vision backbone → fair to all. (§17 risk: the text encoder does real work; swap
it in an ablation to show conclusions are robust to the choice.)

Frozen: eval() + requires_grad_(False). Returns ONE pooled vector per phrase
(mean over tokens, the standard MiniLM pooling).
"""

import torch
from torch import nn


class TextEncoder(nn.Module):
    dim: int  # 384 for all-MiniLM-L6-v2

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        self.model.requires_grad_(False)
        self.dim = self.model.config.hidden_size            # 384

    def train(self, mode: bool = True):
        return super().train(False)                          # frozen: never leave eval

    @torch.no_grad()
    def forward(self, phrases: list[str], device: str = "cuda") -> torch.Tensor:
        """list[str] (len B) → (B, 384) sentence embeddings (mean-pooled)."""
        enc = self.tokenizer(phrases, padding=True, truncation=True,
                             max_length=64, return_tensors="pt").to(device)
        out = self.model(**enc).last_hidden_state            # (B, T, 384) token embeds
        # mean-pool over real tokens (mask out padding) — MiniLM's standard pooling
        mask = enc["attention_mask"].unsqueeze(-1).float()   # (B, T, 1)
        summed = (out * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp_min(1e-8)
        return summed / counts                               # (B, 384)
