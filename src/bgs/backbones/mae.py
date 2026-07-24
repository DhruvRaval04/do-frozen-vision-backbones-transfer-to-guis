"""MAE ViT-L/16 adapter (Block 3).

The masked-reconstruction family, and the whole point of including it: MAE's
frozen features are the classic "probe-weak / finetune-strong" case (He et al.
2021, §4). The encoder was trained only to help a decoder reconstruct masked
PIXELS, never to make a linearly separable global vector — so H1 predicts this
backbone probes ~20 pts BELOW SigLIP/DINOv2 on CIFAR-100/Food-101. Reproducing
that gap is the first hard datapoint that the study measures objective, not
just "which model is newest."

Two MAE-specific gotchas the interface has to hide:

  1. MASKING MUST BE TURNED OFF. ViTMAEModel defaults to mask_ratio=0.75 —
     it randomly DROPS 75% of patches every forward (great for pretraining,
     useless for feature extraction: you'd get different features per call and
     throw away 3/4 of the image). We set config.mask_ratio = 0.0 so all
     patches are kept.

  2. EVEN AT ratio=0, THE ENCODER OUTPUT IS SHUFFLED. MAE's random_masking
     permutes patches then keeps the first len_keep; at ratio 0 it keeps all
     but in shuffled order, and the encoder does NOT unshuffle. So:
       - pooled = MEAN over patch tokens is safe (mean is permutation-invariant,
         and MAE linear-probe convention is global-average-pool anyway, not CLS
         — MAE's CLS was never trained for a clean summary).
       - patches (dense grid) MUST be unshuffled via ids_restore before
         reshaping, or Block 5's grounding head would read a scrambled grid.
"""

import torch
from transformers import AutoImageProcessor, ViTMAEModel

from .base import Backbone, ProcessorTransform, REGISTRY

DEFAULT_CHECKPOINT = "facebook/vit-mae-large"
EVAL_RESOLUTION = 224


class MAEBackbone(Backbone):
    """Frozen MAE ViT-L/16, masking disabled. pooled = mean patch token."""

    def __init__(self, checkpoint: str = DEFAULT_CHECKPOINT, resolution: int | None = None):
        super().__init__()
        self.processor = AutoImageProcessor.from_pretrained(checkpoint)
        self.model = ViTMAEModel.from_pretrained(checkpoint)
        self.model.config.mask_ratio = 0.0   # GOTCHA 1: keep every patch
        self.model.eval()
        self.model.requires_grad_(False)

        cfg = self.model.config
        self.dim = cfg.hidden_size                       # 1024 for ViT-L
        # `resolution` (v2 resolution study, 2026-07-21): 448 -> 448//16 = 28
        # (exact) -> 28x28 = 784 patches via forward(interpolate_pos_encoding=
        # True). The shuffle/unshuffle machinery (GOTCHA 2) is token-count-
        # agnostic: ids_restore always covers however many patches exist.
        # Default (None) keeps the shipped 224 eval exactly as before.
        self.resolution = resolution or EVAL_RESOLUTION   # 224 native
        if self.resolution != EVAL_RESOLUTION:
            import inspect  # fail HERE with a clear message, not mid-forward
            assert "interpolate_pos_encoding" in inspect.signature(
                self.model.forward).parameters, (
                "this transformers version's ViTMAEModel.forward lacks "
                "interpolate_pos_encoding — upgrade transformers to run MAE "
                f"at {self.resolution} (native {EVAL_RESOLUTION})")
        side = self.resolution // cfg.patch_size          # 224->14, 448->28
        self.grid = (side, side)

    def train(self, mode: bool = True):
        return super().train(False)

    def preprocess(self, pil_images: list) -> torch.Tensor:
        if self.resolution != EVAL_RESOLUTION:
            # call-time size override: same squash+ImageNet-normalize, bigger
            # square — coordinate alignment (Block 5 fix) is preserved
            return self.processor(
                images=pil_images, return_tensors="pt",
                size={"height": self.resolution, "width": self.resolution},
            )["pixel_values"]
        return self.processor(images=pil_images, return_tensors="pt")["pixel_values"]

    def forward(self, images: torch.Tensor, return_layers: bool = False) -> dict:
        with torch.no_grad():
            kw = {"interpolate_pos_encoding": True} if self.resolution != EVAL_RESOLUTION else {}
            out = self.model(pixel_values=images, output_hidden_states=return_layers, **kw)

        B = images.shape[0]
        Hp, Wp = self.grid
        # [CLS, patch_0..patch_{N-1}] but patches are in SHUFFLED order.
        cls = out.last_hidden_state[:, :1, :]
        patch_tok = out.last_hidden_state[:, 1:, :]       # (B, 196, 1024), shuffled

        # pooled = mean over patches — permutation-invariant, so shuffle is
        # harmless here; matches MAE's global-average-pool probe convention.
        pooled = patch_tok.mean(dim=1)                     # (B, 1024)

        # GOTCHA 2: unshuffle with ids_restore before building the 2D grid.
        # ids_restore[i] tells where shuffled token i belongs in original order.
        ids_restore = out.ids_restore                      # (B, 196)
        patch_unshuf = torch.gather(
            patch_tok, dim=1,
            index=ids_restore.unsqueeze(-1).expand(-1, -1, self.dim),
        )
        patches = patch_unshuf.reshape(B, Hp, Wp, self.dim)

        layers = None
        if return_layers:
            # Per-layer unshuffle (added 2026-07-22 for the mid-layer norm
            # audit): every hidden state carries the SAME shuffled token order
            # as the final layer (the permutation is applied once, in the
            # embeddings), so the same ids_restore gather fixes each one.
            # hidden_states[0] is the embeddings output; [1:] are the 24 block
            # outputs — kept to match the other adapters' convention. NOTE:
            # these are the raw residual stream (pre final LayerNorm), which is
            # exactly where register-style norm outliers live if they exist.
            layers = []
            for h in out.hidden_states[1:]:
                pt = h[:, 1:, :]                       # drop CLS, still shuffled
                pu = torch.gather(pt, dim=1,
                                  index=ids_restore.unsqueeze(-1).expand(-1, -1, self.dim))
                layers.append(pu.reshape(B, Hp, Wp, self.dim))

        return {
            "pooled": pooled,        # (B, 1024) mean patch token (GAP)
            "patches": patches,      # (B, 14, 14, 1024) unshuffled grid
            "layers": layers,        # list[(B,14,14,1024)] pre-LN, unshuffled
        }

    def eval_transform(self):
        """Processor wrapper — identical to preprocess() by construction
        (MAE processor: resize->224, ImageNet norm). See base.ProcessorTransform."""
        return ProcessorTransform(self.processor)


REGISTRY["mae-large"] = MAEBackbone
# Resolution-study variant (v2): same frozen weights, 448x448 squash -> 28x28
# grid (4x the pixels of the native 224 eval).
REGISTRY["mae-large-448"] = lambda: MAEBackbone(resolution=448)
