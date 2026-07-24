"""ConvNeXt-L adapter (Block 3) — the supervised CNN baseline, via timm.

Two reasons it's in the roster: (1) it's a CNN, so it tests whether the study's
conclusions are about the OBJECTIVE or secretly about the ViT ARCHITECTURE;
(2) its locality/translation-equivariance prior may help tiny GUI targets later.
Supervised on labels (IN-22k), so it's also the "does SSL actually beat labels"
control.

This is the adapter that JUSTIFIES the Backbone interface existing — it breaks
every ViT assumption the other three share:
  - NO patch tokens, NO CLS token. A CNN outputs a feature MAP: a (B, C, H, W)
    tensor. There is no sequence to index.
  - "pooled" = global-average-pool of that map (mean over H, W) -> (B, C).
  - "patches" = the feature map itself, permuted to (B, H, W, C) to match the
    interface's grid convention. The conv map IS the dense grid.
  - dim = 1536 (final stage width for ConvNeXt-L), grid = 7x7 at 224
    (224 / 32 total stride). Bigger dim than the ViTs (1024) — heads must read
    backbone.dim, never hardcode.
Loaded via timm (not HF) on purpose: mixing sources behind one interface is the
whole point. timm's forward_features returns the pre-pool map.
"""

import torch

from .base import Backbone, REGISTRY

DEFAULT_MODEL = "convnext_large.fb_in22k"
EVAL_RESOLUTION = 224


class ConvNeXtBackbone(Backbone):
    """Frozen supervised ConvNeXt-L. pooled = GAP, patches = conv feature map."""

    def __init__(self, model_name: str = DEFAULT_MODEL, aligned_eval: bool = False):
        super().__init__()
        import timm

        self.model = timm.create_model(model_name, pretrained=True, num_classes=0)
        self.model.eval()
        self.model.requires_grad_(False)

        # timm gives the matching preprocessing (resize/crop/mean/std) from the
        # model's pretraining config — the CNN equivalent of an HF processor.
        cfg = timm.data.resolve_model_data_config(self.model)
        self._mean, self._std = cfg["mean"], cfg["std"]
        self._transform = timm.data.create_transform(**cfg, is_training=False)

        # Aligned (no-crop) variant for grounding — Block 5 fix, 2026-07-20.
        # timm's eval transform is resize-shortest-256 + center-crop-224
        # (crop_pct 0.875), which crops away the sides of non-square images
        # while grounding targets stay in ORIGINAL-image fractions (see
        # base.preprocess_aligned docstring for the full failure math). A
        # tuple size in torchvision Resize means EXACT (H, W) -> squash, whole
        # image kept. Same interpolation + mean/std as the timm transform, so
        # only the geometry differs. ConvNeXt is fully convolutional: a
        # 224x224 input yields the same 7x7 map regardless of how we got there.
        from torchvision import transforms as T
        interp = {"bicubic": T.InterpolationMode.BICUBIC,
                  "bilinear": T.InterpolationMode.BILINEAR}.get(
                      cfg.get("interpolation", "bicubic"), T.InterpolationMode.BICUBIC)
        self._aligned_transform = T.Compose([
            T.Resize((EVAL_RESOLUTION, EVAL_RESOLUTION), interpolation=interp),
            T.ToTensor(),
            T.Normalize(self._mean, self._std),
        ])

        self.dim = self.model.num_features                # 1536 for ConvNeXt-L
        self.grid = (EVAL_RESOLUTION // 32, EVAL_RESOLUTION // 32)  # (7, 7)
        # Block-8 FOV ablation (2026-07-22): aligned_eval routes eval_transform()
        # through the existing _aligned_transform (full-FOV squash, no crop_pct
        # 0.875 trim). Registered as 'convnext-large-sq'.
        self.aligned_eval = aligned_eval

    def train(self, mode: bool = True):
        return super().train(False)

    def preprocess(self, pil_images: list) -> torch.Tensor:
        return torch.stack([self._transform(im) for im in pil_images])

    def preprocess_aligned(self, pil_images: list) -> torch.Tensor:
        """No-crop squash for coordinate-aligned tasks (see __init__ comment)."""
        return torch.stack([self._aligned_transform(im) for im in pil_images])

    def forward(self, images: torch.Tensor, return_layers: bool = False) -> dict:
        with torch.no_grad():
            # forward_features returns the pre-pool feature map (B, C, H, W).
            femap = self.model.forward_features(images)

        B, C, H, W = femap.shape
        pooled = femap.mean(dim=(2, 3))                    # GAP -> (B, 1536)
        patches = femap.permute(0, 2, 3, 1).contiguous()   # (B, H, W, C) grid

        return {
            "pooled": pooled,        # (B, 1536)
            "patches": patches,      # (B, 7, 7, 1536)
            "layers": None,          # per-stage maps have DIFFERENT dims/grids;
                                     # layer-wise probing for CNNs is a v2 design.
        }

    def eval_transform(self):
        # timm's own eval transform already IS a per-sample torchvision pipeline
        # (resize -> center-crop -> ToTensor -> normalize), no augmentation.
        # aligned_eval=True swaps in the full-FOV squash (Block-8 ablation) —
        # same mean/std/interpolation, only the geometry differs.
        if self.aligned_eval:
            return self._aligned_transform
        return self._transform


REGISTRY["convnext-large"] = ConvNeXtBackbone
# Block-8 FOV ablation: identical weights/norm/res; eval_transform = full-FOV
# squash instead of resize-256 + crop-224 (crop_pct 0.875).
REGISTRY["convnext-large-sq"] = lambda: ConvNeXtBackbone(aligned_eval=True)
