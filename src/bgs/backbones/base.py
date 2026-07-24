"""The unified Backbone interface every adapter must satisfy (study doc §5).

Heads consume ONLY this contract, so adding a backbone = writing one adapter.
Adapters live in this package (siglip.py, dinov2.py, mae.py, convnext.py, ...)
and register themselves in REGISTRY.
"""

from abc import ABC, abstractmethod

import torch
from torch import nn


class Backbone(nn.Module, ABC):
    """Frozen feature extractor. Subclasses must set `dim` and `grid` and
    freeze themselves (eval mode, requires_grad_(False)) in __init__."""

    dim: int  # feature dimension D
    grid: tuple[int, int]  # (Hp, Wp) patch grid at the eval resolution

    @abstractmethod
    def forward(self, images: torch.Tensor) -> dict:
        """images: (B, 3, H, W), already preprocessed.

        Returns:
            {
              "pooled":  (B, D)           global vector (CLS / attention-pool / GAP),
              "patches": (B, Hp, Wp, D)   dense patch grid,
              "layers":  list[(B, Hp, Wp, D)] | None   optional, for layer-wise probing (RQ4),
            }
        """

    @abstractmethod
    def preprocess(self, pil_images: list) -> torch.Tensor:
        """PIL images -> (B, 3, H, W) tensor with this backbone's normalization."""

    def preprocess_aligned(self, pil_images: list) -> torch.Tensor:
        """PIL images -> pixels for COORDINATE-ALIGNED tasks (grounding, Block 5+).

        Contract: the ENTIRE original image is squash-resized to the eval
        resolution — no cropping — so a fractional coordinate (x, y) in [0,1]
        of the original image lands at the same fraction of the patch grid.
        Grounding targets/boxes (refcoco.py) are normalized to the ORIGINAL
        image; if preprocessing crops (DINOv2's resize-256 + center-crop-224
        keeps only the central ~66% of a 640x480 COCO image's width), the
        supervision Gaussian points at a patch whose CONTENT is up to ~4 patches
        away from the referred object, and edge objects leave the frame
        entirely — that misalignment is unlearnable by a per-patch scorer
        (GroundingHead has no cross-patch pathway to encode a spatial shift),
        so it converts directly into click-accuracy loss (Block 5 bug,
        2026-07-20: cropped backbones DINOv2/ConvNeXt scored 62.2/44.9 vs
        aligned MAE/SigLIP 77.6/65.5 — confounded ranking).

        Default = preprocess(), which is already a squash for MAE (224x224)
        and SigLIP (384x384). Adapters whose checkpoint processor CROPS
        (DINOv2, ConvNeXt) MUST override with a no-crop squash at the same
        resolution and normalization. Classification probes (Blocks 2-4)
        keep using preprocess()/eval_transform() — matching the checkpoint's
        input distribution matters there and no coordinates are involved."""
        return self.preprocess(pil_images)


class ProcessorTransform:
    """Per-image callable wrapping an HF image processor, for DataLoader workers.

    Why this exists (learned the hard way, 2026-07-20): eval_transform() feeds
    the caching DataLoader, and it MUST produce the exact same pixels as the
    checkpoint's processor — otherwise cached features drift from the
    pretraining input distribution and every downstream number is subtly wrong.
    Hand-rolling a torchvision Resize is fragile: DINOv2's processor does
    resize-shortest-edge-256 + center-crop-224 (bicubic), NOT a squash, and a
    hand-rolled squash silently disagreed. Wrapping the processor itself makes
    eval_transform == preprocess() BY CONSTRUCTION.

    Defined at module level (not a closure) so it pickles cleanly for
    DataLoader workers on any start method.
    """

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, pil_img):
        # (1,3,H,W) -> (3,H,W); one image, the processor's real resize/crop/norm
        return self.processor(images=pil_img, return_tensors="pt")["pixel_values"][0]


class AlignedProcessorTransform:
    """Per-image FULL-FOV variant of ProcessorTransform: squash to (res, res),
    no center crop — same processor, same normalization, only geometry changes.

    Why this exists (Block 8 FOV ablation, 2026-07-22): the global/classification
    path uses each checkpoint's stock processor, and for DINOv2/ConvNeXt that
    center-crops. On photo-shaped inputs that trims a border sliver (standard
    linear-probe protocol); on WaveUI element crops it's a different regime — a
    padded link crop is ~96x28, and resize-shortest-256 + crop-224 keeps only
    the central ~25% of its width. The Block-8 result tiers split exactly on the
    squash-vs-crop preprocessor line, so the FOV asymmetry must be measured, not
    argued (the Block-5 lesson). This transform puts a crop model on the same
    100%-FOV geometry SigLIP/MAE always had, holding everything else fixed.

    Module-level class (not a closure) so it pickles for DataLoader workers —
    same constraint as ProcessorTransform."""

    def __init__(self, processor, resolution: int):
        self.processor = processor
        self.resolution = resolution

    def __call__(self, pil_img):
        return self.processor(
            images=pil_img, return_tensors="pt",
            do_resize=True,
            size={"height": self.resolution, "width": self.resolution},  # exact (H,W) = squash
            do_center_crop=False,                                        # full FOV
        )["pixel_values"][0]


# name -> constructor; adapters append to this (see Block 1/3 of the roadmap)
REGISTRY: dict[str, type[Backbone]] = {}
