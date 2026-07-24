"""DINOv2 ViT-L/14 adapter (Block 3).

The self-distillation family. DINOv2 = DINO (image-level self-distillation) +
iBOT (masked *patch-level* prediction), no labels, no text. The iBOT half puts
a loss directly on PATCH tokens, so H1 predicts strong DENSE features here —
the opposite of SigLIP, whose contrastive loss only touched the pooled vector.
This adapter is the one whose PCA figure Block 1's OBS-2 is waiting to be
compared against (prediction: dramatically crisper cat silhouette).

Contrasts with the SigLIP adapter (why the interface earns its keep):
  - DINOv2 HAS a CLS token. Sequence is [CLS, patch_0 ... patch_{N-1}], so
    pooled = last_hidden_state[:, 0] (via pooler_output) and patches =
    last_hidden_state[:, 1:]. SigLIP had NO CLS (MAP-head pooling instead).
  - Native patch-14, but config image_size=518 is only the position-embedding
    REFERENCE grid; DINOv2 interpolates pos-embeds to any input size. We fix
    eval to 224 for comparability with MAE/ConvNeXt -> 224/14 = 16 -> 16x16=256
    patches. (SigLIP ran at 384; resolution is a per-backbone native choice in
    v1, a studied variable in v2.)
  - Normalization = ImageNet mean/std (NOT SigLIP's [0.5]*3) — the processor
    carries the right stats; using SigLIP's would silently degrade features.
"""

import torch
from transformers import AutoImageProcessor, AutoModel

from .base import AlignedProcessorTransform, Backbone, ProcessorTransform, REGISTRY

DEFAULT_CHECKPOINT = "facebook/dinov2-large"
REGISTERS_CHECKPOINT = "facebook/dinov2-with-registers-large"
EVAL_RESOLUTION = 224  # the processor's crop_size; 224/14 = 16 -> 16x16 patches


class Dinov2Backbone(Backbone):
    """Frozen DINOv2 ViT-L/14. pooled = CLS token, patches = patch-token grid."""

    def __init__(self, checkpoint: str = DEFAULT_CHECKPOINT, resolution: int | None = None,
                 aligned_eval: bool = False):
        super().__init__()
        # Use the processor EXACTLY as shipped: resize shortest-edge->256, then
        # center-crop 224 (bicubic), ImageNet normalize. Do NOT override size/
        # crop — an earlier version squashed to 224 and forced size=224, which
        # drifted from the checkpoint's real input distribution (2026-07-20 fix).
        self.processor = AutoImageProcessor.from_pretrained(checkpoint)
        # AutoModel (2026-07-22): resolves to Dinov2Model for the plain
        # checkpoint and Dinov2WithRegistersModel for the registers variant —
        # same output API (pooler_output / last_hidden_state / hidden_states).
        self.model = AutoModel.from_pretrained(checkpoint)
        self.model.eval()
        self.model.requires_grad_(False)

        cfg = self.model.config
        self.dim = cfg.hidden_size                       # 1024 for ViT-L
        # Sequence prefix to strip before the patch grid: [CLS] for plain
        # DINOv2; [CLS, reg_0..reg_3] for dinov2-with-registers (the 4 learned
        # scratch tokens are NOT spatial — including them would corrupt the
        # reshape). Read from config so one adapter serves both variants.
        self.n_prefix = 1 + getattr(cfg, "num_register_tokens", 0)
        # `resolution` (v2 resolution study, 2026-07-21): DINOv2 natively
        # supports variable input size — HF Dinov2Embeddings interpolates the
        # 518-reference pos-embed grid to whatever comes in, every forward.
        # resolution=518 -> 518//14 = 37 -> 37x37 = 1369 patches, a FINER grid
        # than SigLIP's 27x27 and MORE input pixels than SigLIP's 384² — built
        # to deconfound "SigLIP wins GUI grounding via resolution" from "via
        # text exposure". Default (None) keeps the shipped 224 eval exactly as
        # before, so the registered 'dinov2-large' results are untouched.
        self.resolution = resolution or self.processor.crop_size["height"]  # 224 default
        side = self.resolution // cfg.patch_size           # 224->16, 518->37
        self.grid = (side, side)
        # Block-8 FOV ablation (2026-07-22): aligned_eval routes eval_transform()
        # through the full-FOV squash (no center crop) — the geometry SigLIP/MAE
        # always had. Registered as 'dinov2-large-sq' so caches/metrics never
        # collide with the canonical crop-pipeline results.
        self.aligned_eval = aligned_eval

    def train(self, mode: bool = True):
        return super().train(False)  # frozen: never leave eval mode

    def preprocess(self, pil_images: list) -> torch.Tensor:
        if self.resolution != self.processor.crop_size["height"]:
            # Non-native resolution: the shipped resize-256+crop-224 pipeline
            # would contradict self.grid. The resolution variant exists for the
            # dense/grounding path only, so route through the aligned squash.
            return self.preprocess_aligned(pil_images)
        return self.processor(images=pil_images, return_tensors="pt")["pixel_values"]

    def preprocess_aligned(self, pil_images: list) -> torch.Tensor:
        """Grounding path (Block 5 fix, 2026-07-20): squash the WHOLE image to
        224x224 instead of the processor's resize-256 + center-crop-224.

        The shipped crop pipeline is right for classification (matches the
        checkpoint's input distribution) but wrong when targets are fractions
        of the ORIGINAL image: on a 640x480 COCO photo the crop keeps only the
        central 66% of the width, so a target at original fraction x sits at
        crop fraction 1.52x - 0.26 — up to 0.26*W off at the edges (~4 patches
        on the 16x16 grid), and outer-17%-of-width objects vanish entirely.
        Squashing changes aspect ratio, but BOTH squash backbones (MAE, SigLIP)
        already train/eval their heads on squashed pixels, so this is also the
        fairness-matched choice. DINOv2 interpolates pos-embeds to any input
        size, so 224x224 squash is architecturally fine (same 16x16 grid).
        Same bicubic resample + ImageNet normalization via call-time overrides
        on the SAME processor — only the geometry changes."""
        return self.processor(
            images=pil_images, return_tensors="pt",
            do_resize=True,
            # exact (H, W) -> squash; self.resolution = 224 default, 518 for
            # the resolution-study variant (matches self.grid by construction)
            size={"height": self.resolution, "width": self.resolution},
            do_center_crop=False,                          # THE fix: no crop
        )["pixel_values"]

    def forward(self, images: torch.Tensor, return_layers: bool = False) -> dict:
        with torch.no_grad():
            out = self.model(pixel_values=images, output_hidden_states=return_layers)

        B = images.shape[0]
        Hp, Wp = self.grid
        # Drop the non-spatial prefix (CLS, + 4 register tokens for the
        # registers variant), keep the patch tokens -> grid.
        patches = out.last_hidden_state[:, self.n_prefix:, :].reshape(B, Hp, Wp, self.dim)

        layers = None
        if return_layers:
            # hidden_states[1:] = per-block outputs; drop CLS from each.
            layers = [h[:, self.n_prefix:, :].reshape(B, Hp, Wp, self.dim) for h in out.hidden_states[1:]]

        return {
            "pooled": out.pooler_output,   # (B, 1024) — CLS token (post-LN)
            "patches": patches,            # (B, 16, 16, 1024)
            "layers": layers,
        }

    def eval_transform(self):
        """Processor wrapper — identical to preprocess() by construction
        (resize-256 + crop-224 + ImageNet norm). See base.ProcessorTransform.
        aligned_eval=True swaps geometry to full-FOV squash (Block-8 ablation)."""
        if self.aligned_eval:
            return AlignedProcessorTransform(self.processor, self.resolution)
        return ProcessorTransform(self.processor)


REGISTRY["dinov2-large"] = Dinov2Backbone
# Resolution-study variant (v2): same frozen weights, 518x518 squash input ->
# 37x37 grid. Registered under its own name so its metrics never collide with
# the canonical 224 results.
REGISTRY["dinov2-large-518"] = lambda: Dinov2Backbone(resolution=518)
# Registers variant (v2 roster): same recipe/data as dinov2-large plus 4
# dedicated register tokens — the OBS-1/OBS-15 causal comparison. 518 = the
# operating point where plain DINOv2's register outliers are actually
# expressed (25.8x max ratio, block 19; marginal at 224 — OBS-15).
REGISTRY["dinov2-registers-518"] = lambda: Dinov2Backbone(
    checkpoint=REGISTERS_CHECKPOINT, resolution=518)
# Block-8 FOV ablation: same weights, same 224, same ImageNet norm — the ONLY
# change is eval_transform geometry (full-FOV squash vs resize-256+crop-224).
REGISTRY["dinov2-large-sq"] = lambda: Dinov2Backbone(aligned_eval=True)
