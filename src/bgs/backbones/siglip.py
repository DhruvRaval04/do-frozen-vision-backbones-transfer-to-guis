"""SigLIP vision-tower adapter (Block 1).

Every design decision below was established on real tensors in the Block-1
playground notebook; comments record the *why* so future adapters (Block 3)
can be compared against this one before extracting shared logic.

Facts verified in Block 1 (2026-07-20, google/siglip-so400m-patch14-384):
  - No CLS token. The global vector comes from a MAP head
    (SiglipMultiheadAttentionPoolingHead): a single *learned* query vector
    ("probe") cross-attends over all patch tokens -> pooler_output (B, 1152).
    Contrast: CLIP pools via a designated CLS token; DINOv2 has CLS too.
  - last_hidden_state is (B, 729, 1152): 27x27 patch tokens in raster order
    (patchify Conv2d scans left->right, top->bottom), so reshaping the
    sequence to a (27, 27) grid is legal.
  - 27 = floor(384 / 14), NOT 384/14 (which is 27.43): the stride-14 conv
    silently drops the last ~6 pixels of each row/column. Never compute the
    grid as `resolution // patch` and assume; read it from the config.
  - Pre- vs post-projection (study plan section 8.3): SigLIP has no separate
    vision->shared-space projection layer -- the MAP head output IS the
    embedding used by the contrastive loss, at hidden dim 1152. So there is
    no choice to make here. CLIP (v2 roster) DOES have `visual.proj`;
    decide + document there, keeping consistency with this note.
  - Preprocessing: resize-SQUASH to 384x384 (no crop -- aspect ratio is
    destroyed; a 2560-wide screenshot's button becomes a few pixels: the
    resolution confound of section 8.2), rescale 1/255, normalize
    mean=std=0.5 -> [-1, 1]. Matching the pretraining input distribution is
    the whole job; wrong stats degrade features silently.
"""

import torch
from transformers import SiglipImageProcessor, SiglipVisionModel

from .base import Backbone, ProcessorTransform, REGISTRY

DEFAULT_CHECKPOINT = "google/siglip-so400m-patch14-384"


class SiglipBackbone(Backbone):
    """Frozen SigLIP ViT. pooled = MAP-head output, patches = token grid."""

    def __init__(self, checkpoint: str = DEFAULT_CHECKPOINT, resolution: int | None = None):
        super().__init__()
        # The processor is the checkpoint's input contract (see module docstring);
        # shipping it inside the adapter is what makes preprocess() per-backbone.
        self.processor = SiglipImageProcessor.from_pretrained(checkpoint)
        self.model = SiglipVisionModel.from_pretrained(checkpoint)

        # ── The frozen protocol (study plan section 8.4) ──────────────────
        # Two orthogonal switches, both required:
        #   eval()               -> layer *behavior*: dropout off, etc.
        #   requires_grad_(False)-> *autograd*: weights never tracked, so the
        #                           only trainable params in any experiment
        #                           are the head's. Credit assignment depends
        #                           on this.
        # (The third leg, no_grad at call time, lives in forward() below.)
        self.model.eval()
        self.model.requires_grad_(False)

        cfg = self.model.config
        self.dim = cfg.hidden_size                       # 1152 for SO400M
        # `resolution` (v2 resolution study, 2026-07-21): SigLIP's pos-embeds
        # interpolate to other grids via forward(interpolate_pos_encoding=True)
        # in modern transformers. 518 -> 518//14 = 37 (exact) -> 37x37 = 1369
        # tokens, still raster order so the grid reshape stays legal. The MAP
        # pooling head attends over however many tokens exist. Default (None)
        # keeps the shipped 384 eval exactly as before.
        self.resolution = resolution or cfg.image_size    # 384 native
        self._native_res = cfg.image_size
        if self.resolution != self._native_res:
            import inspect  # fail HERE with a clear message, not mid-forward
            assert "interpolate_pos_encoding" in inspect.signature(
                self.model.forward).parameters, (
                "this transformers version's SiglipVisionModel.forward lacks "
                "interpolate_pos_encoding — upgrade transformers to run SigLIP "
                f"at {self.resolution} (native {self._native_res})")
        side = self.resolution // cfg.patch_size          # 384->27, 518->37
        self.grid = (side, side)

    def train(self, mode: bool = True):
        # Frozen means frozen. A head-training loop that naively calls
        # .train() on everything must not be able to flip this module out of
        # eval mode (re-enabling dropout would make "frozen" features
        # stochastic). We swallow the request and stay in eval.
        return super().train(False)

    def preprocess(self, pil_images: list) -> torch.Tensor:
        """PIL images (any sizes) -> (B, 3, 384, 384) float in [-1, 1].

        Returned on CPU; the caller moves it to the model's device. Keeping
        device policy out of the adapter keeps it usable in both the caching
        script (GPU, big batches) and quick CPU sanity checks.
        """
        if self.resolution != self._native_res:
            # call-time size override: same squash+normalize pipeline, bigger
            # square — the aligned-coordinates property is preserved
            return self.processor(
                images=pil_images, return_tensors="pt",
                size={"height": self.resolution, "width": self.resolution},
            )["pixel_values"]
        return self.processor(images=pil_images, return_tensors="pt")["pixel_values"]

    def eval_transform(self):
        """Per-image processor wrapper for the caching DataLoader — identical to
        preprocess() by construction (see base.ProcessorTransform). Runs in
        worker processes, in parallel with the GPU (Block-0 lesson: naive loop
        was CPU-preprocess-bound at ~18 img/s). NO augmentation: cached features
        must be a pure function of the image.

        (SigLIP's processor squashes to 384; the old hand-rolled torchvision
        Compose matched it exactly — max abs diff ~0 in Block 1 — so switching
        to the wrapper leaves SigLIP's v11 caches valid, no re-cache needed.)"""
        return ProcessorTransform(self.processor)

    def forward(self, images: torch.Tensor, return_layers: bool = False) -> dict:
        """images: (B, 3, 384, 384), already preprocessed.

        Uses no_grad rather than @inference_mode: inference-mode tensors
        cannot participate in a later autograd graph, which would break any
        experiment that feeds features straight into a trainable head
        without going through the disk cache. no_grad gives the same
        "backbone contributes no gradients" guarantee without poisoning the
        outputs.
        """
        with torch.no_grad():
            kw = {}
            if self.resolution != self._native_res:
                # bicubic-resample the 27x27 pos-embed grid to the actual
                # input grid (37x37 at 518) — without this the model would
                # hard-error on the token-count mismatch
                kw["interpolate_pos_encoding"] = True
            out = self.model(
                pixel_values=images,
                # hidden_states = per-block token sequences, for the
                # layer-wise probing of RQ4 (study plan section 5.3). Off by
                # default: 27 extra (B, 729, 1152) tensors are not free.
                output_hidden_states=return_layers,
                **kw,
            )

        B = images.shape[0]
        Hp, Wp = self.grid
        # Sequence -> grid: (B, 729, 1152) -> (B, 27, 27, 1152). Legal only
        # because tokens are in raster order (token i -> cell (i//27, i%27)).
        patches = out.last_hidden_state.reshape(B, Hp, Wp, self.dim)

        layers = None
        if return_layers:
            # hidden_states[0] is the embedding-layer output (pre-block);
            # [1:] are the outputs of each of the transformer blocks. Note
            # these are NOT final-LayerNorm'd like last_hidden_state -- a
            # known subtlety to revisit when RQ4 probing actually runs.
            layers = [h.reshape(B, Hp, Wp, self.dim) for h in out.hidden_states[1:]]

        return {
            "pooled": out.pooler_output,   # (B, 1152) global axis: MAP head
            "patches": patches,            # (B, 27, 27, 1152) dense axis
            "layers": layers,              # list[(B, 27, 27, 1152)] | None
        }


# Key matches configs/*.yaml `backbone.name`.
REGISTRY["siglip-so400m-384"] = SiglipBackbone
# Resolution-study variant (v2): same frozen weights, 518x518 squash -> 37x37
# grid (matches dinov2-large-518's geometry exactly — same oracle ceiling).
REGISTRY["siglip-so400m-518"] = lambda: SiglipBackbone(resolution=518)
