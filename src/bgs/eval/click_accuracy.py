"""Click accuracy (Block 5/6) — the grounding metric.

The metric computer-use agents actually care about: is the predicted point
INSIDE the ground-truth box? (point-in-box, the ScreenSpot / RefCOCO-pointing
convention). One number in [0,1], per split.

Also the trivial baselines the head MUST beat, or it learned nothing:
  - center: always predict image center (0.5, 0.5).
  - the head vs these tells you whether dense features carry real signal.
"""

import torch


def point_in_box(points: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """points (B,2) in [0,1]; boxes (B,4) = [x1,y1,x2,y2] in [0,1]. → (B,) bool."""
    x, y = points[:, 0], points[:, 1]
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    return (x >= x1) & (x <= x2) & (y >= y1) & (y <= y2)


def click_accuracy(points: torch.Tensor, boxes: torch.Tensor) -> float:
    return point_in_box(points, boxes).float().mean().item()


def center_baseline_accuracy(boxes: torch.Tensor) -> float:
    """How often the image center lands in the box — the floor the head must clear."""
    pts = torch.full((boxes.shape[0], 2), 0.5, device=boxes.device)
    return click_accuracy(pts, boxes)
