"""RefCOCO referring-expression grounding data (Block 5) — the NATURAL dense task.

Source: lmms-lab/RefCOCO (val pool). VERIFIED 2026-07-20: images are CLEAN COCO
photos (no drawn circle/box — the 'circled' in the prompt is boilerplate), and
bbox is [x, y, w, h] in native px (confirmed against a rendered example: the
top-right-dish box landed on the dish). No canonical train split ships here, so
we split the val pool BY IMAGE (anti-leak) — a controlled frozen-feature probe,
not the canonical train/testA/testB protocol (stated limitation; cross-backbone
ranking is what matters and that stays fair).

Data shape the head needs, per example:
  - a COCO image (→ the backbone's dense grid, cached once per unique image)
  - a referring phrase (→ the frozen text encoder)
  - target POINT in [0,1] = box center (what the heatmap argmax is scored against)
  - GT box in [0,1] xyxy (for click-accuracy: is the predicted point inside it?)

Multiple phrases share one image/box, so we cache dense features per UNIQUE
image and let many text examples index the same grid (cheap).
"""

import hashlib

DATASET = "lmms-lab/RefCOCO"


def _coco_id(file_name: str) -> str:
    # "COCO_train2014_000000580957_4.jpg" -> "000000580957" (the underlying image)
    return file_name.split("_")[2]


def _split_of(coco_id: str, test_frac: float = 0.2) -> str:
    h = int(hashlib.md5(coco_id.encode()).hexdigest(), 16) % 1000
    return "test" if h < test_frac * 1000 else "train"


def load_refcoco(split_pool: str = "val", limit_images: int | None = None):
    """Return (images, examples).

    images:   list of (coco_id, PIL.Image) — UNIQUE images, in a fixed order;
              the row index here is the dense-cache row for that image.
    examples: list of dicts {img_row, text, target_xy, box_xyxy, split} with
              coords normalized to [0,1]. box_xyxy = [x1,y1,x2,y2]; target_xy =
              box center.
    limit_images caps UNIQUE images (smoke); logged by the caller.
    """
    from datasets import load_dataset

    ds = load_dataset(DATASET, split=split_pool)

    img_row = {}        # coco_id -> row index in `images`
    images = []
    examples = []
    for r in ds:
        cid = _coco_id(r["file_name"])
        if cid not in img_row:
            if limit_images is not None and len(images) >= limit_images:
                continue  # cap unique images; skip examples on new images past the cap
            img_row[cid] = len(images)
            images.append((cid, r["image"].convert("RGB")))
        row = img_row[cid]
        W, H = images[row][1].size
        x, y, w, h = r["bbox"]                       # xywh, native px
        x1, y1, x2, y2 = x, y, x + w, y + h
        box = [x1 / W, y1 / H, x2 / W, y2 / H]        # -> [0,1] xyxy
        target = [(x1 + x2) / 2 / W, (y1 + y2) / 2 / H]   # box center in [0,1]
        split = _split_of(cid)
        for phrase in r["answer"]:                    # each referring expression
            examples.append({"img_row": row, "text": phrase,
                             "target_xy": target, "box_xyxy": box, "split": split})
    return images, examples
