"""Input and original VisDrone DET annotations for the Stage 1 asset packs."""

from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

SALT = "fovea-s1-v1/"
SPLIT_COUNTS = {"train": 512, "val": 548}
SPLIT_MANIFEST_SHA256 = {
    "train": "409de727688ccc8f755d9487f4b65a8fe49601c30811d41250153d1f41179067",
    "val": "428dbde49475b7e5408c64ae1a395a78288a339e07eb066f76ef43661b7dd92e",
}
CATEGORY_IDS = tuple(range(1, 11))
INPUT_HW = (1080, 1920)


@dataclass(frozen=True)
class Annotation:
    xyxy: tuple[int, int, int, int]
    category_id: int
    score: int
    truncation: int
    occlusion: int
    ignore: bool


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def parse_annotations(payload, width, height):
    """Return positive clipped half-open source-pixel boxes, retaining ignored areas."""
    rows = []
    for position, line in enumerate(payload.decode("ascii").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.strip().rstrip(",").split(",")
        if len(parts) != 8:
            raise ValueError(f"Expected eight VisDrone fields at row {position}")
        x, y, w, h, score, category, truncation, occlusion = map(int, parts)
        if category not in range(12) or score < 0:
            raise ValueError(f"Invalid VisDrone score or class at row {position}")
        if w <= 0 or h <= 0:
            continue
        xyxy = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
        if xyxy[0] >= xyxy[2] or xyxy[1] >= xyxy[3]:
            continue
        rows.append(
            Annotation(
                xyxy,
                category,
                score,
                truncation,
                occlusion,
                score == 0 or category not in CATEGORY_IDS,
            )
        )
    return rows


def read_manifest(root, split):
    if split not in SPLIT_COUNTS:
        raise ValueError("Expected train or val")
    split_root = Path(root) / split
    payload = (split_root / "manifest.json").read_bytes()
    if sha256(payload) != SPLIT_MANIFEST_SHA256[split]:
        raise ValueError(f"Unexpected {split} manifest SHA-256")
    manifest = json.loads(payload)
    rows = manifest["images"]
    ids = [row["id"] for row in rows]
    count = SPLIT_COUNTS[split]
    if (
        manifest["split"] != split
        or len(ids) != count
        or len(set(ids)) != count
        or manifest["images_count"] != count
    ):
        raise ValueError(f"Unexpected membership in {split}")
    if split == "train":
        ranks = [sha256((SALT + name).encode("ascii")) for name in ids]
        if ranks != sorted(ranks) or ranks != [row["selection_sha256"] for row in rows]:
            raise ValueError(
                "Train membership order differs from its declared hash order"
            )
    elif ids != sorted(ids):
        raise ValueError("Validation members must be in lexical order")
    return split_root, manifest


def member_paths(split_root, row):
    """Resolve the two members of a row under the fixed pack layout."""
    stem = row["id"]
    image_path = f"images/{stem}.jpg"
    gt_path = f"annotations/{stem}.txt"
    if (
        not stem
        or Path(stem).name != stem
        or row["image"] != image_path
        or row["annotation"] != gt_path
    ):
        raise ValueError("Unexpected member path in image manifest")
    return split_root / image_path, split_root / gt_path


def verify_members(row, encoded, target):
    if (
        sha256(encoded) != row["image_sha256"]
        or sha256(target) != row["annotation_sha256"]
    ):
        raise ValueError(f"Packed member hash mismatch for {row['id']}")


def read_example(split_root, row, *, verify=True):
    """Read one native contiguous uint8 RGB image and its original annotations."""
    image_path, gt_path = member_paths(split_root, row)
    encoded, target = image_path.read_bytes(), gt_path.read_bytes()
    if verify:
        verify_members(row, encoded, target)
    hw = (int(row["height"]), int(row["width"]))
    with Image.open(io.BytesIO(encoded)) as image:
        rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    if rgb.shape != (*hw, 3):
        raise ValueError(f"Original image size mismatch for {row['id']}")
    return rgb, parse_annotations(target, hw[1], hw[0])


def scale_boxes(boxes, original_hw, flip):
    height, width = original_hw
    result = boxes.clone()
    if flip:
        result[:, 0] = width - boxes[:, 2]
        result[:, 2] = width - boxes[:, 0]
    out_h, out_w = INPUT_HW
    result[:, 0::2].mul_(out_w / width).clamp_(0, out_w)
    result[:, 1::2].mul_(out_h / height).clamp_(0, out_h)
    return result


class DetectionData(torch.utils.data.Dataset):
    """Read the verified pack in caller-supplied order and expose FCOS targets."""

    def __init__(self, root, split, training=False, *, verify_each_read=False):
        self.split_root, self.manifest = read_manifest(root, split)
        self.rows = self.manifest["images"]
        self.training = training
        self.verify_each_read = verify_each_read
        for row in self.rows:
            image_path, target_path = member_paths(self.split_root, row)
            verify_members(row, image_path.read_bytes(), target_path.read_bytes())

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row_index, flip = index if isinstance(index, tuple) else (index, False)
        if not isinstance(flip, (bool, np.bool_)):
            raise TypeError("The explicit flip flag must be boolean")
        if flip and not self.training:
            raise ValueError("Horizontal flipping is only enabled for training")
        row = self.rows[row_index]
        rgb, annotations = read_example(
            self.split_root, row, verify=self.verify_each_read
        )
        original_hw = rgb.shape[:2]
        foreground = [box for box in annotations if not box.ignore]
        boxes_original = torch.tensor(
            [box.xyxy for box in foreground], dtype=torch.float32
        ).reshape(-1, 4)
        ignore_boxes = torch.tensor(
            [box.xyxy for box in annotations if box.ignore], dtype=torch.float32
        ).reshape(-1, 4)
        sizes = boxes_original[:, 2:] - boxes_original[:, :2]
        target = {
            "boxes": scale_boxes(boxes_original, original_hw, flip),
            "labels": torch.tensor(
                [box.category_id for box in foreground], dtype=torch.int64
            ),
            "ignore_boxes": scale_boxes(ignore_boxes, original_hw, flip),
            "small": sizes.prod(dim=1) < 32**2,
            "original_hw": original_hw,
            "id": row["id"],
            "boxes_original": boxes_original,
        }
        if flip:
            rgb = np.ascontiguousarray(rgb[:, ::-1])
        return rgb, target


def preprocess(rgb, device):
    """Match the Stage 0 GPU resize and normalization through the FP32 output."""
    pixels = torch.as_tensor(rgb)
    if pixels.dtype != torch.uint8 or pixels.ndim != 3 or pixels.shape[-1] != 3:
        raise ValueError("Expected uint8 HWC RGB")
    x = pixels.to(device).permute(2, 0, 1).unsqueeze(0).float().div_(255)
    x = F.interpolate(x, INPUT_HW, mode="bilinear", align_corners=False, antialias=True)
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return ((x - mean) / std).contiguous()
