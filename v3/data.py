"""Locked extracted VisDrone reads and shared train/eval geometry."""

from dataclasses import asdict, dataclass
import hashlib
import random

import numpy as np
import torch
from torch.nn import functional as F

from project_config import SEED
from stage1.data import read_example
from stage1b.fast.data import DetectionData as ExtractedData

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class NativeData(ExtractedData):
    """Yield native decoded RGB and native-pixel annotations."""

    def __init__(self, root, split):
        super().__init__(root, split, training=(split == "train"))

    def __getitem__(self, index):
        row_index, requested_flip = index if isinstance(index, tuple) else (index, None)
        row = self.rows[row_index]
        image, entries = read_example(
            self.split_root, row, verify=self.verify_each_read
        )
        valid = [entry for entry in entries if not entry.ignore]
        boxes = torch.tensor(
            [entry.xyxy for entry in valid], dtype=torch.float32
        ).reshape(-1, 4)
        ignore = torch.tensor(
            [entry.xyxy for entry in entries if entry.ignore], dtype=torch.float32
        ).reshape(-1, 4)
        return image, {
            "id": row["id"],
            "row_index": row_index,
            "requested_flip": requested_flip,
            "original_hw": tuple(image.shape[:2]),
            "boxes": boxes,
            "boxes_original": boxes.clone(),
            "ignore_boxes": ignore,
            "labels": torch.tensor([e.category_id for e in valid], dtype=torch.long),
            "small": (boxes[:, 2:] - boxes[:, :2]).prod(1) < 32**2,
        }


@dataclass(frozen=True)
class Augmentation:
    crop_xyxy: tuple
    zoom: float = 1.0
    flip: bool = False
    brightness: float = 1.0
    contrast: float = 1.0
    saturation: float = 1.0


def augmentation_parameters(target, epoch, *, zoom=(0.8, 1.2), crop=(0.85, 1.0)):
    if epoch is None:
        raise ValueError("Training augmentation needs an explicit epoch")
    h, w = target["original_hw"]
    key = f"v3/{SEED}/{epoch}/{target['row_index']}/{target['id']}".encode()
    rng = random.Random(int.from_bytes(hashlib.sha256(key).digest(), "big"))
    crop_bounds = (0, 0, w, h)
    if rng.random() < 0.5:
        retained = rng.uniform(*crop)
        cw, ch = max(1, round(w * retained)), max(1, round(h * retained))
        x, y = rng.randrange(w - cw + 1), rng.randrange(h - ch + 1)
        crop_bounds = (x, y, x + cw, y + ch)
    zoom_factor = rng.uniform(*zoom)
    flip = rng.random() < 0.5
    if target.get("requested_flip") is not None:
        flip = bool(target["requested_flip"])
    color = (rng.uniform(0.8, 1.2) for _ in range(3))
    return Augmentation(crop_bounds, zoom_factor, flip, *color)


@dataclass(frozen=True)
class Geometry:
    original_hw: tuple
    visible_hw: tuple
    padded_hw: tuple
    resized_hw: tuple
    crop_xyxy: tuple
    scale_xy: tuple
    offset_xy: tuple
    valid_rect: tuple
    flip: bool
    brightness: float
    contrast: float
    saturation: float

    def identity(self):
        return asdict(self)


def geometry_from_parameters(original_hw, visible_hw, parameters):
    h, w = map(int, original_hw)
    vh, vw = map(int, visible_hw)
    x0, y0, x1, y1 = parameters.crop_xyxy
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h and min(vh, vw) > 0):
        raise ValueError("Invalid source crop or visible canvas")
    ch, cw = y1 - y0, x1 - x0
    scale = min(vw / cw, vh / ch) * parameters.zoom
    rh, rw = max(1, round(ch * scale)), max(1, round(cw * scale))
    ox, oy = (vw - rw) // 2, (vh - rh) // 2
    valid = (max(0, ox), max(0, oy), min(vw, ox + rw), min(vh, oy + rh))
    return Geometry(
        (h, w),
        (vh, vw),
        (vh + (-vh) % 32, vw + (-vw) % 32),
        (rh, rw),
        parameters.crop_xyxy,
        (rw / cw, rh / ch),
        (ox, oy),
        valid,
        parameters.flip,
        parameters.brightness,
        parameters.contrast,
        parameters.saturation,
    )


def eval_geometry(original_hw, visible_hw):
    h, w = original_hw
    return geometry_from_parameters(original_hw, visible_hw, Augmentation((0, 0, w, h)))


def prepare_rgb(device_uint8_hwc, geometry):
    """Apply the fixed geometry to an already resident RGB tensor (capture-safe)."""
    rgb = device_uint8_hwc
    if rgb.dtype != torch.uint8 or rgb.shape != (*geometry.original_hw, 3):
        raise ValueError("Expected original uint8 [H,W,3] matching geometry")
    x0, y0, x1, y1 = geometry.crop_xyxy
    x = rgb[y0:y1, x0:x1].permute(2, 0, 1)[None].float().div_(255)
    if geometry.flip:
        x = x.flip(-1)
    x = F.interpolate(
        x, geometry.resized_hw, mode="bilinear", align_corners=False, antialias=True
    )
    if (
        geometry.brightness != 1.0
        or geometry.contrast != 1.0
        or geometry.saturation != 1.0
    ):
        x = (x * geometry.brightness).clamp(0, 1)
        gray = x[:, 0:1] * 0.299 + x[:, 1:2] * 0.587 + x[:, 2:3] * 0.114
        x = (gray.mean() + geometry.contrast * (x - gray.mean())).clamp(0, 1)
        gray = x[:, 0:1] * 0.299 + x[:, 1:2] * 0.587 + x[:, 2:3] * 0.114
        x = (gray + geometry.saturation * (x - gray)).clamp(0, 1)
    # Scalar normalization needs no freshly materialized CPU/device constants inside capture.
    x = torch.cat(
        [
            (x[:, i : i + 1] - mean) / std
            for i, (mean, std) in enumerate(zip(MEAN, STD, strict=True))
        ],
        dim=1,
    )
    l, t, r, b = geometry.valid_rect
    ox, oy = geometry.offset_xy
    ph, pw = geometry.padded_hw
    return F.pad(
        x[..., t - oy : b - oy, l - ox : r - ox], (l, pw - r, t, ph - b)
    ).contiguous()


def transform_points(points, geometry):
    x0, y0, x1, _ = geometry.crop_xyxy
    sx, sy = geometry.scale_xy
    ox, oy = geometry.offset_xy
    x = x1 - points[..., 0] if geometry.flip else points[..., 0] - x0
    return torch.stack((x * sx + ox, (points[..., 1] - y0) * sy + oy), dim=-1)


def transform_boxes(boxes, geometry):
    lo, hi = transform_points(boxes[:, :2], geometry), transform_points(
        boxes[:, 2:], geometry
    )
    return torch.cat((torch.minimum(lo, hi), torch.maximum(lo, hi)), dim=-1)


def invert_boxes(boxes, geometry):
    x0, y0, x1, _ = geometry.crop_xyxy
    sx, sy = geometry.scale_xy
    ox, oy = geometry.offset_xy
    x = (boxes[:, 0::2] - ox) / sx
    y = (boxes[:, 1::2] - oy) / sy
    x = (x1 - x).flip(-1) if geometry.flip else x + x0
    h, w = geometry.original_hw
    return torch.stack(
        (
            x[:, 0].clamp(0, w),
            (y[:, 0] + y0).clamp(0, h),
            x[:, 1].clamp(0, w),
            (y[:, 1] + y0).clamp(0, h),
        ),
        dim=-1,
    )


def clip_boxes(boxes, rect):
    l, t, r, b = rect
    return torch.stack(
        (
            boxes[:, 0].clamp(l, r),
            boxes[:, 1].clamp(t, b),
            boxes[:, 2].clamp(l, r),
            boxes[:, 3].clamp(t, b),
        ),
        dim=-1,
    )


def transform_target(target, geometry):
    original = target["boxes"]
    centers = transform_points((original[:, :2] + original[:, 2:]) * 0.5, geometry)
    boxes = clip_boxes(transform_boxes(original, geometry), geometry.valid_rect)
    good = (boxes[:, 2:] > boxes[:, :2]).all(-1)
    l, t, r, b = geometry.valid_rect
    visible_center = (
        (centers[:, 0] >= l)
        & (centers[:, 0] < r)
        & (centers[:, 1] >= t)
        & (centers[:, 1] < b)
    )
    valid = good & visible_center
    ignored = clip_boxes(
        transform_boxes(target["ignore_boxes"], geometry), geometry.valid_rect
    )
    ignored = ignored[(ignored[:, 2:] > ignored[:, :2]).all(-1)]
    ignored = torch.cat((ignored, boxes[good & ~visible_center]))
    native_visible = invert_boxes(boxes[valid], geometry)
    original_area = (original[valid, 2:] - original[valid, :2]).prod(-1)
    # Avoid an inverse-scale roundoff at the 1024 px boundary for unclipped boxes.
    untouched = (boxes[valid] == transform_boxes(original[valid], geometry)).all(-1)
    visible_area = (native_visible[:, 2:] - native_visible[:, :2]).prod(-1)
    return {
        **target,
        "boxes": boxes[valid],
        "boxes_original": original[valid],
        "labels": target["labels"][valid],
        "centers": centers[valid],
        "small": torch.where(untouched, original_area, visible_area) < 32**2,
        "ignore_boxes": ignored,
    }


def make_batch(rows, visible_hw, device, epoch=None, augment=False, *, augmentation=None):
    images, targets, geometries = [], [], []
    augmentation = augmentation or {}
    for rgb, target in rows:
        shape = target["original_hw"]
        geometry = (
            geometry_from_parameters(
                shape, visible_hw, augmentation_parameters(target, epoch, **augmentation)
            )
            if augment
            else eval_geometry(shape, visible_hw)
        )
        pixels = torch.as_tensor(rgb).to(device, non_blocking=True)
        images.append(prepare_rgb(pixels, geometry))
        targets.append(transform_target(target, geometry))
        geometries.append(geometry)
    if not images:
        raise ValueError("Empty batch")
    valid = torch.tensor([g.valid_rect for g in geometries], dtype=torch.float32).to(
        device
    )
    return torch.cat(images), valid, targets, geometries
