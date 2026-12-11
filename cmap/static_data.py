"""Fixed native VisDrone images for CMAP static train and development."""
import hashlib
import json
from pathlib import Path

import torch

from project_config import LOCAL_DATASETS, SEED
from stage1.data import read_example
from stage1b.data import DetectionData, file_sha256
from v3.data import Augmentation, eval_geometry, geometry_from_parameters, prepare_rgb, transform_target


class StaticData(DetectionData):
    """Frozen train family quarantine and all original development images."""

    def __init__(self, manifest, split, root=LOCAL_DATASETS / "visdrone_det2019"):
        canonical = {"train": "train", "dev": "val", "val": "val"}
        if split not in canonical:
            raise ValueError("Expected train or development")
        split = canonical[split]
        contract = json.loads(Path(manifest).read_text())
        if contract["schema"] != "cmap_static_visdrone_inventory_v1":
            raise ValueError("Unexpected CMAP data inventory")
        super().__init__(root, split, training=(split == "train"))
        approved = contract["data"]["train" if split == "train" else "development"]
        if (approved["zip_sha256"] != self.manifest["source_zip_sha256"]
                or approved["manifest_sha256"] != file_sha256(Path(root)/f"{split}_manifest.json")):
            raise ValueError("Official split differs from CMAP admission")
        by_id = {row["id"]: row for row in self.rows}
        if split == "train":
            ids = approved["proposed_train_ids"]
            quarantine = set(approved["quarantine_families"])
            expected = {name for name in by_id if name.split("_", 1)[0] not in quarantine}
            if len(ids) != 6174 or set(ids) != expected or len(set(ids)) != len(ids):
                raise ValueError("Expected precisely the 6174 approved family-guarded train images")
            self.rows = [by_id[name] for name in ids]
        elif len(self.rows) != 548:
            raise ValueError("Expected all 548 original VisDrone development images")

    def __getitem__(self, index):
        row = self.rows[index]
        rgb, detections = read_example(self.split_root, row, verify=self.verify_each_read)
        positive = [r for r in detections if not r.ignore]
        boxes = torch.tensor([r.xyxy for r in positive], dtype=torch.float32).reshape(-1, 4)
        ignored = torch.tensor([r.xyxy for r in detections if r.ignore], dtype=torch.float32).reshape(-1, 4)
        return rgb, dict(id=row["id"], row_index=index, original_hw=tuple(rgb.shape[:2]),
                         boxes=boxes, boxes_original=boxes.clone(), ignore_boxes=ignored,
                         labels=torch.tensor([r.category_id for r in positive], dtype=torch.long))


def static_geometry(target, visible_hw, *, augment=False, epoch=None, seed=SEED):
    """Geometry depends on dimensions, declared seed, epoch and image ID only."""
    original = target["original_hw"]
    if not augment:
        return eval_geometry(original, visible_hw)
    if epoch is None:
        raise ValueError("Deterministic augmentation requires the explicit epoch")
    h, w = original
    key = f"cmap-static/v1/{seed}/{epoch}/{target['id']}".encode("ascii")
    flip = hashlib.sha256(key).digest()[0] < 128
    return geometry_from_parameters(original, visible_hw, Augmentation((0, 0, w, h), flip=flip))


def make_static_batch(rows, visible_hw, device, epoch=None, augment=False, *, seed=SEED):
    """Return NCHW pixels, valid rectangles, transformed targets and inverse geometry."""
    images, targets, geometries = [], [], []
    for rgb, target in rows:
        geometry = static_geometry(target, visible_hw, augment=augment, epoch=epoch, seed=seed)
        images.append(prepare_rgb(torch.as_tensor(rgb).to(device=device, non_blocking=True), geometry))
        moved = transform_target(target, geometry)
        # With full-frame geometry every legal native object stays supervised,
        # including sub-cell targets, the cropped rectangle is only letterbox.
        if len(moved["labels"]) != len(target["labels"]):
            raise ValueError(f"Full-image mapping lost a legal original target: {target['id']}")
        moved = {name: value.to(device=device, non_blocking=True) if torch.is_tensor(value) else value
                 for name, value in moved.items()}
        targets.append(moved)
        geometries.append(geometry)
    if not images:
        raise ValueError("Empty CMAP batch")
    rect = torch.tensor([g.valid_rect for g in geometries], dtype=torch.float32, device=device)
    return torch.cat(images), rect, targets, geometries
