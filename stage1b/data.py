"""Stage 1B official VisDrone train/val ZIP reader.

Root layout: train.zip, val.zip, train_manifest.json, and val_manifest.json.
Import from the fovea_backbone project root with `from stage1b.data import ...`.
"""

import hashlib
import json
import os
from pathlib import Path
from zipfile import Path as ZipPath
from zipfile import ZipFile

from stage1.data import DetectionData as Stage1DetectionData
from stage1.data import INPUT_HW, SALT, preprocess

from project_config import DET_TRAIN_IMAGES, DET_VAL_IMAGES

SPLIT_COUNTS = {"train": DET_TRAIN_IMAGES, "val": DET_VAL_IMAGES}
ASSETS_PATH = Path(__file__).with_name("assets.json")


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(root, split):
    if split not in SPLIT_COUNTS:
        raise ValueError("Expected official train or val")
    lock = json.loads(ASSETS_PATH.read_text())["splits"][split]
    path = Path(root) / f"{split}_manifest.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != lock["manifest_sha256"]:
        raise ValueError(f"Stage 1B {split} manifest SHA-256 mismatch")
    manifest = json.loads(raw)
    ids = [r["id"] for r in manifest["images"]]
    if (
        manifest["split"] != split
        or manifest["images_count"] != SPLIT_COUNTS[split]
        or len(ids) != SPLIT_COUNTS[split]
        or len(set(ids)) != SPLIT_COUNTS[split]
    ):
        raise ValueError(f"Unexpected {split} manifest membership")
    if split == "train":
        rank = [
            hashlib.sha256((SALT + name).encode("ascii")).hexdigest() for name in ids
        ]
        if rank != sorted(rank) or rank != [
            r["selection_sha256"] for r in manifest["images"]
        ]:
            raise ValueError("Unexpected Stage 1B train order")
    elif ids != sorted(ids):
        raise ValueError("Unexpected Stage 1B val order")
    return manifest


class DetectionData(Stage1DetectionData):
    """Read official archives using the Stage 1 parser, geometry, and flip contract."""

    def __init__(self, root, split, training=False, *, verify_each_read=False):
        self.manifest = read_manifest(root, split)
        self.rows = self.manifest["images"]
        self.training = training
        self.verify_each_read = verify_each_read
        self.archive_path = (Path(root) / f"{split}.zip").resolve()
        self.archive_prefix = f"VisDrone2019-DET-{split}/"
        lock = json.loads(ASSETS_PATH.read_text())["splits"][split]
        if (
            self.archive_path.stat().st_size != lock["archive_bytes"]
            or file_sha256(self.archive_path) != lock["archive_sha256"]
        ):
            raise ValueError(f"Stage 1B {split} archive SHA-256 or size mismatch")
        self._archive = None
        self._pid = None

    @property
    def split_root(self):
        pid = os.getpid()
        if self._pid != pid:
            self.close()
            self._archive = ZipFile(self.archive_path)
            self._pid = pid
        return ZipPath(self._archive, self.archive_prefix)

    def raw_annotation(self, index):
        """Expose the original official TXT bytes to offline evaluators."""
        return (self.split_root / self.rows[index]["annotation"]).read_bytes()

    def close(self):
        if self._archive is not None:
            self._archive.close()
        self._archive = None
        self._pid = None

    def __getstate__(self):
        # A spawned worker opens its own file descriptor on first use.
        return {**vars(self), "_archive": None, "_pid": None}
