"""Freeze CMAP diagnostic image IDs, original pixels, and COCO-size metadata."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from project_config import CMAP_COCO_HW, CMAP_COCO_ROOT
from stage1b.data import file_sha256


ANCHORS = (306161, 88286, 410797, 453519)
SIZES = ("small", "medium", "large")
SALTS = {name: f"cmap-v2-frozen-diagnostic-v1/{name}" for name in
         ("train20k", "dev2k", "deep_train20k", "deep_dev2k")}


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def ranked(ids, name):
    return sorted(ids, key=lambda i: (hashlib.sha256(f"{SALTS[name]}:{i}".encode()).hexdigest(), i))


def coco_size(area):
    return "small" if area < 32**2 else "medium" if area < 96**2 else "large"


def choose_deep(items, split):
    by_id = {row["image_id"]: row for row in items}
    candidates = ranked(by_id, f"deep_{split}")
    chosen = list(ANCHORS) if split == "train20k" else []
    for index in range(16 - len(chosen)):
        wanted = SIZES[index % 3]
        remaining = [i for i in candidates if i not in chosen]
        preferred = [i for i in remaining if wanted in by_id[i]["sizes"]]
        chosen.append((preferred or remaining)[0])
    if not all(any(size in by_id[i]["sizes"] for i in chosen) for size in SIZES):
        raise ValueError(f"Deep subset for {split} misses a COCO size stratum")
    return chosen


def freeze(args):
    pilot = json.loads(args.pilot_config.read_text())
    run_manifest = json.loads(args.pilot_manifest.read_text())
    data = json.loads(args.dataset_manifest.read_text())
    exposure_sha = file_sha256(args.exposure_order)
    data_sha = file_sha256(args.dataset_manifest)
    for arm, record in pilot.items():
        if (record["exposure_order_sha256"] != exposure_sha or record["dataset_manifest_sha256"] != data_sha
                or tuple(record["replay_image_ids"]) != ANCHORS):
            raise ValueError(f"Training exposure or dataset identity differs for {arm}")
    exposed = [int(x) for x in args.exposure_order.read_text().splitlines()][:4000]
    dev = data["splits"]["dev2k"]
    dev_path = args.dataset_manifest.parent / dev["ids_file"]
    if file_sha256(dev_path) != dev["ids_sha256"]:
        raise ValueError("Dev list differs from the frozen source")
    development = list(map(int, dev_path.read_text().splitlines()))
    if len(set(exposed)) != 4000 or len(set(development)) != 2000 or set(exposed) & set(development):
        raise ValueError("Training or development inventory is invalid")
    if not set(ANCHORS) <= set(exposed):
        raise ValueError("The four replay anchors must already be exposed at Step 250")
    ids = {"train20k": [*ANCHORS, *ranked(set(exposed) - set(ANCHORS), "train20k")[:60]],
           "dev2k": ranked(development, "dev2k")[:64]}

    ann_path = args.coco_root / "annotations/instances_train2017.json"
    annotation_sha = file_sha256(ann_path)
    if annotation_sha != data["source"]["train2017"]["sha256"]:
        raise ValueError("Official area metadata differs from the frozen annotation source")
    areas = {}
    wanted = set(ids["train20k"]) | set(ids["dev2k"])
    for ann in json.loads(ann_path.read_bytes())["annotations"]:
        if ann["image_id"] in wanted:
            areas[ann["id"]] = (ann["image_id"], ann["category_id"], int(ann["iscrowd"]), ann["area"])
    labels = [entry["category_id"] for entry in data["category_map"]]
    groups = {}
    for split, selection in ids.items():
        item = data["splits"][split]
        frozen_rows = args.dataset_manifest.parent / item["rows_file"]
        if file_sha256(frozen_rows) != item["rows_sha256"]:
            raise ValueError(f"Frozen annotation projection differs for {split}")
        source = {entry["image_id"]: (i, entry) for i, entry in enumerate(json.loads(frozen_rows.read_bytes()))
                  if entry["image_id"] in selection}
        rows = []
        for image_id in selection:
            index, entry = source[image_id]
            gt, crowd = [], []
            for record in entry["objects"]:
                annotation_id, label, iscrowd, *box = record
                original_image, category_id, official_crowd, area = areas[annotation_id]
                if (original_image, category_id, official_crowd) != (image_id, labels[label], iscrowd):
                    raise ValueError(f"Official annotation or category mismatch at {annotation_id}")
                if iscrowd:
                    crowd.append(box[:4])
                else:
                    gt.append(dict(annotation_id=annotation_id, label=label, category_id=category_id,
                                   xyxy=box[:4], area=area, size=coco_size(area)))
            image = args.coco_root / "train2017" / entry["file_name"]
            rows.append(dict(image_id=image_id, dataset_index=index, native_hw=[entry["height"], entry["width"]],
                             raw_jpeg_sha256=file_sha256(image), target_metadata_sha256=json_sha(entry),
                             gt=gt, ignore_boxes=crowd, sizes=[x["size"] for x in gt]))
        deep = choose_deep(rows, split)
        groups[split] = dict(rows=rows, deep_ids=deep, gradient_ids=deep[:4],
                             example_ids=list(ANCHORS) if split == "train20k" else deep[:4],
                             summary=dict(images=len(rows), valid_gt=sum(len(row["gt"]) for row in rows),
                                          size_counts=dict(Counter(x for row in rows for x in row["sizes"])),
                                          images_without_valid_gt=sum(not row["gt"] for row in rows)))
    result = dict(schema="cmap_v2_frozen_diagnostic_v1", shape=CMAP_COCO_HW, augment=False, salts=SALTS,
                  size_rule="Original COCO area: small <1024; medium [1024,9216); large >=9216",
                  source_revision=run_manifest["source_revision"], dataset_manifest_sha256=data_sha,
                  train_exposure_order_sha256=exposure_sha, official_annotation_sha256=annotation_sha,
                  original_pilot_manifest_sha256=file_sha256(args.pilot_manifest),
                  locked_checkpoints=run_manifest["checkpoints"], pilot=pilot, groups=groups)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print({k: v["summary"] for k, v in groups.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot-config", "pilot-manifest", "dataset-manifest", "exposure-order", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--coco-root", type=Path, default=CMAP_COCO_ROOT)
    freeze(parser.parse_args())
