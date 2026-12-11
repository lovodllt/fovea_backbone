"""Official development scoring and point-level candidate diagnostics for CMAP V3."""

from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.ops import batched_nms

from v3.data import invert_boxes

from .coco20k import write_json
from .coco_bbox import (
    CategoryMap, MAX_DETECTIONS, NMS_IOU, NUM_CLASSES, SCORE_THRESHOLD, TOPK_PER_LEVEL,
    export_detections, score_bbox,
)
from .diagnostic_geometry import IOU_THRESHOLDS, iou_matrix, max_match
from .static_data import make_static_batch
from .train_coco20k_pilot import collate_native, dev_ground_truth, raw_finite


AP_FIELDS = ("AP", "AP50", "AP75", "APs", "APm", "APl")
STAGES = ("raw", "score", "topk", "nms", "nms_max_dets")
MODES = ("class_agnostic", "same_class")


def _threshold_links(gt, boxes):
    links = {iou: [[] for _ in gt] for iou in IOU_THRESHOLDS}
    if len(gt):
        for start in range(0, len(boxes), 2048):
            overlap = iou_matrix(gt, boxes[start:start + 2048])
            for iou, rows in links.items():
                for row, block in zip(rows, overlap >= iou, strict=True):
                    row.append(np.flatnonzero(block) + start)
    return {
        iou: [np.concatenate(parts) if parts else np.empty(0, dtype=np.int64) for parts in rows]
        for iou, rows in links.items()
    }


def _matches(links, allowed, label_matches, point_count):
    class_agnostic = [points[allowed[points]] for points in links]
    same_class = [points[label_matches(points, i)] for i, points in enumerate(class_agnostic)]
    return {
        mode: int((max_match(graph, point_count) >= 0).sum())
        for mode, graph in zip(MODES, (class_agnostic, same_class), strict=True)
    }


def _image_funnel(head, raw, target, geometry, official):
    """Replay exact production filtering, then match each lattice point at most once."""
    grids, levels, top_ids = [], [], []
    cursor = 0
    for stride, level in zip(head.strides, raw, strict=True):
        points = head._points(level, stride)
        rect = points.new_tensor(geometry.valid_rect)
        cls = level["cls"][0].flatten(1).T.float()
        quality = level["centerness"][0].flatten().float().sigmoid()
        if cls.shape[1] != NUM_CLASSES:
            raise ValueError("Expected all COCO class channels in candidate diagnostic")
        valid = head._inside(points, rect)
        score = (cls.sigmoid() * quality[:, None]).sqrt().masked_fill(~valid[:, None], 0)
        indices = score.flatten().topk(min(TOPK_PER_LEVEL, score.numel())).indices
        top_ids.append(indices + cursor * NUM_CLASSES)
        decoded = head._decode(points, level["box"][0].flatten(1).T)
        clipped = torch.minimum(torch.maximum(decoded, rect[:2].repeat(2)), rect[2:].repeat(2))
        grids.append(clipped)
        levels.append((score, valid, cls.argmax(1)))
        cursor += len(points)

    canvas = torch.cat(grids)
    native = invert_boxes(canvas, geometry)
    score, valid, argmax = (torch.cat(parts) for parts in zip(*levels, strict=True))
    canvas_valid = valid & (canvas[:, 2:] > canvas[:, :2]).all(1)
    valid = canvas_valid & native.isfinite().all(1) & (native[:, 2:] > native[:, :2]).all(1)
    flat_score = score.flatten()
    top = torch.cat(top_ids)
    top = top[(flat_score[top] > SCORE_THRESHOLD) & canvas_valid[top // NUM_CLASSES]]
    nms_kept = batched_nms(canvas[top // NUM_CLASSES], flat_score[top], top % NUM_CLASSES, NMS_IOU)
    nms = top[nms_kept]
    final = nms[:MAX_DETECTIONS]
    if not all(torch.equal(official[name], tensor.cpu()) for name, tensor in (
            ("boxes", native[final // NUM_CLASSES]), ("scores", flat_score[final]),
            ("labels", final % NUM_CLASSES))):
        raise ValueError(f"Candidate audit disagrees with the official decoder for image {target['image_id']}")

    valid_np = valid.cpu().numpy()
    gt = target["boxes_original"].cpu().numpy().astype(np.float64)
    labels = target["labels"].cpu().numpy()
    categories, class_positions = np.unique(labels, return_inverse=True)
    argmax_np = argmax.cpu().numpy()
    boxes = native.cpu().numpy().astype(np.float64)
    links = _threshold_links(gt, boxes)
    n_points = len(boxes)

    eligible_score = (score > SCORE_THRESHOLD) & valid[:, None]
    by_stage = {}

    def record(name, eligible, mask, class_slot_count):
        by_stage[name] = {
            "point_count": int(eligible.sum()),
            "point_class_slot_count": class_slot_count,
            "iou": {
                str(iou): {
                    mode: {"numerator": value, "denominator": len(gt)}
                    for mode, value in _matches(edges, eligible, mask, n_points).items()
                }
                for iou, edges in links.items()
            },
        }

    record("raw", valid_np, lambda points, i: np.ones(len(points), dtype=bool), int(valid_np.sum()) * NUM_CLASSES)
    record("raw_argmax", valid_np, lambda points, i: argmax_np[points] == labels[i], int(valid_np.sum()))
    score_any = eligible_score.any(1).cpu().numpy()
    score_classes = eligible_score[:, categories.tolist()].cpu().numpy()
    record("score", score_any, lambda points, i: score_classes[points, class_positions[i]], int(eligible_score.sum()))

    label_index = np.full(NUM_CLASSES, -1, dtype=np.int64)
    label_index[categories] = np.arange(len(categories))
    for name, slots in (("topk", top), ("nms", nms), ("nms_max_dets", final)):
        point_index, category = np.divmod(slots.cpu().numpy(), NUM_CLASSES)
        eligible = np.zeros(n_points, dtype=bool)
        eligible[point_index] = valid_np[point_index]
        survived = np.zeros((n_points, len(categories)), dtype=bool)
        encoded = label_index[category]
        present = encoded >= 0
        survived[point_index[present], encoded[present]] = True
        record(name, eligible, lambda points, i: survived[points, class_positions[i]], len(slots))
    return {"image_id": int(target["image_id"]), "gt_count": len(gt), "stages": by_stage}


def _funnel_report(rows, diagnostic_ids):
    images = [rows[image_id] for image_id in diagnostic_ids]
    gt_count = sum(image["gt_count"] for image in images)
    aggregate = {}
    for stage in ("raw", "raw_argmax", *STAGES[1:]):
        parts = [image["stages"][stage] for image in images]
        aggregate[stage] = {
            "point_count": sum(part["point_count"] for part in parts),
            "point_class_slot_count": sum(part["point_class_slot_count"] for part in parts),
            "iou": {
                str(iou): {
                    mode: {
                        "numerator": sum(part["iou"][str(iou)][mode]["numerator"] for part in parts),
                        "denominator": gt_count,
                    }
                    for mode in MODES
                }
                for iou in IOU_THRESHOLDS
            },
        }
    return {
        "image_ids": list(diagnostic_ids),
        "gt_count": gt_count,
        "stages": list(STAGES),
        "thresholds": {"iou": list(IOU_THRESHOLDS), "score_strictly_greater_than": SCORE_THRESHOLD,
                       "topk_per_level": TOPK_PER_LEVEL, "nms_iou": NMS_IOU, "global_final_cap": MAX_DETECTIONS,
                       "coco_eval_max_dets": [1, 10, MAX_DETECTIONS]},
        "score_rule": "sqrt(sigmoid(class_logit) * sigmoid(iou_quality_logit))",
        "matching": "Maximum-cardinality bipartite matching per image and threshold, one legal non-crowd GT and one "
                    "lattice point per match. Native clipped positive-area boxes at every stage; a point is class "
                    "consistent if that class has a surviving detector slot. Raw admits all classes; raw_argmax "
                    "additionally shows the classifier's top class before score or slot filtering.",
        "nms_scope": "Production class-aware NMS in both matching modes. Exact final decode parity checked on all diagnostic images.",
        "aggregate": aggregate,
        "per_image": images,
    }


def _check_deadline(deadline):
    if deadline is not None and monotonic() >= deadline:
        raise TimeoutError("Dev2k evaluation reached the run deadline")


@torch.inference_mode()
def evaluate_dev(model, dataset, *, dev_annotation, step, use_mass, device, workers, batch_size,
                 output, diagnostic_ids=(), deadline=None):
    """Evaluate the current model over all frozen dev2k images and preserve the native metrics."""
    if step not in (500, 1000) or batch_size < 1 or workers < 0:
        raise ValueError("Expected Step 500/1000 and a valid evaluation loader")
    device = torch.device(device)
    ids = [int(row["image_id"]) for row in dataset.rows]
    gt = dev_ground_truth(dev_annotation, ids)
    categories = CategoryMap.from_categories(gt.dataset["categories"])
    diagnostic_ids = tuple(map(int, diagnostic_ids))
    diagnostic_set = set(diagnostic_ids)
    if step == 1000 and (len(diagnostic_ids) != 32 or len(diagnostic_set) != 32 or not diagnostic_set <= set(ids)):
        raise ValueError("Step 1000 requires the exact 32 distinct frozen diagnostic IDs from dev2k")
    if step == 500 and diagnostic_ids:
        raise ValueError("The frozen 32-image candidate funnel belongs to Step 1000")

    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
        collate_fn=collate_native, pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(215),
        **({"prefetch_factor": 1, "multiprocessing_context": "spawn"} if workers else {}),
    )
    predictions, seen, funnel = [], [], {}
    was_training = model.training
    model.eval()
    try:
        for source in loader:
            _check_deadline(deadline)
            images, valid_rects, targets, geometries = make_static_batch(source, (640, 640), device)
            batch_ids = [int(target["image_id"]) for target in targets]
            with torch.autocast(device.type, dtype=torch.bfloat16):
                raw = model(images, valid_rects, use_mass=use_mass)
            if not bool(raw_finite(raw)):
                raise FloatingPointError(f"Nonfinite raw output on dev2k images {batch_ids}")
            official = model.head.predict(raw, geometries)
            predictions.extend(export_detections(official, batch_ids, categories))
            seen.extend(batch_ids)
            for i, image_id in enumerate(batch_ids):
                if image_id in diagnostic_set:
                    sliced = [{key: value[i:i + 1] for key, value in level.items()} for level in raw]
                    funnel[image_id] = _image_funnel(model.head, sliced, targets[i], geometries[i], official[i])
    finally:
        model.train(was_training)

    _check_deadline(deadline)
    if seen != ids or set(funnel) != diagnostic_set:
        raise ValueError("Development order or frozen diagnostic coverage changed")
    output = Path(output)
    predictions_path = output / "predictions" / f"step_{step:04d}.json"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(predictions_path, predictions, compact=True)
    report = score_bbox(gt, predictions)
    if report["maxDets"] != [1, 10, MAX_DETECTIONS]:
        raise ValueError("COCOeval maxDets differs from the frozen protocol")
    report.update(
        scope="COCO dev2k from train2017, all fixed development images and official category IDs",
        step=step, arm="ON" if use_mass else "OFF", weight_source="current_raw_model",
        units="COCOeval original 0–1; -1 is undefined", display_units="AP points (100 × original)",
        AP_points={key: report[key] * 100 if report[key] >= 0 else None for key in AP_FIELDS},
        active_category_count=sum(value is not None for value in report["AP_per_official_category"].values()),
        prediction_count=len(predictions), inference_batch_size=batch_size, inference_precision="BF16 autocast",
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
    )
    metrics_path = output / "metrics" / f"step_{step:04d}.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(metrics_path, report)
    if step == 1000:
        path = output / "diagnostics" / "candidate_funnel_step_1000.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, _funnel_report(funnel, diagnostic_ids))
    return report
