"""Read-only CMAP COCO20k checkpoint diagnostics on one fixed set of views."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

from PIL import Image, ImageDraw
import torch

from project_config import CMAP_COCO_CLASSES, CMAP_COCO_HW, SEED
from stage1b.data import file_sha256
from .calibrate_coco20k import digest
from .coco20k import CocoRows
from .diagnostic_geometry import GeometryRunner, export_rows
from .diagnostic_gradients import gradient_sources
from .diagnostic_samples import json_sha
from .diagnostic_state import StateByRound, diagnostic_strata, zero_g_update
from .joint_model import JointModel
from .probe_joint import atomic_json, model_hash, system_evidence
from .runtime_switch import configure_runtime
from .static_data import make_static_batch


SIZES = {"small": "s", "medium": "m", "large": "l"}
STEPS = (1000, 250, 500, 0)
SCORE_FIELDS = ("point_id", "stride", "gt_class_sigmoid", "argmax_class", "argmax_sigmoid",
                "quality_sigmoid", "joint_score", "gt_class_level_rank", "gt_class_global_rank",
                "first_eliminated_at", "fallback", "errors")


def fingerprint_sources(expected_path):
    root = Path(__file__).resolve().parents[1]
    expected = json.loads(expected_path.read_text())
    actual = {path: file_sha256(root / path) for path in expected}
    if expected != actual:
        raise ValueError(f"Source differs for {[name for name in expected if expected[name] != actual[name]]}")
    return actual


def prepare(model, data, sources, args, device):
    if file_sha256(args.dataset_manifest) != data["dataset_manifest_sha256"]:
        raise ValueError("Dataset SHA differs from the frozen selection")
    results = {}
    for split, group in data["groups"].items():
        dataset = CocoRows(args.data, args.dataset_manifest, split)
        batch = {}
        for entry in group["rows"]:
            index, image_id = entry["dataset_index"], entry["image_id"]
            row = dataset.rows[index]
            if row["image_id"] != image_id or json_sha(row) != entry["target_metadata_sha256"]:
                raise ValueError(f"BBox or ignore metadata changed at {image_id}")
            if file_sha256(dataset.store.folder / row["file_name"]) != entry["raw_jpeg_sha256"]:
                raise ValueError(f"Original JPEG changed at {image_id}")
            decoded = dataset[index]
            tensor, rect, targets, geometry = make_static_batch([decoded], CMAP_COCO_HW, device, augment=False)
            truth = targets[0]
            if truth["labels"].tolist() != [gt["label"] for gt in entry["gt"]]:
                raise ValueError(f"Target order changed at {image_id}")
            masks = diagnostic_strata(model.head, tensor, rect, targets)
            entry["letterbox"] = asdict(geometry[0])
            entry["input_sha256"] = digest((("RGB640", tensor), ("rect", rect)))
            entry["canvas_target_sha256"] = digest((k, truth[k]) for k in ("boxes", "ignore_boxes", "labels"))
            entry["supervision"] = {str(stride): dict(positive=int(view["positive"].sum()),
                                     core=int(view["groups"]["core"].sum()), fallback=int(view["fallback"].sum()),
                                     background=int(view["groups"]["background"].sum()),
                                     ambiguous=int(view["groups"]["ambiguous"].sum()),
                                     padding=int((~view["valid"]).sum())) for stride, view in masks.items()}
            batch[image_id] = (decoded, tensor.cpu(), rect.cpu(),
                               {k: v.cpu() if torch.is_tensor(v) else v for k, v in truth.items()}, geometry[0], entry)
        results[split] = batch
    data.update(source_sha256=sources, device=str(device), device_name=torch.cuda.get_device_name(device),
                torch=str(torch.__version__), cuda=torch.version.cuda, mode="eval BF16, cold per image",
                input_encoding="Frozen actual normalized FP32 letterbox pixels and valid rect with no random augmentation",
                optimizer_updates=0, EMA_updates=0, initial_environment=system_evidence(), command=sys.argv)
    return results


def load_snapshot(data, arm, step, device):
    torch.manual_seed(SEED)
    model = JointModel(num_classes=CMAP_COCO_CLASSES).eval()
    if step:
        record = data["locked_checkpoints"][arm][str(step)]
        path = Path(record["path"])
        if file_sha256(path) != record["sha256"]:
            raise ValueError(f"Frozen checkpoint SHA changed at {arm}/{step}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["step"] != step or payload["identity"]["arm"] != arm or payload["exposure_cursor"] != 16 * step:
            raise ValueError(f"Checkpoint identity is inconsistent at {arm}/{step}")
        model.load_state_dict(payload["model"], strict=True)
    elif model_hash(model) != data["pilot"][arm]["initialization_sha256"]:
        return None
    return model.to(device).eval()


def summarize_scores(runner, arm, step, split, out):
    result = runner.finish()
    assigned = defaultdict(list)
    for row in result.pop("assigned_points"):
        assigned[row["image_id"], row["gt_index"]].append(row)
    for candidate in result.pop("per_gt"):
        matches = assigned[candidate["image_id"], candidate["gt_index"]]
        best = max(matches, key=lambda r: (r["errors"] or {"iou": -1})["iou"], default=None)
        item = dict(row_type="gt", arm=arm, step=step, split=split, image_id=candidate["image_id"],
                    gt_index=candidate["gt_index"], gt_class=candidate["gt_class"],
                    official_area_bin=candidate["official_area_bin"], input_short_side_bin=candidate["input_short_side_bin"],
                    assigned_count=len(matches), stages_iou75_matched=candidate["iou75_matched"])
        for prefix, row in (("best_raw", candidate["best_raw"]), ("best_assigned", best)):
            if row:
                item.update({f"{prefix}_{k}": row[k] for k in SCORE_FIELDS if k in row})
        out.append(item)
    for name, value in (("all_assigned", result["assigned"]), ("best_raw", result["best_raw_per_gt"]),
                        *((f"assigned_S{k}", v) for k, v in result["assigned_by_stride"].items())):
        for bucket in value["quality_iou_calibration"]:
            out.append(dict(row_type="quality_calibration", arm=arm, step=step, split=split, cohort=name, **bucket))
    return result


def mean_assigned_iou(result):
    values = [row["errors"]["iou"] for row in result["assigned"] if row["errors"] is not None]
    return {"sum": sum(values), "n": len(values), "mean": sum(values) / len(values) if values else None}


def changes(raw, intervened, normal_boxes, masked_boxes, head, geometry):
    logits = {}
    for stride, a, b in zip(head.strides, raw, intervened, strict=True):
        points = head._points(a, stride)
        valid = head._inside(points, points.new_tensor(geometry.valid_rect))
        x = a["cls"][0].flatten(1)[:, valid].float()
        y = b["cls"][0].flatten(1)[:, valid].float()
        delta = x - y
        logits[stride] = dict(n=delta.numel(), squared_sum=float(delta.square().sum()),
                              max_abs=float(delta.abs().max()) if delta.numel() else 0,
                              changed_class_argmax=int((x.argmax(dim=0) != y.argmax(dim=0)).sum()), valid_points=int(valid.sum()))
    n1, n2 = len(normal_boxes["scores"]), len(masked_boxes["scores"])
    overlap = min(n1, n2)
    return dict(logits=logits, normal_detections=n1, zero_detections=n2,
                identical_final_output=normal_boxes == masked_boxes,
                same_ranked_label=sum(a == b for a, b in zip(normal_boxes["labels"], masked_boxes["labels"])),
                same_ranked_box=sum(a == b for a, b in zip(normal_boxes["boxes"], masked_boxes["boxes"])),
                paired_detection_ranks=overlap)


def equal_raw(left, right):
    return all(torch.equal(a[k], b[k]) for a, b in zip(left, right, strict=True) for k in a)


@torch.inference_mode()
def evaluate_split(model, prepared, group, arm, step, split, args, device, score_rows, state_out, hg_out, examples):
    runner = GeometryRunner()
    use_mass = arm == "ON"
    deep_ids = set(group["deep_ids"]) if step == 1000 else set()
    cohort = StateByRound(model, scratch_dir=args.output / "scratch") if deep_ids else nullcontext()
    restored_checked = False
    with cohort as state:
        for index, (image_id, item) in enumerate(prepared.items()):
            decoded, tensor, rect, target, geometry, meta = item
            tensor, rect = tensor.to(device), rect.to(device)
            target = {key: v.to(device) if torch.is_tensor(v) else v for key, v in target.items()}
            sizes = [SIZES[size] for size in meta["sizes"]]
            deep = image_id in deep_ids
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with state.capture(tensor, rect, [target]) if deep else nullcontext():
                    raw, last = model(tensor, rect, use_mass=use_mass, return_details="loss")
                result = runner.image(model.head, raw, target, geometry, image_id=image_id, gt_sizes=sizes)
                runner.add(result)
                if deep:
                    det, _ = model.loss(raw, [target], rect, last, auxiliary=False)
                    with zero_g_update(model) as hook:
                        changed, changed_state = model(tensor, rect, use_mass=use_mass, return_details="loss")
                    altered = runner.image(model.head, changed, target, geometry, image_id=image_id, gt_sizes=sizes)
                    det_zero, _ = model.loss(changed, [target], rect, changed_state, auxiliary=False)
                    record = dict(image_id=image_id, split=split, hook=hook, gt_count=result["gt_count"],
                                  normal_loss=float(det), zero_loss=float(det_zero),
                                  normal_assigned_iou=mean_assigned_iou(result), zero_assigned_iou=mean_assigned_iou(altered),
                                  normal_coverage=result["coverage"], zero_coverage=altered["coverage"])
                    record.update(changes(raw, changed, result["final_predictions"], altered["final_predictions"], model.head, geometry))
                    if not restored_checked:
                        restored = model(tensor, rect, use_mass=use_mass)
                        if not equal_raw(raw, restored):
                            raise ValueError("A normal replay after hook removal changed the original model output")
                        record["normal_replay_after_hook_exact"] = restored_checked = True
                    hg_out.append(record)
            if step == 1000 and image_id in group["example_ids"]:
                examples[image_id, arm] = (decoded[0], result)
            if (index + 1) % 16 == 0:
                print(f"step {step:04d} {arm} {split} {index + 1}/{len(prepared)}", flush=True)
        if deep_ids:
            state_out[split] = state.summary()
    return summarize_scores(runner, arm, step, split, score_rows)


def render_examples(examples, data, output):
    images = [image_id for group in data["groups"].values() for image_id in group["example_ids"]]
    width, height = 560, 340
    sheet = Image.new("RGB", (width * 2, height * len(images) + 28), (18, 24, 31))
    legend = ImageDraw.Draw(sheet)
    legend.text((10, 8), "GREEN GT    GOLD best raw geometry    RED top-3 final    first GT highlighted", fill="white")
    for index, image_id in enumerate(images):
        for col, arm in enumerate(("OFF", "ON")):
            if (image_id, arm) not in examples:
                continue
            original, row = examples[image_id, arm]
            rgb = Image.fromarray(original)
            rgb.thumbnail((width - 12, height - 30), Image.Resampling.LANCZOS)
            sx, sy = rgb.width / original.shape[1], rgb.height / original.shape[0]
            draw = ImageDraw.Draw(rgb)
            def rectangle(box, color, thickness=1):
                if box is not None:
                    draw.rectangle((box[0]*sx, box[1]*sy, box[2]*sx, box[3]*sy), outline=color, width=thickness)
            for gt in row["per_gt"]:
                rectangle(gt["gt_xyxy"], "#73ff90")
            best = row["per_gt"][0]["best_raw"] if row["per_gt"] else None
            if best:
                rectangle(best["box_xyxy"], "#f9ce60", 2)
            predicted = row["final_predictions"]
            for box, score, label in list(zip(predicted["boxes"], predicted["scores"], predicted["labels"]))[:3]:
                rectangle(box, "#ff6268", 2)
                draw.text((min(rgb.width - 74, max(0, box[0]*sx)), min(rgb.height - 15, max(0, box[1]*sy))),
                          f"{label}:{score:.3f}", fill="#ffb3b6", stroke_width=1, stroke_fill="black")
            x, y = width * col, height * index + 28
            sheet.paste(rgb, (x + 6, y + 22))
            text = f"{image_id}  {arm}  GT {row['gt_count']}"
            if best and best.get("errors"):
                text += f"   best raw IoU {best['errors']['iou']:.3f}   GT-class score {best['joint_score']:.3f}"
            legend.text((x + 6, y + 5), text, fill="white")
    sheet.save(output, quality=86, optimize=True)


def run(args):
    started = time.monotonic()
    sources = fingerprint_sources(args.sources)
    data = json.loads(args.samples.read_text())
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    runtime = configure_runtime(True)
    if any(p["runtime"] != runtime for p in data["pilot"].values()):
        raise ValueError("The diagnostic runtime differs from the frozen training settings")
    args.output.mkdir(parents=True, exist_ok=False)
    sample_model = JointModel(num_classes=CMAP_COCO_CLASSES).eval()
    prepared = prepare(sample_model, data, sources, args, device)
    del sample_model
    data.update(runtime=runtime, sample_selection_sha256=file_sha256(args.samples), completed=[], model_hashes={})
    manifest = args.output / "diagnostic_manifest.json"
    atomic_json(manifest, data)
    funnel, state, gradients, intervention, examples = {}, {}, {}, {}, {}
    records = []
    for step in STEPS:
        if step == 0 and time.monotonic() - started > 2400:
            data["initialization_diagnostic"] = "not_run_to_preserve_the_one_hour_budget"
            break
        for arm in ("OFF", "ON"):
            model = load_snapshot(data, arm, step, device)
            if model is None:
                data["initialization_diagnostic"] = "unavailable_exact_initialization_hash_did_not_match"
                continue
            before = model_hash(model)
            data["model_hashes"].setdefault(arm, {})[str(step)] = before
            rows = funnel.setdefault(arm, {}).setdefault(str(step), {})
            arm_state = state.setdefault(arm, {}) if step == 1000 else {}
            arm_hg = intervention.setdefault(arm, []) if step == 1000 else []
            for split, images in prepared.items():
                rows[split] = evaluate_split(model, images, data["groups"][split], arm, step, split, args, device,
                                             records, arm_state, arm_hg, examples)
                atomic_json(args.output / "funnel_and_geometry.json", funnel)
                if step == 1000:
                    atomic_json(args.output / "state_by_round.json", state)
                    atomic_json(args.output / "hg_intervention.json", intervention)
                data["completed"].append([arm, step, split])
                data["elapsed_seconds"] = time.monotonic() - started
                atomic_json(manifest, data)
            if step == 1000:
                gradients[arm] = {}
                for split, images in prepared.items():
                    picked = [images[i][0] for i in data["groups"][split]["gradient_ids"]]
                    gradients[arm][split] = gradient_sources(model, picked, device, arm == "ON")
                    atomic_json(args.output / "gradient_sources.json", gradients)
            if model_hash(model) != before:
                raise ValueError(f"Frozen model was modified at {arm}/{step}")
            del model
            torch.cuda.empty_cache()
        csv = args.output / "score_quality.csv"
        pending = csv.with_suffix(".pending")
        export_rows(pending, records)
        pending.replace(csv)
        if step == 1000:
            render_examples(examples, data, args.output / "examples.jpg")
    data.update(status="complete", elapsed_seconds=time.monotonic() - started, end_environment=system_evidence())
    atomic_json(manifest, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("samples", "sources", "data", "dataset-manifest", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())
