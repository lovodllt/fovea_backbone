"""Real-video numerical diagnostics for the locked V6.2 initialization."""
import hashlib
import io
from pathlib import Path
import tempfile
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from project_config import REPO, V62_BACKBONE_SHA as LOCK_SHA, VID_VAL_ZIP
from v3.data import eval_geometry, prepare_rgb
from .modern_real_b2 import CASES, load_case, raw_slice
from .v62_model import Model

LOCAL_LOCK = REPO / "results/incoming/v6_v61_pretrain_best_backbone_ema.pt"
STABILITY_SEQUENCE = CASES[0]["sequence"]
STABILITY_START = 233
STABILITY_WARM = 100


def load_locked(model, path):
    from .finetune import load_pretrained

    load_pretrained(model, path, LOCK_SHA)
    return model


def configure_ieee():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def input_bytes(root, path):
    if isinstance(root, ZipFile):
        return root.read(f"VisDrone2019-VID-val/{path}")
    return (root / path).read_bytes()


def image_frame(content, target_hw, device, dtype=torch.float32):
    with Image.open(io.BytesIO(content)) as image:
        rgb = np.array(image.convert("RGB"), copy=True)
    geometry = eval_geometry(rgb.shape[:2], target_hw)
    frame = prepare_rgb(torch.from_numpy(rgb).to(device), geometry).to(dtype)
    rect = torch.tensor([geometry.valid_rect], device=device, dtype=torch.float32)
    return frame, rect


def load_real_cases(source, device):
    with tempfile.TemporaryDirectory(prefix="v62-b2-") as directory:
        root = Path(directory)
        for case in CASES:
            sequence = case["sequence"]
            names = [f"annotations/{sequence}.txt"]
            names.extend(f"sequences/{sequence}/{frame:07}.jpg" for frame in case["frames"])
            for name in names:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(input_bytes(source, name))
        return [load_case(root, case, device) for case in CASES]


def full_crop_targets(source, case, device):
    """Use visible centers for positives and overlap-only fragments for ignores."""
    left, top, right, bottom = case["crop"]
    sx, sy = 128 / (right - left), 128 / (bottom - top)
    categories, boxes, ignores, visible_rows = [], [], [], []
    annotation = input_bytes(source, f"annotations/{case['sequence']}.txt")
    for line in annotation.decode().splitlines():
        row = [int(value) for value in line.split(",")]
        frame, _, x, y, width, height, score, category, *_ = row
        if frame != case["frames"][1] or width <= 0 or height <= 0:
            continue
        x0, y0, x1, y1 = max(x, left), max(y, top), min(x + width, right), min(y + height, bottom)
        if x1 <= x0 or y1 <= y0:
            continue
        box = [(x0 - left) * sx, (y0 - top) * sy, (x1 - left) * sx, (y1 - top) * sy]
        visible_rows.append(row)
        if score == 1 and 1 <= category <= 10 and (
                left <= x + .5 * width < right and top <= y + .5 * height < bottom):
            categories.append(category)
            boxes.append(box)
        else:
            ignores.append(box)
    return dict(boxes=torch.tensor(boxes, device=device).reshape(-1, 4),
                labels=torch.tensor(categories, device=device, dtype=torch.long),
                ignore_boxes=torch.tensor(ignores, device=device).reshape(-1, 4)), visible_rows


def real_b2(model, source, device):
    from .v62_loss import STAT_KEYS, detection_loss

    items = load_real_cases(source, device)
    initial = torch.stack([frames[0] for frames, _, _ in items]).contiguous(memory_format=torch.channels_last)
    later = torch.stack([frames[1] for frames, _, _ in items]).contiguous(memory_format=torch.channels_last)
    rect = initial.new_tensor([[0, 0, 128, 128]] * 2)
    cold, state, _ = model.step(initial, valid_rects=rect)
    warm, _, info = model.step(later, state, valid_rects=rect)
    comparisons = {}
    with torch.no_grad():
        individual = []
        for index in range(2):
            r = rect[index:index + 1]
            a, s, _ = model.step(initial[index:index + 1], valid_rects=r)
            b, _, _ = model.step(later[index:index + 1], s, valid_rects=r)
            individual.append((a, b))
        for frame, batch in enumerate((cold, warm)):
            rows = {}
            for level, pred in enumerate(batch):
                for key in ("cls", "box", "box_logits", "phase"):
                    if key in pred:
                        ref = torch.cat([one[frame][level][key] for one in individual])
                        rows[f"p{level+3}.{key}"] = float((pred[key] - ref).abs().max())
            comparisons[("cold", "warm")[frame]] = rows

    def gradient_audit(raw, targets, rects, retain_graph):
        model.zero_grad(set_to_none=True)
        loss, stats = detection_loss(raw, targets, rects)
        loss.backward(retain_graph=retain_graph)
        bad, nonfinite, qkv = [], [], {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            grad = param.grad
            finite = grad is not None and bool(torch.isfinite(grad).all())
            if not finite or not bool(grad.ne(0).any()):
                bad.append(name)
            if grad is not None and not finite:
                nonfinite.append(name)
            if "cross_attn.in_proj_weight" in name:
                qkv[name] = [bool(torch.isfinite(q).all() & q.ne(0).any())
                             for q in grad.chunk(3)] if grad is not None else [False] * 3
        positives = [int(value) for value in stats[:, STAT_KEYS.index("positive_points")]]
        finite = bool(torch.isfinite(loss))
        return dict(positive_points=positives, detection_loss=float(loss.detach()) if finite else None,
                    missing_nonfinite_or_zero_gradients=bad, cross_attention_qkv_nonzero=qkv,
                    finite=finite and not nonfinite, nonfinite_gradients=nonfinite, qkv_pass=bool(qkv) and all(all(q) for q in qkv.values()))

    counts = [int(row["active_count"].sum()) for row in info]
    samples = []
    for index, (_, target, _) in enumerate(items):
        report = gradient_audit(raw_slice(warm, index), [target], rect[index:index + 1], True)
        bad = report["missing_nonfinite_or_zero_gradients"]
        covered = all(name == "phase.weight" for name in bad)
        report.update(index=index, real_active_tiles=counts[index],
                      covered_pass=counts[index] > 0 and min(report["positive_points"]) > 0
                      and report["finite"] and report["qkv_pass"] and covered)
        samples.append(report)

    full = [full_crop_targets(source, case, device) for case in CASES]
    full_targets = [target for target, _ in full]
    later_cold, _, _ = model.step(later, valid_rects=rect)
    full_audits = {}
    for stage, raw in (("cold", later_cold), ("warm", warm)):
        audit = gradient_audit(raw, full_targets, rect, False)
        audit["passed"] = (min(audit["positive_points"]) > 0 and audit["finite"]
                           and audit["qkv_pass"] and not audit["missing_nonfinite_or_zero_gradients"])
        full_audits[stage] = audit
    passed = all(audit["passed"] for audit in full_audits.values()) and all(
        row["covered_pass"] for row in samples) and all(
        value < 1e-5 for rows in comparisons.values() for value in rows.values())
    return dict(passed=passed, warm_batch_size=2, b2_vs_two_b1=comparisons,
                inputs=[item[2] for item in items], selected_tracks=samples,
                full_batch=full_audits, full_target_annotation_rows=[rows for _, rows in full])


def state_tensors(value):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from state_tensors(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from state_tensors(child)


@torch.no_grad()
def stability(model, source, target_hw, device, *, deployment=None):
    checksum = hashlib.sha256()
    active_counts, peaks, errors = [], [], []
    state = None
    for number in range(STABILITY_START, STABILITY_START + STABILITY_WARM + 1):
        path = f"sequences/{STABILITY_SEQUENCE}/{number:07}.jpg"
        content = input_bytes(source, path)
        checksum.update(hashlib.sha256(content).digest())
        image, rect = image_frame(content, target_hw, device)
        if number == STABILITY_START or deployment is None:
            _, state, info = model.step(image, state, valid_rects=rect)
        else:
            state, info = deployment(image, rect, state if not active_counts else None)
        if number == STABILITY_START:
            continue
        active = int(info["active_count"].sum())
        memory = state["backbone"]["memory32"]
        finite = torch.stack([torch.isfinite(t).all() for t in state_tensors(state)
                              if t.is_floating_point()]).all()
        peak = float(memory.abs().max())
        active_counts.append(active)
        peaks.append(peak if np.isfinite(peak) else None)
        if not bool(finite) or active <= 0 or not peak < 25 or int(info["dropped"].sum()):
            errors.append(number)
    return dict(passed=len(active_counts) == STABILITY_WARM and not errors,
                sequence=STABILITY_SEQUENCE, first_frame=STABILITY_START,
                last_frame=STABILITY_START + STABILITY_WARM,
                inputs_sha256=checksum.hexdigest(), canvas=list(target_hw),
                warm_frames=len(active_counts), min_active_tiles=min(active_counts),
                memory32_peak=max((x for x in peaks if x is not None), default=None),
                failed_frames=errors, deployment_graph=deployment is not None)


def run_cpu_check():
    torch.set_num_threads(4)
    torch.manual_seed(215)
    configure_ieee()
    model = load_locked(Model(), LOCAL_LOCK).to(memory_format=torch.channels_last)
    with ZipFile(VID_VAL_ZIP) as source:
        b2 = real_b2(model.train(), source, "cpu")
        stable = stability(model.eval(), source, (288, 512), "cpu")
    return dict(passed=b2["passed"] and stable["passed"], backbone_sha256=LOCK_SHA,
                real_b2=b2, stability=stable)


if __name__ == "__main__":
    import json
    result = run_cpu_check()
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
