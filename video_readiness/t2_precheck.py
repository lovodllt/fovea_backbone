"""Five fixed-weight T2 VID comparisons with one shared frozen visual encoding per frame."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from project_config import DET_HW, REPO, VID_VAL
from stage1b.fast.runner import atomic_json, state_sha
from v3.data import eval_geometry, prepare_rgb
from v4.decode import MAX_PER_LEVEL, SCORE_THRESHOLD
from v6_snn_backbone import v61_runtime
from v6_snn_backbone.modern_checkpoint import v7_sources
from v6_snn_backbone.prod_video import list_sequences, read_rgb, write_predictions
from v6_snn_backbone.read_relax_model import FullReadP5
from v6_snn_backbone.smoke import digest
from v6_snn_backbone.v61_model import enable_deployment
from v6_snn_backbone.v62_model import topk_static
from v6_snn_backbone.v7_model import Model
from video_readiness.r0_candidate_export import gt_for_frame
from video_readiness.t2_level_audit import audit_frame


AUDIT_BASE = "f0b72703bb7834351a2885500763bf1e6bea21f2"
E10_EXPORT_SHA = "a1a85b7fbbf39dafb3d05b47d59be143b7224a3d507b93013b6ab01a0a03634e"
E10_STATE_SHA = "4cde19bf943843276b1b8e60e0d9cb9cb91da9edea290527ca7cb1a8aa537cf1"
T1_SHA = "02ec4467fd0c514cd87fe13ea033195600b8ab0f66e4ba9934ada3bdf9008942"
TRAIN_RELAX = 1
MODES = {
    "e10_dense": (None, "independent_dense"),
    "t1_cold_r1": (1, "cold"),
    "t1_carry_r1": (1, "carry"),
    "t1_cold_r4": (4, "cold"),
    "t1_carry_r4": (4, "carry"),
}


def load_models(args, canvas, device):
    if digest(args.e10) != E10_EXPORT_SHA or digest(args.t1) != T1_SHA:
        raise ValueError("Expected the original R0 E10 EMA export and locked T1 checkpoint")
    base = torch.load(args.e10, map_location="cpu", weights_only=True)
    if (base["epoch"] != 10 or state_sha(base["model"]) != E10_STATE_SHA
            or base["identity"]["v7_sources"] != v7_sources()):
        raise ValueError("E10 epoch, EMA tensors or frozen V7 sources differ from R0")
    t1 = torch.load(args.t1, map_location="cpu", weights_only=True)
    receipt = json.loads(args.t1_receipt.read_text())
    if (receipt["status"] != "passed" or receipt["updates"] != 100 or t1["updates"] != 100
            or receipt["checkpoint_sha256"] != T1_SHA or t1["v7_state_sha256"] != E10_STATE_SHA
            or state_sha(t1["model"]) != receipt["trained_state_sha256"]
            or list(t1["canvas"]) != receipt["identity"]["canvas"]):
        raise ValueError("T1 functional receipt and frozen checkpoint do not agree")
    hidden = t1["model"]["evidence.weight"].shape[0]
    detector = Model()
    detector.load_state_dict(base["model"], strict=True)
    detector.to(device, memory_format=torch.channels_last).eval()
    enable_deployment(detector)
    models = {}
    for steps in (1, 4):
        adapter = FullReadP5(detector, canvas, hidden_channels=hidden, relax_steps=steps).to(device).eval()
        expected = {name for name, param in adapter.named_parameters() if param.requires_grad}
        if set(t1["model"]) != expected:
            raise ValueError("The frozen T1 checkpoint must cover exactly the trainable tensors")
        adapter.load_state_dict(t1["model"], strict=False)
        models[steps] = adapter
    return detector, models, hidden, receipt


def dense_head(detector, visual, rect):
    pyramid = (visual.p3, visual.p4, visual.p5)
    preds = detector.head.dense(pyramid, visual.phase)
    return detector.readout(preds, visual.features, rect, visual.back)


def canonical_hash(tensors):
    # Explicit packed storage handles channels-last tensors with singleton
    # dimensions whose ordinary contiguous() can retain a non-unit stride.
    packed = {name: torch.empty(value.shape, dtype=value.dtype, device="cpu").copy_(value.detach())
              for name, value in tensors.items()}
    return state_sha(packed)


def frozen_hashes(detector, models):
    return {"e10": canonical_hash(detector.state_dict()),
            **{f"t1_eval_r{steps}": canonical_hash({
                name: value for name, value in model.state_dict().items()
                if not name.startswith("detector.")
            }) for steps, model in models.items()}}


def max_delta(a, b):
    return max(float((x[key].float() - y[key].float()).abs().max())
               for x, y in zip(a, b, strict=True) for key in ("cls", "box_logits", "box", "points"))


def sample_geometry(path, visible, device):
    rgb = read_rgb(path)
    geometry = eval_geometry(rgb.shape[:2], visible)
    image = prepare_rgb(torch.from_numpy(rgb).to(device), geometry).contiguous(memory_format=torch.channels_last)
    rect = torch.tensor([geometry.valid_rect], device=device, dtype=torch.float32)
    return image, rect, geometry


def audit_values(event, payload, out):
    if event == "relax":
        residuals = payload["residual_bound"].detach().float().flatten()
        stats = torch.stack((residuals.mean(), residuals.quantile(.95), residuals.max())).cpu().tolist()
        out["residuals"].append(dict(iteration=payload["iteration"], mean=stats[0], p95=stats[1], maximum=stats[2]))
    else:
        correction = payload["correction"].detach().float().norm()
        scale = payload["p5"].detach().float().norm()
        out.update(correction_l2=float(correction), p5_l2=float(scale),
                   correction_over_p5=float(correction / scale.clamp_min(1e-12)))


def nms_trace(top, geometry):
    recorded = []
    original = v61_runtime.batched_nms

    def keep(*args, **kwargs):
        indices = original(*args, **kwargs)
        recorded.append(indices)
        return indices

    with patch.object(v61_runtime, "batched_nms", keep):
        pred = v61_runtime.postprocess_graph_candidates(top, geometry)
    (indices,) = recorded
    return pred, indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e10", type=Path, required=True)
    parser.add_argument("--t1", type=Path, required=True)
    parser.add_argument("--t1-receipt", type=Path, required=True)
    parser.add_argument("--r0-status", type=Path, required=True)
    parser.add_argument("--diagnostic-frames", type=Path, required=True)
    parser.add_argument("--vid-root", type=Path, default=VID_VAL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True, help="Git revision of the deployed source archive")
    parser.add_argument("--verify-predictions-from", type=Path,
                        help="Compare a scoped replay with predictions from the complete audited run")
    parser.add_argument("--verify-sequence", help="One validation sequence for the inference weight audit")
    args = parser.parse_args()
    if (args.verify_predictions_from is None) != (args.verify_sequence is None):
        parser.error("--verify-predictions-from and --verify-sequence must be supplied together")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one RTX 5090")
    device = torch.device("cuda:0")
    r0 = json.loads(args.r0_status.read_text())
    sequences = list_sequences(args.vid_root)
    counts = {name: len(frames) for name, frames in sequences}
    if (r0["checkpoint_sha256"] != E10_EXPORT_SHA or r0["sequence_counts"] != counts
            or r0["batch"] != 1 or r0["precision"] != "BF16 autocast"):
        raise ValueError("R0 E10 inference identity or sequence counts differ")
    selected = {(item["sequence"], int(item["frame"])): item["jpeg_sha256"]
                for item in json.loads(args.diagnostic_frames.read_text())["frames"]}
    frame_rows = []
    for name, frames in sequences:
        for frame, path in frames:
            if (name, frame) in selected and digest(path) != selected[name, frame]:
                raise ValueError(f"R0 diagnostic JPEG differs: {name}/{frame}")
            frame_rows.append([name, frame, str(path.relative_to(args.vid_root))])
    frame_keys = {(name, frame) for name, frame, _ in frame_rows}
    if len(selected) != 28 or not set(selected) <= frame_keys:
        raise ValueError("Expected the same 28 R0 diagnostic frames")
    first = read_rgb(sequences[0][1][0][1])
    canvas = eval_geometry(first.shape[:2], DET_HW).padded_hw
    detector, models, hidden, receipt = load_models(args, canvas, device)
    expected_state_hashes = {"e10": E10_STATE_SHA, "t1_eval_r1": receipt["trained_state_sha256"],
                             "t1_eval_r4": receipt["trained_state_sha256"]}
    pre_hashes = frozen_hashes(detector, models)
    if pre_hashes != expected_state_hashes:
        raise ValueError("Deployed E10 or T1 weight bytes differ from the locked checkpoints")
    modes = {name: dict(relax_steps_eval=steps, state_policy=policy,
                        iteration_ablation=steps == 4)
             for name, (steps, policy) in MODES.items()}
    atomic_json(args.output / "validation_frames.json", frame_rows)
    manifest = {
        "audit_base": AUDIT_BASE, "source_revision": args.revision,
        "command": sys.argv, "script_sha256": digest(Path(__file__)),
        "source_sha256": {str(path.relative_to(REPO)): digest(path) for path in (
            REPO/"v6_snn_backbone/read_relax_model.py", REPO/"v6_snn_backbone/read_relax.py",
            REPO/"video_readiness/t2_level_audit.py", REPO/"video_readiness/vid_parallel.py",
            REPO/"video_readiness/vid_class_score.m")},
        "e10_checkpoint_sha256": E10_EXPORT_SHA, "e10_ema_state_sha256": E10_STATE_SHA,
        "t1_checkpoint_sha256": T1_SHA, "t1_state_sha256": receipt["trained_state_sha256"],
        "pre_inference_state_hashes": pre_hashes,
        "hidden_channels": hidden, "train_canvas": receipt["identity"]["canvas"],
        "visible_hw": DET_HW, "padded_hw": canvas, "injection_site": "fpn_post_p5",
        "relax_steps_train": TRAIN_RELAX, "modes": modes, "batch": 1,
        "compute_precision": "BF16 autocast", "solver_state_precision": "FP32",
        "timing_scope": "no deployment or latency claims; shared visual inference",
        "train_exposure": {"optimizer_updates_vid_to_det": [1, 1],
                           "frame_exposure_vid_to_det": [4, 1],
                           "within_vid_clip_loss": "mean of four frames"},
        "postprocess": {"score_threshold": SCORE_THRESHOLD, "max_per_level": MAX_PER_LEVEL,
                        "nms_iou": 0.6, "final_cap": 500},
        "sequence_counts": counts, "frames_sha256": digest(args.output / "validation_frames.json"),
        "verification_sequence": args.verify_sequence,
        "diagnostic_sha256": digest(args.diagnostic_frames), "r0_status_sha256": digest(args.r0_status),
        "gt_sha256": {f"{name}.txt": digest(args.vid_root/"annotations"/f"{name}.txt") for name in counts},
        "gpu": torch.cuda.get_device_name(device), "torch": torch.__version__, "cuda": torch.version.cuda,
    }
    atomic_json(args.output / "manifest.json", manifest)
    for name in modes:
        (args.output / "predictions" / name).mkdir(parents=True)
    checks = {}
    completed = 0
    seen = set()
    prediction_hashes = {name: {} for name in modes}
    replay_matches = {name: {} for name in modes}
    evaluated = sequences
    if args.verify_sequence is not None:
        evaluated = [(name, frames) for name, frames in sequences if name == args.verify_sequence]
        if not evaluated:
            raise ValueError("Unknown verification sequence")
    evaluated_names = {name for name, _ in evaluated}
    frames_expected = sum(len(frames) for _, frames in evaluated)
    selected_expected = {key for key in selected if key[0] in evaluated_names}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16), ExitStack() as stack:
        state_log = level_log = None
        if args.verify_predictions_from is None:
            state_log = stack.enter_context((args.output / "state_diagnostics.jsonl").open("x"))
            level_log = stack.enter_context((args.output / "level_rows.jsonl").open("x"))
        for sequence, frames in evaluated:
            states = {}
            with ExitStack() as sequence_stack:
                writers = {name: sequence_stack.enter_context(
                    (args.output/"predictions"/name/f"{sequence}.txt").open("x")) for name in modes}
                for index, (frame, path) in enumerate(frames):
                    image, rect, geometry = sample_geometry(path, DET_HW, device)
                    visual = models[1].encode_visual(image, rect)
                    base_raw = dense_head(detector, visual, rect)
                    fixed_frame = (sequence, frame) in selected
                    diagnose = fixed_frame and level_log is not None
                    if fixed_frame:
                        seen.add((sequence, frame))
                    if diagnose:
                        gt, integral = gt_for_frame(args.vid_root/"annotations"/f"{sequence}.txt", frame, geometry)
                    current = {}
                    for name, (steps, policy) in MODES.items():
                        record = dict(sequence_id=sequence, frame_id=frame, mode=name)
                        if steps is None:
                            raw = base_raw
                            if index == 0:
                                native, _, _ = detector.step(image, valid_rects=rect)
                                disabled, _ = models[1](image, rect, enabled=False)
                                checks[sequence] = {"first_frame": frame, "bypass_max_abs": max_delta(native, disabled),
                                                    "shared_visual_base_max_abs": max_delta(native, base_raw)}
                        else:
                            prior = states.get(name)
                            reset = prior is None
                            nodes = models[steps].solver.nodes
                            record.update(state_reset=reset,
                                          reset_reason=("per_frame_cold" if policy == "cold" else "sequence_boundary")
                                          if reset else None, read_nodes=nodes, relax_nodes=nodes*steps)
                            if diagnose:
                                record["residuals"] = []
                            def observe(event, value):
                                audit_values(event, value, record)
                            raw, updated = models[steps].from_visual(
                                visual, rect, prior, audit=observe if diagnose else None)
                            if policy == "carry":
                                states[name] = updated
                            if (index == 0 or diagnose) and policy == "cold":
                                current[steps] = raw
                            if (index == 0 or diagnose) and policy == "carry":
                                delta = max_delta(raw, current.pop(steps))
                                if index == 0:
                                    checks[sequence][f"cold_carry_r{steps}_max_abs"] = delta
                                if diagnose:
                                    record["cold_carry_raw_max_abs"] = delta
                            if state_log is not None:
                                state_log.write(json.dumps(record, allow_nan=False) + "\n")
                        top = topk_static(raw, rect)
                        if diagnose:
                            pred, keep = nms_trace(top, geometry)
                            tier = audit_frame(raw=raw, top=top, keep=keep, pred=pred,
                                               geometry=geometry, gt=gt, integral=integral, reference_raw=base_raw,
                                               sequence_id=sequence, frame_id=frame, mode=name)
                            level_log.write(json.dumps(tier, allow_nan=False) + "\n")
                        else:
                            pred = v61_runtime.postprocess_graph_candidates(top, geometry)
                        write_predictions(writers[name], frame, pred)
                    if index == 0 and any(value for key,value in checks[sequence].items() if key != "first_frame"):
                        raise RuntimeError(f"Frozen BF16 first-frame equality failed: {checks[sequence]}")
                    completed += 1
                    if completed % 100 == 0:
                        atomic_json(args.output / "progress.json", dict(frames=completed, sequence=sequence))
            for name in modes:
                local_name = f"{sequence}.txt"
                value = digest(args.output / "predictions" / name / local_name)
                prediction_hashes[name][local_name] = value
                if args.verify_predictions_from is not None:
                    original = args.verify_predictions_from / name / local_name
                    replay_matches[name][local_name] = value == digest(original)
    if completed != frames_expected or seen != selected_expected:
        raise RuntimeError("Incomplete VID evaluation")
    atomic_json(args.output / "prediction_hashes.json", prediction_hashes)
    post_hashes = frozen_hashes(detector, models)
    if post_hashes != pre_hashes:
        raise RuntimeError("E10 or T1 frozen weights changed during evaluation")
    atomic_json(args.output / "inference_contract.json", dict(passed=True, frames=completed,
                 diagnostics=len(seen), checks=checks, first_frame_tolerance=0,
                 state_resets="carry at video boundary; cold at every frame",
                 frozen_weights_unchanged=True, before=pre_hashes, after=post_hashes,
                 replay_of=str(args.verify_predictions_from) if args.verify_predictions_from else None,
                 verification_sequence=args.verify_sequence,
                 prediction_bytes_match=replay_matches if args.verify_sequence else None))
    atomic_json(args.output / "progress.json", dict(frames=completed, status="complete"))


if __name__ == "__main__":
    main()
