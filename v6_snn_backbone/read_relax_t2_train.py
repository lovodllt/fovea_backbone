"""Matched T2 training with a fixed full-resolution stream and step-200 head unfreeze."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import torch

from project_config import DET, DET_HW, GRAD_CLIP_NORM, SEED, V62_CROP, V62_ZOOM, VID_TRAIN
from stage1b.fast.runner import append_json, atomic_json, file_sha256, save_atomic, state_sha
from v3.data import NativeData, make_batch
from .modern_checkpoint import v7_sources
from .read_relax_t2 import RELAX_STEPS, T2ReadRelax
from .read_relax_train import FourFrames
from .v62_loss import detection_loss
from .v7_data import Replay, epoch_groups, loader
from .v7_model import Model

TOTAL = 2_000
UNFREEZE_AFTER = 200
PROBE_SECONDS = 120
EFFECTIVE = 16
PADDED = (1088, 1920)
ADAPTER_LR, HEAD_LR, WEIGHT_DECAY = 1e-3, 1e-4, 0.01
E10_SHA = "a1a85b7fbbf39dafb3d05b47d59be143b7224a3d507b93013b6ab01a0a03634e"
E10_STATE = "4cde19bf943843276b1b8e60e0d9cb9cb91da9edea290527ca7cb1a8aa537cf1"
HEAD = "detector.head."


def base_weights(path):
    if file_sha256(path) != E10_SHA:
        raise ValueError("Expected the canonical R0 E10 EMA export")
    base = torch.load(path, map_location="cpu", weights_only=True)
    if (base["epoch"] != 10 or state_sha(base["model"]) != E10_STATE
            or base["identity"]["v7_sources"] != v7_sources()):
        raise ValueError("Inherited E10 weights or frozen source identity differ")
    return base["model"]


def order(vid, det):
    count = min(len(vid), len(det)) // EFFECTIVE * EFFECTIVE
    if not count:
        raise ValueError("Both training sources need at least one full group")
    steps = []
    for epoch in range(1, 1 + (TOTAL * EFFECTIVE + 2 * count - 1) // (2 * count)):
        groups = zip(epoch_groups(len(vid), count, EFFECTIVE, epoch, "t2_vid"),
                     epoch_groups(len(det), count, EFFECTIVE, epoch, "t2_det"), strict=True)
        for pair in groups:
            steps.extend((epoch, source, ids) for source, ids in enumerate(pair))
    return steps[:TOTAL]


def micro_batches(schedule, size):
    for _, source, ids in schedule:
        for offset in range(0, len(ids), size):
            yield [(source, index) for index in ids[offset:offset + size]]


def loss_for(model, batch, device, epoch, audit=None):
    options = dict(epoch=epoch, augment=True, augmentation=dict(zoom=V62_ZOOM, crop=V62_CROP))
    rows = list(batch)
    groups = zip(*rows, strict=True) if batch.temporal else (rows,)
    state, reference, losses = None, None, []
    for group in groups:
        image, rect, targets, geometry = make_batch(group, DET_HW, device, **options)
        if reference is None:
            reference = geometry
        elif reference != geometry:
            raise ValueError("Frames in the clip must use identical geometry")
        raw, state = model(image, rect, state, audit=audit)
        losses.append(detection_loss(raw, targets, rect)[0])
    if len(losses) != (4 if batch.temporal else 1):
        raise ValueError("The training loss requires a four-frame clip or one DET image")
    return torch.stack(losses).mean()


def make_model(arm, weights, device):
    torch.manual_seed(SEED)
    detector = Model()
    detector.load_state_dict(weights, strict=True)
    model = T2ReadRelax(detector, PADDED, stateful=arm == "state", hidden_channels=32).to(device)
    return model.train()


@torch.no_grad()
def initial_check(model, first, device):
    image, rect, _, _ = make_batch([first], DET_HW, device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        native, _ = model(image, rect, enabled=False)
        adapted, _ = model(image, rect)
    for base, new in zip(native, adapted, strict=True):
        if any(not torch.equal(base[key], new[key]) for key in ("cls", "box_logits", "box", "points")):
            raise RuntimeError("Zero readout must reproduce E10 at the full-resolution GPU entry point")


def parameters(model):
    new = {name: p for name, p in model.named_parameters() if not name.startswith("detector.")}
    head = {name: p for name, p in model.named_parameters() if name.startswith(HEAD)}
    return new, head


def digest_frozen(model):
    return state_sha({name: p for name, p in model.detector.state_dict().items()
                      if not name.startswith("head.")})


def trainable_state(model):
    return {name: p.detach().cpu() for name, p in model.state_dict().items()
            if not name.startswith("detector.") or name.startswith(HEAD)}


def summaries(parameters, previous):
    totals = {}
    for name, value in parameters.items():
        value = value.detach()
        label = (
            "head" if name.startswith(HEAD) else name
            if name in ("solver.edge_logits", "solver.channel_gain") else name.split(".")[0]
        )
        total = totals.setdefault(label, dict(parameters=0, grad_squared=0.0, update_squared=0.0,
                                              missing_gradient_tensors=0))
        total["parameters"] += value.numel()
        grad = parameters[name].grad
        if grad is None:
            total["missing_gradient_tensors"] += 1
        else:
            total["grad_squared"] += float(grad.detach().float().square().sum())
        total["update_squared"] += float((value.float() - previous[name].float()).square().sum())
    return {label: dict(parameters=row["parameters"], gradient_l2=row["grad_squared"]**.5,
                        gradient_rms=(row["grad_squared"]/row["parameters"])**.5,
                        update_l2=row["update_squared"]**.5,
                        update_rms=(row["update_squared"]/row["parameters"])**.5,
                        missing_gradient_tensors=row["missing_gradient_tensors"])
            for label,row in totals.items()}


def run(args, weights, vid, det, schedule, identity, micro, device):
    model = make_model(args.arm, weights, device)
    new, head = parameters(model)
    frozen_sha = digest_frozen(model)
    head_sha = state_sha(head)
    initial_check_done = False
    visual_check = None
    first = 0
    optimizer = torch.optim.AdamW([dict(params=list(new.values()), lr=ADAPTER_LR),
                                  dict(params=list(head.values()), lr=HEAD_LR)], weight_decay=WEIGHT_DECAY)
    config = identity | dict(microbatch=micro, accumulation=EFFECTIVE // micro)
    if args.resume:
        resume = torch.load(args.resume, map_location="cpu", weights_only=True)
        if resume["configuration"] != config or not 0 <= resume["updates"] < TOTAL:
            raise ValueError("Checkpoint does not match the locked T2 schedule")
        if resume["frozen_sha256"] != frozen_sha:
            raise ValueError("Frozen baseline changed")
        model.load_state_dict(resume["model"], strict=False)
        optimizer.load_state_dict(resume["optimizer"])
        first = resume["updates"]
        initial_check_done = True
        visual_check = resume["visual_gradient_check"]
    if not initial_check_done:
        initial_check(model, vid[0][0], device)
    reader = iter(loader(Replay(vid, det), micro_batches(schedule[first:], micro), args.workers, True))
    torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    durations_start = None
    recent = {}
    all_parameters = new | head
    for step in range(first + 1, TOTAL + 1):
        head_trainable = args.mode == "probe" or step > UNFREEZE_AFTER
        model.detector.head.requires_grad_(head_trainable)
        active = all_parameters if head_trainable else new
        epoch, source, _ = schedule[step - 1]
        inspect = args.mode == "train" and (step <= 3 or step % 25 == 0 or step == UNFREEZE_AFTER + 1)
        previous = {name: p.detach().clone() for name, p in active.items()} if inspect else None
        diagnostics = []

        def observe(event, data):
            if event == "residual":
                value = data.detach().float()
                diagnostics.append({"residual_mean": float(value.mean()), "residual_max": float(value.max())})
            else:
                correction, p5 = (item.detach().float().norm() for item in data)
                diagnostics.append({"correction_l2": float(correction), "p5_l2": float(p5),
                                    "correction_over_p5": float(correction/p5.clamp_min(1e-12))})

        optimizer.zero_grad(set_to_none=True)
        summed = torch.zeros((), device=device)
        for part in range(EFFECTIVE // micro):
            batch = next(reader)
            if batch.temporal != (source == 0) or len(batch) != micro:
                raise RuntimeError("Loader diverged from the matched training schedule")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_for(model, batch, device, epoch, observe if inspect and part == 0 else None)
            (loss * (micro / EFFECTIVE)).backward()
            summed += loss.detach() * (micro / EFFECTIVE)
        # Save actual pre-clip gradients; AdamW leaves gradient tensors intact.
        if inspect:
            grad_values = {name: None if p.grad is None else p.grad.detach().clone()
                           for name,p in active.items()}
        norm = torch.nn.utils.clip_grad_norm_(active.values(), GRAD_CLIP_NORM, error_if_nonfinite=True)
        optimizer.step()
        loss_value = float(summed)
        if not torch.isfinite(summed):
            raise RuntimeError("Nonfinite T2 loss")
        if inspect:
            groups = summaries(active, previous)
            for label, totals in groups.items():
                selected = [value for name,value in grad_values.items()
                            if name == label or name.startswith(label + ".") or (label == "head" and name.startswith(HEAD))]
                l2 = sum(float(value.float().square().sum()) for value in selected if value is not None)**.5
                totals["gradient_l2"] = l2
                totals["gradient_rms"] = l2 / totals["parameters"]**.5
            if step == 2:
                visual_check = check_readout(model, vid[0][0], device)
                if args.arm == "state" and any(groups[name]["gradient_l2"] == 0
                        for name in ("solver.edge_logits", "solver.channel_gain")):
                    raise RuntimeError("The sampled cold DET R4 loss did not reach the message parameters")
            append_json(args.output / "gradients.jsonl", dict(step=step, source="vid" if source==0 else "det",
                        head_trainable=head_trainable, groups=groups, state=diagnostics))
        recent["vid_loss" if source == 0 else "det_loss"] = loss_value
        elapsed = time.monotonic() - started
        if step == first+2:
            durations_start = time.monotonic()
        measured_steps = max(0, step-first-2)
        measured_seconds = time.monotonic()-durations_start if durations_start is not None else 0
        if step % 2 == 0:
            atomic_json(args.output/"progress.json", dict(updates=step, mode=args.mode, arm=args.arm,
                microbatch=micro, seconds=elapsed,
                measured_updates=measured_steps, measured_seconds=measured_seconds,
                phase="adapter_and_head" if head_trainable else "adapter_only",
                grad_l2=float(norm), peak_reserved_bytes=torch.cuda.max_memory_reserved(device), **recent))
        if args.mode == "probe" and step % 2 == 0 and measured_seconds >= PROBE_SECONDS:
            return dict(status="passed", arm=args.arm, physical_batch=micro, effective_batch=EFFECTIVE,
                        measured_updates=measured_steps, seconds=measured_seconds,
                        seconds_per_update=measured_seconds/measured_steps,
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(device), phase="adapter_and_head")
        if args.mode == "train" and step % 100 == 0:
            if digest_frozen(model) != frozen_sha or (step <= UNFREEZE_AFTER and state_sha(head) != head_sha):
                raise RuntimeError("A frozen parameter changed")
            checkpoint = {"model": trainable_state(model), "optimizer": optimizer.state_dict(),
                          "updates": step, "configuration": config, "frozen_sha256": frozen_sha,
                          "head_sha256": state_sha(head), "visual_gradient_check": visual_check,
                          "phase": "adapter_and_head" if head_trainable else "adapter_only"}
            target = args.output / (f"step_{step:04}.pt" if step in (UNFREEZE_AFTER, TOTAL) else "last.pt")
            save_atomic(target, checkpoint)
    if args.mode == "probe":
        raise RuntimeError("Probe did not cover its specified steady-state window")
    return dict(status="passed", updates=TOTAL, seconds=elapsed, physical_batch=micro,
                effective_batch=EFFECTIVE, final_checkpoint_sha256=file_sha256(target),
                frozen_sha256=frozen_sha, head_sha256=state_sha(head), **recent)


@torch.no_grad()
def check_readout(model, sample, device):
    image, rect, _, _ = make_batch([sample], DET_HW, device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        native, _ = model(image, rect, enabled=False)
        adapted, _ = model(image, rect)
    deltas = [float((a["cls"].float()-b["cls"].float()).abs().max()) for a,b in zip(native,adapted,strict=True)]
    if not all(delta>0 for delta in deltas):
        raise RuntimeError("Updated readout did not affect all FPN detection levels")
    return {"all_levels_changed_after_readout_update": True, "max_cls_delta_p3_p4_p5": deltas}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("state", "single"), required=True)
    parser.add_argument("--mode", choices=("probe", "train"), required=True)
    parser.add_argument("--e10", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--vid", type=Path, default=VID_TRAIN)
    parser.add_argument("--det", type=Path, default=DET)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--memory-fraction", type=float, default=.50)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--microbatch", type=int, choices=(1, 2, 4, 8, 16))
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if (args.mode == "train") != (args.probe is not None and args.microbatch is not None):
        parser.error("Training needs an admitted --probe and --microbatch")
    if args.resume and args.mode != "train":
        parser.error("Only the formal train mode supports --resume")
    args.output.mkdir(parents=True, exist_ok=args.resume is not None)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one admitted CUDA GPU")
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    torch.set_num_threads(2)
    weights = base_weights(args.e10)
    vid, det = FourFrames(args.vid), NativeData(args.det, "train")
    schedule = order(vid, det)
    identity = dict(arm=args.arm, revision=args.revision, e10_checkpoint_sha256=E10_SHA,
                    e10_state_sha256=E10_STATE, seed=SEED, relax_steps=RELAX_STEPS if args.arm=="state" else 0,
                    injection="lateral5_before_topdown", hidden_channels=32, visible_hw=list(DET_HW),
                    padded_hw=list(PADDED), total_updates=TOTAL, unfreeze_after=UNFREEZE_AFTER,
                    adapter_lr=ADAPTER_LR, head_lr=HEAD_LR, weight_decay=WEIGHT_DECAY,
                    augmentation={"zoom": list(V62_ZOOM), "crop": list(V62_CROP)},
                    head_training_behavior="eval kernels; weights trainable after 200",
                    clip_norm=GRAD_CLIP_NORM, state_precision="FP32", model_compute="BF16 autocast",
                    effective_batch=EFFECTIVE, ordered_data_sha256=hashlib.sha256(
                        json.dumps(schedule,separators=(",",":")).encode()).hexdigest(),
                    vid=str(args.vid.resolve()), det=str(args.det.resolve()), workers=args.workers,
                    vid_frames_per_clip=4, optimizer_updates_vid_det=[1,1], gpu_memory_fraction=args.memory_fraction)
    atomic_json(args.output/"manifest.json", identity)
    attempts = []
    try:
        if args.mode == "train":
            probe = json.loads(args.probe.read_text())
            if (probe.get("status") != "passed" or probe.get("identity") != identity
                    or probe["seconds"] < PROBE_SECONDS or probe["physical_batch"] < args.microbatch):
                raise ValueError("Probe did not admit this matched training configuration")
            result = run(args, weights, vid, det, schedule, identity, args.microbatch, device)
        else:
            for micro in (16, 8, 4, 2, 1):
                try:
                    result = run(args, weights, vid, det, schedule, identity, micro, device)
                    break
                except torch.cuda.OutOfMemoryError:
                    attempts.append({"physical_batch": micro, "reason": "cuda_oom"})
                    atomic_json(args.output/"memory_attempts.json", attempts)
                gc.collect()
                torch.cuda.empty_cache()
            else:
                raise RuntimeError("No physical batch fits the admitted GPU allocation")
        atomic_json(args.output/"exit.json", result | dict(identity=identity, attempts=attempts))
    except Exception as exc:
        atomic_json(args.output/"exit.json", dict(status="failed", identity=identity,
                    attempts=attempts, error_type=type(exc).__name__, error=str(exc)))
        raise


if __name__ == "__main__":
    main()
