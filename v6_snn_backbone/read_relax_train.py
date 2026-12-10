"""Single-device T1 throughput probe and 100-update functional check."""

import argparse
import gc
import json
from pathlib import Path
import time

import torch

from project_config import DET, GRAD_CLIP_NORM, SEED, V62_CROP, V62_ZOOM, VID_TRAIN
from stage1b.data import file_sha256
from stage1b.fast.runner import atomic_json, save_atomic, state_sha
from v3.data import NativeData, make_batch
from v6_snn_backbone.v62_loss import detection_loss
from v6_snn_backbone.v7_data import Clips, Replay, epoch_groups, loader
from v6_snn_backbone.v7_model import Model

from .read_relax_model import FullReadP5

EFFECTIVE = 16
UPDATES = 100
PROBE_SECONDS = 120


class FourFrames:
    def __init__(self, root):
        self.data = Clips(root)
        self.starts = [(name, first) for name, first, last in self.data.pairs
                       if last == first + 3 and
                       all(i in self.data.frames[name] and i in self.data.annotations[name]
                           for i in range(first, last + 1))]
        if not self.starts:
            raise ValueError("No consecutive four-frame annotated training clips")

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        name, first = self.starts[index]
        clip_id = f"{name}/{first}/{first + 3}"
        return tuple(self.data.frame(name, frame, index, clip_id) for frame in range(first, first + 4))


def plan(vid, det, micro):
    count = min(len(vid), len(det)) // EFFECTIVE * EFFECTIVE
    if count < UPDATES // 2 * EFFECTIVE:
        raise ValueError("Insufficient training rows for the balanced functional run")
    epoch = 0
    while True:
        epoch += 1
        temporal = epoch_groups(len(vid), count, EFFECTIVE, epoch, "t1_vid")
        replay = epoch_groups(len(det), count, EFFECTIVE, epoch, "t1_det")
        for pair in zip(temporal, replay, strict=True):
            for kind, group in enumerate(pair):
                for start in range(0, EFFECTIVE, micro):
                    yield [(kind, i) for i in group[start:start + micro]]


def batch_loss(model, batch, device):
    options = dict(epoch=1, augment=True, augmentation=dict(zoom=V62_ZOOM, crop=V62_CROP))
    rows = list(batch)
    frame_rows = zip(*rows, strict=True) if batch.temporal else (rows,)
    data = [make_batch(group, model.canvas_hw, device, **options) for group in frame_rows]
    if batch.temporal and (len(data) != 4 or any(frame[3] != data[0][3] for frame in data[1:])):
        raise ValueError("Four-frame VID observations must share one geometry per clip")
    state, losses = None, []
    for image, rects, targets, _ in data:
        raw, state = model(image, rects, state)
        losses.append(detection_loss(raw, targets, rects)[0])
    return torch.stack(losses).mean(), len(data)


def run(args, checkpoint, vid, det, device, micro):
    torch.manual_seed(SEED)
    detector = Model()
    detector.load_state_dict(checkpoint["ema"], strict=True)
    model = FullReadP5(detector, tuple(args.canvas), relax_steps=1).to(device).train()
    trainable = {name: parameter for name, parameter in model.named_parameters()
                 if parameter.requires_grad}
    initial_sha = state_sha(trainable)
    optimizer = torch.optim.AdamW(trainable.values(), lr=args.lr)
    reader = iter(loader(Replay(vid, det), plan(vid, det, micro), args.workers, True))
    torch.cuda.reset_peak_memory_stats(device)
    updates, counts = 0, [0, 0]
    pair_losses = torch.zeros(2, device=device)
    curve = []
    warmup_updates = 2 if args.mode == "probe" else 0
    started = time.monotonic()
    while True:
        source = updates % 2
        optimizer.zero_grad(set_to_none=True)
        loss_total = torch.zeros((), device=device)
        for _ in range(EFFECTIVE // micro):
            batch = next(reader)
            if batch.temporal != (source == 0) or len(batch) != micro:
                raise RuntimeError("Ordered loader returned an unexpected source or microbatch")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, frames = batch_loss(model, batch, device)
            (loss * (micro / EFFECTIVE)).backward()
            loss_total += loss.detach() * (micro / EFFECTIVE)
            counts[source] += micro * frames
        gradient = torch.nn.utils.clip_grad_norm_(trainable.values(), GRAD_CLIP_NORM,
                                                 error_if_nonfinite=True)
        optimizer.step()
        pair_losses[source] = loss_total
        updates += 1
        if updates % 2 == 0:
            torch.cuda.synchronize(device)
            if updates == warmup_updates:
                # Exclude the first real VID/DET pair from steady throughput.
                counts = [0, 0]
                started = time.monotonic()
                continue
            elapsed = time.monotonic() - started
            receipt = dict(mode=args.mode, updates=updates, warmup_updates=warmup_updates,
                           physical_batch=micro, effective_batch=EFFECTIVE,
                           accumulation=EFFECTIVE // micro, seconds=elapsed,
                           processed_images_per_second=sum(counts) / elapsed,
                           processed_images_vid_det=counts,
                           loss_vid_det=pair_losses.tolist(), last_grad_norm=float(gradient),
                           peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
            atomic_json(args.output / "progress.json", receipt)
            curve.append(receipt | {"processed_images_vid_det": counts.copy()})
            if ((args.mode == "probe" and elapsed >= PROBE_SECONDS)
                    or (args.mode == "functional" and updates == UPDATES)):
                if state_sha(model.detector.state_dict()) != args.state_sha256:
                    raise RuntimeError("Frozen detector tensors changed")
                trained = {name: parameter.detach().cpu() for name, parameter in trainable.items()}
                trained_sha = state_sha(trained)
                if trained_sha == initial_sha:
                    raise RuntimeError("No T1 parameters changed")
                receipt.update(initial_trainable_sha256=initial_sha,
                               trained_state_sha256=trained_sha)
                atomic_json(args.output / "curve.json", curve)
                if args.mode == "functional":
                    weight = args.output / "read_relax_t1.pt"
                    save_atomic(weight, {"model": trained, "updates": updates,
                                         "v7_state_sha256": args.state_sha256,
                                         "canvas": tuple(args.canvas)})
                    receipt["checkpoint_sha256"] = file_sha256(weight)
                return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("probe", "functional"), required=True)
    p.add_argument("--checkpoint", type=Path, required=True, help="Committed V7 E10 resume.pt")
    p.add_argument("--checkpoint-sha256", required=True)
    p.add_argument("--state-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--probe", type=Path, help="Completed probe exit.json for functional mode")
    p.add_argument("--vid", type=Path, default=VID_TRAIN)
    p.add_argument("--det", type=Path, default=DET)
    p.add_argument("--canvas", nargs=2, type=int, default=(384, 640))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args()
    if (args.mode == "functional") != (args.probe is not None):
        p.error("Only functional mode requires --probe")
    args.output.mkdir(parents=True, exist_ok=False)
    identity = dict(checkpoint_sha256=args.checkpoint_sha256, state_sha256=args.state_sha256,
                    epoch=10, source_updates=2000, canvas=list(args.canvas), workers=args.workers,
                    lr=args.lr, vid=str(args.vid.resolve()), det=str(args.det.resolve()))
    attempts = []
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("Expose one admitted GPU through CUDA_VISIBLE_DEVICES")
        device = torch.device("cuda:0")
        gpu = torch.cuda.get_device_name(device)
        if "5090" not in gpu:
            raise ValueError("The throughput probe requires one RTX 5090")
        identity["gpu"] = gpu
        if file_sha256(args.checkpoint) != args.checkpoint_sha256:
            raise ValueError("Unexpected V7 E10 checkpoint bytes")
        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if (ck.get("epoch"), ck.get("updates")) != (10, 2000) or state_sha(ck["ema"]) != args.state_sha256:
            raise ValueError("Expected committed V7 E10 EMA state")
        if ck.get("identity", {}).get("architecture") != "v7":
            raise ValueError("Expected V7 checkpoint identity")
        vid, det = FourFrames(args.vid), NativeData(args.det, "train")
        if args.probe is not None:
            probe = json.loads(args.probe.read_text())
            micro = probe.get("physical_batch")
            if (probe.get("status") != "passed" or probe.get("mode") != "probe"
                    or probe.get("seconds", 0) < PROBE_SECONDS or probe.get("identity") != identity
                    or micro not in (16, 8)):
                raise ValueError("Functional mode requires the matching completed 120 s probe")
            result = run(args, ck, vid, det, device, micro)
        else:
            try:
                result = run(args, ck, vid, det, device, 16)
            except torch.cuda.OutOfMemoryError:
                attempts.append(dict(physical_batch=16, status="cuda_oom"))
            if attempts:
                gc.collect()
                torch.cuda.empty_cache()
                result = run(args, ck, vid, det, device, 8)
        atomic_json(args.output / "exit.json",
                    dict(result, status="passed", identity=identity, attempts=attempts))
    except Exception as exc:
        atomic_json(args.output / "exit.json", dict(status="failed", mode=args.mode, identity=identity,
                    attempts=attempts, error_type=type(exc).__name__, error=str(exc)))
        raise


if __name__ == "__main__":
    main()
