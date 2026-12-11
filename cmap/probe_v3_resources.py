"""Measure disposable V3.0 updates on the frozen COCO resource-probe cohort."""
import argparse
from itertools import cycle, islice
import json
from math import isfinite
from pathlib import Path
from statistics import median
import time

import torch

from project_config import (
    CMAP_COCO_HW, CMAP_V3_DATA, CMAP_V3_EFFECTIVE_BATCH, CMAP_V3_MANIFEST_SHA256,
    CMAP_V3_MIN_HEADROOM, CMAP_V3_PROBE_SHA256, CMAP_V3_SPEED_FLOOR, CMAP_V3_V2_TRAINER_SECONDS, COCO,
    PROBE_SECONDS, SEED,
)
from stage1b.data import file_sha256
from .benchmark_cmap_speed import freeze_inputs
from .coco20k import write_json
from .probe_joint import model_hash
from .runtime_switch import configure_runtime
from .static_data import make_static_batch
from .train_coco20k_pilot import batches, lr_at, raw_finite, seed_all
from .v3_model import V3Model


def configure_resource_runtime():
    # V2's retained trainer setting disables debug fills while keeping
    # deterministic kernels mandatory.
    torch.utils.deterministic.fill_uninitialized_memory = False
    return configure_runtime(True)


@torch.no_grad()
def ledger_valid(details):
    checks = []
    for level in details.values():
        state, valid = level["state"], level["valid"]
        checks.extend((
            torch.isfinite(state.h).all(), torch.isfinite(state.m).all(),
            ((state.m >= 0) & (valid | (state.m == 0))).all(),
            ((state.p >= 0) & (state.p <= 1) & (valid | (state.p == 0))).all(),
            (state.q >= 0).all(), (state.unknown >= 0).all(),
            ((state.q.sum(1, keepdim=True) + state.unknown - valid.float()).abs() < 5e-5).all(),
        ))
    return torch.stack(checks).all()


def update(model, optimizer, ema, stream, step, device, use_mass, accumulation, resident):
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group["lr"] = lr_at(step)
    data_seconds = 0.
    for _ in range(accumulation):
        start = time.perf_counter()
        batch = next(stream)
        if not resident:
            batch = make_static_batch(batch, CMAP_COCO_HW, device, epoch=1, augment=True, seed=SEED)
        data_seconds += time.perf_counter() - start
        images, rect, truth, _ = batch
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw, details = model(images, rect, use_mass=use_mass, return_details="loss")
            loss, _ = model.loss(raw, truth, rect, details, auxiliary=True, return_records=not resident)
        if not bool(loss.detach().isfinite() & raw_finite(raw) & ledger_valid(details)):
            raise FloatingPointError("Nonfinite or invalid V3 loss, prediction or state")
        (loss / accumulation).backward()
        last_loss = loss.detach()
        del raw, details, loss, batch
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    with torch.no_grad():
        if not bool(torch.stack([p.isfinite().all() for p in model.parameters()]).all()):
            raise FloatingPointError("Nonfinite V3 parameters after AdamW")
        torch._foreach_lerp_(ema, list(model.parameters()), .001)
    torch.cuda.synchronize(device)
    return data_seconds, float(last_loss)


@torch.inference_mode()
def inference(model, example, device, use_mass):
    model.eval()
    images, rect, _, _ = example
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(5):
            model(images[:1], rect[:1], use_mass=use_mass)
        samples = []
        for _ in range(20):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            model(images[:1], rect[:1], use_mass=use_mass)
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end))
    return {"batch": 1, "median_model_forward_ms": median(samples)}


def run(args):
    if file_sha256(args.dataset_manifest) != CMAP_V3_MANIFEST_SHA256:
        raise ValueError("COCO dataset manifest differs from the frozen V2/V3 split")
    if file_sha256(args.probe_manifest) != CMAP_V3_PROBE_SHA256:
        raise ValueError("Resource-probe images differ from the frozen V2 cohort")
    if not (args.data / "train2017").is_dir():
        raise ValueError("The resource probe requires unpacked train2017 JPEGs")
    dataset, ordered, image_ids = freeze_inputs(args)
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = dict(status="initializing", arm=args.arm, mode=args.mode, microbatch=args.microbatch,
                   effective_batch=CMAP_V3_EFFECTIVE_BATCH, requested_steady_seconds=args.seconds,
                   input_hw=CMAP_COCO_HW, image_ids=image_ids, formal_optimizer_updates=0,
                   dataset_manifest_sha256=CMAP_V3_MANIFEST_SHA256,
                   probe_manifest_sha256=CMAP_V3_PROBE_SHA256)
    path = args.output / "resource_probe.json"
    write_json(path, receipt)
    try:
        torch.set_num_threads(2)
        receipt["runtime"] = configure_resource_runtime()
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        seed_all()
        free_before, total_memory = torch.cuda.mem_get_info(device)
        properties = torch.cuda.get_device_properties(device)
        receipt["gpu"] = dict(name=properties.name, uuid=str(properties.uuid), torch=str(torch.__version__),
                              total_bytes=total_memory, free_before_bytes=free_before)
        model = V3Model().train()
        receipt["initialization_sha256"] = model_hash(model)
        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr_at(1), weight_decay=.05)
        ema = [p.detach().clone() for p in model.parameters()]
        resident = args.mode == "resident"
        if resident:
            cpu_batches = batches(dataset, ordered, args.microbatch, args.workers)
            stream = cycle([make_static_batch(rows, CMAP_COCO_HW, device, epoch=1, augment=True, seed=SEED)
                            for rows in cpu_batches])
        else:
            order = list(islice(cycle(ordered), 1600 * CMAP_V3_EFFECTIVE_BATCH))
            stream = batches(dataset, order, args.microbatch, args.workers)
        accumulation = CMAP_V3_EFFECTIVE_BATCH // args.microbatch
        use_mass = args.arm == "ON"
        torch.cuda.reset_peak_memory_stats(device)
        receipt["status"] = "running"
        receipt["completed_updates"] = 0
        write_json(path, receipt)
        durations, data_durations = [], []
        # Keep cold start out of the median. Actual update counts include warmup.
        for step in range(1, 1601):
            started = time.perf_counter()
            data_seconds, loss = update(model, optimizer, ema, stream, step, device,
                                        use_mass, accumulation, resident)
            elapsed = time.perf_counter() - started
            receipt.update(completed_updates=step, last_loss=loss)
            if step > 3:
                durations.append(elapsed)
                data_durations.append(data_seconds)
            if step == 1 or step % 10 == 0:
                write_json(path, receipt)
                print(json.dumps(dict(step=step, seconds=elapsed, loss=loss)), flush=True)
            if len(durations) >= 3 and sum(durations) >= args.seconds:
                break
        median_seconds = median(durations)
        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        headroom = (free_before - peak_reserved) / total_memory
        receipt.update(steady_updates=len(durations), steady_seconds=sum(durations),
                       median_update_seconds=median_seconds,
                       images_per_second=CMAP_V3_EFFECTIVE_BATCH / median_seconds,
                       median_input_seconds=median(data_durations),
                       peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved,
                       headroom_fraction=headroom, enough_headroom=headroom >= CMAP_V3_MIN_HEADROOM)
        if not resident and args.microbatch == 4:
            relative_speed = CMAP_V3_V2_TRAINER_SECONDS / median_seconds
            receipt.update(v2_historical_speed_ratio=relative_speed,
                           nominal_speed_floor_met=relative_speed >= CMAP_V3_SPEED_FLOOR)
        example = make_static_batch([dataset[ordered[0]]], CMAP_COCO_HW, device)
        receipt["inference"] = inference(model, example, device, use_mass)
        receipt["status"] = "complete"
        write_json(path, receipt)
    except Exception as error:
        receipt.update(status="blocked", error=f"{type(error).__name__}: {error}")
        write_json(path, receipt)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=COCO)
    parser.add_argument("--dataset-manifest", type=Path, default=CMAP_V3_DATA / "dataset_manifest.json")
    parser.add_argument("--probe-manifest", type=Path, default=CMAP_V3_DATA / "probe_images.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("OFF", "ON"), required=True)
    parser.add_argument("--microbatch", type=int, choices=(16, 8, 4), default=16)
    parser.add_argument("--mode", choices=("trainer", "resident"), default="trainer")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--seconds", type=float, default=PROBE_SECONDS)
    args = parser.parse_args()
    if not isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be positive")
    run(args)


if __name__ == "__main__":
    main()
