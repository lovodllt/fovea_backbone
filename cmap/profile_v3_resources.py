"""Attribute one real CMAP V3 resource-probe update after warmup."""

import argparse
from contextlib import ExitStack
from itertools import cycle, islice
from pathlib import Path
import time
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from project_config import (
    CMAP_COCO_HW,
    CMAP_V3_DATA,
    CMAP_V3_EFFECTIVE_BATCH,
    CMAP_V3_MANIFEST_SHA256,
    CMAP_V3_PROBE_SHA256,
    COCO,
    SEED,
)
from stage1b.data import file_sha256

from . import probe_v3_resources as probe
from .probe_joint import model_hash
from .speed_profile import _summarize, _timing, _wrapped


def observed_input(stream):
    while True:
        with record_function("update.input_wait"):
            batch = next(stream, None)
        if batch is None:
            return
        yield batch


def capture(model, callback, device):
    cuda = device.type == "cuda"
    activities = [ProfilerActivity.CPU]
    if cuda:
        activities.append(ProfilerActivity.CUDA)
        torch.cuda.synchronize(device)
    scopes = (
        (model, "forward", "update.forward"),
        (model, "loss", "update.loss"),
        (probe, "make_static_batch", "update.data_prepare_h2d"),
        (probe, "ledger_valid", "update.ledger_checks"),
        (torch.autograd, "backward", "update.backward"),
        (torch.nn.utils, "clip_grad_norm_", "update.gradient_clip"),
        (torch, "_foreach_lerp_", "update.ema"),
    )
    with profile(activities=activities, profile_memory=True, record_shapes=False) as observed:
        with ExitStack() as stack:
            stack.enter_context(patch.object(model, "profile_scopes", True))
            for obj, name, scope in scopes:
                stack.enter_context(patch.object(obj, name, _wrapped(getattr(obj, name), scope)))
            started = time.perf_counter()
            with record_function("update.window"):
                result = callback()
            wall_ms = (time.perf_counter() - started) * 1000
    summary = _summarize(observed, cuda)
    backward = [row for row in observed.key_averages()
                if row.key.startswith("autograd::engine::evaluate_function: ")]
    backward.sort(key=lambda row: row.device_time_total if cuda else row.cpu_time_total, reverse=True)
    return result, dict(
        profiled_window_wall_ms=wall_ms,
        top_backward_nodes={row.key.removeprefix("autograd::engine::evaluate_function: "): _timing(row, cuda)
                            for row in backward[:12]},
        **summary,
    )


def run(args):
    if file_sha256(args.dataset_manifest) != CMAP_V3_MANIFEST_SHA256:
        raise ValueError("COCO dataset manifest differs from the frozen V2/V3 split")
    if file_sha256(args.probe_manifest) != CMAP_V3_PROBE_SHA256:
        raise ValueError("Resource-probe images differ from the frozen V2 cohort")
    if not (args.data / "train2017").is_dir():
        raise ValueError("The resource profiler requires unpacked train2017 JPEGs")
    dataset, ordered, image_ids = probe.freeze_inputs(args)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "profile.json"
    accumulation = CMAP_V3_EFFECTIVE_BATCH // args.microbatch
    profiled_step = args.warmup + 1
    image_order = list(islice(cycle(image_ids), profiled_step * CMAP_V3_EFFECTIVE_BATCH))
    receipt = dict(
        status="initializing", arm=args.arm, mode=args.mode, microbatch=args.microbatch,
        accumulation=accumulation, effective_batch=CMAP_V3_EFFECTIVE_BATCH,
        input_hw=CMAP_COCO_HW, image_ids=image_ids, profile_image_ids=image_order[-CMAP_V3_EFFECTIVE_BATCH:],
        warmup_updates=0, profiled_updates=0, formal_optimizer_updates=0, formal_EMA_updates=0,
        throughput_measurement=False, dataset_manifest_sha256=CMAP_V3_MANIFEST_SHA256,
        probe_manifest_sha256=CMAP_V3_PROBE_SHA256,
        profiler_source_sha256=file_sha256(Path(__file__)),
        update_source_sha256=file_sha256(Path(probe.__file__)),
        timing_scope="Inclusive phase timings may nest. CPU elapsed time and associated CUDA kernel time overlap. "
                     "Allocator deltas are event attribution. Use the normal resource probe for throughput and peak memory.",
    )
    probe.write_json(path, receipt)
    try:
        torch.set_num_threads(2)
        receipt["runtime"] = probe.configure_resource_runtime()
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        properties = torch.cuda.get_device_properties(device)
        receipt["gpu"] = dict(name=properties.name, uuid=str(properties.uuid), torch=str(torch.__version__))
        probe.seed_all()
        model = probe.V3Model().train()
        receipt["initialization_sha256"] = model_hash(model)
        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=probe.lr_at(1), weight_decay=.05)
        ema = [param.detach().clone() for param in model.parameters()]
        resident = args.mode == "resident"
        if resident:
            batches = probe.batches(dataset, ordered, args.microbatch, args.workers)
            stream = cycle([probe.make_static_batch(rows, CMAP_COCO_HW, device, epoch=1, augment=True, seed=SEED)
                            for rows in batches])
        else:
            order = list(islice(cycle(ordered), profiled_step * CMAP_V3_EFFECTIVE_BATCH))
            stream = probe.batches(dataset, order, args.microbatch, args.workers)

        def one_update(step, inputs):
            return probe.update(model, optimizer, ema, inputs, step, device, args.arm == "ON", accumulation, resident)

        receipt["status"] = "warming_up"
        probe.write_json(path, receipt)
        for step in range(1, profiled_step):
            one_update(step, stream)
            receipt["warmup_updates"] = step
        receipt["status"] = "profiling"
        probe.write_json(path, receipt)
        result, summary = capture(model, lambda: one_update(profiled_step, observed_input(stream)), device)
        data_seconds, last_loss = result
        receipt.update(summary, status="complete", profiled_updates=1, profiled_step=profiled_step,
                       input_wall_ms=1000 * data_seconds, last_microbatch_loss=last_loss)
        probe.write_json(path, receipt)
    except Exception as error:
        receipt.update(status="blocked", error=f"{type(error).__name__}: {error}")
        probe.write_json(path, receipt)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=COCO)
    parser.add_argument("--dataset-manifest", type=Path, default=CMAP_V3_DATA / "dataset_manifest.json")
    parser.add_argument("--probe-manifest", type=Path, default=CMAP_V3_DATA / "probe_images.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("OFF", "ON"), required=True)
    parser.add_argument("--microbatch", type=int, choices=(16, 8, 4), default=4)
    parser.add_argument("--mode", choices=("trainer", "resident"), default="trainer")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--warmup", type=int, choices=(1, 2, 3), default=3)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
