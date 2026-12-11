"""Check phase attribution independently with CUDA stream events on matched B4×4."""

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch

from stage1b.data import file_sha256
from . import joint_model, speed_cmap as cmap, speed_profile
from .benchmark_cmap_speed import assert_runtime, build_factory, count_updates, freeze_inputs
from .probe_joint import atomic_json, cleanup, model_hash
from .runtime_switch import configure_runtime


def phase_events(model, callback, device):
    values = defaultdict(list)

    @contextmanager
    def mark(name):
        enter = torch.cuda.Event(enable_timing=True)
        leave = torch.cuda.Event(enable_timing=True)
        started = time.perf_counter()
        enter.record()
        try:
            yield
        finally:
            leave.record()
            values[name].append((enter, leave, (time.perf_counter()-started)*1000))

    token = speed_profile._ACTIVE.set(True)
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(speed_profile,"record_function",mark))
            stack.enter_context(patch.object(joint_model,"split_scope",lambda active,name: mark(name) if active else nullcontext()))
            speed_profile._add_scopes(stack, model)
            torch.cuda.synchronize(device)
            with mark("update.window"):
                callback()
                torch.cuda.synchronize(device)
    finally:
        speed_profile._ACTIVE.reset(token)
    torch.cuda.synchronize(device)
    return {name: dict(calls=len(rows), cpu_scope_wall_ms=sum(x[2] for x in rows),
                       cuda_stream_interval_ms=sum(a.elapsed_time(b) for a,b,_ in rows))
            for name,rows in values.items()}


def run(args):
    begun = time.monotonic()
    prior = json.loads(args.measured.read_text())
    if prior["status"] not in ("complete", "completed_with_blockers") or prior["elapsed_seconds"] > 820:
        raise ValueError("Main run did not leave a bounded budget for a phase attribution check")
    manifest = json.loads(args.manifest.read_text())
    torch.set_num_threads(2)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    runtime = configure_runtime(True)
    assert_runtime(manifest["runtime"])
    parent = json.loads(args.parent.read_text())
    factory, _ = build_factory(Path(parent["path"]), parent, device)
    dataset, order, ids = freeze_inputs(args)
    if ids[:16] != manifest["baseline_image_ids"]:
        raise ValueError("Phase attribution has different training images")
    rows = [dataset[i] for i in order[:16]]
    output = dict(status="running", paths={}, benchmark_only_counts={}, formal_optimizer_updates=0, formal_EMA_updates=0,
        source_sha256=file_sha256(Path(__file__)), comparison_manifest_sha256=file_sha256(args.manifest),
        scope="Supplemental CUDA events, one timed instrumented update per path after one warmup. "
              "Each value is an elapsed interval on the CUDA stream; it includes scheduler gaps. "
              "CPU scopes are elapsed, inclusive call ranges. Both clocks overlap; children can nest, never sum buckets.",
        throughput_measurement=False, A_input="Predecoded native rows, original H2D and guards; JPEG prefetch is in main A only")
    for name in ("A","B"):
        cleanup(device)
        model,opt,ema = factory()
        if model_hash(model) != manifest["parent_checkpoint"]["model_sha256"]:
            raise ValueError("Phase check model is not the frozen parent")
        if name == "A":
            def callback(): cmap.original_update(model,opt,ema,rows,device,False)
        else:
            resident = cmap.resident_batches(rows,device)
            def callback(): cmap.resident_update(model,opt,ema,resident,False)
        with count_updates(output["benchmark_only_counts"],(name,opt,ema)):
            callback()
            output["paths"][name] = dict(profiled_updates=1, warmup_updates=1, scopes=phase_events(model,callback,device))
        del model,opt,ema,callback
        atomic_json(args.output,output)
    if file_sha256(Path(parent["path"])) != parent["sha256"]:
        raise ValueError("The parent checkpoint changed during the phase verification")
    elapsed=time.monotonic()-begun
    output.update(status="complete",elapsed_seconds=elapsed,combined_seconds=prior["elapsed_seconds"]+elapsed,
                  parent_checkpoint_verified_after=True)
    atomic_json(args.output,output)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("measured", "manifest", "parent", "data", "dataset-manifest", "probe-manifest", "output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--device",default="cuda:0")
    run(parser.parse_args())
