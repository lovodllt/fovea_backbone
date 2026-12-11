"""Bounded, disposable CMAP/YOLO training-speed comparison on one RTX 5090."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import torch

from project_config import CMAP_COCO_CLASSES, CMAP_COCO_HW, SEED
from stage1b.data import file_sha256
from .coco20k import CocoRows
from .joint_model import JointModel
from .probe_joint import atomic_json, cleanup, memory, model_hash, system_evidence
from .runtime_switch import configure_runtime, runtime_settings


BASELINE = dict(microbatch=4, accumulation=4, effective_batch=16, checkpoint_blocks=False)
MIN_HEADROOM = .15
BUDGET_SECONDS = 870


@contextmanager
def utilization(uuid, out):
    """Outside the timed update, ask NVML for brief whole-device samples."""
    with tempfile.TemporaryFile(mode="w+") as buffer:
        query = subprocess.Popen(["nvidia-smi", "--id", uuid,
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,temperature.gpu,power.draw,clocks.sm",
            "--format=csv,noheader,nounits", "--loop-ms=500"], stdout=buffer, stderr=subprocess.DEVNULL)
        try:
            yield
        finally:
            if query.poll() is None:
                query.terminate()
            query.wait(timeout=5)
            buffer.seek(0)
            vals = [[] for _ in range(6)]
            for row in buffer:
                for group, field in zip(vals, row.strip().split(",")):
                    try:
                        group.append(float(field))
                    except ValueError:
                        continue
            for name, group in zip(("gpu_busy_pct", "memory_controller_busy_pct", "device_memory_mib", "temperature_c",
                                    "board_power_w", "sm_clock_mhz"), vals, strict=True):
                out[name] = dict(samples=len(group), mean=statistics.mean(group), median=statistics.median(group),
                                 max=max(group)) if group else None
            out["scope"] = "Whole-device nvidia-smi samples every 0.5 s across the path, including its warmup"


def build_factory(path, receipt, device, *, arm="OFF", restore_parent_rng=False):
    if file_sha256(path) != receipt["sha256"]:
        raise ValueError("The parent checkpoint hash differs from the frozen pilot")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["step"] != 1000 or payload["identity"]["arm"] != arm or payload["exposure_cursor"] != 16000:
        raise ValueError(f"Expected the original current {arm} Step 1000 weights, AdamW and EMA")

    def factory(checkpoint_blocks=False):
        model = JointModel(num_classes=CMAP_COCO_CLASSES,checkpoint_blocks=checkpoint_blocks).to(device).train()
        model.load_state_dict(payload["model"], strict=True)
        optim = torch.optim.AdamW(model.parameters(),lr=3e-4,betas=(.9,.999),eps=1e-8,weight_decay=.05)
        # Non-capturable AdamW step counters can stay on the CPU and keep the
        # original storage on load. Every disposable copy must own its steps.
        optim.load_state_dict(deepcopy(payload["optimizer"]))
        ema = [param.detach().to(device, copy=True) for param in payload["ema"]]
        if restore_parent_rng:
            from .train_coco20k_pilot import restore_rng
            restore_rng(payload["rng"])
        return model, optim, ema
    return factory, payload["identity"]


def freeze_inputs(args):
    from PIL import Image
    data = CocoRows(args.data, args.dataset_manifest, "train20k")
    frozen = json.loads(args.probe_manifest.read_text())["splits"]["train20k"]
    if len(frozen) != 32:
        raise ValueError("Expected the existing frozen 32 training images")
    selection = [*frozen[::2], *frozen[1::2]]
    indices = {row["image_id"]: index for index, row in enumerate(data.rows)}
    ordered = []
    for row in selection:
        index = indices[row["image_id"]]
        original = data.rows[index]
        if file_sha256(data.store.folder / original["file_name"]) != row["image_sha256"]:
            raise ValueError(f"PNG/JPEG bytes differ at {row['image_id']}")
        with Image.open(data.store.folder / original["file_name"]) as img:
            if img.size != (original["width"], original["height"]):
                raise ValueError(f"Image dimensions differ at {row['image_id']}")
        ordered.append(index)
    return data, ordered, [row["image_id"] for row in selection]


def versions(args, identity, parent, parent_model_sha, img_ids, runtime, device):
    root = Path(__file__).resolve().parents[1]
    paths = ["cmap/benchmark_cmap_speed.py", "cmap/joint_model.py", "cmap/joint_state.py", "cmap/static_detector.py",
             "cmap/coco_bbox.py", "cmap/static_data.py", "cmap/train_coco20k_pilot.py", "cmap/speed_cmap.py",
             "cmap/speed_profile.py", "cmap/speed_yolo.py", "cmap/runtime_switch.py", "v3/data.py", "v3/detector.py"]
    changes = {"cmap/joint_model.py", "cmap/static_detector.py"}
    for file, expected in identity["model_source_sha256"].items():
        if file_sha256(root/file) != expected and file not in changes:
            raise ValueError(f"Original training implementation changed at {file}")
    source_sha = {file:file_sha256(root/file) for file in paths}
    if source_sha != json.loads(args.sources.read_text()):
        raise ValueError("5090 checkout does not match the committed benchmark sources")
    return dict(schema="cmap_v2_bounded_training_speed", device=torch.cuda.get_device_name(device),
        torch=str(torch.__version__), cuda=torch.version.cuda, python=sys.version.split()[0],
        input_hw=CMAP_COCO_HW, formal_optimizer_updates=0, formal_EMA_updates=0, benchmark_only=True,
        parent_checkpoint=dict(parent, model_sha256=parent_model_sha, arm="OFF"), baseline=BASELINE,
        dataset_manifest_sha256=file_sha256(args.dataset_manifest), probe_manifest_sha256=file_sha256(args.probe_manifest),
        ordered_real_images=img_ids, baseline_image_ids=img_ids[:16], transforms="Original epoch-1 native letterbox and flip",
        runtime=runtime, environment=system_evidence(), min_headroom_fraction=MIN_HEADROOM,
        source_sha256=source_sha, parent_training_source_sha256=identity["model_source_sha256"], command=sys.argv,
        loss_path_delta="Opt-in record suppression on B; A retains original loss and diagnostics by default",
        context="A/B restore the same model, AdamW moments and EMA. YOLO starts from native YAML random weights.")


def timed_callback(callback, device, warmup, repeats):
    def sync():
        torch.cuda.synchronize(device)
    count = 0
    clean = memory(device)
    torch.cuda.reset_peak_memory_stats(device)
    for i in range(warmup):
        callback()
        count += 1
    sync()
    warm = memory(device)
    begin = time.perf_counter()
    for i in range(repeats):
        callback()
        count += 1
    sync()
    elapsed = time.perf_counter()-begin
    peak = memory(device)
    margin = min(peak["device_free"], clean["device_free"]+clean["reserved"]-peak["peak_reserved"])
    return dict(status="complete", warmup_updates=warmup, timed_updates=repeats, wall_seconds=elapsed,
                seconds_per_update=elapsed/repeats, sample_count=16*repeats, images_per_second=16*repeats/elapsed,
                peak_allocated_bytes=peak["peak_allocated"], peak_reserved_bytes=peak["peak_reserved"],
                minimum_headroom_fraction=max(0.,margin/clean["device_total"]), warmup_memory=warm,
                temporary_optimizer_updates=count, temporary_EMA_updates=count)


def assert_runtime(runtime):
    if runtime_settings() != runtime:
        raise ValueError("An auxiliary path changed the actual CUDA numerical settings")


@contextmanager
def count_updates(book, *trials):
    """Count actual disposable calls, including completed steps in a failed path."""
    ema_fn = torch._foreach_lerp_
    records = [(book.setdefault(name, {"optimizer":0,"EMA":0}), optimizer, ema) for name, optimizer, ema in trials]
    def counter(record):
        def increment(*_):
            record["optimizer"] += 1
        return increment
    hooks = [optimizer.register_step_post_hook(counter(record)) for record, optimizer, _ in records]
    def ema_update(first, *args, **kwargs):
        result = ema_fn(first, *args, **kwargs)
        for record, _, ema in records:
            if first is ema:
                record["EMA"] += 1
        return result
    try:
        with patch.object(torch,"_foreach_lerp_",ema_update):
            yield
    finally:
        for hook in hooks:
            hook.remove()


def timed_jpegs(dataset, indices, image_ids, iterations):
    from .train_coco20k_pilot import batches
    loader = batches(dataset, indices*iterations, size=4, workers=4)
    for step, rows in enumerate(loader):
        offset = (step % 4)*4
        if [row["image_id"] for _, row in rows] != image_ids[offset:offset+4]:
            raise ValueError("Native JPEG prefetch changed the comparison order")
        yield rows


def run(args):
    from . import speed_cmap as cmap
    from . import speed_yolo as yolo
    from .speed_profile import profile_update

    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    runtime = configure_runtime(True)
    if "5090" not in torch.cuda.get_device_name(device) or not torch.cuda.is_bf16_supported():
        raise ValueError("This comparison requires the frozen RTX 5090 BF16 environment")
    uuid = runtime["cuda_visible_devices"]
    if not uuid or not uuid.startswith("GPU-") or "," in uuid:
        raise ValueError("Bind the single reference card by UUID before launching")
    parent = json.loads(args.parent.read_text())
    checkpoint = Path(parent["path"])
    factory, identity = build_factory(checkpoint,parent,device)
    if (identity["runtime"] != runtime or identity["dataset_manifest_sha256"] != file_sha256(args.dataset_manifest)
            or json.loads(args.dataset_manifest.read_text())["probe_manifest_sha256"] != file_sha256(args.probe_manifest)):
        raise ValueError("Runtime or sampled input contract differs from the original pilot")
    dataset, order, ids = freeze_inputs(args)
    rows = [dataset[i] for i in order]
    first = rows[:16]
    model, optimizer, ema = factory()
    baseline_hash = model_hash(model)
    if baseline_hash != parent["current_model_sha256"]:
        raise ValueError("Model payload is not the current OFF endpoint")
    manifest = versions(args, identity, parent, baseline_hash, ids, runtime, device)
    manifest["cmap_training_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    del model, optimizer, ema
    cleanup(device)
    manifest["status"] = "running"
    atomic_json(args.output/"speed_manifest.json",manifest)
    receipt = dict(status="running", formal_optimizer_updates=0, formal_EMA_updates=0,
                   paths={}, capacity_trials={}, parity={}, benchmark_only_counts={})
    profiles = {}
    def flush():
        book = receipt["benchmark_only_counts"]
        receipt["benchmark_optimizer_updates"] = sum(trial["optimizer"] for trial in book.values())
        receipt["benchmark_EMA_updates"] = sum(trial["EMA"] for trial in book.values())
        receipt["elapsed_seconds"] = time.monotonic()-start
        atomic_json(args.output/"training_speed.json",receipt)
        atomic_json(args.output/"profile_summary.json",profiles)

    def attempt(name, callback, container):
        state = container[name] = {"status":"running"}
        flush()
        print(name, "running", flush=True)
        try:
            cleanup(device)
            state.update(callback())
        except torch.cuda.OutOfMemoryError as error:
            state.update(status="oom", error=str(error).splitlines()[0], memory=memory(device))
        except (RuntimeError, ValueError, AssertionError, FloatingPointError, ImportError, KeyError, TypeError, OSError) as error:
            state.update(status="blocked", error=f"{type(error).__name__}: {error}")
        finally:
            flush()
        print(name, state.get("status"), state.get("images_per_second"), flush=True)
        return state

    def parity():
        a, b = factory(), factory()
        with count_updates(receipt["benchmark_only_counts"],("parity_A",a[1],a[2]),("parity_B",b[1],b[2])):
            result = cmap.paired_parity(*a,*b,first,device,False)
        return dict(status="complete",**result)

    def cmap_path(name):
        model, opt, ema = factory()
        loader = timed_jpegs(dataset, order[:16], ids[:16], args.warmup+args.repeats) if name=="A" else None
        telem={}
        with count_updates(receipt["benchmark_only_counts"],(name,opt,ema)),utilization(uuid,telem):
            results = cmap.measure(model,opt,ema,first,device,False,path=name,
                                   warmup=args.warmup,repeats=args.repeats,loader=loader)
        if loader is not None:
            loader.close()
        assert_runtime(runtime)
        return dict(results,status="complete",utilization=telem,
                    input_source="Native JPEG from ordered pinned prefetch, repeating warmed files" if name=="A" else
                                 "Identical preprocessed microbatches resident before timing")

    def reference():
        ref = yolo.build_reference(device,SEED,site_packages=args.yolo_site_packages,config_dir=args.output/"yolo_settings")
        manifest["reference_yolo"] = ref.metadata
        atomic_json(args.output/"speed_manifest.json",manifest)
        assert_runtime(runtime)
        data = yolo.prepare_batches(cmap.resident_batches(first,device))
        opt, ema = yolo.optimizer_ema(ref)
        telem, last = {}, {}
        def update():
            last.update(yolo.update(ref,data,opt,ema))
        with count_updates(receipt["benchmark_only_counts"],("Y",opt,ema)),utilization(uuid,telem):
            update()
            check = yolo.validate_update(ref,last)
            # This separately validated live BF16 update is not part of throughput.
            result = timed_callback(update,device,args.warmup,args.repeats)
            after = yolo.validate_update(ref,last)
        assert_runtime(runtime)
        return dict(result,reference=ref.metadata,validation_before=check,validation_after=after,utilization=telem,
                    microbatch=4,accumulation=4,effective_batch=16,checkpoint_blocks=False)

    def structural_profile(name):
        model,opt,ema = factory()
        if name=="A":
            def update(): cmap.original_update(model,opt,ema,first,device,False)
        else:
            resident = cmap.resident_batches(first,device)
            def update(): cmap.resident_update(model,opt,ema,resident,False)
        with count_updates(receipt["benchmark_only_counts"],(f"profile_{name}",opt,ema)):
            update()
            return profile_update(model,update,device)

    def capacity(microbatch, accumulation, ckpt, key):
        model,opt,ema = factory(checkpoint_blocks=ckpt)
        telem={}
        with count_updates(receipt["benchmark_only_counts"],(key,opt,ema)),utilization(uuid,telem):
            result = cmap.capacity(model,opt,ema,rows[:microbatch*accumulation],device,False,
                                   microbatch=microbatch,accumulation=accumulation,warmup=2,repeats=5)
        measured = result.get("mean_timed_seconds")
        return dict(result,utilization=telem,images_per_second=microbatch*accumulation/measured if measured else None,
                    comparison_scope="Additional batch/activation memory engineering trial; no learning comparison")

    parity_result = attempt("A_B_one_update",parity,receipt["parity"])
    attempt("A",lambda:cmap_path("A"),receipt["paths"])
    passed = parity_result.get("passed",False)
    if passed:
        attempt("B",lambda:cmap_path("B"),receipt["paths"])
    else:
        receipt["paths"]["B"] = dict(status="blocked_parity")
    attempt("Y",reference,receipt["paths"])
    for name in ("B","A"):
        if receipt["paths"].get(name,{}).get("status")=="complete" and time.monotonic()-start<BUDGET_SECONDS-210:
            attempt(name,lambda:structural_profile(name),profiles)
    trials = {False: ((5,4),(6,4),(7,4)), True: ((16,1),(20,1),(24,1))}
    if passed:
        for checkpoint_blocks, shape_list in trials.items():
            for microbatch, accumulation in shape_list:
                key=f"B{microbatch}x{accumulation}_{'checkpoint' if checkpoint_blocks else 'no_checkpoint'}"
                if time.monotonic()-start>BUDGET_SECONDS-50:
                    receipt["capacity_trials"][key]=dict(status="not_run_time_budget")
                    break
                state=attempt(key,lambda:capacity(microbatch,accumulation,checkpoint_blocks,key),receipt["capacity_trials"])
                if state["status"]!="complete":
                    break
    assert_runtime(runtime)
    if file_sha256(checkpoint)!=parent["sha256"]:
        raise ValueError("The parent checkpoint changed during the benchmark")
    manifest.update(status="complete",parent_checkpoint_verified_after=True,end_environment=system_evidence())
    atomic_json(args.output/"speed_manifest.json",manifest)
    receipt["status"]="complete" if all(path["status"]=="complete" for path in receipt["paths"].values()) else "completed_with_blockers"
    flush()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","data","dataset-manifest","probe-manifest","sources","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--yolo-site-packages",type=Path)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--warmup",type=int,default=10)
    parser.add_argument("--repeats",type=int,default=40)
    run(parser.parse_args())
