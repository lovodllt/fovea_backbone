"""Execute the fixed R0→R3 CMAP engineering gate; never write training state."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import sys
import time

import torch
from torch.utils import deterministic

from project_config import SEED
from stage1b.data import file_sha256
from . import speed_cmap as cmap
from . import speed_yolo as yolo
from .benchmark_cmap_speed import (assert_runtime, build_factory, count_updates, freeze_inputs, timed_callback,
                                   timed_jpegs, utilization)
from .check_hg_merge import cpu_audit, microbenchmark
from .check_runtime_switch import local_checks
from .joint_state import RegionRead
from .optimization_attribution import attribute_update
from .optimization_numeric import compare_loss_edges, compare_update
from .probe_joint import atomic_json, cleanup, model_hash, system_evidence
from .runtime_switch import configure_runtime, runtime_settings


@dataclass(frozen=True)
class Variant:
    fill: bool = True
    merged_hg: bool = False
    reuse_loss_indices: bool = False


REFERENCE = Variant()
FLOOR = .15
WARMUP = 10
REPEATS = 40
MAX_SECONDS = 1800


@contextmanager
def only_fill(enabled):
    previous = deterministic.fill_uninitialized_memory
    deterministic.fill_uninitialized_memory = enabled
    try:
        yield
    finally:
        deterministic.fill_uninitialized_memory = previous


def configured(factory, variant):
    model, optimizer, ema = factory()
    model.head.loss_index_reuse = variant.reuse_loss_indices
    for region in (layer for layer in model.modules() if isinstance(layer, RegionRead)):
        region.merged_k4 = variant.merged_hg
    return model, optimizer, ema


def hashes(path):
    root = Path(__file__).resolve().parents[1]
    wanted = json.loads(path.read_text())
    actual = {name: file_sha256(root/name) for name in wanted}
    if wanted != actual:
        raise ValueError(f"Fixed deployed code differs at {[key for key in wanted if wanted[key] != actual[key]]}")
    return actual


def run(args):
    if not 0 <= args.prior_measurement_seconds < MAX_SECONDS:
        raise ValueError("Prior GPU measurement time is outside the shared cap")
    start = time.monotonic()-args.prior_measurement_seconds
    args.output.mkdir(parents=True,exist_ok=False)
    before_sources=hashes(args.sources)
    limit = lambda: MAX_SECONDS - (time.monotonic()-start)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    device=torch.device(args.device)
    torch.cuda.set_device(device)
    deterministic.fill_uninitialized_memory=True
    baseline_runtime=configure_runtime(True)
    uuid=baseline_runtime["cuda_visible_devices"]
    if not uuid or not uuid.startswith("GPU-") or "," in uuid or "5090" not in torch.cuda.get_device_name(device):
        raise ValueError("Only the frozen single RTX 5090 is supported")
    with only_fill(False):
        reduced_runtime=runtime_settings()
    if {k for k in baseline_runtime if baseline_runtime[k]!=reduced_runtime[k]}!={"fill_uninitialized_memory"}:
        raise ValueError("Runtime ablation may change only fill_uninitialized_memory")
    original=json.loads(args.prior_manifest.read_text())
    original_results=json.loads(args.prior_speed.read_text())
    parent=json.loads(args.parents.read_text())
    data, order, ids=freeze_inputs(args)
    if (original["baseline_image_ids"]!=ids[:16] or original["dataset_manifest_sha256"]!=file_sha256(args.dataset_manifest)
            or original["probe_manifest_sha256"]!=file_sha256(args.probe_manifest) or original["runtime"]!=baseline_runtime):
        raise ValueError("Input or runtime differs from the frozen B4×4 benchmark")
    factories={}
    for arm in ("OFF","ON"):
        p=parent[arm]
        factory,_=build_factory(Path(p["path"]),p,device,arm=arm,restore_parent_rng=True)
        model,optimizer,ema=factory()
        if model_hash(model)!=p["current_model_sha256"]:
            raise ValueError(f"The parent {arm} model hash differs")
        factories[arm]=factory
        del model,optimizer,ema
    cleanup(device)
    rows=[data[i] for i in order[:16]]
    original_rows=tuple(rows)
    resident=cmap.resident_batches(rows,device)
    counters={}
    numeric={"formal_optimizer_updates":0,"formal_EMA_updates":0,"variants":{}}
    rates={"status":"running","R":{},"A_final":None,"Y_final":None}
    traces={}
    attribution={}
    manifest=dict(schema="cmap_v2_bounded_equivalent_optimizations",status="running",device=torch.cuda.get_device_name(device),
        torch=str(torch.__version__),cuda=torch.version.cuda,software_python=sys.version.split()[0],
        rows=ids[:16], dataset_manifest_sha256=file_sha256(args.dataset_manifest), probe_manifest_sha256=file_sha256(args.probe_manifest),
        prior_benchmark_manifest_sha256=file_sha256(args.prior_manifest), prior_training_speed_sha256=file_sha256(args.prior_speed),
        settings={"fill_enabled":baseline_runtime,"fill_disabled":reduced_runtime},parents=parent,source_sha256=before_sources,
        formal_optimizer_updates=0,formal_EMA_updates=0, minimum_device_headroom_fraction=FLOOR,
        width_height=original["input_hw"],microbatch=4,accumulation=4,effective_batch=16,checkpoint_blocks=False,
        gate_baseline="R0 original deterministic math; strict FP32 and exact hard routes, existing BF16 rep boundary",
        goal_full_update_reduction_fraction=.20,published_reference_seconds=original_results["paths"]["B"]["seconds_per_update"],
        clock_scope="Wall clock includes CUDA boundary sync; trace and numeric checks excluded from the formal throughput windows",
        fill_source_audit=dict(targeted_core_files=["cmap/joint_state.py","cmap/joint_model.py","cmap/static_detector.py",
            "cmap/static_data.py","v3/data.py","v3/detector.py"], operational_unwritten_empty="none found in scoped Python paths",
            observed_empty="zero-length bbox test fixture and device shape mocks; no nonempty unwritten read", native_dependency_scope=
            "Library internals were not audited line by line; special-case and full-training-step numerical checks remain mandatory."),
        initial_environment=system_evidence(),hard_budget_seconds=MAX_SECONDS,
        prior_measurement_seconds=args.prior_measurement_seconds,command=sys.argv)

    def publish():
        rates["elapsed_seconds"]=time.monotonic()-start
        manifest["elapsed_seconds"]=rates["elapsed_seconds"]
        manifest["benchmark_only_update_counts"]=counters
        for key,item in (("optimization_manifest.json",manifest),("numeric_equivalence.json",numeric),
                         ("runtime_ablation.json",rates),("hotspot_attribution.json",attribution),("profile_summary.json",traces)):
            atomic_json(args.output/key,item)

    def baseline_state():
        assert_runtime(baseline_runtime)

    def trace(name, variant):
        cleanup(device)
        model,opt,ema=configured(factories["OFF"],variant)
        key=f"trace_{name}"
        with only_fill(variant.fill),count_updates(counters,(key,opt,ema)):
            def update():
                cmap.resident_update(model,opt,ema,resident,False)
            update()
            attribution[name]=attribute_update(model,update,device)
        traces[name]=dict(profiled_wall_seconds=attribution[name]["profiled_wall_seconds"],
                          operator_counts=attribution[name]["operator_counts"],scope=attribution[name]["rule"])
        baseline_state()

    def perform_trace(name, variant):
        print("TRACE",name,"running",flush=True)
        try:
            trace(name,variant)
            print("TRACE",name,"complete",flush=True)
        except (RuntimeError,ValueError,AttributeError,TypeError) as error:
            attribution[name]=dict(status="blocked",reason=f"{type(error).__name__}: {error}")
        publish()

    def variant_numeric(name, variant):
        record=dict(variant=asdict(variant),arms={},operator_checks={},passed=False)
        numeric["variants"][name]=record
        print("GATE",name,"start",flush=True)
        if variant.fill is False:
            with only_fill(False):
                record["operator_checks"]=local_checks(device)
            if not all(x["passed"] for x in record["operator_checks"].values()):
                publish()
                return False
        for arm in ("OFF","ON"):
            cleanup(device)
            left,right=configured(factories[arm],REFERENCE),configured(factories[arm],variant)
            runtime=lambda:only_fill(variant.fill)
            edge=compare_loss_edges(left[0],right[0],use_mass=arm=="ON",candidate_runtime=runtime)
            with count_updates(counters,(f"gate_{name}_{arm}_reference",left[1],left[2]),
                               (f"gate_{name}_{arm}_candidate",right[1],right[2])):
                full=compare_update(left,right,resident,use_mass=arm=="ON",candidate_runtime=runtime,
                                    scratch_dir=args.output/"scratch")
            record["arms"][arm]=dict(complete_update=full,empty_ignore_fallback_final_center=edge)
            del left,right
            baseline_state()
            publish()
            print("GATE",name,arm,full.get("passed"),edge.get("passed"),flush=True)
        record["passed"]=all(all(row["passed"] for row in arm.values()) for arm in record["arms"].values())
        publish()
        return record["passed"]

    def speed(name, variant, path="B"):
        cleanup(device)
        model,opt,ema=configured(factories["OFF"],variant)
        loader=timed_jpegs(data,order[:16],ids[:16],WARMUP+REPEATS) if path=="A" else None
        telem={}
        try:
            with only_fill(variant.fill),count_updates(counters,(name,opt,ema)),utilization(uuid,telem):
                measured=cmap.measure(model,opt,ema,original_rows,device,False,path=path,warmup=WARMUP,repeats=REPEATS,
                                      loader=loader,minimum_headroom=FLOOR)
        finally:
            if loader is not None: loader.close()
        baseline_state()
        return dict(measured,variant=asdict(variant),utilization=telem)

    def perform_speed(name,variant,path="B"):
        print("SPEED",name,"running",flush=True)
        if limit()<165:
            return dict(status="not_run_budget")
        try:
            result=speed(name,variant,path)
        except (RuntimeError,ValueError,FloatingPointError) as error:
            result=dict(status="blocked",error=f"{type(error).__name__}: {error}")
        print("SPEED",name,result.get("status"),result.get("seconds_per_update"),flush=True)
        return result

    def reference_y(variant):
        cleanup(device)
        with only_fill(variant.fill):
            model=yolo.build_reference(device,SEED,site_packages=args.yolo_site_packages,config_dir=args.output/"yolo_settings")
            opt, ema=yolo.optimizer_ema(model)
            batches=yolo.prepare_batches(resident)
            last={}
            def update(): last.update(yolo.update(model,batches,opt,ema))
            with count_updates(counters,("Y_final",opt,ema)):
                update()
                yolo.validate_update(model,last)
                result=timed_callback(update,device,WARMUP,REPEATS)
                yolo.validate_update(model,last)
        baseline_state()
        return dict(result,model=model.metadata,fill=variant.fill)

    publish()
    if args.retained_r0_trace:
        retained=json.loads(args.retained_r0_trace.read_text())["R0"]
        if retained.get("status")!="complete" or args.prior_measurement_seconds<=0:
            raise ValueError("Retained attribution requires a completed R0 trace and charged prior time")
        attribution["R0"]=retained
        traces["R0"]=dict(profiled_wall_seconds=retained["profiled_wall_seconds"],operator_counts=retained["operator_counts"],
                          scope=retained["rule"],retained=True)
        manifest["retained_r0_trace_sha256"]=file_sha256(args.retained_r0_trace)
        manifest["retained_trace_scope"]="First single-optimizer R0 run, before optimizer copies were compared"
    else:
        perform_trace("R0",REFERENCE)
    rates["R"]["R0"]=perform_speed("R0",REFERENCE)
    checked_hg=cpu_audit()
    numeric["HG_independent_CPU_FP64"]=checked_hg
    accepted=REFERENCE
    passing={"R0":REFERENCE}
    changes=(("R1","fill",False),("R2","merged_hg",True),("R3","reuse_loss_indices",True))
    for name, flag, value in changes:
        if limit()<250:
            rates["R"][name]=dict(status="not_run_budget")
            continue
        if name=="R3":
            nonzero=attribution.get("R0",{}).get("by_nearest_retained_ancestor",{}).get("CPU:aten::nonzero",{})
            repeated=nonzero.get("detector_head_loss",{}).get("calls",0)
            if not repeated:
                rates["R"][name]=dict(status="not_run_missing_head_loss_attribution")
                continue
            rates["R3_trace_basis"]=dict(detector_head_loss_nonzero_calls=repeated)
        standalone=replace(REFERENCE,**{flag:value})
        candidate=replace(accepted,**{flag:value})
        passed=variant_numeric(name+"_standalone",standalone)
        if passed and candidate != standalone:
            passed=variant_numeric(name+"_combined",candidate)
        if passed:
            rate=perform_speed(name,candidate)
            if rate["status"]=="complete":
                passing[name]=accepted=candidate
        else:
            rate=dict(status="blocked_numeric",variant=asdict(candidate))
        rates["R"][name]=rate
        publish()
    complete={name: row for name,row in rates["R"].items() if row.get("status")=="complete"}
    if "R0" not in complete:
        raise ValueError("No contemporaneous R0 throughput; cannot adjudicate speed")
    chosen=min(complete,key=lambda name:complete[name]["seconds_per_update"])
    best=passing[chosen]
    r0=complete["R0"]["seconds_per_update"]
    best_seconds=complete[chosen]["seconds_per_update"]
    rates["chosen"]=dict(row=chosen,variant=asdict(best),reduction_vs_same_run_R0=1-best_seconds/r0,
                         reduction_vs_prior_2_5521=1-best_seconds/manifest["published_reference_seconds"],
                         meets_20pct=(1-best_seconds/r0)>=.20,paired_8000_update_hours=best_seconds*8000/3600)
    publish()
    rates["A_final"]=perform_speed("A_final",best,"A")
    publish()
    if best.fill:
        rates["Y_final"]=dict(original_results["paths"]["Y"],source="Prior same-runtime measured YOLO; fill unchanged")
    elif limit()>70:
        print("SPEED Y_final running",flush=True)
        try:
            rates["Y_final"]=reference_y(best)
        except (RuntimeError,ValueError,ImportError,OSError) as error:
            rates["Y_final"]=dict(status="blocked",error=f"{type(error).__name__}: {error}")
    else:
        rates["Y_final"]=dict(status="not_run_budget")
    publish()
    if best != REFERENCE and limit()>180:
        perform_trace(chosen,best)
    if limit()>40:
        for key,variant in (("R0",REFERENCE),(chosen,best)):
            if "HG_isolated" in traces.get(key,{}): continue
            cleanup(device)
            with only_fill(variant.fill):
                result=microbenchmark(device,warmup=2,repeats=6,variants=(variant.merged_hg,))
            traces.setdefault(key,{})["HG_isolated"]=result
            publish()
    for orig in parent.values():
        if file_sha256(Path(orig["path"]))!=orig["sha256"]:
            raise ValueError("Frozen parent file changed during benchmark")
    if hashes(args.sources)!=before_sources:
        raise ValueError("Source changed during benchmark")
    baseline_state()
    manifest.update(status="complete",parent_files_verified_after=True,source_files_verified_after=True,
                    end_environment=system_evidence())
    rates["status"]="complete"
    publish()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("parents","prior-manifest","prior-speed","sources","data","dataset-manifest","probe-manifest","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--yolo-site-packages",type=Path)
    parser.add_argument("--retained-r0-trace",type=Path)
    parser.add_argument("--prior-measurement-seconds",type=int,default=0)
    parser.add_argument("--device",default="cuda:0")
    run(parser.parse_args())
