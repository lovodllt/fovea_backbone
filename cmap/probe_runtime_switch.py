"""Paired, native-only CMAP v2 deterministic runtime-switch resource probe."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

from . import probe_joint as joint
from .runtime_switch import configure_runtime, runtime_settings


REVISION = "0728308eeca6a829fee4a27218af57234d8e7196"
INIT = "8f1ea528206088238134f8fd2f240531928c554272abec0658ac4a6135df8516"
IMAGES = "fec1f4e17cf1a5887a52fc5fb013bc4ce5ef2a52303d74949935b46999cf1700"
# Revision and three module hashes agree with the released v2 manifest.
SOURCES = {
    "cmap/joint_model.py":"ccfccef1cd9321ec958ff38f55c05eee72ac37594952e1d1a21b4abcf48cdcc6",
    "cmap/joint_state.py":"690b0459a7ced8082abab7e1d1b8606075515a5ea414b3c92f6e942a35b1eb5e",
    "cmap/static_detector.py":"ee7199c43be3fdebe8d420c6bee731ba799cba5ddf266b6d2bf82eca14624a10",
}
HW = (1088,1920)
MODES = {True:"deterministic_on",False:"deterministic_off"}
ARMS = {False:"OFF",True:"ON"}
CONDITIONS = tuple((det,mass) for mass in (False,True) for det in (True,False))
REPOSITORY = Path(__file__).resolve().parents[1]


def key(det,mass):
    return f"{MODES[det]}_mass_{ARMS[mass]}"


def verified_sources():
    actual={name:joint.file_sha256(REPOSITORY/name) for name in SOURCES}
    if actual!=SOURCES:
        raise ValueError("Model sources differ from the frozen v2 release manifest")
    return actual


def numeric_admission(path, sources):
    if path is None:
        return dict(training_allowed=False,reason="No nondeterministic RTX 5090 numeric receipt supplied")
    try:
        receipt=json.loads(path.read_bytes())
        device=receipt["device"]
        if (not isinstance(device,dict) or device.get("type")!="cuda" or "5090" not in device.get("name","")
                or receipt["model_source_revision"]!=REVISION or receipt["initialization_sha256"]!=INIT
                or receipt["image_manifest_sha256"]!=IMAGES
                or any(receipt["model_source_sha256"].get(k)!=v for k,v in sources.items())
                or receipt["runtime"]["deterministic_algorithms"] is not False):
            raise ValueError("Numeric receipt is not bound to this frozen RTX 5090 nondeterministic route")
        allowed=receipt.get("training_allowed") is True and receipt.get("passed") is True
        return dict(training_allowed=allowed,reason=None if allowed else "Nondeterministic numerical hard gate blocked",
                    receipt_sha256=joint.file_sha256(path),numeric_runtime=receipt["runtime"])
    except (AttributeError,KeyError,TypeError,ValueError,OSError) as error:
        return dict(training_allowed=False,reason=f"Unusable nondeterministic numeric receipt: {error}")


def environment():
    query=subprocess.run(["nvidia-smi","--query-gpu=uuid,temperature.gpu,power.draw,pstate,"
                          "power.limit,memory.used,clocks.sm,clocks.mem","--format=csv,noheader,nounits"],
                         check=False,capture_output=True,text=True)
    row_names=("uuid","temperature_c","power_draw_w","pstate","power_limit_w",
               "memory_used_mib","sm_clock_mhz","memory_clock_mhz")
    devices=[dict(zip(row_names,(value.strip() for value in line.split(",")),strict=True))
             for line in query.stdout.splitlines() if len(line.split(","))==len(row_names)] if query.returncode==0 else None
    return dict(nvidia_smi=joint.system_evidence(),power_clock_samples=devices,
                power_clock_error=query.stderr if query.returncode else None)


def require_mode(det, expected):
    now=runtime_settings()
    if torch.are_deterministic_algorithms_enabled()!=det or now!=expected:
        raise RuntimeError(f"Runtime settings drifted in {MODES[det]}")
    return now


def train_b4(factory,rows,mass,device,record,partial):
    clean=joint.memory(device)
    model=factory(checkpoint_blocks=True).to(device).train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.05)
    ema=[parameter.detach().clone() for parameter in model.parameters()]
    record.update(status="running",capacity_probe_steps=0,capacity_probe_ema_updates=0,
                  microbatch=4,accumulation=4,effective_batch=16,checkpoint_blocks=True,
                  resident=joint.memory(device),samples=[])
    initial_headroom=clean["device_free"]+clean["reserved"]
    torch.cuda.reset_peak_memory_stats(device)
    actual_lerp=torch._foreach_lerp_

    def count_ema(*args,**kwargs):
        result=actual_lerp(*args,**kwargs)
        if args[0] is ema:
            # AdamW's internal foreach interpolation must not count as EMA.
            record["capacity_probe_ema_updates"]+=1
        return result

    partial()
    with patch.object(torch,"_foreach_lerp_",count_ema):
        for iteration in range(3):
            sample=joint.train_update(model,optimizer,ema,rows,4,4,mass,device,iteration*16,record)
            if iteration==0:
                record["warmup"]=sample
            else:
                record["samples"].append(sample)
            window=[record["warmup"],*record["samples"]]
            peaks={name:max(x[name] for x in window) for name in ("peak_allocated","peak_reserved")}
            free=max(0,min(sample["device_free"],initial_headroom-peaks["peak_reserved"]))
            headroom=free/sample["device_total"]
            record.update(safety_peaks_including_warmup=peaks,peak_headroom_fraction=headroom,
                          peak_headroom_bytes=free,AdamW_state_entries=len(optimizer.state),
                          EMA_tensor_count=len(ema))
            if headroom<joint.MIN_HEADROOM:
                record.update(status="blocked_below_headroom",stopped_after_update=iteration+1)
                partial()
                return
            if len(optimizer.state)!=len(ema):
                raise RuntimeError("Probe did not materialize every trainable parameter's AdamW state")
            partial()
    record["status"]="complete"


def execute_condition(callback,result):
    try:
        joint.attempt(callback,result)
    except RuntimeError as error:
        result.update(status="runtime_error",error=str(error))


def added_costs(receipt):
    for det,mode in MODES.items():
        results={}
        for mass,arm in ARMS.items():
            row=receipt["capacity"].get(key(det,mass),{})
            if row.get("status")=="complete":
                wall=float(np.mean([r["cpu_wall_with_preprocessing_and_finite_checks_ms"] for r in row["samples"]]))
                results[arm]=dict(measured_update_wall_ms_mean=wall,updates_per_arm=joint.BUDGET_UPDATES,
                                  hours=wall*joint.BUDGET_UPDATES/3.6e6)
        receipt["budget"][mode]=dict(by_arm=results,hours_both_arms=sum(x["hours"] for x in results.values())
            if set(results)==set(ARMS.values()) else None,
            scope="Two synchronized full B16 updates per arm; includes in-memory preprocessing, "
                  "excludes storage/JPEG decode, validation and saving.")


def run(args):
    from .joint_model import JointModel

    args.output.mkdir(parents=True,exist_ok=False)
    order=[key(det,mass) for det,mass in CONDITIONS]
    receipt=dict(status="preflight",formal_optimizer_steps=0,formal_EMA_updates=0,
                 condition_order=order,inference={},capacity={},budget={},command=sys.argv)
    contract=dict(status="preflight",model_source_revision=REVISION,initialization_sha256=INIT,
                  image_manifest_sha256=IMAGES,condition_order=order,
                  probe_source_sha256=joint.file_sha256(Path(__file__)),
                  reused_probe_source_sha256=joint.file_sha256(Path(joint.__file__)),
                  modes={mode:dict(training_allowed=False,reason="Preflight not yet verified") for mode in MODES.values()},
                  precision="BF16 representation with existing FP32 ledger and H/G",
                  compile_mode="eager",CUDA_Graph="not_attempted")
    receipt["runtime_contract_file"]="runtime_contract.json"

    def partial():
        for field in ("capacity_probe_steps","capacity_probe_ema_updates"):
            receipt[field]=sum(row.get(field,0) for row in receipt["capacity"].values())
        joint.atomic_json(args.output/"runtime_profile.json",receipt)

    joint.atomic_json(args.output/"runtime_contract.json",contract)
    partial()
    try:
        torch.set_num_threads(2)
        sources=verified_sources()
        if joint.file_sha256(args.image_manifest)!=IMAGES:
            raise ValueError("Frozen 32-image manifest hash differs")
        settings={det:configure_runtime(det) for det in (True,False)}
        without_switch=lambda r:{k:v for k,v in r.items() if k!="deterministic_algorithms"}
        if without_switch(settings[True])!=without_switch(settings[False]):
            raise RuntimeError("The global deterministic_algorithms boolean is not the sole differing setting")
        guard=numeric_admission(args.numeric_checks,sources)
        if guard["training_allowed"] and guard["numeric_runtime"]!=settings[False]:
            guard.update(training_allowed=False,reason="Gate and probe runtime settings differ")
        if not torch.cuda.is_available():
            raise RuntimeError("Actual RTX 5090 is unavailable")
        device=torch.device(args.device)
        torch.cuda.set_device(device)
        props=torch.cuda.get_device_properties(device)
        if "5090" not in props.name:
            raise RuntimeError(f"Actual resource target is not RTX 5090: {props.name}")
        torch.manual_seed(joint.SEED)
        initial=JointModel().cpu()
        if joint.model_hash(initial)!=INIT:
            raise ValueError("Initialized state differs from the frozen supplement")
        rows=joint.load_rows(args.image_manifest,args.manifest,args.asset_zip,args.det)
        dense=sorted(rows,key=lambda r:(-len(r[1]["labels"]),r[1]["id"]))[:16]
        def factory(*,checkpoint_blocks=False):
            model=JointModel(checkpoint_blocks=checkpoint_blocks).cpu()
            model.load_state_dict(initial.state_dict(),strict=True)
            return model

        contract.update(status="verified",model_source_sha256=sources,
            data_manifest_sha256=joint.file_sha256(args.manifest),asset_zip_sha256=joint.file_sha256(args.asset_zip) if args.asset_zip else None,
            torch_version=str(torch.__version__),cuda_build=torch.version.cuda,device=props.name,device_total=props.total_memory)
        contract["modes"]={MODES[True]:dict(training_allowed=True,settings=settings[True],
              reason="Existing deterministic v2 gate on the exact frozen source, state and data"),
            MODES[False]:dict(guard,settings=settings[False])}
        joint.atomic_json(args.output/"runtime_contract.json",contract)
        receipt.update(status="running",device=props.name,device_total=props.total_memory,
                       preflight_modes=contract["modes"],start_environment=environment(),warmup=joint.WARMUP,
                       measured_samples=joint.REPEATS,native_canvas=list(HW),formal_training_updates=0)
        partial()

        for det,mass in CONDITIONS:
            configure_runtime(det)
            state=dict(status="running",deterministic_algorithms=det,use_mass=mass,hardware=dict(start=environment()),
                       settings=require_mode(det,settings[det]))
            receipt["inference"][key(det,mass)]=state
            partial()
            joint.cleanup(device)
            execute_condition(lambda:joint.run_inference(factory,rows,HW,mass,device,partial,state),state)
            state["hardware"]["end"]=environment()
            require_mode(det,settings[det])
            partial()

        for det,mass in CONDITIONS:
            condition=key(det,mass)
            decision=contract["modes"][MODES[det]]
            state=dict(status="pending",training_allowed=decision["training_allowed"],
                       capacity_probe_steps=0,capacity_probe_ema_updates=0)
            receipt["capacity"][condition]=state
            if not decision["training_allowed"]:
                state.update(status="blocked_numeric_gate",reason=decision.get("reason"))
            elif receipt["inference"][condition]["status"]!="complete":
                state.update(status="blocked_inference",reason=receipt["inference"][condition]["status"])
            else:
                configure_runtime(det)
                state.update(settings=require_mode(det,settings[det]),hardware=dict(start=environment()))
                joint.cleanup(device)
                execute_condition(lambda:train_b4(factory,dense,mass,device,state,partial),state)
                state["hardware"]["end"]=environment()
                require_mode(det,settings[det])
            added_costs(receipt)
            partial()
        all_states=(*receipt["inference"].values(),*receipt["capacity"].values())
        receipt["status"]="complete" if all(r["status"]=="complete" for r in all_states) else "completed_with_blockers"
    except Exception as error:
        receipt.update(status="incomplete",exception=f"{type(error).__name__}: {error}")
        raise
    finally:
        receipt["end_environment"]=environment()
        partial()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--image-manifest",type=Path,required=True)
    parser.add_argument("--asset-zip",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--numeric-checks",type=Path)
    parser.add_argument("--det",type=Path,default=joint.DET_ROOT)
    parser.add_argument("--device",default="cuda:0")
    run(parser.parse_args())


if __name__=="__main__":
    main()
