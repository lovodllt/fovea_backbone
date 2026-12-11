"""Repeat the locked small-model CMAP v2 numeric gate with determinism off."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shlex
import sys
import time

import torch

from . import joint_model
from .check_joint import ATOL, RTOL, SEED, detector_fixture, merge_reference, sha, state_hash
from .check_joint_v2 import (ARM_NAMES, compare_trials, full_trial, hg_target_device, matched_gate,
                             stable_tie_checkpoint, tensor_error)
from .joint_state import cold_start
from .runtime_switch import configure_runtime, runtime_settings

REVISION="0728308eeca6a829fee4a27218af57234d8e7196"
INITIAL="8f1ea528206088238134f8fd2f240531928c554272abec0658ac4a6135df8516"
IMAGES="fec1f4e17cf1a5887a52fc5fb013bc4ce5ef2a52303d74949935b46999cf1700"
REPEATS=3
MODEL_FILES=("joint_model.py","joint_state.py","static_detector.py")


def count_mismatches(a,b):
    if a.shape!=b.shape:
        raise ValueError(f"Discrete shape changed from {tuple(a.shape)} to {tuple(b.shape)}")
    return int((a!=b).count_nonzero())


def compare_details(reference, observed):
    comparisons={}
    def add(name,a,b):
        if a.is_floating_point():
            if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
                raise ValueError(f"Nonfinite {name}")
            close=torch.isclose(a,b,atol=ATOL,rtol=RTOL)
            comparisons[name]=dict(tensor_error(b,a),outside_frozen_tolerance=int((~close).sum()))
        else:
            comparisons[name]=dict(mismatches=count_mismatches(a,b))
    for i,(a,b) in enumerate(zip(reference["raw"],observed["raw"],strict=True)):
        for key,value in a.items():
            add(f"raw.S{4<<i}.{key}",value,b[key])
    for i,(a,b) in enumerate(zip(reference["losses"],observed["losses"],strict=True)):
        add(("detect_loss","combined_loss")[i],a,b)
    for stride,a in reference["levels"].items():
        b=observed["levels"][stride]
        for key,aa,bb in zip(a["state"]._fields,a["state"],b["state"],strict=True):
            add(f"state.S{stride}.{key}",aa,bb)
    for key,a in reference["gradients"].items():
        add(f"gradient.{key}",a,observed["gradients"][key])
    first_drift=None
    for block,a in reference["routes"].items():
        for i,(aa,bb) in enumerate(zip(a,observed["routes"][block],strict=True)):
            key=f"route.{block}.{i}"
            add(key,aa,bb)
            sa=reference["supports"][block][i]
            sb=observed["supports"][block][i]
            same_pos=count_mismatches(sa,sb)
            positive_ids=int(((aa!=bb)&(sa|sb)).count_nonzero())
            comparisons[key].update(positive_id_mismatches=positive_ids,support_mismatches=same_pos)
            if first_drift is None and (positive_ids or same_pos):
                first_drift=key
    threshold=[key for key,value in comparisons.items() if value.get("outside_frozen_tolerance",0)]
    try:
        compare_trials(reference,observed,"checkpoint")
        established_check=dict(passed=True)
    except (AssertionError,ValueError) as error:
        established_check=dict(passed=False,error=str(error))
    return dict(tensors=comparisons,continuous_over_limit=threshold,first_positive_forward_route_drift=first_drift,
                independent_forward_check=established_check)


def auditable_trial(network,images,rects,targets,on,checkpointed):
    forward=defaultdict(list)
    support=defaultdict(list)
    mass_residual=[]
    rounds=defaultdict(list)
    with ExitStack() as hooks:
        for name,block in network.named_modules():
            if not isinstance(block,joint_model.JointBlock):
                continue
            @torch.no_grad()
            def spy(_module,args,name=name):
                _,_,p,ids,q,valid=args
                forward[name].append(ids.detach().clone())
                support[name].append(((ids>0)&(p*q>0)&valid).detach().clone())
            hooks.enter_context(block.region_read.register_forward_pre_hook(spy))
            @torch.no_grad()
            def verify(_module,args,ret,name=name):
                old,evidence,_,valid,_,stride=args
                out,d=ret
                if len(rounds[name])>=2:
                    return
                rounds[name].append(d["first_round"])
                if d["first_round"]:
                    for x,y in zip(old[2:],cold_start(valid),strict=True):
                        torch.testing.assert_close(x,y,atol=0,rtol=0)
                    torch.testing.assert_close(old.h,evidence,atol=0,rtol=0)
                    torch.testing.assert_close(old.m,valid.float(),atol=0,rtol=0)
                for x in (out.h,out.m,out.p,out.q,out.unknown,d["raw_mass"],d["flow"],d["H"],d["G"]):
                    assert x.isfinite().all(),f"Nonfinite S{stride}/{name} state/ledger"
                legal_ids=out.ids.masked_select(valid.expand_as(out.ids))
                assert (legal_ids>=0).all() and (legal_ids<=valid[0].numel()).all(),name
                id_pairs=out.ids[:,:,None]==out.ids[:,None]
                slots=torch.eye(4,device=valid.device,dtype=torch.bool)[None,:,:,None,None]
                assert not (id_pairs & ~slots & (out.ids[:,:,None]>0)).any(),f"Duplicate IDs in {name}"
                root_valid=valid.flatten(1).gather(1,(out.ids.flatten(1)-1).clamp_min(0)).reshape_as(out.ids)
                assert not ((out.ids>0)&~root_valid).any(),f"Padding root in {name}"
                assert not out.ids.masked_select(~valid.expand_as(out.ids)).count_nonzero(),name
                assert not (out.q.masked_select(out.ids==0)!=0).any(),name
                assert (out.q>=0).all() and (out.unknown>=0).all() and (out.m>=0).all(),name
                torch.testing.assert_close(out.q.sum(1,keepdim=True)+out.unknown,valid.float(),atol=ATOL,rtol=RTOL)
                raw=d["raw_mass"].sum((1,2,3))
                expected=(d["source_mass"]*d["retention"]).sum((1,2,3))
                torch.testing.assert_close(raw,expected,atol=ATOL,rtol=RTOL)
                mass_residual.append(float((raw-expected).abs().max().detach()))
                torch.testing.assert_close(out.m,d["raw_mass"] if on else valid.float(),atol=0,rtol=0)
                torch.testing.assert_close(d["mass_denominator"],d["raw_mass"]+joint_model.EPSILON,atol=0,rtol=0)
                torch.testing.assert_close(d["transition"].sum(1,keepdim=True),valid.float(),atol=ATOL,rtol=RTOL)
                region=d["region"]
                torch.testing.assert_close(region["weights"],(out.p*out.q).masked_fill(out.ids<=0,0),atol=0,rtol=0)
            hooks.enter_context(block.register_forward_hook(verify))
        result=full_trial(network,images,rects,targets,on,"checkpoint" if checkpointed else "plain")
    if len(rounds)!=11 or len(forward)!=11:
        raise ValueError("Incomplete block inventory")
    for name,flags in rounds.items():
        expected=[name.startswith("down.") and name.endswith(".0"),False]
        if flags!=expected:
            raise ValueError(f"Wrong first-round scope at {name}: {flags}")
    support_errors=[]
    for block,ids in forward.items():
        masks=support[block]
        if len(ids)!=(4 if checkpointed else 2):
            raise ValueError(f"Wrong observed round count for {block}: {len(ids)}")
        if checkpointed:
            for i in range(2):
                a,b=masks[i],masks[2+i]
                support_delta=count_mismatches(a,b)
                id_delta=int(((ids[i]!=ids[2+i])&(a|b)).count_nonzero())
                if support_delta or id_delta:
                    support_errors.append(dict(block=block,round=i,support=support_delta,positive_ids=id_delta))
    if support_errors:
        raise ValueError(f"Checkpoint recompute positive support changed: {support_errors}")
    result["supports"]={name:tuple(items[:2]) for name,items in support.items()}
    result["round_checks"]=dict(forward_rounds=sum(map(len,rounds.values())),
        checkpoint_recompute_rounds=result["recompute_rounds"],max_mass_conservation_residual= max(mass_residual),
        exact_recompute_ids_and_positive_support=checkpointed)
    return result


def local_checks(device):
    tests=(("FP64_ownership_scalar_cpu_reference",merge_reference),
           ("same_precision_identity_reference",lambda:matched_gate(device)),
           ("tiny_HG_device",lambda:hg_target_device(device)),
           ("checkpoint_exact_tie",lambda:stable_tie_checkpoint(device)))
    results={}
    for name,test in tests:
        try:
            results[name]=dict(passed=True,observed=test())
        except (AssertionError,RuntimeError,ValueError) as error:
            results[name]=dict(passed=False,error=str(error))
    return results


def repeat_models(device,receipt,*,make_model=joint_model.JointModel,fixture=detector_fixture,
                  expected_initialization=INITIAL):
    imgs,rects,targets,_=fixture()
    imgs,rects=imgs.to(device),rects.to(device)
    targets=[{k:v.to(device) for k,v in row.items()} for row in targets]
    torch.manual_seed(SEED)
    base=make_model().train()
    identity=state_hash(base)
    receipt["initialization_sha256"]=identity
    if identity!=expected_initialization:
        raise ValueError(f"Locked initialization mismatch: observed {identity}")
    ckpt=make_model(checkpoint_blocks=True).train()
    ckpt.load_state_dict(base.state_dict(),strict=True)
    base.to(device)
    ckpt.to(device)
    for arm,on in ARM_NAMES:
        out=[]
        receipt["arms"][arm]=out
        prior_plain=None
        for i in range(REPEATS):
            record=dict(repetition=i+1)
            out.append(record)
            attempts={}
            for name,network,flag in (("plain",base,False),("checkpoint",ckpt,True)):
                try:
                    if device.type=="cuda":
                        torch.cuda.synchronize(device)
                    began=time.monotonic()
                    trial=auditable_trial(network,imgs,rects,targets,on,flag)
                    if device.type=="cuda":
                        torch.cuda.synchronize(device)
                    attempts[name]=trial
                    record[name]=dict(passed=True,elapsed_seconds=time.monotonic()-began,
                                      round_checks=trial["round_checks"],gradient_paths=trial["paths"])
                except (AssertionError,RuntimeError,ValueError) as error:
                    record[name]=dict(passed=False,error=str(error))
                    receipt["blocking_failures"].append(f"{arm}/{i+1}/{name}: {error}")
            if "plain" in attempts:
                plain=attempts["plain"]
                if prior_plain is None:
                    prior_plain=plain
                else:
                    record["repeat_vs_first_plain"]=compare_details(prior_plain,plain)
                    if not record["repeat_vs_first_plain"]["independent_forward_check"]["passed"]:
                        receipt["blocking_failures"].append(f"{arm}/{i+1}/repeat_vs_first_plain")
                if "checkpoint" in attempts:
                    record["plain_vs_checkpoint"]=compare_details(plain,attempts["checkpoint"])
                    if not record["plain_vs_checkpoint"]["independent_forward_check"]["passed"]:
                        receipt["blocking_failures"].append(f"{arm}/{i+1}/plain_vs_checkpoint")
            print(f"{arm} {i+1}/{REPEATS} plain={record['plain']['passed']} checkpoint={record['checkpoint']['passed']}",
                  flush=True)
    if any(state_hash(network)!=identity for network in (base,ckpt)):
        raise ValueError("Official input weights changed")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("image-manifest","archived-reference","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    device=torch.device(args.device)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    if device.type=="cpu":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    settings=configure_runtime(False)
    names={f"cmap/{name}":sha(Path(__file__).with_name(name)) for name in MODEL_FILES}
    proof=json.loads(args.archived_reference.read_bytes())
    validate=(proof["passed"] is True and proof["numeric_runtime"]["deterministic"] is True
              and all(proof["source_sha256"][name]==names[f"cmap/{name}"] for name in MODEL_FILES))
    if not validate or sha(args.image_manifest)!=IMAGES:
        raise ValueError("Archived deterministic numeric reference or locked image manifest changed")
    name=torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU"
    is_5090=device.type=="cuda" and "RTX 5090" in name
    command=shlex.join(["python","-m","cmap.check_runtime_switch",*sys.argv[1:]])
    receipt=dict(passed=False,training_allowed=False,
        device=dict(name=name,type=device.type,index=device.index),runtime=runtime_settings(),
        model_source_revision=REVISION,model_source_sha256=names,
        numeric_script_sha256=sha(Path(__file__)),image_manifest_sha256=IMAGES,
        archived_deterministic_reference=dict(sha256=sha(args.archived_reference),passed=True,
                                              provenance="Archived independent deterministic gate; retained"),
        seed=SEED,repetitions_per_arm=REPEATS,
        tolerance=dict(atol=ATOL,rtol=RTOL),
        repro_command=f"CUBLAS_WORKSPACE_CONFIG=:4096:8 {command}", optimizer_steps=0,EMA_updates=0,
        blocking_failures=[],arms={})
    start=time.monotonic()
    try:
        receipt["small_operator_checks"]=local_checks(device)
        receipt["blocking_failures"].extend(key for key,result in receipt["small_operator_checks"].items()
                                             if not result["passed"])
        repeat_models(device,receipt)
    except (AssertionError,ValueError,RuntimeError) as error:
        receipt["blocking_failures"].append(str(error))
    receipt["elapsed_seconds"]=time.monotonic()-start
    receipt["passed"]=not receipt["blocking_failures"]
    receipt["training_allowed"]=is_5090 and receipt["passed"]
    args.output.mkdir(parents=True,exist_ok=True)
    output=args.output/"runtime_numeric_checks.json"
    output.write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(output,receipt["passed"],receipt["training_allowed"],flush=True)
    if not receipt["passed"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
