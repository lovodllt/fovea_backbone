"""Scope BF16 stem repeatability without changing the original COCO gate."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import time

import torch

from .check_coco20k import FACTORY, fixture
from .check_joint import ATOL, RTOL, SEED, final_center, grad_of, require_gradients, sha, state_hash
from .check_joint_v2 import ARM_NAMES
from .check_runtime_switch import local_checks
from .coco20k import PortableRows
from .probe_joint import atomic_json
from .runtime_switch import configure_runtime
from .static_data import make_static_batch
from . import joint_model

INITIAL="7102792528188683d3a4ba89a30b50ce68995702d823cd8dc4489f9b5dd32e07"
STEM="stem.0.0.weight"
REPEATS=5


def digest(items):
    h=hashlib.sha256()
    for name,value in items:
        a=value.detach().cpu().contiguous()
        h.update(f"{name}:{a.dtype}:{tuple(a.shape)}".encode())
        h.update(a.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def fixture_inputs(device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        image,rect,targets,_=fixture()
    return image.to(device),rect.to(device),[{k:v.to(device) for k,v in target.items()} for target in targets]


def hashes(inputs):
    image,rect,targets=inputs
    labels=((f"{i}.{key}",value) for i,target in enumerate(targets)
            for key,value in sorted(target.items()) if torch.is_tensor(value))
    return dict(images_and_rectangles=digest((("images",image),("rectangles",rect))),
                transformed_labels=digest(labels))


def norm_summary(gradients):
    by_group=defaultdict(list)
    absent=[name for name,grad in gradients.items() if grad is None]
    if absent:
        raise ValueError(f"Combined-loss parameters lack gradients: {absent}")
    flat=[]
    for name,grad in gradients.items():
        parts=name.split(".")
        group=parts[-2] if parts[0] in ("down","up") and parts[-2]!="project" else parts[0]
        if "region_read" in parts:
            group="region_read"
        v=grad.detach().float().norm()
        flat.append(v)
        by_group[group].append(v)
    accum=torch.stack(flat)
    if not accum.isfinite().all():
        bad=[name for name,v in zip(gradients,accum,strict=True) if not v.isfinite()]
        raise ValueError(f"Nonfinite combined gradients/norms: {bad}")
    global_l2=accum.norm().item()
    if not torch.isfinite(accum.norm()):
        raise ValueError("Global gradient norm is not finite")
    return dict(parameter_tensor_count=len(flat),all_finite=True,global_l2=global_l2,
                groups={group:dict(tensors=len(values),l2=torch.stack(values).norm().item())
                        for group,values in sorted(by_group.items())})


def state_checks(old,new,detail,valid,use_mass):
    values=(new.h,new.m,new.p,new.q,new.unknown,detail["H"],detail["G"],detail["flow"])
    if not torch.stack([x.isfinite().all() for x in values]).all():
        raise ValueError("Nonfinite state or H/G ledger")
    if ((new.q<0)|(new.ids<0)|(new.ids>valid[0].numel())).any() or (new.unknown<0).any():
        raise ValueError("Illegal ownership support or ID")
    if (new.q.masked_select(new.ids==0)!=0).any() or (new.ids.masked_select(~valid.expand_as(new.ids))!=0).any():
        raise ValueError("Empty or padded slots have nonempty identity")
    root_valid=valid.flatten(1).gather(1,(new.ids.flatten(1)-1).clamp_min(0)).reshape_as(new.ids)
    if ((new.ids>0)&~root_valid).any():
        raise ValueError("A participating ID addresses a padding root")
    def eq(a,b):
        torch.testing.assert_close(a,b,atol=ATOL,rtol=RTOL)
    eq(new.q.sum(1,keepdim=True)+new.unknown,valid.float())
    eq(detail["transition"].sum(1,keepdim=True),valid.float())
    eq(detail["raw_mass"].sum((1,2,3)),(detail["source_mass"]*detail["retention"]).sum((1,2,3)))
    eq(detail["feedback_summary"],(detail["raw_mass"] if use_mass else valid.float()).log1p())
    eq(detail["region"]["weights"],(new.p*new.q).masked_fill(new.ids<=0,0))
    if detail["first_round"]:
        eq(old.m,valid.float())
        eq(old.p,valid.float()*.5)
        eq(old.q[:,0:1],valid.float())
        if detail["rho"].count_nonzero() or old.q[:,1:].count_nonzero() or old.unknown.count_nonzero():
            raise ValueError("First transport did not start from a cold ownership ledger")


def stem_metrics(a,b):
    """The only revised comparison on BF16 stored stem gradients."""
    a,b=a.double(),b.double()
    na,nb=torch.linalg.vector_norm(a),torch.linalg.vector_norm(b)
    error=torch.linalg.vector_norm(a-b)
    common=dict(max_abs=float((a-b).abs().max()),norms=[na.item(),nb.item()])
    if na==0 and nb==0:
        return dict(common,passed=True,branch="both_zero",relative_l2=0.,cosine=None)
    normal=torch.finfo(torch.float32).tiny
    if min(na,nb)<normal:
        passed=torch.allclose(a,b,atol=ATOL,rtol=0)
        return dict(common,passed=passed,branch="zero_or_subnormal_original_absolute",relative_l2=None,cosine=None)
    rel=float(error/max(na,nb))
    cos=float((a.flatten()/na).dot(b.flatten()/nb))
    return dict(common,passed=rel<=.01 and cos>=.9999,branch="fp64_relative_and_cosine",relative_l2=rel,cosine=cos)


def trial(network, inputs, use_mass, *, details=False):
    image,rect,targets=inputs
    routes=defaultdict(list)
    forward_counts=defaultdict(int)
    is_ckpt=network.checkpoint_blocks
    with ExitStack() as stack:
        for name,block in network.named_modules():
            if not isinstance(block,joint_model.JointBlock):
                continue

            @torch.no_grad()
            def ownership_input(_module,args,name=name):
                _,_,p,ids,q,valid=args
                routes[name].append((ids.detach().clone(),((p*q>0)&(ids>0)&valid).detach()))

            @torch.no_grad()
            def ledger(_module,args,result,name=name):
                if forward_counts[name]==2:
                    return
                old,evidence,_,valid,_,_=args
                new,detail=result
                i=forward_counts[name]
                first=name.startswith("down.") and name.endswith(".0") and i==0
                if detail["first_round"] is not first:
                    raise ValueError(f"Unexpected first-round flag at {name}/{i+1}")
                if first:
                    torch.testing.assert_close(old.h,evidence,atol=0,rtol=0)
                state_checks(old,new,detail,valid,use_mass)
                forward_counts[name]+=1

            stack.enter_context(block.region_read.register_forward_pre_hook(ownership_input))
            stack.enter_context(block.register_forward_hook(ledger))
        with torch.autocast(image.device.type,dtype=torch.bfloat16):
            raw,levels=network(image,rect,use_mass=use_mass,return_details=True if details else "loss")
            detect,_=network.loss(raw,targets,rect,levels,auxiliary=False)
            loss,records=network.loss(raw,targets,rect,levels,auxiliary=True)
        if not torch.stack([detect.isfinite(),loss.isfinite(),*
                [value.isfinite().all() for level in raw for value in level.values()]]).all():
            raise ValueError("Nonfinite predictions or loss")
        if any(row["represented_targets"]!=row["targets"] for row in records):
            raise ValueError("Detection assignment did not retain legal positives")
        watch=network.last_block(4)
        params=dict(network.named_parameters())
        key_params=dict(center=watch.center_head.weight,retention=watch.retention_head.weight,
                        region=watch.region_read.project.weight,gate_eta=watch.kappa_eta,
                        stem_first_weight=params[STEM])
        path={}
        if details:
            row=levels[4]
            last=row["last"]
            h,p,q=row["state"].h,row["state"].p,row["state"].q
            named=dict(h_final=h,H_last=last["H"],G_last=last["G"],p_last=p,q_last=q)|key_params
            path["detect_only"]=grad_of(detect,named)
            require_gradients(path["detect_only"])
            center=final_center(raw[0],network.head,4)[:,0,2:8,3:10]
            path["final_center_only"]=grad_of(center.square().mean(),
                                            {k:named[k] for k in ("h_final","H_last","G_last")})
            require_gradients(path["final_center_only"])
        grads=dict(zip(params,torch.autograd.grad(loss,tuple(params.values()),allow_unused=True),strict=True))
    groups=norm_summary(grads)
    if not torch.stack([p.isfinite().all() for p in params.values()]).all():
        raise ValueError("Model parameters are nonfinite")
    # First-step AdamW arithmetic without a stateful optimizer or writes.
    # Actual disposable optimizer/EMA updates are exercised by capacity.
    clip=min(1.,1./max(groups["global_l2"],1e-12))
    with torch.no_grad():
        virtual=[(p*(1-3e-4*.05)-3e-4*(grads[name]*clip)/((grads[name]*clip).abs()+1e-8)).isfinite().all()
                 for name,p in params.items()]
    if not torch.stack(virtual).all():
        raise ValueError("Virtual first AdamW step would produce nonfinite parameters")
    if len(routes)!=11 or len(forward_counts)!=11 or set(forward_counts.values())!={2}:
        raise ValueError("Do not have all 22 block forward ledgers")
    expected=4 if is_ckpt else 2
    for name,frames in routes.items():
        if len(frames)!=expected:
            raise ValueError(f"Unexpected region reads at {name}: {len(frames)}")
        if is_ckpt:
            for i,((ids,active),(resume,support)) in enumerate(zip(frames[:2],frames[2:],strict=True),1):
                drift=int((ids!=resume).count_nonzero())
                positive_drift=int(((ids!=resume)&(active|support)).count_nonzero())
                mask=int((active!=support).count_nonzero())
                if drift or mask:
                    raise ValueError(f"{name}/round{i} checkpoint recompute IDs {drift}, "
                                     f"positive IDs {positive_drift}, positive support {mask}")
    arrays={"loss_detect":detect.detach().cpu(),"loss_combined":loss.detach().cpu()}
    arrays.update({f"S{4<<i}.raw.{key}":value.detach().cpu()
                   for i,level in enumerate(raw) for key,value in level.items()})
    arrays.update({f"S{stride}.state.{key}":value.detach().cpu() for stride,row in levels.items()
                   for key,value in zip(row["state"]._fields,row["state"],strict=True)})
    grad_by_key={id(param):grads[name] for name,param in params.items()}
    arrays.update({f"gradient.{name}":grad_by_key[id(param)].detach().cpu() for name,param in key_params.items()})
    paths=dict(optimizer_updates=0,finite_virtual_first_AdamW_update=True,gradients=groups,paths=path,
               checkpoint=is_ckpt,exact_recomputed_routes=22 if is_ckpt else None)
    route_cpu={name:tuple((ids.cpu(),support.cpu()) for ids,support in rows[:2]) for name,rows in routes.items()}
    return arrays,route_cpu,paths


def comparison(reference,observed,*,cross_mode=False):
    before,prior_routes,_=reference
    after,routes,_=observed
    tests={}
    hard=[]
    for key,a in before.items():
        b=after[key]
        if not a.is_floating_point():
            stat=dict(differing_elements=int((a!=b).count_nonzero()))
            ok=stat["differing_elements"]==0
        elif key=="gradient.stem_first_weight":
            stat=stem_metrics(a,b)
            ok=stat.pop("passed")
        else:
            delta=b.double()-a.double()
            norm=max(a.double().norm(),b.double().norm())
            stat=dict(max_abs=float(delta.abs().max()),relative_l2=float(delta.norm()/norm) if norm else 0.)
            ok=torch.allclose(a,b,atol=ATOL,rtol=RTOL)
        tests[key]=dict(stat,within_limit=ok)
        if not ok:
            hard.append(key)
    for name,rounds in prior_routes.items():
        for i,((ids,support),(other,active)) in enumerate(zip(rounds,routes[name],strict=True),1):
            affected=int(((ids!=other)&(support|active)).count_nonzero())
            masks=int((support!=active).count_nonzero())
            key=f"route.{name}.{i}"
            tests[key]=dict(positive_id_changes=affected,positive_support_changes=masks)
            if affected or masks:
                hard.append(key)
    return dict(passed=None if cross_mode else not hard,diagnostic_cross_mode=cross_mode,
                over_limits=hard,tensors=tests)


def checkpoint_recheck(model, *, use_mass):
    """Inspect a copied checkpoint model without writing weights, optimizer, or RNG."""
    if not model.checkpoint_blocks or not model.training:
        raise ValueError("Checkpoint recheck expects a train-mode checkpointed model copy")
    device=next(model.parameters()).device
    cuda_devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=="cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        starting=state_hash(model)
        _,_,record=trial(model,fixture_inputs(device),use_mass)
        if state_hash(model)!=starting:
            raise ValueError("Checkpoint verification changed the copied model")
    return dict(record,model_sha256=starting,rng_restored=True)


def verify_prior(path):
    prior=json.loads(path.read_bytes())
    if (prior["initialization_sha256"]!=INITIAL or prior["modes"]["deterministic_off"]["passed"]
            or not prior["modes"]["deterministic_on"]["passed"]):
        raise ValueError("Original strict pass/fail receipt does not match the audited comparison")
    root=Path(__file__).resolve().parents[1]
    sources={name:sha(root/name) for name in ("cmap/joint_model.py","cmap/joint_state.py",
                                               "cmap/static_detector.py","cmap/coco_bbox.py")}
    if any(prior["model_source_sha256"].get(key)!=value for key,value in sources.items()
           if key in prior["model_source_sha256"]):
        raise ValueError("Model changed after the archived COCO gate")
    return sources


def execute(args):
    device=torch.device(args.device)
    torch.set_num_threads(2)
    if device.type=="cpu":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    sources=verify_prior(args.prior_numeric)
    prior_sha=sha(args.prior_numeric)
    if args.output.resolve()==args.prior_numeric.resolve():
        raise ValueError("The archived original receipt cannot be overwritten")
    if not args.small_only and not all((args.asset_zip,args.probe_manifest)):
        raise ValueError("Full calibration requires the frozen COCO probe manifest and JPEG bundle")
    configure_runtime(True)
    torch.manual_seed(SEED)
    base=FACTORY().train()
    if state_hash(base)!=INITIAL:
        raise ValueError("Incorrect COCO initialization")
    checkpoint=FACTORY(checkpoint_blocks=True).train()
    checkpoint.load_state_dict(base.state_dict(),strict=True)
    base.to(device)
    checkpoint.to(device)
    tiny=fixture_inputs(device)
    cases={"small":tiny}
    real_image=None
    if not args.small_only:
        rows=PortableRows(args.asset_zip,args.probe_manifest,split="train20k")
        row=rows[0]
        pixels,rect,targets,geometry=make_static_batch([row],(640,640),device,augment=False)
        cases["real640"]=(pixels,rect,targets)
        real_image=dict(id=row[1]["image_id"],geometry=dict(original_hw=geometry[0].original_hw,
                         resized_hw=geometry[0].resized_hw,valid_rect=geometry[0].valid_rect))
    name=torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU"
    device_ok=device.type=="cuda" and "RTX 5090" in name and not args.small_only
    record=dict(device=dict(type=device.type,name=name,index=device.index),initialization_sha256=INITIAL,
                original_numeric_sha256=prior_sha,model_source_sha256=sources,
                probe_manifest_sha256=sha(args.probe_manifest) if args.probe_manifest else None,
                asset_zip_sha256=sha(args.asset_zip) if args.asset_zip else None,
                inputs={key:hashes(value) for key,value in cases.items()},real_image=real_image,
                training_allowed=False,selected_deterministic=True,optimizer_steps=0,EMA_updates=0,
                small_repetitions_per_arm=REPEATS,stem_only_limits=dict(relative_l2_max=.01,cosine_min=.9999,
                    near_zero="Double zero agrees. Any norm below FP32 min normal uses only original atol."),
                strict_elsewhere=dict(atol=ATOL,rtol=RTOL),modes={},
                torch=str(torch.__version__),cuda=torch.version.cuda,
                source_sha256={x:sha(Path(__file__).with_name(x)) for x in ("calibrate_coco20k.py",
                    "check_runtime_switch.py","runtime_switch.py","check_coco20k.py")},
                repro_command="CUBLAS_WORKSPACE_CONFIG=:4096:8 "+shlex.join(
                    ["python","-m","cmap.calibrate_coco20k",*sys.argv[1:]]))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    reference={}
    began=time.monotonic()
    for deterministic in (True,False):
        settings=configure_runtime(deterministic)
        mode="deterministic_on" if deterministic else "deterministic_off"
        results=dict(runtime=settings,passed=False,training_allowed=False,blocking_failures=[],arms={})
        record["modes"][mode]=results
        hard=results["blocking_failures"]
        results["operator_checks"]=local_checks(device)
        hard.extend(key for key,item in results["operator_checks"].items() if not item["passed"])
        for arm,use_mass in ARM_NAMES:
            results["arms"][arm]={}
            for kind,inputs in cases.items():
                rows=[]
                results["arms"][arm][kind]=rows
                first=None
                repeats=1 if kind=="real640" or deterministic else REPEATS
                for i in range(repeats):
                    tick=time.monotonic()
                    result=dict(repetition=i+1)
                    rows.append(result)
                    key=(arm,kind)
                    try:
                        plain=trial(base,inputs,use_mass,details=kind=="small")
                        result["plain"]=plain[2]
                        if deterministic:
                            reference[key]=plain
                        else:
                            if key in reference:
                                result["plain_vs_deterministic_diagnostic"]=comparison(reference[key],plain,cross_mode=True)
                            if first is None:
                                first=plain
                            else:
                                result["plain_repeat_vs_first"]=comparison(first,plain)
                            checked=trial(checkpoint,inputs,use_mass)
                            result["checkpoint"]=checked[2]
                            result["plain_vs_checkpoint"]=comparison(plain,checked)
                            for item in ("plain_repeat_vs_first","plain_vs_checkpoint"):
                                if item in result and not result[item]["passed"]:
                                    hard.append(f"{arm}/{kind}/{i+1}/{item}: {result[item]['over_limits']}")
                            del checked
                        del plain
                    except (AssertionError,ValueError,RuntimeError) as error:
                        result["exception"]=f"{type(error).__name__}: {error}"
                        hard.append(f"{arm}/{kind}/{i+1}: {result['exception']}")
                        if isinstance(error,torch.OutOfMemoryError):
                            if device.type=="cuda":
                                torch.cuda.empty_cache()
                            break
                    result["elapsed_seconds"]=time.monotonic()-tick
                    print(mode,arm,kind,i+1,flush=True)
                    atomic_json(args.output,record)
        results["passed"]=not hard
        results["training_allowed"]=results["passed"] and device_ok
        atomic_json(args.output,record)
    on,off=(record["modes"][key] for key in ("deterministic_on","deterministic_off"))
    if {key for key in on["runtime"] if on["runtime"][key]!=off["runtime"][key]}!={"deterministic_algorithms"}:
        raise ValueError("Calibration changed more than the single runtime switch")
    if sha(args.prior_numeric)!=prior_sha or any(state_hash(m)!=INITIAL for m in (base,checkpoint)):
        raise ValueError("Original strict evidence or frozen model was modified")
    if {key:hashes(value) for key,value in cases.items()}!=record["inputs"]:
        raise ValueError("Calibration modified its frozen input tensors")
    record.update(training_allowed=off["training_allowed"],
                  selected_deterministic=False if off["training_allowed"] else True if on["passed"] else None,
                  elapsed_seconds=time.monotonic()-began)
    atomic_json(args.output,record)
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("asset-zip","probe-manifest","prior-numeric","output"):
        p.add_argument("--"+name,type=Path,required=name in ("prior-numeric","output"))
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--small-only",action="store_true",help="Local fixture smoke only; cannot authorize capacity")
    execute(p.parse_args())


if __name__=="__main__":
    main()
