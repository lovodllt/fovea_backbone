"""Target-device acceptance checks for CMAP joint v2."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path

import torch

from . import joint_model as model
from .check_joint import (ATOL, RTOL, SEED, close, detector_fixture, diagnostic_fixture,
                          final_center, grad_of, grad_stats, merge_reference, require_gradients,
                          sha, state_hash, try_check)
from .joint_state import RegionRead, cold_start, identity_gate

ARM_NAMES=(("OFF",False),("ON",True))
EPS=1e-12


def old_snapshot(valid,h,mass=None):
    return model.Snapshot(h,valid.float() if mass is None else mass,*cold_start(valid))


def tensor_error(a,b):
    delta=a.detach().double()-b.detach().double()
    return dict(max_abs=float(delta.abs().max()) if delta.numel() else 0.,
                relative_l2=float(delta.norm()/b.detach().double().norm().clamp_min(1e-20)))


def boundary_reference(h,e,gate,legal):
    """Direct FP64 receiver loop on exact source-oriented gate inputs."""
    from .dynamic import OFFSETS
    b,c,hh,ww=h.shape
    result=torch.zeros((b,2*c,hh,ww),dtype=torch.float64)
    h,e,gate,legal=(t.detach().cpu().double() for t in (h,e,gate,legal))
    for batch in range(b):
        for y in range(hh):
            for x in range(ww):
                degree=0
                for k,(dy,dx) in enumerate(OFFSETS[1:],1):
                    if not legal[batch,k,y,x]:
                        continue
                    degree+=1
                    difference=torch.cat((h[batch,:,y+dy,x+dx]-h[batch,:,y,x],
                                          e[batch,:,y+dy,x+dx]-e[batch,:,y,x]))
                    result[batch,:,y,x]+=(1-gate[batch,k,y,x])*difference
                result[batch,:,y,x]/=max(1,degree)
    return result


def configured_block(device):
    c=8
    block=model.JointBlock(c).to(device)
    with torch.no_grad():
        block.center_head.weight.zero_()
        block.center_head.bias.zero_()
        block.center_head.weight[0,0]=1
    h=torch.arange(c*6,device=device,dtype=torch.float32).reshape(1,c,2,3)*.125
    h[:,0]=torch.tensor([[.5,-.5,-1.5],[.5,-.5,-1.5]],device=device)
    e=(h.sin()*3).cos()
    valid=torch.ones(1,1,2,3,device=device,dtype=torch.bool)
    valid[...,1,2]=False
    return block,h,e,valid


def boundary_and_ports(device):
    block,h,e,valid=configured_block(device)
    amps=[]
    with block.update.register_forward_pre_hook(lambda _m,args: amps.append(args[0])):
        old=old_snapshot(valid,h)
        # Neighbor x=0/1 have coincident centers, distinct one-hot identities,
        # equal p=1 and eta=.5, so their fused gate equals .5.
        pn=valid.float()
        distinct=old._replace(p=pn)
        same_ids=old.ids.clone()
        same_ids[0,0,0,1]=same_ids[0,0,0,0]
        same_owner=distinct._replace(ids=same_ids)
        fg_bg=pn.clone()
        fg_bg[0,0,0,1]=0.
        contrast=distinct._replace(p=fg_bg)
        grid=model.xy_grid(e,4)
        report={}
        for name,old_i,expected in (("coincident_distinct",distinct,.5),
                                    ("coincident_shared",same_owner,1.),
                                    ("foreground_background",contrast,0.)):
            with torch.autocast(device.type,dtype=torch.bfloat16):
                new,d=block(old_i,e,torch.zeros_like(e),valid,grid,4,use_mass=True,first_round=False)
            c,rho,_=identity_gate(old_i.p,old_i.ids,old_i.q,old_i.unknown,valid,block.kappa_eta.sigmoid())
            neigh=torch.cat([model._neighbour(old_i.p,dy,dx) for dy,dx in model.OFFSETS],dim=1)
            expected_gate=(1-(old_i.p-neigh).abs())*((1-rho)*d["affinity"]+rho*c)
            expected_gate=torch.cat((valid.float(),expected_gate[:,1:]),1).masked_fill(~d["legal"],0)
            close(expected_gate[0,5,0,0],expected_gate.new_tensor(expected))
            close(d["fused_gate"],expected_gate)
            scalar=model.boundary_messages(h,e,d["fused_gate"],d["legal"],implementation="scalar")
            physical=boundary_reference(h,e,expected_gate,d["legal"]).to(device,scalar.dtype)
            close(scalar,physical)
            close(d["boundary"],physical)
            predicted=amps[-1][:,3*h.shape[1]:5*h.shape[1]]
            oracle=boundary_reference(h,e,expected_gate,d["legal"]).to(device,predicted.dtype)
            close(predicted,oracle)
            joined=amps[-1]
            assert joined.shape[1]==6*h.shape[1]+36
            resolved=1-new.unknown
            resolved=resolved.masked_fill(~valid,0)
            safe=torch.where(resolved>0,resolved,torch.ones_like(resolved))
            kappa=((4*(new.q/safe).square().sum(1,keepdim=True)-1)/3).clamp(0,1)
            kappa=kappa.masked_fill(resolved<=0,0)
            close(joined[:,-3:],torch.cat((new.p,resolved,kappa),1).to(joined.dtype),atol=0,rtol=0)
            report[name]=dict(selected_fused_gate=float(expected_gate[0,5,0,0].detach()),
                              max_boundary_error=tensor_error(predicted,oracle),
                              scalar_vs_fp64_boundary=tensor_error(scalar,physical),
                              vectorized_vs_fp64_boundary=tensor_error(d["boundary"],physical),
                              combined_dtype=str(joined.dtype),
                              state_ports_use_new_snapshot=True)
    return report


def hg_target_device(device):
    """BF16 descriptors with real FP32 support arithmetic on the named device."""
    layer=RegionRead(1).to(device)
    with torch.no_grad():
        layer.project.weight.zero_()
        layer.project.bias.zero_()
        layer.project.weight[0,0,0,0]=1
    box=(1,1,1,2)
    evidence=torch.zeros(box,device=device,dtype=torch.bfloat16)
    valid=torch.ones(box,device=device,dtype=torch.bool)
    ids=torch.zeros((1,4,1,2),device=device,dtype=torch.long)
    ids[:,0]=1
    q=ids.float()
    rows={}
    for requested in (0.,1e-20,1e-35,1e-40,9e-13,EPS,1.1e-12,.5):
        h=torch.tensor([1.,-2.],device=device,dtype=torch.bfloat16).reshape(box).requires_grad_()
        p=torch.full(box,requested*.5,device=device,dtype=torch.float32).requires_grad_()
        p_check=p.detach().clone()
        with torch.autocast(device.type,dtype=torch.bfloat16):
            g,d=layer(h,evidence,p,ids,q,valid)
        a=d["area"][0,0]
        if a.dtype!=torch.float32 or any(d[name].dtype!=torch.float32 for name in ("region","weights","value")):
            raise ValueError("An H/G contiguous ledger was converted out of FP32")
        close(p.detach(),p_check,atol=0,rtol=0)
        expect_active=requested>EPS
        assert bool(d["active"][0,0]) is expect_active
        actual=float(a.detach())
        flushed=requested!=0 and actual==0
        if flushed and requested>=torch.finfo(torch.float32).tiny:
            raise ValueError("An FP32 normal support value flushed to zero")
        if not flushed and abs(actual-requested)>max(1e-45,requested*2e-6):
            raise ValueError(f"Real support mass changed at {requested:g}")
        purpose=d["region"][0,0,0]
        close(purpose,purpose.new_tensor(-.5 if expect_active else 1.))
        close(g[:,0],p[:,0]*( -.5 if expect_active else 1.),atol=1e-45,rtol=1e-5)
        grads=torch.autograd.grad(g.sum(),(h,p))
        if not all(t.isfinite().all() for t in (g,*d.values(),*grads)):
            raise ValueError(f"Nonfinite H/G gradient at {requested:g}")
        rows[f"{requested:g}"]=dict(actual_area=actual,normalization_branch=expect_active,
            real_support_not_changed_by_threshold=not flushed or requested<torch.finfo(torch.float32).tiny,
            flushed_to_zero=flushed,h=grad_stats(grads[0]),p=grad_stats(grads[1]))
    return dict(device=str(device),autocast="bf16",fp32_region_and_support=True,cases=rows,
                subnormal_fixture_preserved=not rows["1e-40"]["flushed_to_zero"])


def matched_gate(device):
    """Vectorized comparison against its separately retained scalar reference."""
    h=torch.randn((2,8,2,3),device=device)
    val=torch.ones(2,1,2,3,device=device,dtype=torch.bool)
    val[1,:,-1,-1]=False
    p,ids,q,u=cold_start(val)
    # Use shared IDs, sparse slots, varied probabilities, and one fully
    # unresolved valid point; avoid artificial ID 0 collisions.
    ids[:,1,:,0]=2
    q[:,0,:,0]=.4
    q[:,1,:,0]=.3
    u[:,:, :,0]=.3
    q[0,:,-1,-1]=0.
    u[0,:,-1,-1]=1.
    ids[0,:,-1,-1]=0
    p=(p+.05*h[:,:1].tanh()).masked_fill(~val,0).requires_grad_()
    q=q.requires_grad_()
    eta=torch.tensor(.5,device=device,requires_grad=True)
    def result(kind):
        return identity_gate(p,ids,q,u,val,eta,implementation=kind)
    exact,vec=result("scalar"),result("vectorized")
    for left,right in zip(exact,vec,strict=True):
        close(left,right)
    scalar_g,vec_g=(torch.autograd.grad(sum(v.square().sum() for v in outputs),(p,q,eta))
                   for outputs in (exact,vec))
    for left,right in zip(scalar_g,vec_g,strict=True):
        close(left,right)
    return dict(outputs=[tensor_error(v,s) for v,s in zip(vec,exact,strict=True)],
                gradients=[tensor_error(v,s) for v,s in zip(vec_g,scalar_g,strict=True)],
                same_fp32_ledger=True)


def fallback_and_pairs(device):
    head=model.JointHead().to(device)
    rect=torch.tensor([[0.,0.,32.,32.]],device=device)
    targets=[dict(boxes=torch.tensor([[3.,0.,5.,8.],[12.,10.,24.,25.]],device=device),
                  labels=torch.tensor([1,3],device=device),ignore_boxes=torch.empty(0,4,device=device))]
    raw=[]
    grids=[]
    for stride in (4,8,16,32):
        size=32//stride
        blank=torch.zeros((1,1,size,size),device=device)
        raw.append(dict(cls=blank.expand(-1,10,-1,-1),box=blank.expand(-1,4,-1,-1)+stride,
                        centerness=blank))
        grids.append(model.xy_grid(blank,stride))
    centers=torch.cat([x.flatten(2).transpose(1,2) for x in grids],1)
    loss,records,masks=head.loss_batch(raw,targets,rect,[centers],return_assignments=True)
    if not torch.isfinite(loss) or records[0]["represented_targets"]!=2:
        raise ValueError("The external fallback target lost ordinary detector supervision")
    fallback=sum(int(row["fallback"].sum()) for row in masks.values())
    outside=sum(int(row["outside_fallback"].sum()) for row in masks.values())
    assert (fallback,outside)==(1,1)
    ordinary_core=ordinary_background=0
    for stride,grid in zip((4,8,16,32),grids,strict=True):
        valid=torch.ones_like(grid[:,:1],dtype=torch.bool)
        row=masks[stride]
        ex=row["outside_fallback"]
        assert row["positive"][ex].all()
        before=model.core_labels(grid,valid,targets)
        after=model.core_labels(grid,valid,targets,outside_fallback=ex)
        if ex.any():
            assert (before[ex]==0).all() and (after[ex]<0).all()
        close(after[~ex],before[~ex],atol=0,rtol=0)
        ordinary_core+=int(((after>0)&~ex).sum())
        ordinary_background+=int(((after==0)&~ex).sum())
    assert ordinary_core and ordinary_background
    labels=torch.tensor([[[[1,1]]]],device=device)
    resolved=torch.ones_like(labels,dtype=torch.float32)
    before=model.pair_mask(labels,resolved)
    resolved[...,0]=0
    after=model.pair_mask(labels,resolved)
    assert int(before.sum())==2 and not after.any()
    return dict(external_bbox=[3,0,5,8],fallback_points=fallback,outside_box_fallbacks=outside,
                all_gt_still_assigned=True,outside_fallback_labels_ignored=True,
                unchanged_ordinary_core_points=ordinary_core,unchanged_ordinary_bg_points=ordinary_background,
                pair_count_resolved=int(before.sum()),pair_count_one_endpoint_U_eq_1=int(after.sum()))


def tagged_close(a,b,what,**tolerance):
    try:
        close(a,b,**tolerance)
    except AssertionError as error:
        raise AssertionError(f"{what} (observed {a.dtype}, reference {b.dtype}): {error}") from error


def compare_continuous(a,b,*,dtype,what):
    what=f"{dtype}/{what}"
    if not a.is_floating_point():
        tagged_close(a,b,what,atol=0,rtol=0)
        return dict(discrete_exact=True)
    if not a.isfinite().all() or not b.isfinite().all():
        raise ValueError(f"Nonfinite tensor in {what}")
    error=tensor_error(a,b)
    if dtype=="checkpoint":
        # Identical mathematical operations and precision. A small FP32 sum
        # tolerance allows atomic accumulation order, never route differences.
        tagged_close(a,b,what)
    elif a.dtype==torch.bfloat16 or b.dtype==torch.bfloat16:
        # One ULP at unit scale is 0.0078125 for BF16.
        tagged_close(a.float(),b.float(),what,atol=.0078125,rtol=.0078125)
        if error["relative_l2"]>0.008:
            raise ValueError(f"BF16 relative L2 exceeded 0.8% in {what}")
    else:
        tagged_close(a,b,what)
    return error


def full_trial(network,images,rects,targets,on,variant,*,amp=True):
    trace_paths=variant not in ("checkpoint","plain_loss")
    named_modules={name:block for name,block in network.named_modules()
                   if isinstance(block,model.JointBlock)}
    routes=defaultdict(list)
    center_calls=[]
    with ExitStack() as stack:
        for name,block in named_modules.items():
            stack.enter_context(block.region_read.register_forward_pre_hook(
                lambda _block,args,name=name:routes[name].append(args[3].detach().clone())))
        stack.enter_context(network.last_block(4).center_head.register_forward_pre_hook(
            lambda _block,args:center_calls.append(args[0])))
        with torch.autocast(images.device.type,dtype=torch.bfloat16,enabled=amp):
            raw,levels=network(images,rects,use_mass=on,
                return_details=True if trace_paths else "loss")
            detection,det_records=network.loss(raw,targets,rects,levels,auxiliary=False)
            auxiliary,_=network.loss(raw,targets,rects,levels,auxiliary=True)
        forward_routes={key:tuple(values) for key,values in routes.items()}
        center=final_center(raw[0],network.head,4)
        close(center_calls[-1],levels[4]["state"].h,atol=0,rtol=0)
        keep=(levels[4]["valid"]).expand_as(center)
        close(center[keep],levels[4]["centers_final"][keep],atol=4e-6)
        last_block=network.last_block(4)
        watched_params={"center_weight":last_block.center_head.weight,"retention_weight":last_block.retention_head.weight,
                        "region_projection":last_block.region_read.project.weight,"gate_eta":last_block.kappa_eta,
                        "stem_first_weight":network.stem[0][0].weight}
        state=levels[4]["state"]
        if trace_paths:
            detail=levels[4]["last"]
            traced=dict(h_final=state.h,H_last=detail["H"],G_last=detail["G"],p_last=state.p,q_last=state.q)
            named=traced | watched_params
            final_box=center[:,0,2:8,3:10].square().mean()
            paths={"detect_only":grad_of(detection,named),"combined_aux":grad_of(auxiliary,named),
                   "final_center_only":grad_of(final_box,{k:traced[k] for k in ("h_final","H_last","G_last")})}
            for rec in paths.values():
                require_gradients(rec)
        else:
            paths={}
        for name,items in routes.items():
            if len(items)!=2:
                raise ValueError(f"Unexpected forward round count at {name}: {len(items)}")
        values=torch.autograd.grad(auxiliary,tuple(watched_params.values()),allow_unused=False)
        recomputed={name:tuple(items[2:]) for name,items in routes.items() if len(items)>2}
        if variant=="checkpoint":
            if set(recomputed)!=set(forward_routes):
                raise ValueError("Not every checkpointed block recorded recomputed routes")
            for name,record in recomputed.items():
                if len(record)!=2:
                    raise ValueError(f"Incorrect 2-round recomputation at {name}")
                for index,(first,replayed) in enumerate(zip(forward_routes[name],record,strict=True)):
                    tagged_close(replayed,first,f"checkpoint/recomputed_route.{name}.{index}",atol=0,rtol=0)
        elif recomputed:
            raise ValueError("Plain model unexpectedly recomputed hard routes")
    return dict(raw=raw,levels=levels,losses=(detection,auxiliary),routes=forward_routes,
                gradients=dict(zip(watched_params,values,strict=True)),paths=paths,
                recompute_rounds=sum(map(len,recomputed.values())),records=det_records)


def stable_tie_checkpoint(device):
    from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop
    from .joint_state import ownership
    valid=torch.ones(1,1,3,3,device=device,dtype=torch.bool)
    p,ids,q,u=cold_start(valid)
    flow=torch.zeros(1,9,3,3,device=device)
    for slot,(dy,dx) in enumerate(model.OFFSETS):
        flow[0,slot,1-dy,1-dx]=.125
    flow.requires_grad_()
    trace=[]
    def trial(inputs,p,ids,q,u,valid):
        _,roots,value,_,_=ownership(inputs,p,ids,q,u,valid,torch.zeros_like(p),torch.full_like(p,-5))
        trace.append(roots.detach().clone())
        return value[0,1,1,1].square()
    plain=trial(flow,p,ids,q,u,valid)
    with set_checkpoint_early_stop(False):
        staged=checkpoint(trial,flow,p,ids,q,u,valid,use_reentrant=False)
    plain_g=torch.autograd.grad(plain,flow)[0]
    staged_g=torch.autograd.grad(staged,flow)[0]
    assert len(trace)==3
    for value in trace:
        assert value[0,:,1,1].tolist()==[5,1,2,3]
    close(trace[0],trace[1],atol=0,rtol=0)
    close(trace[1],trace[2],atol=0,rtol=0)
    close(plain_g,staged_g)
    return dict(central_own_plus_tied_top3=trace[0][0,:,1,1].tolist(),
                forward_and_recompute_routes_identical=True,gradient_error=tensor_error(staged_g,plain_g))


def compare_trials(reference, observed,variant):
    report={}
    for index,(a,b) in enumerate(zip(reference["raw"],observed["raw"],strict=True)):
        for name in a:
            key=f"raw.{index}.{name}"
            report[key]=compare_continuous(b[name],a[name],dtype=variant,what=key)
    for stride,row in reference["levels"].items():
        for name,a,b in zip(row["state"]._fields,row["state"],observed["levels"][stride]["state"],strict=True):
            key=f"S{stride}.{name}"
            report[key]=compare_continuous(b,a,dtype=variant,what=key)
    for i,(a,b) in enumerate(zip(reference["losses"],observed["losses"],strict=True)):
        key=f"loss.{i}"
        report[key]=compare_continuous(b,a,dtype=variant,what=key)
    for name,a in reference["gradients"].items():
        key=f"gradient.{name}"
        b=observed["gradients"][name]
        if variant=="scalar_bf16":
            if not a.isfinite().all() or not b.isfinite().all():
                raise ValueError(f"Nonfinite mixed-precision gradient for {name}")
            report[key]=tensor_error(b,a)
        else:
            report[key]=compare_continuous(b,a,dtype=variant,what=key)
    for name,route in reference["routes"].items():
        for i,(a,b) in enumerate(zip(route,observed["routes"][name],strict=True)):
            tagged_close(b,a,f"{variant}/route.{name}.{i}",atol=0,rtol=0)
    report["discrete_routes_exact"]=True
    return report


def compare_tagged(reference,observed,variant,scope,diagnose=False):
    try:
        return compare_trials(reference,observed,variant)
    except (AssertionError,ValueError) as error:
        tag=f"{scope}: {error}"
        if not diagnose:
            raise AssertionError(tag) from error
        print(tag,flush=True)
        return dict(failed_check=tag,
                    gradient_errors={key:tensor_error(observed["gradients"][key],a)
                                     for key,a in reference["gradients"].items()},
                    differing_route_elements=sum(int((a!=b).count_nonzero())
                        for key,values in reference["routes"].items()
                        for a,b in zip(values,observed["routes"][key],strict=True)))


def model_device(device,*,diagnose=False):
    images,rects,targets,replacements=detector_fixture()
    images,rects=images.to(device),rects.to(device)
    def move(rows):
        return [{key:value.to(device) for key,value in row.items()} for row in rows]
    targets,replacements=move(targets),move(replacements)
    base=model.JointModel().to(device).train()
    initial=state_hash(base)
    record={}
    for arm,on in ARM_NAMES:
        plain=full_trial(base,images,rects,targets,on,"plain")
        checkpointed=model.JointModel(checkpoint_blocks=True).to(device).train()
        checkpointed.load_state_dict(base.state_dict(),strict=True)
        checkpoint_trial=full_trial(checkpointed,images,rects,targets,on,"checkpoint")
        checkpoint_delta=compare_tagged(plain,checkpoint_trial,"checkpoint",f"{arm}/BF16 plain→checkpoint",diagnose)
        controls={}
        if diagnose:
            loss_only=full_trial(base,images,rects,targets,on,"plain_loss")
            repeat=full_trial(base,images,rects,targets,on,"plain_loss")
            for name,left,right in (("plain_debug_vs_loss",plain,loss_only),
                                    ("plain_loss_repeat",loss_only,repeat),
                                    ("loss_vs_checkpoint",loss_only,checkpoint_trial)):
                controls[name]=compare_tagged(left,right,"checkpoint",f"{arm}/BF16 {name}",True)
            del loss_only,repeat
        if state_hash(checkpointed)!=initial:
            raise ValueError("Checker altered checkpointed model parameters")
        # Scalar corrected reference follows the exact same BF16 boundary as
        # vectorized, with all formulas/macrostates held fixed.
        reference=model.JointModel(implementation="scalar").to(device).train()
        reference.load_state_dict(base.state_dict(),strict=True)
        scalar=full_trial(reference,images,rects,targets,on,"scalar")
        vector_delta=compare_tagged(scalar,plain,"scalar_bf16",f"{arm}/BF16 scalar→vectorized",diagnose)
        # FP32 provides the hard arithmetic/derivative identity check. Raw BF16
        # gradients are logged separately: BF16 rep boundaries quantize
        # backward intermediates even when parameter gradient storage is FP32.
        ref_fp32=full_trial(reference,images,rects,targets,on,"scalar",amp=False)
        opt_fp32=full_trial(base,images,rects,targets,on,"plain",amp=False)
        fp32_delta=compare_tagged(ref_fp32,opt_fp32,"fp32",f"{arm}/FP32 scalar→vectorized",diagnose)
        del ref_fp32,opt_fp32
        with torch.no_grad(),torch.autocast(device.type,dtype=torch.bfloat16):
            alternate_raw,alternate_states=base(images,rects,use_mass=on,return_details="loss")
            base.loss(alternate_raw,replacements,rects,alternate_states,auxiliary=True)
        for a,b in zip(plain["raw"],alternate_raw,strict=True):
            for key,before in a.items():
                close(before,b[key],atol=0,rtol=0)
        sample=plain["levels"][4]
        shared=(sample["state"].ids[:,1:]>0)&(sample["state"].q[:,1:]>0)
        assert shared.any()
        record[arm]=dict(checkpoint_bf16=checkpoint_delta,scalar_vs_vectorized_bf16=vector_delta,
                         scalar_vs_vectorized_fp32=fp32_delta,diagnostic_controls=controls,
                         bf16_gradient_equivalence="Finite checked paths and descriptive relative L2; "
                             "independent arithmetic identity is gated in FP32; checkpoint uses strict comparison.",
                         actual_checkpoint_recomputed_rounds=checkpoint_trial["recompute_rounds"],
                         gradient_paths=plain["paths"],init_sha256=initial,
                         GT_replacement_raw_exact=True,nonempty_shared_competitor_slots=int(shared.sum()),
                         feature_dtype=str(sample["state"].h.dtype),area_dtype=str(sample["last"]["region"]["area"].dtype))
        del plain,checkpointed,checkpoint_trial,reference,scalar
    if state_hash(base)!=initial:
        raise ValueError("Checker altered official model initialization")
    failures=[comparison["failed_check"] for arm in record.values()
              for comparison in (arm["checkpoint_bf16"],arm["scalar_vs_vectorized_bf16"],
                                 arm["scalar_vs_vectorized_fp32"],*arm["diagnostic_controls"].values())
              if "failed_check" in comparison]
    return dict(model_arms=record,optimizer_steps=0,EMA_updates=0,new_initialization_sha256=initial,
                diagnostic_comparison_failures=failures)


def run(output,device,*,device_only=False,diagnose=False):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    if device.type=="cuda":
        torch.cuda.manual_seed_all(SEED)
    observed_name=torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU"
    common=dict(device=str(device),device_name=observed_name,torch=str(torch.__version__),
                cuda=torch.version.cuda,seed=SEED,precision="BF16 autocast with FP32 geometry/ledgers/HG",
                numeric_runtime=dict(deterministic=torch.are_deterministic_algorithms_enabled(),
                                     cudnn_deterministic=torch.backends.cudnn.deterministic,
                                     cudnn_benchmark=torch.backends.cudnn.benchmark,
                                     cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                                     matmul_precision=torch.get_float32_matmul_precision()),
                fp32_tolerance=dict(atol=ATOL,rtol=RTOL),
                model_bf16_reference_tolerance=dict(atol=.0078125,rtol=.0078125,relative_l2_max=.008),
                source_sha256={name:sha(Path(__file__).with_name(name)) for name in
                               ("check_joint_v2.py","joint_model.py","joint_state.py","static_detector.py")})
    checks={"new_ports_and_final_fused_gate":try_check(lambda:boundary_and_ports(device)),
            "out_of_box_fallback_and_resolved_core_pairs":try_check(lambda:fallback_and_pairs(device))}
    gradient={"tiny_HG":try_check(lambda:hg_target_device(device)),
              "matched_reference_and_checkpoint_model":try_check(lambda:model_device(device,diagnose=diagnose)),
              "equal_score_route_checkpoint":try_check(lambda:stable_tie_checkpoint(device))}
    model_check=gradient["matched_reference_and_checkpoint_model"]
    if model_check.get("diagnostic_comparison_failures"):
        model_check["verdict"]="FAIL"
    state={"matched_identity_gate_fp32":try_check(lambda:matched_gate(device))}
    if not device_only:
        state["fp64_ownership_cpu_reference"]=try_check(merge_reference)
    diagnostics=try_check(diagnostic_fixture)
    checks["four_fixes"]={k:checks["new_ports_and_final_fused_gate"]["verdict"] for k in
                           ("explicit_new_foreground_resolved_kappa_ports","boundary_uses_final_fused")}
    checks["four_fixes"].update({k:checks["out_of_box_fallback_and_resolved_core_pairs"]["verdict"] for k in
                                 ("outside_fallback_loss_isolation","skip_unresolved_pair_endpoints")})
    success=lambda group:all(value["verdict"]=="PASS" for value in group.values())
    files={
        "contract_fixes.json":dict(common,passed=success({k:v for k,v in checks.items() if k!="four_fixes"}),
                                   checks=checks),
        "state_contract_checks.json":dict(common,passed=success(state),checks=state),
        "gradient_paths.json":dict(common,passed=success(gradient),checks=gradient),
        "ownership_diagnostics.json":dict(common,passed=diagnostics["verdict"]=="PASS",checks=diagnostics)}
    output.mkdir(parents=True,exist_ok=True)
    for filename,data in files.items():
        (output/filename).write_text(json.dumps(data,allow_nan=False,ensure_ascii=False,indent=2)+"\n",
                                     encoding="utf8")
    return all(record["passed"] for record in files.values())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--device-only",action="store_true")
    parser.add_argument("--diagnose-model",action="store_true",
                        help="Report failing comparisons and repeat BF16 plain loss-only controls")
    parser.add_argument("--deterministic",action="store_true",
                        help="Audit repeatability; launch CUDA with CUBLAS_WORKSPACE_CONFIG=:4096:8")
    parser.add_argument("--ieee-fp32",action="store_true",
                        help="Disable TF32 convolution and matmul for the FP32 reference")
    args=parser.parse_args()
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False
    if args.ieee_fp32:
        torch.backends.cudnn.allow_tf32=False
        torch.set_float32_matmul_precision("highest")
    if not run(args.output,torch.device(args.device),device_only=args.device_only,diagnose=args.diagnose_model):
        raise SystemExit(1)


if __name__=="__main__":
    main()
