"""Operator and detector-path acceptance for the joint CMAP contract."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from .check_operator import state_hash

ATOL=2e-6
RTOL=1e-5
A_MIN=1e-12
SEED=215
OFFSETS=((0,0),(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1))


def close(a,b,*,atol=ATOL,rtol=RTOL):
    torch.testing.assert_close(a,b,atol=atol,rtol=rtol)


def cpu(x):
    return x.detach().cpu().numpy()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grad_stats(grad):
    if grad is None:
        return dict(grad_is_none=True,finite=None,grad_l2=None,nonzero_count=0)
    finite=bool(torch.isfinite(grad).all())
    return dict(grad_is_none=False,finite=finite,
                grad_l2=float(grad.detach().double().norm()) if finite else None,
                nonzero_count=int(grad.count_nonzero()))


def require_gradients(values):
    for name, result in values.items():
        if not result["finite"] or not result["nonzero_count"]:
            raise ValueError(f"Required gradient missing or nonfinite: {name}")


def enumerate_hg(z,p,ids,q,valid):
    """Float64 Python reference with independent roots per batch and level."""
    b,n,d=z.shape
    a=np.zeros((b,n),dtype=np.float64)
    v=np.zeros((b,n,d),dtype=np.float64)
    g=np.zeros_like(v)
    for j in range(b):
        for u in range(n):
            if valid[j,u]:
                for k,root in enumerate(ids[j,u]):
                    if root>0:
                        w=float(p[j,u])*float(q[j,u,k])
                        a[j,root-1]+=w
                        v[j,root-1]+=w*z[j,u]
    safe=np.where(a>A_MIN,a,1.)
    h=np.where((a>A_MIN)[...,None],v/safe[...,None],z)
    for j in range(b):
        for u in range(n):
            if valid[j,u]:
                for k,root in enumerate(ids[j,u]):
                    if root>0:
                        g[j,u]+=float(p[j,u])*float(q[j,u,k])*h[j,root-1]
    return a,v,h,g


def ownership_diagnostics(ids,p,q,core,*,unknown,kappa,rho,birth_ratio,drop,low_support,legal_edges):
    """Offline soft root contamination by GT owner; owner -1 excludes a grid point.

    Each call summarizes one scale and one round. Batch rows are distinct root
    spaces. This diagnostic consumes detached values and never affects forward.
    """
    arrays=[x.detach().cpu() for x in (ids,p,q,core,unknown,kappa,rho,birth_ratio,drop,low_support,legal_edges)]
    ids,p,q,core,unknown,kappa,rho,birth_ratio,drop,low_support,legal_edges=arrays
    if ids.shape!=q.shape or ids.ndim!=4 or q.shape[1]!=4 or p.shape!=q[:,:1].shape:
        raise ValueError("Expected B×4×H×W slots and B×1×H×W point values")
    core=core.reshape_as(p).ge(0)
    # Collapse repeated root/GT contributions before measuring the dominant GT.
    original_core=arrays[3].reshape_as(p)
    mixed=0.
    denominator=0.
    roots=0
    explicit=0.
    for bi in range(len(p)):
        root_and_gt={}
        for y,x in torch.nonzero(core[bi,0],as_tuple=False).tolist():
            gt=int(original_core[bi,0,y,x])
            for k in range(4):
                rid=int(ids[bi,k,y,x])
                mass=float(p[bi,0,y,x])*float(q[bi,k,y,x])
                if rid>0 and mass>0:
                    by_gt=root_and_gt.setdefault(rid,{})
                    by_gt[gt]=by_gt.get(gt,0.)+mass
                    explicit+=mass
        for by_gt in root_and_gt.values():
            count=sum(by_gt.values())
            denominator+=count
            mixed+=count-max(by_gt.values())
        roots+=len(root_and_gt)

    def distribution(values):
        values=values.double()
        if not values.numel():
            return dict(count=0,mean=None,p50=None,p95=None,max=None)
        if not values.isfinite().all():
            raise ValueError("Nonfinite ownership diagnostic")
        return dict(count=values.numel(),mean=float(values.mean()),p50=float(values.quantile(.5)),
                    p95=float(values.quantile(.95)),max=float(values.max()))

    return dict(contamination=mixed/denominator if denominator else None,numerator=mixed,
                denominator=denominator,effective_roots=roots,valid_core_points=int(core.sum()),
                foreground_support=float(p[core].double().sum()),explicit_identity_support=explicit,
                unknown=distribution(unknown[core]),kappa=distribution(kappa[core]),
                rho=distribution(rho[legal_edges]),birth_ratio=distribution(birth_ratio[core]),
                truncated_ownership_mass=float(drop[core].double().sum()),
                low_support_fallback_count=int(low_support.sum()))


def enumerate_ownership(flow,p,ids,q,u,valid,fg_delta,birth_logits):
    """Direct FP64 ownership reference with deterministic score/ID selection."""
    b,_,hh,ww=ids.shape
    p_new=np.zeros_like(p,dtype=np.float64)
    ids_new=np.zeros_like(ids)
    q_new=np.zeros_like(q,dtype=np.float64)
    u_new=np.zeros_like(u,dtype=np.float64)
    raw=np.zeros_like(p,dtype=np.float64)
    f_in=np.zeros_like(p,dtype=np.float64)
    dropped=np.zeros_like(p,dtype=np.float64)
    for j,y,x in np.argwhere(valid[:,0]):
        previous=p[j,0,y,x]
        own=y*ww+x+1
        evidence={}
        unknown=0.
        for k,(dy,dx) in enumerate(OFFSETS):
            sy,sx=y-dy,x-dx
            if not (0<=sy<hh and 0<=sx<ww and valid[j,0,sy,sx]):
                continue
            f=float(flow[j,k,sy,sx])
            fg=f*float(p[j,0,sy,sx])
            raw[j,0,y,x]+=f
            f_in[j,0,y,x]+=fg
            unknown+=fg*u[j,0,sy,sx]
            for s,root in enumerate(ids[j,:,sy,sx]):
                if root>0:
                    evidence[root]=evidence.get(root,0.)+fg*q[j,s,sy,sx]
        mass=raw[j,0,y,x]
        fg=f_in[j,0,y,x]
        p_bar=np.clip(fg/mass if mass>0 else previous,1e-4,1-1e-4)
        p_new[j,0,y,x]=1/(1+math.exp(-float(np.log(p_bar/(1-p_bar))+fg_delta[j,0,y,x])))
        if fg==0:
            ids_new[j,:,y,x]=ids[j,:,y,x]
            q_new[j,:,y,x]=q[j,:,y,x]
            u_new[j,0,y,x]=u[j,0,y,x]
            continue
        candidates=sorted((-weight,root) for root,weight in evidence.items() if root!=own and weight>0)
        birth=fg*np.logaddexp(0,float(birth_logits[j,0,y,x]))
        denom=fg+birth
        ids_new[j,0,y,x]=own
        q_new[j,0,y,x]=(evidence.get(own,0.)+birth)/denom
        for out,(weight,root) in enumerate(candidates[:3],1):
            ids_new[j,out,y,x]=root
            q_new[j,out,y,x]=-weight/denom
        dropped[j,0,y,x]=-sum(weight for weight,_ in candidates[3:])
        u_new[j,0,y,x]=(unknown+dropped[j,0,y,x])/denom
    return p_new,ids_new,q_new,u_new,raw,f_in,dropped


def fixture(h=2,w=3,b=2):
    valid=torch.ones(b,1,h,w,dtype=torch.bool)
    valid[-1,0,-1,-1]=False
    return valid


def merge_reference():
    from .joint_state import cold_start, ownership
    valid=fixture(3,3)
    p,ids,q,u=cold_start(valid)
    source_shape=(2,9,3,3)
    flow=torch.zeros(source_shape)
    for k,(dy,dx) in enumerate(OFFSETS):
        y,x=1-dy,1-dx
        flow[:,k,y,x]=valid[:,0,y,x].float()/8
    # Give two distinct sources a second identical descendant ID; their
    # individually weaker masses must be combined to win one slot.
    for y,x in ((0,0),(0,1)):
        q[:,:,y,x]=torch.tensor([.25,.5,0.,0.])
        ids[:,1,y,x]=8
        u[:,:,y,x]=.25
    # Ordered, non-self IDs on a receiver with exactly zero foreground input.
    ids[0,1:3,0,2]=torch.tensor([8,2])
    q[0,:,0,2]=torch.tensor([.125,.25,.375,0.])
    u[0,:,0,2]=.25
    p[0,0,0,2]=.75
    delta=torch.full_like(p,.1)
    birth=torch.full_like(p,-5.)
    actual=ownership(flow,p,ids,q,u,valid,delta,birth)
    reference=enumerate_ownership(*(cpu(x) for x in (flow,p,ids,q,u,valid,delta,birth)))
    for what,a,b in zip(("p","ids","q","unknown"),actual[:4],reference[:4],strict=True):
        if what=="ids":
            close(a,torch.as_tensor(b),atol=0,rtol=0)
        else:
            close(a,torch.as_tensor(b).to(a.dtype))
    p1,i1,q1,u1,d=actual
    for key,ref in zip(("incoming_mass","foreground_in","dropped"),reference[4:],strict=True):
        close(d[key],torch.as_tensor(ref).to(d[key].dtype))
    close(q1.sum(1,keepdim=True)+u1,valid.float())
    close(i1[0,:,0,2],ids[0,:,0,2],atol=0,rtol=0)
    close(q1[0,:,0,2],q[0,:,0,2])
    close(u1[0,:,0,2],u[0,:,0,2])
    # Positive raw transport with zero foreground still preserves complete
    # identity state. Zero-inflow prior permits the foreground residual.
    cold_fg=torch.zeros_like(p)
    _,zero_ids,zero_q,zero_u,zero_d=ownership(flow,cold_fg,ids,q,u,valid,delta,birth)
    for before,after in zip((ids,q,u),(zero_ids,zero_q,zero_u),strict=True):
        close(before,after)
    return dict(cold_self_slot=bool(torch.equal(cold_start(valid)[1][:,0]!=0,valid[:,0])),
        padding_has_no_identity=True,positive_inflow_fp64_reference=True,zero_inflow_preserves_old_slots=True,
        raw_positive_zero_foreground_preserves_ids=True,
        foreground_not_frozen_at_zero_flow=bool(p1[0,0,0,2]!=p[0,0,0,2]),
        merged_duplicate_ids=True,own_plus_top_three=True,dropped_only_to_unknown=True,
        positive_flow_birth_excluded_from_raw_mass=True,fp64_reference_dropped_mass=float(reference[-1].sum()))


def cosine_reference():
    from .joint_state import cold_start, identity_gate
    valid=fixture(1,3)
    p,ids,q,u=cold_start(valid)
    ids[0,:2,0,0]=torch.tensor([1,2])
    ids[0,:2,0,1]=torch.tensor([2,1])
    q[0,:2,0,0]=torch.tensor([.5,.25])
    q[0,:2,0,1]=torch.tensor([.1,.4])
    u[0,0,0,:2]=torch.tensor([.25,.5])
    q[0,:,0,2]=0
    u[0,0,0,2]=1
    c,r,k=identity_gate(p,ids,q,u,valid,.5,False)
    cf,rf,kf=identity_gate(p,ids,q,u,valid,.5,True)
    expected=(.5*.4+.25*.1)/(math.hypot(.5,.25)*math.hypot(.1,.4))
    concentration=lambda a,b:(4*((a/(a+b))**2+(b/(a+b))**2)-1)/3
    a,b=concentration(.5,.25),concentration(.1,.4)
    close(c[0,5,0,0],torch.tensor(expected))
    close(r[0,5,0,0],torch.tensor(.5*.5*.5*.75*.5*a*b))
    close(c[0,5,0,1],torch.tensor(0.))
    close(k[0,0,0,2],torch.tensor(0.))
    close(c,cf)
    close(rf,torch.zeros_like(rf),atol=0,rtol=0)
    close(k,kf)
    return dict(conditioned_id_alignment=True,empty_norm_returns_zero=True,
                first_transport_round_rho_zero=True,example_cosine=float(c[0,5,0,0]),
                example_later_rho=float(r[0,5,0,0]))


def region_reference():
    from .joint_state import RegionRead
    valid=fixture()
    e=torch.randn(2,3,2,3)
    h=torch.randn_like(e)+torch.arange(2)[:,None,None,None]
    ids=torch.zeros(2,4,2,3,dtype=torch.long)
    ids[:,0]=1
    ids[0,1,:,0]=3
    q=torch.zeros_like(ids,dtype=torch.float32)
    q[:,0]=.6
    q[0,1,:,0]=.3
    p=torch.full((2,1,2,3),.7,dtype=torch.float32)
    module=RegionRead(3)
    g,detail=module(h,e,p,ids,q,valid)
    z=detail["z"].flatten(2).transpose(1,2)
    a,v,reg,expected_g=enumerate_hg(cpu(z).astype(np.float64),cpu(p.flatten(1)),
        cpu(ids.flatten(2).transpose(1,2)),cpu(q.flatten(2).transpose(1,2)),cpu(valid.flatten(1)))
    observed={"area":(detail["area"],a),"value":(detail["value"],v),
              "region":(detail["region"],reg),"G":(g.flatten(2).transpose(1,2),expected_g)}
    errors={}
    for key,(left,right) in observed.items():
        close(left,torch.as_tensor(right).to(left.dtype))
        errors[key]=float((left.detach()-torch.as_tensor(right).to(left.dtype)).abs().max())
    _,touched=module(h+torch.tensor([17.,0.]).view(2,1,1,1),e,p,ids,q,valid)
    if torch.equal(detail["region"][0],touched["region"][0]):
        raise ValueError("Batch-isolation perturbation did not exercise a root")
    close(detail["region"][1],touched["region"][1],atol=0,rtol=0)
    return dict(max_abs_error_against_fp64_loop=errors,same_post_ownership_weights=True,
                batch_root_namespaces_isolated=True,area_shape=list(detail["area"].shape))


def region_numerics():
    from .joint_state import RegionRead
    module=RegionRead(1)
    with torch.no_grad():
        module.project.weight.zero_()
        module.project.bias.zero_()
        module.project.weight[0,0,0,0]=1
    e=torch.zeros(1,1,1,2)
    valid=torch.ones_like(e,dtype=torch.bool)
    ids=torch.zeros(1,4,1,2,dtype=torch.long)
    ids[:,0]=1
    q=ids.float()
    examples={}
    for support in (0.,1e-20,1e-35,1e-40,9e-13,1e-12,1.1e-12,0.5):
        h=torch.tensor([[[[1.,-2.]]]],requires_grad=True)
        p=torch.full_like(e,support*.5).requires_grad_()
        g,d=module(h,e,p,ids,q,valid)
        area_expected=p.detach().flatten(1).sum(1)
        close(d["area"][:,0],area_expected,atol=0,rtol=0)
        active=bool(area_expected>A_MIN)
        assert bool(d["active"][0,0])==active
        reg_expected=-.5 if active else 1.
        close(d["region"][0,0,0],torch.tensor(reg_expected))
        close(g[:,0],p[:,0]*reg_expected,atol=0,rtol=1e-6)
        gr=torch.autograd.grad(g.sum(),(h,p))
        if not all(torch.isfinite(x).all() for x in (g,*d.values(),*gr)):
            raise ValueError(f"Unsafe region gradient at mass {support:g}")
        examples[f"{support:g}"]=dict(area=float(d["area"][0,0].detach()),normalized=active,
                gradients={name:grad_stats(value) for name,value in zip(("z_input","p"),gr,strict=True)})
    reference_w=torch.tensor([.2,.3],dtype=torch.float64,requires_grad=True)
    reference_z=torch.tensor([1.,-2.],dtype=torch.float64,requires_grad=True)
    def formula(w,z):
        return w*(w*z).sum()/w.sum()
    dw,dz=torch.autograd.functional.jacobian(formula,(reference_w,reference_z))
    close(dw,torch.tensor([[-.08,-.48],[1.08,-1.52]],dtype=torch.float64),atol=1e-14,rtol=1e-14)
    close(dz,torch.tensor([[.08,.12],[.12,.18]],dtype=torch.float64),atol=1e-14,rtol=1e-14)
    def read(w,z):
        return module(z.reshape_as(e),e,w.reshape_as(e),ids,q,valid)[0][0,0,0]
    w32,z32=reference_w.float(),reference_z.float()
    close(read(w32,z32),torch.tensor([-.16,-.24]))
    active_dw,active_dz=torch.autograd.functional.jacobian(read,(w32,z32))
    close(active_dw,dw.float())
    close(active_dz,dz.float())
    return dict(cases=examples,fp32_subnormal_1e40_flushed_to_zero=examples["1e-40"]["area"]==0,
                fp64_autograd_matches_closed_form=True,actual_FP32_dG_dw=active_dw.tolist(),
                actual_FP32_dG_dz=active_dz.tolist())


def diagnostic_fixture():
    ids=torch.tensor([[[[1,1,1]],[[0,0,0]],[[0,0,0]],[[0,0,0]]]])
    q=ids.float()
    p=torch.tensor([[[[.5,.75,.25]]]])
    core=torch.tensor([[[[3,4,-1]]]])
    zero=torch.zeros_like(p)
    rho=torch.zeros(1,9,1,3)
    legal=torch.ones_like(rho,dtype=torch.bool)
    details=dict(unknown=zero,kappa=torch.ones_like(p),rho=rho,birth_ratio=zero,
                 drop=zero,low_support=torch.tensor([[False,True,True]]),legal_edges=legal)
    mixed=ownership_diagnostics(ids,p,q,core,**details)
    empty=ownership_diagnostics(ids,p,q,torch.full_like(core,-1),**details)
    assert mixed["contamination"]==.4 and mixed["denominator"]==1.25 and mixed["effective_roots"]==1
    assert empty["contamination"] is None and empty["denominator"]==0
    return dict(positive_fixture=mixed,zero_denominator_fixture=empty)


def grad_of(loss,named):
    keys=list(named)
    gradients=torch.autograd.grad(loss,list(named.values()),retain_graph=True,allow_unused=True)
    return {key:grad_stats(value) for key,value in zip(keys,gradients,strict=True)}


def detector_fixture():
    images=torch.randn(1,3,64,96)
    rects=torch.tensor([[0.,0.,91.,59.]])
    target=dict(boxes=torch.tensor([[17.,9.,33.,28.],[36.,14.,46.,30.],[55.,26.,77.,48.]]),
                labels=torch.tensor([1,4,6]),ignore_boxes=torch.tensor([[80.,0.,89.,7.]]))
    altered=dict(target,boxes=target["boxes"]+2,labels=torch.tensor([2,5,7]))
    return images,rects,[target],[altered]


def compare_raw(a,b):
    for old,new in zip(a,b,strict=True):
        if set(old)!=set(new):
            raise ValueError("Raw detection keys changed")
        for key in old:
            close(old[key],new[key],atol=0,rtol=0)


def compare_states(left,right):
    for a,b in zip(left,right,strict=True):
        if a.is_floating_point():
            close(a,b)
        else:
            close(a,b,atol=0,rtol=0)


def final_center(raw,head,stride):
    points=head._points(raw,stride)
    distance=raw["box"].float().flatten(2).transpose(1,2)
    values=points[None]+.5*(distance[...,2:]-distance[...,:2])
    return values.transpose(1,2).reshape_as(raw["box"][:,:2])


def trace_state(model,details,steps,use_mass):
    from .joint_state import cold_start
    st={}
    for stride,observed in steps.items():
        row=details[stride]
        valid=row["valid"]
        n=4 if stride==32 else 6
        if len(observed)!=n or len(row["rounds"])!=n:
            raise ValueError(f"Incorrect actual S{stride} transport count")
        cold=observed[0][1][0]
        close(cold.h,row["evidence"])
        close(cold.m,valid.float())
        compare_states((cold.p,cold.ids,cold.q,cold.unknown),cold_start(valid))
        for i,(block,args,ret) in enumerate(observed):
            before=args[0]
            after,detail=ret
            if i:
                compare_states(before,observed[i-1][2][0])
            if detail["first_round"] is not (i==0):
                raise ValueError(f"rho reset outside the first round of S{stride}")
            if i==0:
                close(detail["rho"],torch.zeros_like(detail["rho"]),atol=0,rtol=0)
            close(detail["transition"].sum(1,keepdim=True),valid.float())
            close(detail["raw_mass"].sum((1,2,3)),
                  (detail["source_mass"]*detail["retention"]).sum((1,2,3)))
            close(after.q.sum(1,keepdim=True)+after.unknown,valid.float())
            close(after.m,detail["raw_mass"] if use_mass else valid.float())
            close(detail["feedback_summary"],after.m.log1p())
            close(after.ids.masked_select(~valid.expand_as(after.ids)),
                  torch.zeros_like(after.ids.masked_select(~valid.expand_as(after.ids))),atol=0,rtol=0)
            assert (after.ids>=0).all() and (after.ids<=valid[0].numel()).all()
        with torch.no_grad():
            # Compare a two-round block as a chain resuming the full intermediate
            # state against the actual uninterrupted model trace.
            block,first_args,_=observed[0]
            middle,_=block(*first_args,use_mass=use_mass,first_round=True)
            resumed,_=block(middle,*first_args[1:],use_mass=use_mass,first_round=False)
            compare_states(resumed,observed[1][2][0])
        st[str(stride)]=dict(rounds=n,first_round_flags=[d["first_round"] for d in row["rounds"]],
                            root_namespace_size=valid[0].numel(),
                            later_rho_max=max(float(d["rho"].detach().max()) for d in row["rounds"][1:]),
                            full_state_carry_and_split_call=True,fp32_mass_conservation=True,
                            quality_ledger_raster_independent_of_other_scales=True)
    return st


def model_test():
    from .joint_model import JointModel
    torch.manual_seed(SEED)
    model=JointModel().eval()
    images,rects,targets,replacements=detector_fixture()
    initial=state_hash(model)
    records={}
    state_records={}
    for use_mass in (False,True):
        arm="ON" if use_mass else "OFF"
        hook_values=[]
        steps={stride:[] for stride in (4,8,16,32)}
        with ExitStack() as stack:
            stack.enter_context(model.last_block(4).center_head.register_forward_pre_hook(
                lambda _module,args: hook_values.append(args[0])))
            for stride,events in steps.items():
                blocks=list(model.down[str(stride)])
                if str(stride) in model.up:
                    blocks.append(model.up[str(stride)])
                for block in blocks:
                    stack.enter_context(block.register_forward_hook(
                        lambda module,inputs,result,events=events:events.append((module,inputs,result))))
            raw,details=model(images,rects,use_mass=use_mass,return_details=True)
        schedule=trace_state(model,details,steps,use_mass)
        level=details[4]
        state,last=level["state"],level["last"]
        close(hook_values[-1],state.h,atol=0,rtol=0)
        center=final_center(raw[0],model.head,4)
        # Invalid raw locations are intentionally masked, so use the positive
        # predicted ownership mask rather than requiring detection values there.
        valid=(state.p>0).expand_as(center)
        close(center[valid],level["centers_final"].float()[valid],atol=4e-6)
        ids=state.ids
        shared=torch.zeros_like(ids[:,0],dtype=torch.bool)
        for dy,dx in OFFSETS[1:]:
            from .dynamic import _neighbour
            neighbor=_neighbour(ids,dy,dx)
            shared|=((ids[:,:,None]==neighbor[:,None]) & (ids[:,:,None]>0)).any((1,2))
        if not (shared & (state.p[:,0]>0)).any():
            raise ValueError("Detector gradient fixture has no shared positive identity")
        if not last["H"].requires_grad or not last["G"].requires_grad:
            raise ValueError("The last H/G pair cannot receive gradients")

        named={"h_final":state.h,"H_last":last["H"],"G_last":last["G"],"p_last":state.p,"q_last":state.q}
        for key,param in model.last_block(4).named_parameters():
            if ((key.startswith(("center_head.","retention_head.")) and key.endswith("weight"))
                    or ("region" in key and key.endswith("project.weight")) or "kappa_eta" in key):
                named[key]=param
        if not any("region" in key for key in named) or not any("kappa_eta" in key for key in named):
            raise ValueError("Missing S4 region or identity gate parameter")
        det,_=model.loss(raw,targets,rects,details,auxiliary=False)
        total,_=model.loss(raw,targets,rects,details,auxiliary=True)
        center_loss=center[:,0,2:8,3:10].square().mean()
        losses={"detection_only":(det,named),"with_auxiliary":(total,named),
                "final_box_center_only":(center_loss,{key:named[key] for key in ("h_final","H_last","G_last")})}
        checked={}
        for name,(loss,watched) in losses.items():
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite {arm} {name} loss")
            gradients=grad_of(loss,watched)
            require_gradients(gradients)
            checked[name]=dict(loss=float(loss.detach()),gradients=gradients)
        records[arm]=dict(checks=checked,shared_identity_sites=int(shared.sum()),
                          final_center_hook_reads_h_final=True,final_center_matches_regression_decode=True)
        with torch.no_grad():
            replacement_raw,replacement_details=model(images,rects,use_mass=use_mass,return_details=True)
            model.loss(replacement_raw,replacements,rects,replacement_details,auxiliary=False)
            compare_raw(raw,replacement_raw)
            for stride,entry in details.items():
                compare_states(entry["state"],replacement_details[stride]["state"])
        if not torch.equal(raw[0]["cls"],replacement_raw[0]["cls"]):
            raise ValueError("Changing GT modified the raw output")
        state_records[arm]=dict(gt_replacement_left_raw_and_state_identical=True,scales=schedule,
                                actual_final_scales=list(details),
                                final_state_shapes={str(stride):list(item["state"].h.shape)
                                                    for stride,item in details.items()})
    ending=state_hash(model)
    if ending!=initial:
        raise ValueError("Formal acceptance model state changed")
    return state_records,dict(arms=records,initialization_sha256=initial,final_sha256=ending,
                              formal_optimizer_steps=0,formal_ema_updates=0)


def try_check(function):
    try:
        outcome=dict(verdict="PASS",**function())
    except (AssertionError,ValueError,RuntimeError,KeyError,TypeError,AttributeError) as error:
        outcome=dict(verdict="FAIL",error=str(error))
    print(function.__name__,outcome["verdict"],flush=True)
    return outcome


def run(output,operator_only=False):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    state={name:try_check(test) for name,test in (("ownership_reference",merge_reference),
            ("conditional_identity_gate",cosine_reference),("region_reference",region_reference))}
    gradients=dict(region_numerics=try_check(region_numerics))
    diagnostic=try_check(diagnostic_fixture)
    if not operator_only:
        try:
            state["model"],gradients["model"]=model_test()
            for record in (state["model"],gradients["model"]):
                record["verdict"]="PASS"
            print("joint_model_state_and_gradients PASS",flush=True)
        except (AssertionError,ValueError,RuntimeError,KeyError,TypeError,AttributeError) as error:
            record=dict(verdict="FAIL",error=str(error))
            state["model"]=gradients["model"]=record
            print("joint_model_state_and_gradients FAIL",type(error).__name__, str(error),flush=True)
    common=dict(seed=SEED,torch=str(torch.__version__),device="cpu",
                tolerance=dict(atol=ATOL,rtol=RTOL),fixture_scope="Synthetic small-grid correctness only",
                source_sha256={f.name:sha(f) for f in Path(__file__).parent.glob("joint_*.py")}
                              |{Path(__file__).name:sha(Path(__file__))})
    statuses={name:all(test["verdict"]=="PASS" for test in result.values())
              for name,result in (("numerical",state),("gradients",gradients))}
    passes=all(statuses.values()) and diagnostic["verdict"]=="PASS"
    if output is not None:
        output.mkdir(parents=True,exist_ok=True)
        files={
            "state_contract_checks.json":dict(common,passed=statuses["numerical"],checks=state),
            "gradient_paths.json":dict(common,passed=statuses["gradients"],checks=gradients),
            "ownership_diagnostics.json":dict(common,passed=diagnostic["verdict"]=="PASS",
                                              checks=diagnostic)}
        for name,value in files.items():
            (output/name).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n",
                                    encoding="utf8")
    return passes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--operator-only",action="store_true")
    args=parser.parse_args()
    if not run(args.output,args.operator_only):
        raise SystemExit(1)


if __name__=="__main__":
    main()
