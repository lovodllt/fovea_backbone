"""Independent numerical and counterfactual audit of the dynamic CMAP layer."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from .check_operator import finite, same, state_hash
from .dynamic import DynamicLayer

STRIDES = (4, 8, 16, 32)
CHANNELS = 4
SEED = 215
OFFSETS = ((0,0),(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1))
EPS = 1e-8


def fp64_reference(centers, retention, source_mass, messages, valid, stride, epsilon=EPS):
    """Traverse source rows independently of the tensor stencil implementation."""
    batch,height,width=valid.shape
    edges=(batch,len(OFFSETS),height,width)
    gate,progress,logits,weight,flow=(np.zeros(edges) for _ in range(5))
    incoming=np.zeros(valid.shape)
    numerator=np.zeros_like(messages,dtype=np.float64)
    legal=np.zeros(edges,dtype=bool)
    for b,y,x in np.argwhere(valid):
        source_xy=np.array([(x+.5)*stride,(y+.5)*stride])
        source_center=centers[b,:,y,x]
        slots=[]
        for i,(dy,dx) in enumerate(OFFSETS):
            ry,rx=y+dy,x+dx
            if not (0<=ry<height and 0<=rx<width and valid[b,ry,rx]):
                continue
            j=b,i,y,x
            legal[j]=True
            delta=(source_center-centers[b,:,ry,rx])/stride
            consistency=-.5*(delta@delta)
            target_xy=np.array([(rx+.5)*stride,(ry+.5)*stride])
            directional=(np.linalg.norm(source_xy-source_center)-np.linalg.norm(target_xy-source_center))/stride
            gate[j]=math.exp(consistency)
            progress[j]=directional
            logits[j]=consistency+directional
            slots.append((j,ry,rx))
        values=np.array([logits[j] for j,_,_ in slots])
        values=np.exp(values-values.max())
        for (j,ry,rx),probability in zip(slots,values/values.sum(),strict=True):
            amount=probability*retention[b,y,x]*source_mass[b,y,x]
            weight[j]=probability
            flow[j]=amount
            incoming[b,ry,rx]+=amount
            numerator[b,:,ry,rx]+=amount*messages[b,:,y,x]
    denominator=incoming+epsilon
    return dict(affinity=gate,progress=progress,logits=logits,weights=weight,flow=flow,
                incoming_mass=incoming,denominator=denominator,
                incoming_features=numerator/denominator[:,None],legal=legal)


def array(value):
    return value.detach().float().cpu().numpy().astype(np.float64)


def b1hw(value):
    return value[:,0] if value.ndim==4 else value


def assert_matches(detail,ref,atol=3e-6):
    legal=ref["legal"]
    worst={}
    for key,expected in ref.items():
        if key=="legal":
            continue
        actual=array(detail[key])
        if key in ("incoming_mass","denominator"):
            actual=actual[:,0] if actual.ndim==4 else actual
        if key in ("affinity","progress","logits"):
            actual,expected=actual[legal],expected[legal]
        np.testing.assert_allclose(actual,expected,rtol=0,atol=atol,err_msg=key)
        worst[key]=float(np.max(np.abs(actual-expected),initial=0))
    return worst


def dump(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def step(layer,evidence,semantic,valid,stride,hidden,mass,use_mass):
    return layer.step(evidence,semantic,valid,stride,hidden,mass,use_mass=use_mass)


def reference_boundary(affinity,legal,h,e):
    # Read neighbors at each receiver independently. The gate is symmetric
    # even though the normalized transport probabilities are directed.
    result=np.zeros((h.shape[0],2*h.shape[1],*h.shape[2:]))
    for b,y,x in np.argwhere(legal[:,0]):
        slots=np.flatnonzero(legal[b,1:,y,x])+1
        for j in slots:
            dy,dx=OFFSETS[j]
            delta=np.r_[h[b,:,y+dy,x+dx]-h[b,:,y,x],e[b,:,y+dy,x+dx]-e[b,:,y,x]]
            result[b,:,y,x]+=(1-affinity[b,j,y,x])*delta/len(slots)
    return result


def random_case():
    evidence=torch.randn(2,CHANNELS,3,4)
    semantic=torch.randn_like(evidence)
    valid=torch.ones(2,3,4,dtype=torch.bool)
    valid[0,0,3]=valid[1,2,0]=False
    old=torch.randn_like(evidence)
    mass=torch.linspace(.01,3.,24).reshape(2,1,3,4)
    return evidence,semantic,valid,old,mass


@torch.no_grad()
def scalar_and_transport():
    layer=DynamicLayer(CHANNELS,epsilon=.0625)
    same(layer.retention_head.weight,torch.zeros_like(layer.retention_head.weight))
    same(layer.retention_head.bias,torch.full_like(layer.retention_head.bias,math.log(4)))
    evidence,semantic,valid,hidden,mass=random_case()
    errors={}
    for stride in STRIDES:
        for use_mass in (False,True):
            h,m,detail=step(layer,evidence,semantic,valid,stride,hidden,mass,use_mass)
            r=b1hw(detail["retention"])
            source=b1hw(mass) if use_mass else valid.float()
            masked_hidden=hidden.masked_fill(~valid[:,None],0)
            reference=fp64_reference(array(detail["centers"]),array(r),array(source),
                                     array(layer.message(masked_hidden)),valid.numpy(),stride,.0625)
            errors[f"S{stride}/{use_mass}"]=assert_matches(detail,reference)
            np.testing.assert_array_equal(detail["legal"].numpy(),reference["legal"])
            np.testing.assert_allclose(array(detail["boundary"]),reference_boundary(
                reference["affinity"],reference["legal"],array(hidden),array(evidence)),rtol=0,atol=2e-6)
            assert detail["progress"][detail["legal"]].abs().max()<=math.sqrt(2)+1e-6
            same(detail["weights"].sum(1),valid.float(),tol=2e-7)
            total_in=b1hw(detail["incoming_mass"]).sum((1,2))
            retained=(r*source*valid).sum((1,2))
            # The transport totals reduce different terms and FP32 orders.
            torch.testing.assert_close(total_in,retained,atol=2e-7,rtol=3e-7)
            errors[f"S{stride}/{use_mass}"]["batchwise_conservation"]=float((total_in-retained).abs().max())
            expected_mass=b1hw(detail["incoming_mass"]) if use_mass else valid.float()
            same(b1hw(m),expected_mass)
            same(b1hw(detail["feedback_summary"]),torch.log1p(expected_mass))
            same(r[valid],torch.full_like(r[valid],.8))
            same(h.masked_fill(valid[:,None],0),torch.zeros_like(h))
    return dict(max_abs_error_by_stride_and_arm=errors,initial_retention_on_valid=.8,
                nonunit_denominator_fixture_epsilon=.0625,outgoing_weights_and_batchwise_mass_conserved=True)


@torch.no_grad()
def direction_and_boundaries():
    layer=DynamicLayer(CHANNELS)
    hidden=torch.zeros(1,CHANNELS,1,3)
    with torch.no_grad():
        layer.center_head.weight.zero_()
        layer.center_head.bias.zero_()
        layer.center_head.weight[0,0].fill_(1)
        # A zero retention logit offset on the fixture keeps lambda constant.
    hidden[0,0,0]=torch.tensor([2.,1.,0.])
    evidence=torch.randn_like(hidden)
    valid=torch.ones(1,1,3,dtype=torch.bool)
    _,_,detail=step(layer,evidence,torch.zeros_like(hidden),valid,4,hidden,valid[:,None].float(),True)
    c=detail["centers"]
    same(c,c[:,:,:,-1:].expand_as(c))
    same(detail["progress"][0,[4,0,5],0,1],torch.tensor([-1.,0.,1.]))
    same(detail["logits"][0,[4,0,5],0,1],torch.tensor([-1.,0.,1.]))
    same(detail["affinity"][0,[4,0,5],0,1],torch.ones(3))
    same(detail["boundary"],torch.zeros_like(detail["boundary"]))
    same(detail["weights"].sum(1),torch.ones_like(valid,dtype=torch.float32),tol=2e-7)
    # Make the left neighbor predict a center 8 px away, then 16 px away.
    affinity={}
    for offset,distance in ((0.,8),( -2.,16)):
        varied=hidden.clone()
        varied[0,0,0,0]=offset
        _,_,issued=step(layer,evidence,torch.zeros_like(hidden),valid,4,varied,valid[:,None].float(),True)
        g=issued["affinity"][0,4,0,1]
        same(g,torch.tensor(math.exp(-.5*(distance/4)**2)),tol=1e-7)
        affinity[str(distance)]=float(g)
        if not issued["boundary"].abs().sum()>0:
            raise ValueError("Nonzero contrast did not exercise the cross-boundary branch")
    return dict(s4_source_middle_left_self_right_progress=[-1,0,1],g_at_separation_px=affinity,
                boundary_zero_with_equal_centers=True,source_softmax_with_equal_centers=True)


@torch.no_grad()
def matched_feedback():
    layer=DynamicLayer(CHANNELS)
    evidence,semantic,valid,hidden,mass=random_case()
    valid4=valid[:,None]
    mutated=mass.clone()
    mutated.flatten()[::2]=float("nan")
    on=step(layer,evidence,semantic,valid,4,hidden,mass,True)
    off=step(layer,evidence,semantic,valid,4,hidden,mass,False)
    ignored=step(layer,evidence,semantic,valid,4,hidden,mutated,False)
    same(off[0],ignored[0])
    same(off[1],ignored[1])
    for key in off[2]:
        if isinstance(off[2][key],torch.Tensor):
            same(off[2][key],ignored[2][key])
    for key in ("centers","retention","affinity","progress","weights","boundary"):
        same(on[2][key],off[2][key])
    if torch.equal(on[0],off[0]):
        raise ValueError("Unequal source mass did not differentiate the arm outputs")
    semantic_only=step(layer,evidence,semantic+1,valid,4,hidden,mass,True)
    for key in ("centers","retention","weights","flow","incoming_mass"):
        same(on[2][key],semantic_only[2][key])
    if torch.equal(on[0],semantic_only[0]):
        raise ValueError("Coarse semantic input did not reach the update")
    first=step(layer,evidence,semantic,valid,4,evidence,valid4.float(),True)
    out,raw,rounds=layer(evidence,semantic,valid,4,use_mass=True,rounds=2,return_details=True)
    same(rounds[0]["centers"],first[2]["centers"])
    same(rounds[0]["weights"],first[2]["weights"])
    second=step(layer,evidence,semantic,valid,4,first[0],first[1],True)
    same(out,second[0])
    same(raw,second[1])
    same(rounds[1]["centers"],second[2]["centers"])
    distance=(rounds[1]["centers"]-rounds[0]["centers"]).abs().max()
    weight_shift=(rounds[1]["weights"]-rounds[0]["weights"]).abs().max()
    if not (distance>0 and weight_shift>0):
        raise ValueError("Later rounds did not re-read evolved state")
    duplicate=deepcopy(layer)
    init=state_hash(layer)
    if init!=state_hash(duplicate):
        raise ValueError("Matched arm fixture initial parameter bytes differ")
    with torch.no_grad():
        layer.retention_head.weight[0,0].fill_(.25)
    previous=step(layer,evidence,semantic,valid,4,hidden,mass,True)
    changed=step(layer,evidence,semantic,valid,4,hidden+.5,mass,True)
    for key in ("centers","retention","weights"):
        if torch.equal(previous[2][key],changed[2][key]):
            raise ValueError(f"Perturbing frozen hidden alone did not affect {key}")
    layer.update[-1].weight.zero_()
    layer.update[-1].bias.zero_()
    direct=step(layer,evidence,semantic,valid,4,hidden,mass,True)[0]
    same(direct,evidence.masked_fill(~valid4,0))
    return dict(disabled_ignores_external_mass_exactly=True,shared_frozen_state_heads_and_boundary_exact=True,
                isolated_semantic_input_updates_features_only_this_round=True,
                cold_h0_equals_evidence=True,frozen_hidden_perturbation_changes_center_retention_and_gate=True,
                direct_evidence_exact_when_shared_update_is_zero=True,
                exact_shared_init_sha256=init,second_round_max_center_change_px=float(distance),
                second_round_max_outgoing_weight_change=float(weight_shift))


def gradients_and_padding():
    results={}
    for dtype in (torch.float32,torch.bfloat16):
        for use_mass in (False,True):
            for mass_scale in (0.,1e-35,.6):
                layer=DynamicLayer(CHANNELS)
                e,s,valid,h,m=random_case()
                # Invalid payloads would propagate through a multiplication mask.
                e=e.to(dtype).masked_fill(~valid[:,None],float("nan")).requires_grad_()
                h=h.to(dtype).masked_fill(~valid[:,None],float("inf")).requires_grad_()
                s=s.to(dtype).masked_fill(~valid[:,None],float("nan")).requires_grad_()
                m=(m*mass_scale).masked_fill(~valid[:,None],float("nan")).requires_grad_()
                with torch.autocast("cpu",dtype=torch.bfloat16,enabled=dtype==torch.bfloat16):
                    y,m1,d1=step(layer,e,s,valid,4,h,m,use_mass)
                    yy,m2,d2=step(layer,e,s,valid,4,y,m1,use_mass)
                    regression=yy[valid[:,None].expand_as(yy)].float().square().mean()
                grads=torch.autograd.grad(regression,(e,s,h,m,*layer.parameters()),allow_unused=True)
                finite(yy,m2,*[v for v in grads if v is not None])
                for detail in (d1,d2):
                    finite(*[value for key,value in detail.items() if key not in ("logits","legal")],
                           detail["logits"][detail["legal"]])
                    if any(detail[name].dtype!=torch.float32 for name in
                           ("source_mass","flow","incoming_mass","denominator","feedback_mass","feedback_summary")):
                        raise ValueError("A transport field left FP32")
                for grad in grads[:3]:
                    if grad is None or not grad[valid[:,None].expand_as(grad)].count_nonzero():
                        raise ValueError("A current evidence, semantic, or carried-state gradient is missing")
                    if grad.masked_fill(valid[:,None],0).count_nonzero():
                        raise ValueError("A gradient leaked into padding")
                if (grads[3] is None)==use_mass:
                    raise ValueError("External mass gradient does not match the ON/OFF contract")
                norms={name:float(grad.float().norm()) if grad is not None else None
                       for (name,_),grad in zip(layer.named_parameters(),grads[4:],strict=True)}
                if not use_mass or mass_scale==.6:
                    if any(not norms[name] for name in ("center_head.weight","retention_head.weight","message.weight")):
                        raise ValueError("A dynamic operator parameter group lacks regression gradients")
                results[f"{dtype}/{use_mass}/{mass_scale:g}"]=dict(
                    two_round_surrogate_regression_gradients=norms,evidence_l2=float(grads[0].float().norm()),
                    carried_features_l2=float(grads[2].float().norm()),mass_ledger_is_fp32=True)
    layer=DynamicLayer(CHANNELS)
    with torch.no_grad():
        layer.center_head.weight.zero_()
        layer.center_head.bias.zero_()
        layer.center_head.weight[0,0].fill_(1)
    h=torch.zeros(1,CHANNELS,1,2)
    h[0,0,0,0]=1
    h.requires_grad_()
    e=torch.ones_like(h,requires_grad=True)
    valid=torch.ones((1,1,2),dtype=torch.bool)
    y,mass,detail=step(layer,e,torch.zeros_like(h),valid,4,h,valid[:,None].float(),True)
    same(detail["centers"][...,0],detail["centers"][...,1])
    finite(*torch.autograd.grad(y.float().sum()+mass.sum(),(h,e)))
    zeros=torch.zeros_like(valid)
    bad=torch.full_like(h,float("nan"))
    none,no_mass,d=step(layer,bad,bad,zeros,4,bad,torch.full_like(mass,float("nan")),True)
    finite(none,no_mass,d["boundary"],d["denominator"])
    if none.count_nonzero() or no_mass.count_nonzero() or d["weights"].count_nonzero():
        raise ValueError("An all-invalid grid emitted features, weights, or mass")
    return dict(amp_cases=results,coincident_center_gradients_finite=True,all_invalid_grid_empty=True,
                masked_logit_policy="Illegal slots are masked with -Inf and not used by the softmax")


@torch.no_grad()
def symmetric_pair():
    layer=DynamicLayer(CHANNELS)
    with torch.no_grad():
        layer.center_head.weight.zero_()
        layer.center_head.bias.zero_()
        # FP32 sigmoid saturates exactly to lambda=1 for finite logit 80.
        layer.retention_head.bias.fill_(80)
    e=torch.ones(1,CHANNELS,1,2)
    valid=torch.ones(1,1,2,dtype=torch.bool)
    h=e
    mass=valid[:,None].float()*2
    for _ in range(4):
        h,mass,detail=step(layer,e,torch.zeros_like(e),valid,4,h,mass,True)
        same(detail["retention"],torch.ones_like(detail["retention"]))
        same(mass,torch.full_like(mass,2),tol=5e-7)
        same(h[...,0],h[...,1])
    return dict(rounds=4,retention=1.,final_mass=mass.flatten().tolist())


def run(specification,prior,output):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    old_checks=prior/"operator_checks.json"
    old_contract=prior/"operator_contract.json"
    if json.loads(old_checks.read_bytes())["passed"] is not True:
        raise ValueError("Historical fixed operator checks are not passing")
    old={path.name:digest(path) for path in (old_checks,old_contract)}
    outputs={}
    for test in (scalar_and_transport,direction_and_boundaries,matched_feedback,gradients_and_padding,symmetric_pair):
        try:
            outputs[test.__name__]=dict(verdict="PASS",**test())
        except (AssertionError,ValueError,RuntimeError) as error:
            outputs[test.__name__]=dict(verdict="FAIL",error=str(error))
        print(test.__name__,outputs[test.__name__]["verdict"],flush=True)
    hashes={path.name:digest(path) for path in (Path(__file__),Path(__file__).with_name("dynamic.py"))}
    receipt=dict(passed=all(case["verdict"]=="PASS" for case in outputs.values()),checks=outputs,
                 scope="Independent static layer fixtures with CPU FP32 and CPU BF16 autocast. "
                       "Loss is synthetic regression; complete detector evidence is in integration_checks.json.",
                 seed=SEED,torch=str(torch.__version__),source_sha256=hashes,
                 authority_sha256=digest(specification),historical_fixed_fixture_sha256=old)
    contract=dict(stage="CMAP static integration operator",authority=dict(name=specification.name,sha256=digest(specification)),
        historical_fixed_fixture_sha256=old,source_sha256=hashes,
        coordinates=dict(canvas="transformed current input pixels",order="xy",
                         grid_position="((x+0.5)*stride,(y+0.5)*stride)",
                         center="x_u + stride_l * CenterHead(old h_u)",fixture_strides_px=STRIDES,
                         bandwidth="sigma_l = stride_l; fixed",initial_hidden="current evidence"),
        graph=dict(scope="one independent layer call; no cross-level mass edges",outgoing_offsets_dy_dx=OFFSETS,
                   invalid_edge="Either endpoint invalid",self="explicit (0,0) slot with direction progress zero",
                   affinity="g_uv = exp(-0.5*(d_uv/stride_l)^2)",
                   progress="(|x_u-center_u|-|x_v-center_u|)/stride_l; abs <= sqrt(2)",
                   logits="-0.5*(d_uv/stride_l)^2 + progress",weights="source softmax on valid outgoing slots"),
        retention=dict(head="shared 1x1 on old hidden state with all-zero weight and bias log(4)",
                       activation="FP32 sigmoid; effective initial lambda=0.8 on valid positions"),
        mass=dict(raw_source_on="previous raw FP32 mass",raw_source_off="constant one on valid nodes",
                  flow="P_uv * lambda_u * source_mass_u",inflow="directed sum incoming",
                  epsilon=EPS,aggregation="sum incoming flow * shared psi(old h_u) / (raw incoming mass + epsilon)",
                  feedback_on="raw incoming mass",feedback_off="constant one before update input and return",
                  shared_transform="log1p of feedback; cache carries raw feedback mass",
                  precision="raw source, flow, inflow, denominator and log1p are FP32"),
        update=dict(inside="normalized flow aggregation",boundary="valid nonself neighbor mean of "
                    "(1-g)*(local differences of old h and current evidence), evaluated synchronously",
                    coarse_semantics="separate tensor input with no mass transport",
                    evidence="direct residual and updater input each iteration",state="commit after all old-state reads"),
        scope="Operator contract only; detector topology and schedule are separately declared.")
    output.mkdir(parents=True,exist_ok=True)
    dump(output/"operator_contract.json",contract)
    dump(output/"operator_checks.json",receipt)
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ("specification","prior","output"):
        parser.add_argument("--"+flag,type=Path,required=True)
    args=parser.parse_args()
    if not run(args.specification,args.prior,args.output)["passed"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
