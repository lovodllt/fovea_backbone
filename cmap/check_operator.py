"""Once-only numeric and counterfactual acceptance suite for the CMAP cell."""

import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .operator import CMAPCell, Contract, State, absolute_centers, center_distance, spatial_graph, transport


CONFIG = Contract()
STRIDES = (8,16,32)
SHAPES = ((4,4),(2,2),(1,1))
CHANNELS = 192
SEED = 215


def same(left,right,*,tol=0.):
    torch.testing.assert_close(left,right,rtol=0,atol=tol)


def finite(*values):
    if not all(torch.isfinite(value).all() for value in values):
        raise ValueError("Expected all outputs and checked gradients to be finite")


def state_hash(module):
    digest=hashlib.sha256()
    for name,tensor in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def numerical_centers():
    # Scale original XY, crop, then flip across the continuous input width.
    target=torch.tensor([[192.-(92.*1.5-14.),64.*1.5-8.]])
    positions=torch.tensor([[4.,12.],[76.,60.],[112.,112.],[float("nan"),float("inf")]])
    strides=torch.tensor([8.,16.,32.,32.])
    mask=torch.tensor([True,True,True,False])
    per_level=((target-positions)/strides[:,None]).requires_grad_()
    actual=absolute_centers(positions,per_level,strides,mask)
    same(actual[:3],target.expand(3,2))
    same(absolute_centers(positions, target-positions,strides,mask,units="pixels"),actual)
    distances=center_distance(actual,torch.tensor([[0,1,2],[2,0,1]]))
    same(distances,torch.zeros_like(distances))
    gradient,=torch.autograd.grad(distances.sum(),per_level)
    finite(actual,distances,gradient)
    same(gradient,torch.zeros_like(gradient))
    return dict(transformed_center_xy=target[0].tolist(),tested_feature_strides=strides[:3].tolist(),
                offsets_of_different_sign_share_center=True,max_abs_center_error_px=float((actual[:3]-target).detach().abs().max()),
                coincidence_max_abs_gradient=float(gradient.abs().max()),padding_centers_finite=True)


def validate_edges(edges,valid):
    src,dst=edges
    self_count=torch.zeros(len(valid),dtype=torch.long).index_add(0,src,(src==dst).long())
    same(self_count,torch.ones_like(self_count))
    if torch.unique(src*len(valid)+dst).numel()!=src.numel():
        raise ValueError("The graph has duplicate source-target pairs")


def transport_ledger():
    points,stride,edges=spatial_graph(SHAPES,STRIDES)
    n=len(points)
    valid=torch.arange(n)%6!=0
    validate_edges(edges,valid)
    state=State(torch.randn(n,CHANNELS),torch.linspace(0.,4.,n))
    centres=absolute_centers(points,torch.sin(points),stride,valid)
    retention=torch.linspace(0.,1.,n).masked_fill(~valid,float("nan"))
    actual=transport(centres,edges,valid,state,CONFIG,use_mass=True,retention=retention)
    expected_flow=np.zeros(edges.shape[1])
    expected_weights=np.zeros_like(expected_flow)
    incoming=np.zeros(n)
    vals=np.zeros((n,CHANNELS))
    source,destination=edges.numpy()
    centre=centres.numpy().astype(np.float64)
    for i in range(n):
        if not valid[i]:
            continue
        ids=np.flatnonzero((source==i)&valid.numpy()[destination])
        src_affinity=np.exp(-.5*np.square((centre[i]-centre[destination[ids]])/CONFIG.center_scale_px).sum(1))
        expected_weights[ids]=src_affinity/src_affinity.sum()
        expected_flow[ids]=float(retention[i])*float(state.mass[i])*expected_weights[ids]
        for j in ids:
            incoming[destination[j]]+=expected_flow[j]
            vals[destination[j]]+=expected_flow[j]*state.features[i].numpy()
    normalized=vals/(incoming[:,None]+CONFIG.epsilon)
    same(actual.transport_weights,torch.from_numpy(expected_weights).float(),tol=2e-7)
    same(actual.flow,torch.from_numpy(expected_flow).float(),tol=5e-7)
    same(actual.incoming_features,torch.from_numpy(normalized).float(),tol=9e-7)
    by_source=actual.flow.new_zeros(n).index_add(0,edges[0],actual.transport_weights)
    same(by_source,valid.float(),tol=2e-7)
    self_indices=edges[0]==edges[1]
    if not (actual.transport_weights[self_indices][valid]>0).all():
        raise ValueError("Every valid source requires an explicit self transport weight")
    expected=(retention[valid]*state.mass[valid]).sum()
    same(actual.incoming_mass.sum(),expected,tol=5e-6)
    reversed_ledger=transport(centres,edges.flip(1),valid,state,CONFIG,use_mass=True,retention=retention)
    same(actual.incoming_features,reversed_ledger.incoming_features,tol=1e-6)
    same(actual.incoming_mass,reversed_ledger.incoming_mass,tol=1e-6)
    same(actual.feedback_mass,actual.incoming_mass)
    same(actual.feedback_summary,torch.log1p(actual.incoming_mass))
    next_=transport(centres,edges,valid,State(state.features,actual.feedback_mass),CONFIG,use_mass=True)
    same(next_.incoming_mass.sum(),CONFIG.retention*expected,tol=5e-6)
    self_only=transport(torch.zeros(1,2),torch.zeros(2,1,dtype=torch.long),torch.tensor([True]),
                        State(torch.tensor([[6.,-1.]]),torch.tensor([2.])),CONFIG,use_mass=True)
    same(self_only.incoming_mass,torch.tensor([2.*CONFIG.retention]))
    same(self_only.incoming_features,torch.tensor([[6.,-1.]])*(2.*CONFIG.retention)/(2.*CONFIG.retention+CONFIG.epsilon),tol=1e-6)
    return dict(valid_nodes=int(valid.sum()),edges=edges.shape[1],positive_self_weights=True,
                max_row_sum_error=float((by_source-valid.float()).abs().max()),
                expected_total_mass=float(expected),actual_total_mass=float(actual.incoming_mass.sum()),
                second_round_actual_mass=float(next_.incoming_mass.sum()),self_only_conforms=True,
                nonuniform_source_retention_exercised=True,
                independently_accumulated_directed_fp64_reference=True,edge_order_invariant_with_tolerance=True,
                raw_mass_is_cached=True,log1p_feedback_only=True)


def symmetric_pair():
    centres=torch.tensor([[0.,0.],[11.,0.]])
    edges=torch.tensor([[0,0,1,1],[0,1,0,1]])
    valid=torch.ones(2,dtype=torch.bool)
    state=State(torch.tensor([[1.,2.],[1.,2.]]),torch.full((2,),2.))
    cases={}
    for rho in (1.,CONFIG.retention):
        config=Contract(retention=rho)
        mass=state.mass
        for step in range(1,5):
            out=transport(centres,edges,valid,State(state.features,mass),config,use_mass=True)
            mass=out.feedback_mass
            same(mass,torch.full_like(mass,2*rho**step),tol=5e-7)
            same(out.incoming_features,state.features,tol=5e-7)
        cases[str(rho)]=mass.tolist()
    return dict(symmetric_inputs_stay_uniform=True,rounds=4,mass_after_four_rounds=cases)


def normalization_control():
    centres=torch.tensor([[0.,0.],[16.,0.],[40.,0.]])
    edges=torch.tensor([[0,0,1,2,2],[0,1,1,1,2]])
    valid=torch.ones(3,dtype=torch.bool)
    state=State(torch.tensor([[1.],[8.],[31.]]),torch.tensor([4.,19.,.2]))
    # A visible epsilon distinguishes r+epsilon from either 1 or a clamp.
    fixture=Contract(epsilon=.0625)
    ledger=transport(centres,edges,valid,state,fixture,use_mass=False)
    a,b=math.exp(-.5),math.exp(-.5*(24./16.)**2)
    factors=torch.tensor([a/(1+a),1.,b/(1+b)])*CONFIG.retention
    mass=factors.sum()
    numerator=(factors*state.features[:,0]).sum()
    same(ledger.incoming_mass[1],mass,tol=2e-7)
    same(ledger.aggregation_denominator[1],mass+fixture.epsilon,tol=2e-7)
    same(ledger.incoming_features[1,0],numerator/(mass+fixture.epsilon),tol=1e-6)
    if torch.isclose(mass,torch.ones_like(mass)) or torch.isclose(ledger.incoming_features[1,0],numerator):
        raise ValueError("Expected an asymmetric case that distinguishes actual-flow normalization from a sum")
    same(ledger.feedback_mass,torch.ones(3))
    same(ledger.feedback_summary,torch.full((3,),math.log(2.)))
    return dict(actual_inflow=float(mass),epsilon_fixture=fixture.epsilon,weighted_sum=float(numerator),
                denominator=float(ledger.aggregation_denominator[1]),weighted_aggregate=float(ledger.incoming_features[1,0]),
                disabled_uses_actual_inflow_denominator=True,disabled_feedback_summary=ledger.feedback_summary.tolist())


class DetectionFixture(nn.Module):
    """A common readout/Loss test fixture, without an experimental backbone."""

    def __init__(self):
        super().__init__()
        self.cell=CMAPCell(CHANNELS,CONFIG)
        self.score=nn.Linear(CHANNELS,10)
        self.box=nn.Linear(CHANNELS,4)

    def step(self,e,positions,strides,edges,valid,state,use_mass):
        state,centres,ledger=self.cell(e,positions,strides,edges,valid,state,use_mass=use_mass)
        f=state.features
        prediction=self.score(f)[valid],self.box(f)[valid]
        return state,centres,ledger,prediction

    @staticmethod
    def objective(prediction,target_class,target_box):
        return F.cross_entropy(prediction[0],target_class)+F.smooth_l1_loss(prediction[1],target_box)


def paired_arms():
    model=DetectionFixture()
    p,s,edges=spatial_graph(SHAPES,STRIDES)
    n=len(p)
    mask=torch.arange(n)%7!=0
    e=torch.randn((n,CHANNELS))
    old=State(torch.randn_like(e),torch.linspace(.01,10.,n))
    corrupted=State(old.features,torch.tensor([float("nan"),float("inf"),-3.,1e30,0.]*(n//5)+[.125]*(n%5)))
    hook_values=[]
    with model.cell.update[0].register_forward_pre_hook(lambda layer,args:hook_values.append(args[0][:,-1].detach().clone())):
        close,c0,l0,d0=model.step(e,p,s,edges,mask,old,False)
        close_alt,c1,l1,d1=model.step(e,p,s,edges,mask,corrupted,False)
        active,c_on,l_on,_=model.step(e,p,s,edges,mask,old,True)
    for left,right in zip((*close,c0,*l0,*d0),(*close_alt,c1,*l1,*d1),strict=True):
        same(left,right)
    same(hook_values[0],torch.full_like(mask,math.log(2),dtype=torch.float32).masked_fill(~mask,0))
    same(hook_values[1],hook_values[0])
    same(hook_values[2],torch.log1p(l_on.incoming_mass))
    same(c_on,c0)
    same(l_on.transport_weights,l0.transport_weights)
    _,_,equal_mass,_=model.step(e,p,s,edges,mask,State(old.features,torch.ones_like(old.mass)),True)
    for active_value,disabled_value in zip(equal_mass[:7],l0[:7],strict=True):
        same(active_value,disabled_value)
    src,dst=edges
    messages=model.cell.message(old.features.masked_fill(~mask[:,None],0))
    expected=messages.new_zeros(messages.shape).index_add(0,dst,l0.flow[:,None]*messages[src])
    same(l0.incoming_features,expected/(l0.incoming_mass[:,None]+CONFIG.epsilon))
    if torch.equal(close.features[mask],active.features[mask]):
        raise ValueError("Constructed unequal masses did not exercise its feedback and aggregation paths")
    duplicate=deepcopy(model)
    pairs=list(zip(model.named_parameters(),duplicate.named_parameters(),strict=True))
    if any(a!=b or left.shape!=right.shape for (a,left),(b,right) in pairs):
        raise ValueError("Paired parameter structures differ")
    state_initial=(state_hash(model),state_hash(duplicate))
    if state_initial[0]!=state_initial[1]:
        raise ValueError("Paired initial weights differ")
    target_cls=torch.arange(mask.sum())%10
    target_box=torch.randn(int(mask.sum()),4)
    evidence_grads={}
    external_mass_grads={}
    for mode,variant in ((False,model),(True,duplicate)):
        key="enabled" if mode else "disabled"
        evidence=e.detach().clone().requires_grad_()
        mass=old.mass.detach().clone().requires_grad_()
        _,_,_,pred=variant.step(evidence,p,s,edges,mask,State(old.features,mass),mode)
        loss=variant.objective(pred,target_cls,target_box)
        observed,external=torch.autograd.grad(loss,(evidence,mass),allow_unused=True)
        finite(loss,observed)
        if observed[mask].abs().sum()==0 or observed[~mask].count_nonzero()!=0:
            raise ValueError("Current evidence gradient is absent or leaked into padding")
        if mode:
            if external is None:
                raise ValueError("Enabled transport did not read old mass")
            finite(external)
        elif external is not None:
            raise ValueError("Closed control consumed external mass")
        evidence_grads[key]=float(observed.norm())
        external_mass_grads[key]=None if external is None else float(external.norm())
    return dict(ignored_external_mass_bitwise_exact=True,feedback_constant_before_feature_update=True,
                shared_centers_and_transport_weights_exact=True,equal_source_mass_gives_identical_prefeedback_ledger=True,
                exact_initialization_sha256=state_initial[0],
                parameter_count=sum(v.numel() for v in model.parameters()),
                shared_readout="same 10-way and four-regression fixture heads, valid points only",
                shared_supervision="same fixture target tensors; cross entropy + SmoothL1",
                shared_message_projection_from_old_state=True,evidence_gradient_l2=evidence_grads,
                external_mass_gradient_l2=external_mass_grads,
                branch_exclusive_trainable_parameters=[],note="None gradient on disabled external mass is expected")


def numerical_gradients():
    p,s,edges=spatial_graph(SHAPES,STRIDES)
    valid=torch.arange(len(p))%5!=0
    model=DetectionFixture()
    with torch.no_grad():
        model.cell.center_head.weight.zero_()
        model.cell.center_head.bias.zero_()
    scenarios={}
    configs=(torch.float32,torch.bfloat16)
    for dtype in configs:
        for quality in (0.,1e-20,1e-35,1e-43):
            e=torch.randn(len(p),CHANNELS).to(dtype).masked_fill(~valid[:,None],float("nan")).requires_grad_()
            positions=torch.full_like(p,32.).masked_fill(~valid[:,None],float("nan"))
            m=torch.full((len(p),),quality).masked_fill(~valid,float("inf")).requires_grad_()
            h=torch.randn_like(e).masked_fill(~valid[:,None],float("nan")).requires_grad_()
            with torch.autocast("cpu",dtype=torch.bfloat16,enabled=dtype==torch.bfloat16):
                state,centres,ledger,output=model.step(e,positions,s,edges,valid,State(h,m),True)
                loss=state.features[valid].float().square().mean()+output[1].float().square().mean()
            grad=torch.autograd.grad(loss,(e,m,h,*model.parameters()),allow_unused=True)
            finite(*state,centres,*ledger,*output,*[x for x in grad if x is not None])
            if any(x.dtype!=torch.float32 for x in (state.mass,ledger.flow,ledger.incoming_mass,ledger.aggregation_denominator)):
                raise ValueError("A mass ledger or aggregation denominator left FP32")
            if state.mass[~valid].count_nonzero()!=0 or ledger.feedback_summary[~valid].count_nonzero()!=0:
                raise ValueError("Invalid positions participated in mass or feedback")
            same(state.features[~valid],torch.zeros_like(state.features[~valid]))
            if grad[0] is None or float(grad[0][valid].abs().sum())==0 or grad[0][~valid].count_nonzero()!=0:
                raise ValueError("Current evidence gradient disappeared or leaked into padding")
            if quality==0:
                same(ledger.incoming_features,torch.zeros_like(ledger.incoming_features))
            scenarios[f"{dtype}/{quality:g}"]=dict(finite=True,evidence_abs_gradient_sum=float(grad[0][valid].float().abs().sum()),
                                                    raw_mass_fp32=True)
    # All padding, with NaN placeholders under the validity mask.
    all_invalid=torch.zeros_like(valid)
    invalid_e=torch.full((len(p),CHANNELS),float("nan"))
    none,_,ledger,pred=model.step(invalid_e,p,s,edges,all_invalid,State(invalid_e,torch.full((len(p),),float("nan"))),True)
    finite(*none,*ledger,*pred)
    if none.mass.count_nonzero() or none.features.count_nonzero() or len(pred[0]):
        raise ValueError("An all-invalid graph emitted mass, features, or detections")
    border_p=torch.tensor([[0.,0.],[31.999,31.999],[float("nan"),32.]])
    border_valid=torch.tensor([True,True,False])
    border_edges=torch.tensor([[0,0,1,1,2,2],[0,1,0,1,1,2]])
    border_e=torch.ones(3,CHANNELS,requires_grad=True)
    border_state,_,border_ledger,border_pred=model.step(border_e,border_p,torch.ones(3)*8,border_edges,
                               border_valid,State(border_e,torch.tensor([0.,1e-35,float("nan")])),True)
    derivative,=torch.autograd.grad(border_pred[1].sum(),border_e)
    finite(*border_state,*border_ledger,*border_pred,derivative)
    return dict(scenarios=scenarios,coinciding_predictions=True,padding_skipped=True,
                boundary_canvas_fixture_finite=True,all_invalid_graph_finite=True)


def describe(specification):
    return dict(stage="CMAP operator acceptance only",configured_parameters=asdict(CONFIG),
        authority=dict(formula_document=specification.name,sha256=hashlib.sha256(specification.read_bytes()).hexdigest(),
            fixed_fixture_choices="Gaussian center-distance gate, the numeric center scale, default retention, epsilon, "
                                  "pyramid adjacency and 192-channel width are explicit acceptance settings; the document does not fix their values."),
        coordinate_system=dict(order="xy",units="transformed input pixels",levels=["P3","P4","P5"],strides_pixels=STRIDES,
            prediction="c_i = p_i + stride_i * offset_grid_i (or p_i + offset_pixels_i)",
            gate="sqrt(sum((c_i-c_j)^2)) using vector norm; exact zero uses finite zero subgradient",
            gate_affinity="exp(-0.5 * (distance_px / center_scale_px)^2)",uses_gt_in_inference=False),
        adjacency=dict(direction="source to receiver",within_level="four axial neighbors and exactly one self edge",
            across_levels="aligned adjacent-scale parent with reverse child edges in acceptance fixture; caller supplies graph",
            self_affinity=1,normalization="outgoing by valid source including self",invalid="both edge endpoints must be valid"),
        mass=dict(source_enabled="old raw m on valid nodes",source_disabled="1 on valid nodes",
            flow="F_uv = P_uv * lambda_u * source_mass_u",incoming="raw_incoming_v = sum_u F_uv",
            source_retention="per-source value in [0,1]; default fixed retention declared above",
            message="shared psi(h_u) linear projection from old source features",
            aggregate="sum_u(F_uv * psi(old_h_u)) / (raw_incoming_v + epsilon); zero result at zero flow",
            cache_and_feedback_enabled="r_j",cache_and_feedback_disabled="constant 1 before feature update",
            feature_feedback_transform="log1p(cache_and_feedback) for each valid node; log(2) in disabled control",
            evidence_path="previous and transported features plus current evidence and the mass summary enter one shared MLP, "
                          "with a current evidence residual in both arms",
            synchrony="all messages and flows read a single old state, then state is returned together"),
        precision=dict(transport_ledger="float32 raw mass, flow, numerator, incoming denominator, log1p",
                       current_features="configured network precision; tested FP32 and CPU BF16 autocast"),
        input_preconditions="Each valid source has exactly one self edge, the adjacency has no duplicate edges, "
                            "retention is [N] in [0,1], enabled source masses are finite and nonnegative for valid nodes.",
        fixture=dict(channels=CHANNELS,hidden_channels=CHANNELS*2,seed=SEED,scope="operator checks on normal multi-scale widths"),
        detector_scope="The compared detector readout and losses are the same test fixture, not a trained full detector.")


def run_checks():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    tests=dict(center_coordinates=numerical_centers,transport_accounting=transport_ledger,
               symmetric_two_nodes=symmetric_pair,normalized_control=normalization_control,
               shared_arms_and_disabled_isolation=paired_arms,numerics_and_gradients=numerical_gradients)
    results={}
    for name,test in tests.items():
        try:
            results[name]=dict(verdict="PASS",**test())
        except (AssertionError,ValueError,RuntimeError) as error:
            results[name]=dict(verdict="FAIL",error=str(error))
        print(name,results[name]["verdict"],flush=True)
    return dict(passed=all(result["verdict"]=="PASS" for result in results.values()),checks=results,
                operator_source_sha256=hashlib.sha256(Path(__file__).with_name("operator.py").read_bytes()).hexdigest(),
                check_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                environment=dict(torch=str(torch.__version__),device="cpu",tested_feature_precisions=["FP32","BF16 autocast"]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--specification",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    results=run_checks()
    for name,value in (("operator_contract.json",describe(args.specification)),("operator_checks.json",results)):
        (args.output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    if not results["passed"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
