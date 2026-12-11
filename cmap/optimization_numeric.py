"""Numerical R0/candidate equivalence on one frozen-disposable training update."""

from collections import defaultdict
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import joint_model
from .check_joint import ATOL, RTOL
from .train_coco20k_pilot import ledger_valid, lr_at

REP_ATOL=.0078125
REP_RTOL=.0078125
REP_RELATIVE_L2=.008
ROUNDS=22


class NumericMismatch(ValueError):
    def __init__(self,key,reason,**measurements):
        self.record=dict(field=key,reason=reason,**measurements)
        super().__init__(f"{key}: {reason}")


def _cpu(tensor):
    tensor=tensor.detach()
    return tensor.to("cpu",copy=True) if tensor.device.type=="cpu" else tensor.cpu()


def _tensor(a,b,key,*,exact=False,representation=False):
    if a.shape!=b.shape or a.dtype!=b.dtype:
        raise NumericMismatch(key,"shape_or_dtype",reference_shape=list(a.shape),candidate_shape=list(b.shape),
                              reference_dtype=str(a.dtype),candidate_dtype=str(b.dtype))
    if not a.is_floating_point():
        diff=a!=b
        if diff.any():
            raise NumericMismatch(key,"discrete_difference",mismatches=int(diff.count_nonzero()),
                                  first_flat_index=int(diff.flatten().long().argmax()))
        return
    if not a.isfinite().all() or not b.isfinite().all():
        raise NumericMismatch(key,"nonfinite",reference_nonfinite=int((~a.isfinite()).count_nonzero()),
                              candidate_nonfinite=int((~b.isfinite()).count_nonzero()))
    if torch.equal(a,b):
        return
    if exact:
        raise NumericMismatch(key,"required_bitwise_initial_identity",mismatches=int((a!=b).count_nonzero()))
    bf16=representation and a.dtype==torch.bfloat16
    atol,rtol=(REP_ATOL,REP_RTOL) if bf16 else (ATOL,RTOL)
    outside=~torch.isclose(a.float(),b.float(),atol=atol,rtol=rtol)
    relative=None
    if bf16 or outside.any():
        af,bf=a.float(),b.float()
        rel=(af-bf).norm()/af.norm().clamp_min(1e-20)
        relative=float(rel)
    if outside.any() or (bf16 and relative>REP_RELATIVE_L2):
        delta=(a.float()-b.float()).abs()
        raise NumericMismatch(key,"continuous_difference",mismatches=int(outside.count_nonzero()),
            atol=atol,rtol=rtol,max_abs=float(delta.max()),relative_l2=relative,
            first_flat_index=int(outside.flatten().long().argmax()) if outside.any() else None)


def _tree(a,b,key,*,exact=False,representation=False):
    if isinstance(a,torch.Tensor) and isinstance(b,torch.Tensor):
        _tensor(a,b,key,exact=exact,representation=representation)
    elif isinstance(a,dict) and isinstance(b,dict):
        if a.keys()!=b.keys():
            raise NumericMismatch(key,"mapping_keys",reference=sorted(map(str,a)),candidate=sorted(map(str,b)))
        for name in a:
            _tree(a[name],b[name],f"{key}.{name}",exact=exact,representation=representation)
    elif isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
        if len(a)!=len(b):
            raise NumericMismatch(key,"sequence_length",reference=len(a),candidate=len(b))
        for i,(left,right) in enumerate(zip(a,b,strict=True)):
            _tree(left,right,f"{key}.{i}",exact=exact,representation=representation)
    elif a!=b:
        raise NumericMismatch(key,"scalar_difference",reference=str(a),candidate=str(b))


def _round_values(new,detail):
    values=dict(zip(new._fields,new,strict=True))
    values["positive_support"]=(new.ids>0)&(new.p*new.q>0)
    for field in ("retention","raw_mass","foreground_in","mass_denominator","transition","feedback_summary","H","G"):
        values[field]=detail[field]
    values["H_area"]=detail["region"]["area"]
    values["H_active"]=detail["region"]["active"]
    return values


class _Tape:
    """One reference microbatch, stored on CPU or an optional scratch volume."""

    def __init__(self,path):
        self.path=Path(path) if path else None
        self.order=[]
        self.rows={}
        self.compared=0

    def write(self,tag,entries):
        data={key:_cpu(value) for key,value in entries.items()}
        loc=len(self.order)
        self.order.append(tag)
        if self.path:
            torch.save(data,self.path/f"{loc:02d}.pt")
        else:
            self.rows[loc]=data

    def check(self,tag,entries):
        i=self.compared
        if i>=len(self.order) or self.order[i]!=tag:
            raise NumericMismatch(tag,"round_order",observed_slot=i,
                                  reference=self.order[i] if i<len(self.order) else None)
        if self.path:
            item=self.path/f"{i:02d}.pt"
            data=torch.load(item,map_location="cpu",weights_only=True)
            item.unlink()
        else:
            data=self.rows.pop(i)
        if data.keys()!=entries.keys():
            raise NumericMismatch(tag,"round_fields")
        for key,value in entries.items():
            _tensor(data[key],_cpu(value),f"{tag}.{key}",representation=True)
        self.compared+=1


def _call(model,inputs,use_mass,*,loss_records,tape,reference,tag,divisor):
    images,rect,targets=inputs
    counts=defaultdict(int)
    with ExitStack() as handles:
        for name,module in model.named_modules():
            if not isinstance(module,joint_model.JointBlock):
                continue

            @torch.no_grad()
            def capture(_module,_inputs,output,name=name):
                counts[name]+=1
                updated,detail=output
                call=f"{tag}.{name}.round{counts[name]}"
                (tape.write if reference else tape.check)(call,_round_values(updated,detail))

            handles.enter_context(module.register_forward_hook(capture))
        with torch.autocast(images.device.type,dtype=torch.bfloat16):
            raw,details=model(images,rect,use_mass=use_mass,return_details="loss")
            loss,_=model.loss(raw,targets,rect,details,auxiliary=True,return_records=loss_records)
        if not loss.isfinite() or not bool(ledger_valid(details)):
            raise NumericMismatch(tag,"nonfinite_loss_or_invalid_final_ledger")
        outputs={f"S{4<<i}.{key}":value for i,row in enumerate(raw) for key,value in row.items()}
        outputs["loss"]=loss
        (tape.write if reference else tape.check)(tag+".raw_and_total_loss",outputs)
        (loss/divisor).backward()
    if len(counts)!=11 or sum(counts.values())!=ROUNDS or set(counts.values())!={2}:
        raise NumericMismatch(tag,"invalid_round_inventory",blocks=dict(counts))
    return float(loss.detach())


def _parameters(model):
    return dict(model.named_parameters())


def _validate_grads(model,label):
    params=_parameters(model)
    missing=[name for name,p in params.items() if p.grad is None]
    if missing:
        raise NumericMismatch(label,"parameter_gradients_missing",names=missing)
    flags=torch.stack([p.grad.isfinite().all() for p in params.values()]).detach().cpu()
    if not flags.all():
        raise NumericMismatch(label,"nonfinite_gradients",names=[name for i,name in enumerate(params) if not flags[i]])
    return params


def _clip_step(bundle,steps):
    model,optimizer,ema=bundle
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    steps["optimizer"]+=1
    with torch.no_grad():
        torch._foreach_lerp_(ema,list(model.parameters()),.001)
        steps["EMA"]+=1
    return _cpu(grad)


def compare_update(reference,candidate,resident,*,use_mass,reference_runtime=nullcontext,
                   candidate_runtime=nullcontext,reference_loss_records=False,candidate_loss_records=False,
                   scratch_dir=None,step=1001):
    """Compare one B4×4 update of independent copies. Neither parent is saved."""
    ref,ref_opt,ref_ema=reference
    opt,opt_opt,opt_ema=candidate
    counters={key:dict(optimizer=0,EMA=0) for key in ("reference","candidate")}
    record=dict(passed=False,arm="ON" if use_mass else "OFF",formal_optimizer_updates=0,
                formal_EMA_updates=0,disposable_updates=counters,microbatches=[],compared_gradients=0,
                tolerance=dict(fp32=dict(atol=ATOL,rtol=RTOL),bf16_representation=dict(atol=REP_ATOL,
                    rtol=REP_RTOL,relative_l2_limit=REP_RELATIVE_L2),
                    discrete="exact; applies to IDs and positive support"))
    phase="initial"
    try:
        if len(resident)!=4 or any(images.shape[0]!=4 for images,_,_ in resident):
            raise ValueError("Expected the four frozen B4 microbatches")
        if ref.checkpoint_blocks or opt.checkpoint_blocks or ref is opt or ref_opt is opt_opt or ref_ema is opt_ema:
            raise ValueError("Equivalence requires separate, non-checkpointed disposable copies")
        def optimizer_storages(optimizer):
            return {(value.device, value.untyped_storage().data_ptr()) for state in optimizer.state.values()
                    for value in state.values() if torch.is_tensor(value) and value.numel()}
        if optimizer_storages(ref_opt) & optimizer_storages(opt_opt):
            raise NumericMismatch("initial.AdamW", "disposable optimizer states share storage")
        _tree(ref.state_dict(),opt.state_dict(),"initial.model",exact=True)
        _tree(ref_opt.state_dict(),opt_opt.state_dict(),"initial.AdamW",exact=True)
        _tree(ref_ema,opt_ema,"initial.EMA",exact=True)
        device=resident[0][0].device
        cuda=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=="cuda" else []
        if scratch_dir is not None:
            Path(scratch_dir).mkdir(parents=True,exist_ok=True)
        with torch.random.fork_rng(devices=cuda):
            for model,optimizer,_ in (reference,candidate):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                for group in optimizer.param_groups:
                    group["lr"]=lr_at(step)
            for i,inputs in enumerate(resident,1):
                phase=f"microbatch{i}"
                cpu_rng=torch.random.get_rng_state()
                cuda_rng=torch.cuda.get_rng_state(device) if cuda else None
                disk=TemporaryDirectory(prefix="cmap_numeric_",dir=scratch_dir) if scratch_dir is not None else nullcontext()
                with disk as path:
                    tape=_Tape(path)
                    with reference_runtime():
                        a=_call(ref,inputs,use_mass,loss_records=reference_loss_records,tape=tape,
                                reference=True,tag=phase,divisor=len(resident))
                    reference_cpu=torch.random.get_rng_state()
                    reference_cuda=torch.cuda.get_rng_state(device) if cuda else None
                    torch.random.set_rng_state(cpu_rng)
                    if cuda:
                        torch.cuda.set_rng_state(cuda_rng,device)
                    with candidate_runtime():
                        b=_call(opt,inputs,use_mass,loss_records=candidate_loss_records,tape=tape,
                                reference=False,tag=phase,divisor=len(resident))
                    if tape.compared!=ROUNDS+1 or tape.compared!=len(tape.order):
                        raise NumericMismatch(phase,"incomplete_round_comparison",compared=tape.compared)
                    _tree(reference_cpu,torch.random.get_rng_state(),phase+".cpu_rng",exact=True)
                    if cuda:
                        _tree(reference_cuda,torch.cuda.get_rng_state(device),phase+".cuda_rng",exact=True)
                    record["microbatches"].append(dict(index=i,reference_loss=a,candidate_loss=b,rounds=ROUNDS))
            phase="gradients"
            a=_validate_grads(ref,phase+".reference")
            b=_validate_grads(opt,phase+".candidate")
            if a.keys()!=b.keys():
                raise NumericMismatch(phase,"parameter_names")
            for name,p in a.items():
                _tensor(p.grad,b[name].grad,phase+"."+name)
                record["compared_gradients"]+=1
            phase="AdamW_EMA_update"
            with reference_runtime():
                nref=_clip_step(reference,counters["reference"])
            with candidate_runtime():
                nopt=_clip_step(candidate,counters["candidate"])
            _tensor(nref,nopt,phase+".preclip_grad_norm")
        phase="updated_state"
        _tree(ref.state_dict(),opt.state_dict(),"updated.model")
        _tree(ref_opt.state_dict(),opt_opt.state_dict(),"updated.AdamW")
        _tree(ref_ema,opt_ema,"updated.EMA")
        record["passed"]=True
    except (AssertionError,RuntimeError,ValueError) as error:
        record["first_failure"]=dict(phase=phase,error_type=type(error).__name__,
            **(error.record if isinstance(error,NumericMismatch) else {"reason":str(error)}))
    return record


def compare_loss_edges(reference,candidate,*,use_mass,reference_runtime=nullcontext,candidate_runtime=nullcontext):
    """Small frozen empty/ignore/fallback and final-center-to-H/G check; no step."""
    from .check_joint import final_center
    device=next(reference.parameters()).device
    images=torch.arange(3*3*32*32,device=device,dtype=torch.float32).reshape(3,3,32,32)
    images=images.remainder(31)/16-1
    rectangles=images.new_tensor([[0,0,32,32],[0,0,31,30],[0,0,32,32]])
    targets=[
        dict(boxes=images.new_empty((0,4)),ignore_boxes=images.new_empty((0,4)),
             labels=torch.empty(0,device=device,dtype=torch.long)),
        dict(boxes=images.new_tensor([[10,6,24,24]]),ignore_boxes=images.new_tensor([[0,0,25,25]]),
             labels=torch.tensor([0],device=device)),
        dict(boxes=images.new_tensor([[3,0,5,8]]),ignore_boxes=images.new_empty((0,4)),
             labels=torch.tensor([79],device=device)),
    ]

    def check(net,runtime):
        was_training=net.training
        centers_seen=[]
        net.eval()
        try:
            with runtime(),net.last_block(4).center_head.register_forward_pre_hook(
                    lambda _module,args: centers_seen.append(args[0])):
                with torch.autocast(device.type,dtype=torch.bfloat16):
                    raw,levels=net(images,rectangles,use_mass=use_mass,return_details=True)
                    det,_=net.loss(raw,targets,rectangles,levels,auxiliary=False,return_records=False)
                    loss,_=net.loss(raw,targets,rectangles,levels,auxiliary=True,return_records=False)
                late=levels[4]
                h_final=late["state"].h
                _tensor(centers_seen[-1],h_final,"final_center.actual_head_input",exact=True)
                center=final_center(raw[0],net.head,4)
                keep=late["valid"].expand_as(center)
                _tensor(center[keep],late["centers_final"][keep],"final_center.raw_decode")
                watched=(h_final,late["last"]["H"],late["last"]["G"])
                grads=torch.autograd.grad(center[keep].square().mean(),watched,allow_unused=True)
                if any(grad is None or not grad.isfinite().all() or not grad.count_nonzero() for grad in grads):
                    raise NumericMismatch("final_center.HG","missing_nonzero_finite_center_only_gradient")
                centers=torch.cat([row["centers_final"].flatten(2).transpose(1,2)
                                   for row in levels.values()],dim=1)
                _,records,assigned=net.head.loss_batch(raw,targets,rectangles,[centers],return_assignments=True)
                if records[0]["positive_points"] or records[1]["represented_targets"]!=1:
                    raise NumericMismatch("assignment.empty_and_crowd","unexpected_detection_coverage")
                if sum(int(m["outside_fallback"][2].sum()) for m in assigned.values())!=1:
                    raise NumericMismatch("assignment.fallback","tiny_box_did_not_exercise_outside_fallback")
                if any((m["outside_fallback"]&~m["positive"]).any() for m in assigned.values()):
                    raise NumericMismatch("assignment.fallback","fallback_not_detection_positive")
                snapshots={f"S{stride}":{name:_cpu(value) for name,value in row.items()}
                           for stride,row in assigned.items()}
                snapshots["gradients"]={name:_cpu(grad) for name,grad in zip(("h_final","H","G"),grads,strict=True)}
                snapshots["detect_loss"]=_cpu(det)
                snapshots["total_loss"]=_cpu(loss)
                return snapshots
        finally:
            net.train(was_training)
    try:
        a=check(reference,reference_runtime)
        b=check(candidate,candidate_runtime)
        _tree(a,b,"loss_edges",representation=True)
        return dict(passed=True,optimizer_updates=0,EMA_updates=0,empty_ignore_and_outside_fallback_checked=True,
                    finite_nonzero_final_center_to_HG=True)
    except (AssertionError,RuntimeError,ValueError) as error:
        return dict(passed=False,optimizer_updates=0,EMA_updates=0,
                    first_failure=error.record if isinstance(error,NumericMismatch) else {"reason":str(error)})
