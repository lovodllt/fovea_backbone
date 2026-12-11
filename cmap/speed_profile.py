"""One-update profiler evidence, separate from production throughput timing."""

from collections import defaultdict
from contextlib import ExitStack, nullcontext
from contextvars import ContextVar
from functools import wraps
import sys
import time
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from . import joint_model


_ACTIVE=ContextVar("cmap_speed_profile",default=False)
PHASES=("data","forward","loss","backward","optimizer","ema","diagnostic_sync")
TRACKED=(
    "aten::sort","aten::argsort","aten::topk","aten::scatter_add","aten::scatter_add_",
    "aten::scatter_reduce","aten::scatter_reduce_","aten::gather","aten::remainder",
    "aten::cat","aten::copy_","aten::clone","aten::empty","aten::empty_strided","aten::pad",
    "aten::constant_pad_nd","aten::index","aten::nonzero","aten::_local_scalar_dense",
    "aten::item","aten::convolution","aten::convolution_backward",
)


def phase(name):
    """Inexpensive no-op on the measured, unprofiled path."""
    if name not in PHASES:
        raise ValueError(f"Unknown update phase {name}")
    return record_function(f"update.{name}") if _ACTIVE.get() else nullcontext()


def _wrapped(function,name):
    @wraps(function)
    def call(*args,**kwargs):
        with record_function(name):
            return function(*args,**kwargs)
    return call


def _add_scopes(stack,model):
    if hasattr(model,"profile_scopes"):
        stack.enter_context(patch.object(model,"profile_scopes",True))
    for name,label in (("identity_gate","identity_gate"),("masked_log","fused_gate_log_arithmetic"),
                       ("inflow","flow_aggregation"),("boundary_messages","boundary"),
                       ("core_labels","auxiliary_core_labels")):
        function=getattr(joint_model,name)
        stack.enter_context(patch.object(joint_model,name,_wrapped(function,f"cmap.{label}")))
    if callable(getattr(model,"loss",None)):
        stack.enter_context(patch.object(model,"loss",_wrapped(model.loss,"cmap.detector_loss")))
    stack.enter_context(patch.object(torch.autograd,"backward",_wrapped(torch.autograd.backward,
                                                                     "update.framework_backward")))
    training=sys.modules.get("cmap.train_coco20k_pilot")
    if training is not None:
        for name,label in (("make_static_batch","data_prepare_h2d"),("ledger_valid","ledger_tensor_checks"),
                           ("loss_with_taps","loss_and_optional_logging"),("gradient_summary","gradient_logging")):
            if callable(fn:=getattr(training,name,None)):
                stack.enter_context(patch.object(training,name,_wrapped(fn,f"original.{label}")))

    # This scope captures the shared node updater, independently of whether
    # the caller uses the normal forward trace or checkpointed replay.
    for name,block in model.named_modules():
        if not isinstance(block,joint_model.JointBlock):
            continue
        open_scopes=[]
        def enter(_mod,_args,active=open_scopes):
            marker=record_function("cmap.node_update")
            marker.__enter__()
            active.append(marker)
        def leave(_mod,_args,_result,active=open_scopes):
            if active:
                active.pop().__exit__(None,None,None)
        stack.enter_context(block.update.register_forward_pre_hook(enter))
        stack.enter_context(block.update.register_forward_hook(leave,always_call=True))


def _timing(event,device):
    return dict(
        calls=int(event.count),
        cpu_inclusive_ms=float(event.cpu_time_total)/1000,
        cpu_self_ms=float(event.self_cpu_time_total)/1000,
        device_inclusive_ms=float(event.device_time_total)/1000 if device else None,
        device_self_ms=float(event.self_device_time_total)/1000 if device else None,
        cpu_inclusive_net_memory_bytes=int(event.cpu_memory_usage),
        cpu_self_net_memory_bytes=int(event.self_cpu_memory_usage),
        device_inclusive_net_memory_bytes=int(event.device_memory_usage) if device else None,
        device_self_net_memory_bytes=int(event.self_device_memory_usage) if device else None,
    )


def _summarize(observed,device):
    summaries={item.key:_timing(item,device) for item in observed.key_averages()}
    scopes={name:value for name,value in summaries.items() if name.startswith(("cmap.","update.","original."))
                  or name.startswith(("Optimizer.step#","Optimizer.zero_grad#"))}
    tracked={key:summaries[key] for key in TRACKED if key in summaries}
    sync={key:value for key,value in summaries.items()
          if any(token in key.lower() for token in ("synchronize","_local_scalar_dense","cudamemcpy"))}
    dynamic={key:value["calls"] for key,value in summaries.items()
             if any(token in key for token in ("nonzero","unique"))}
    allocations=defaultdict(lambda:dict(positive_net_bytes=0,negative_net_bytes=0,observed_events=0,
                                       maximum_positive_event_bytes=0))
    for event in observed.events():
        value=int(event.self_device_memory_usage if device else event.self_cpu_memory_usage)
        if not value:
            continue
        row=allocations[event.name]
        row["observed_events"]+=1
        row["positive_net_bytes"]+=max(value,0)
        row["negative_net_bytes"]+=min(value,0)
        row["maximum_positive_event_bytes"]=max(row["maximum_positive_event_bytes"],value)
    largest=sorted(allocations,key=lambda key:allocations[key]["positive_net_bytes"],reverse=True)[:12]
    operators={key:value for key,value in summaries.items() if key not in scopes}
    top_cpu=sorted(operators,key=lambda key:operators[key]["cpu_self_ms"],reverse=True)[:12]
    top_device=(sorted(operators,key=lambda key:operators[key]["device_self_ms"],reverse=True)[:12]
                if device else [])
    return dict(
        scopes=scopes,tracked_operators=tracked,synchronization=sync,dynamic_shape_counts=dynamic,
        observed_phase_hooks=[name for name in PHASES if f"update.{name}" in scopes],
        top_operators_by_cpu_self={key:summaries[key] for key in top_cpu},
        top_operators_by_device_self={key:summaries[key] for key in top_device},
        operator_self_memory_deltas={key:allocations[key] for key in largest},
        operator_self_memory_device="CUDA device" if device else "CPU",
    )


def profile_update(model,callback,device):
    """Execute callback() once on an already warmed disposable training model."""
    device=torch.device(device)
    cuda=device.type=="cuda"
    if device.type not in ("cpu","cuda"):
        raise ValueError(f"Unsupported profiler device {device}")
    active=[ProfilerActivity.CPU,ProfilerActivity.CUDA] if cuda else [ProfilerActivity.CPU]
    token=_ACTIVE.set(True)
    try:
        with ExitStack() as stack:
            _add_scopes(stack,model)
            if cuda:
                torch.cuda.synchronize(device)
            with profile(activities=active,profile_memory=True,record_shapes=False,
                         with_stack=False) as observed:
                start=time.perf_counter()
                with record_function("update.window"):
                    callback()
                    if cuda:
                        with record_function("update.final_device_sync"):
                            torch.cuda.synchronize(device)
                wall=(time.perf_counter()-start)*1000
        result=_summarize(observed,cuda)
    finally:
        _ACTIVE.reset(token)
    return dict(status="complete",device=str(device),profiled_updates=1,profiled_window_wall_ms=wall,
        throughput_measurement=False,
        timing_scope="Instrumented update only. CPU time and CUDA kernel time can overlap. "
                     "Inclusive scopes nest, and the two clocks must neither be summed nor treated as disjoint.",
        allocation_scope="Positive/negative sums are event-level self net memory deltas. "
                         "They are allocation attribution, not gross allocated bytes or allocator peak.",
        coverage=dict(gating="Identity and log-combination helpers plus model per-scale step; inline spatial/directional "
                             "gate operations remain inside the per-scale scope.",
                      ownership="Sorting and merge live in cmap.ownership; tracked aten ops aggregate "
                                "across the full update and are not exclusive to ownership.",
                      unannotated_original_phases="When the original callback has no phase markers, only explicit "
                                                   "original/model scopes and framework optimizer/operators are reported."),
        **result)
