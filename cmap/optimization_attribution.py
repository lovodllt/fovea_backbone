"""One instrumented update with compact, ancestor-aware operator attribution."""

from collections import defaultdict
from contextlib import ExitStack
import time
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from . import speed_profile


EXACT = {"aten::nonzero", "aten::nonzero_static", "aten::_local_scalar_dense", "aten::item", "aten::fill_",
         "aten::copy_", "aten::scatter_add", "aten::scatter_add_", "aten::scatter_reduce", "aten::index_add",
         "aten::index_add_", "aten::sort", "aten::argsort", "aten::gather", "aten::index", "aten::_index_put_impl_",
         "aten::slice_backward", "aten::select_backward", "aten::index_backward", "aten::convolution_backward"}
SCOPES = {"cmap.HG":"HG", "cmap.ownership":"ownership", "cmap.identity_gate":"identity_gate",
          "cmap.auxiliary_core_labels":"aux_core_labels", "attribution.assignment":"detector_assignment",
          "attribution.head_loss":"detector_head_loss", "cmap.detector_loss":"model_loss",
          "update.backward":"backward", "update.framework_backward":"backward", "update.optimizer":"optimizer",
          "update.ema":"EMA", "update.forward":"forward", "update.loss":"loss", "update.final_device_sync":"final_sync"}


def category(event):
    name = event.name.lower()
    if event.name in EXACT:
        return event.name
    if "synchronize" in name or name.startswith("cudalaunch"):
        return event.name
    if "indexing_backward" in name or "index_backward" in name or "index_put" in name:
        return "indexing_backward_or_index_put_kernel"
    if "fill" in name and "aten::" not in name:
        return "fill_device_or_runtime"
    return None


def ancestors(event):
    chain = []
    parent = event.cpu_parent
    while parent is not None:
        chain.append(parent.name)
        parent = parent.cpu_parent
    return chain


def attributed_module(chain):
    for name in chain:
        if name in SCOPES:
            return SCOPES[name]
        if name.startswith("autograd::engine::evaluate_function:"):
            return "backward/" + name.rsplit(":",1)[1].strip()
        if name.startswith(("cmap.S4.step","cmap.S8.step","cmap.S16.step","cmap.S32.step")):
            return name
    return "unattributed"


def summarize(events):
    groups = {}
    totals = defaultdict(int)
    ranges = defaultdict(lambda: {"calls":0,"cpu_exclusive_ms":0.,"cpu_inclusive_ms":0.})
    for event in events:
        kind = getattr(event.device_type,"name",str(event.device_type))
        is_cpu = kind == "CPU"
        if is_cpu and event.name in SCOPES:
            scope=ranges[event.name]
            scope["calls"]+=1
            scope["cpu_exclusive_ms"]+=event.self_cpu_time_total/1000
            scope["cpu_inclusive_ms"]+=event.cpu_time_total/1000
        op = category(event)
        if op is None:
            continue
        chain = ancestors(event) if is_cpu else []
        module = attributed_module(chain)
        key = f"{kind}:{op}"
        totals[key] += 1
        item = groups.setdefault(key,{}).setdefault(module,dict(calls=0,cpu_exclusive_ms=0.,
                            device_event_duration_ms=0.,positive_self_device_bytes=0,example_chain=[]))
        item["calls"] += 1
        item["cpu_exclusive_ms"] += event.self_cpu_time_total/1000 if is_cpu else 0.
        item["device_event_duration_ms"] += event.time_range.elapsed_us()/1000 if not is_cpu else 0.
        item["positive_self_device_bytes"] += max(0,int(event.self_device_memory_usage))
        if chain and not item["example_chain"]:
            item["example_chain"] = list(reversed(chain[:12])) + [event.name]
    return dict(operator_counts=dict(totals), by_nearest_retained_ancestor=groups, cpu_ranges=dict(ranges),
                rule="CPU attribution uses recorded cpu_parent links only. GPU activity and unlinked runtime calls stay unattributed. "
                     "Time per CPU operator is self time. Device duration sums device events of that name without treating kernel ranges as disjoint. "
                     "Positive memory is self-net allocation over events, not peak or physical VRAM.")


def attribute_update(model, callback, device):
    token = speed_profile._ACTIVE.set(True)
    try:
        with ExitStack() as stack:
            speed_profile._add_scopes(stack,model)
            for method, label in (("assign_all","attribution.assignment"),("loss_batch","attribution.head_loss")):
                function = getattr(model.head,method)
                stack.enter_context(patch.object(model.head,method,speed_profile._wrapped(function,label)))
            torch.cuda.synchronize(device)
            with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA], profile_memory=True,
                         record_shapes=False,with_stack=False) as observed:
                start = time.perf_counter()
                with record_function("update.window"):
                    callback()
                    with record_function("update.final_device_sync"):
                        torch.cuda.synchronize(device)
                wall = time.perf_counter()-start
            result = summarize(observed.events())
    finally:
        speed_profile._ACTIVE.reset(token)
    return dict(status="complete",benchmark_only=True,updates=1,profiled_wall_seconds=wall,**result)
