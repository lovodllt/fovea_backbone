"""Shared tensor and CUDA replay comparisons for the deployment gate."""

import torch


def compare_tree(a,b,path='root'):
    if isinstance(a,dict):
        if set(a)!=set(b):return [{'path':path,'error':'keys differ'}]
        return [z for k in a for z in compare_tree(a[k],b[k],path+'.'+str(k))]
    if isinstance(a,(tuple,list)):
        if not isinstance(b,(tuple,list)) or len(a)!=len(b):return [{'path':path,'error':'sequence differs'}]
        return [z for i,(x,y) in enumerate(zip(a,b)) for z in compare_tree(x,y,path+f'[{i}]')]
    if torch.is_tensor(a):
        if not torch.is_tensor(b) or a.shape!=b.shape or a.dtype!=b.dtype:return [{'path':path,'error':'tensor shape/dtype differs'}]
        row={'path':path,'dtype':str(a.dtype),'shape':list(a.shape),'exact':torch.equal(a,b)}
        if a.is_floating_point():
            row['finite']=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
            delta=(a.double()-b.double()).abs();row['max_abs']=float(delta.max()) if delta.numel() else 0.
        return [row]
    return [{'path':path,'exact':a==b}]


def trace_one(graph,count,trace_path):
    from .zero_runtime import replay_bucket
    from torch.profiler import profile,ProfilerActivity
    # The CUDA runtime API event is observed independently of Python wrappers.
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
        replay_bucket(graph,count)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace_path))
    events=[e.name for e in prof.events()]
    runtime=[name for name in events if 'cudagraphlaunch' in name.lower()]
    driver=[name for name in events if 'cugraphlaunch' in name.lower()]
    observed=len(runtime) if runtime else (len(driver) if driver else None)
    return {'host_graph_launches':observed,'runtime_events':runtime,'driver_events':driver,
            'trace':str(trace_path),'proven':observed is not None}


def scenario_route(route,ids):
    # Mutate existing CUDA buffers captured by both graph implementations.
    route['active'].zero_();route['membrane'].zero_()
    if ids:
        idx=torch.tensor(ids,device=route['active'].device,dtype=torch.long)
        route['active'][0,idx]=True;route['membrane'][0,idx]=.5
    route['active_count'].fill_(len(ids))
