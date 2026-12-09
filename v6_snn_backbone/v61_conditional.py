"""CUDA conditional graph bridge for V61 (CUDA 12.8+).

The native helper is built separately with the same CUDA toolkit as the worker.
A FrameGraph owns its parent CUDA graph and retains all PyTorch child graphs,
tensors and their allocator pools until close(). Never close while work is in
flight; close synchronizes the owning device first.
"""
import ctypes
import torch


class FrameGraph:
    def __init__(self,library,route_graph,bucket_graphs,count,capacities,keepalive=(),*,trace_selector=False):
        caps=tuple(capacities)
        if not caps or tuple(sorted(set(caps)))!=caps or len(caps)!=len(bucket_graphs):
            raise ValueError('capacities must be unique sorted and match bucket graphs')
        if not count.is_cuda or count.dtype!=torch.int64 or count.numel()!=1:
            raise ValueError('device-side count must be one CUDA int64')
        self.device=count.device
        self.lib=ctypes.CDLL(str(library))
        self.lib.v61_cg_error.argtypes=[ctypes.c_int];self.lib.v61_cg_error.restype=ctypes.c_char_p
        self.lib.v61_cg_check.argtypes=[ctypes.c_size_t,ctypes.POINTER(ctypes.c_int)];self.lib.v61_cg_check.restype=ctypes.c_int
        self.lib.v61_cg_build.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),ctypes.c_int,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_size_t]
        self.lib.v61_cg_build.restype=ctypes.c_int
        self.lib.v61_cg_launch.argtypes=[ctypes.c_void_p,ctypes.c_size_t];self.lib.v61_cg_launch.restype=ctypes.c_int
        self.lib.v61_cg_destroy.argtypes=[ctypes.c_void_p];self.lib.v61_cg_destroy.restype=ctypes.c_int
        self.route_graph=route_graph
        self.bucket_graphs=tuple(bucket_graphs)
        self.count=count
        self.caps=torch.tensor(caps,device=count.device,dtype=torch.int32)
        self.selector_trace = (torch.full((len(caps), 2), -2, device=self.device, dtype=torch.int64)
                               if trace_selector else None)
        self.keepalive=tuple(keepalive)
        self.handle=ctypes.c_void_p()
        self.launches=0
        raw=[int(g.raw_cuda_graph()) for g in self.bucket_graphs]
        route=int(route_graph.raw_cuda_graph())
        if not route or not all(raw):raise RuntimeError('child CUDAGraph requires keep_graph=True')
        # CUDA 12.8 forbids e.g. event/host/allocation nodes inside a
        # conditional body. Fail closed before building the parent.
        for label,ptr in [('route',route),*((str(c),p) for c,p in zip(caps,raw,strict=True))]:
            bad=ctypes.c_int(-1);code=self.lib.v61_cg_check(ptr,ctypes.byref(bad))
            if code:self._raise(code,f'child {label}, forbidden node type {bad.value}')
        array=(ctypes.c_size_t*len(raw))(*raw)
        debug_ptr = 0 if self.selector_trace is None else self.selector_trace.data_ptr()
        with torch.cuda.device(self.device):
            code=self.lib.v61_cg_build(ctypes.byref(self.handle),route,array,len(raw),
                                       count.data_ptr(),self.caps.data_ptr(),debug_ptr)
        if code:self._raise(code,'conditional parent build')

    def _raise(self,code,where):
        msg=self.lib.v61_cg_error(code)
        raise RuntimeError(f'{where}: CUDA {code} {msg.decode() if msg else "unknown"}')

    def replay(self):
        if not self.handle:raise RuntimeError('graph is closed')
        with torch.cuda.device(self.device):
            stream=torch.cuda.current_stream(self.device).cuda_stream
            code=self.lib.v61_cg_launch(self.handle,stream)
        if code:self._raise(code,'cudaGraphLaunch')
        self.launches+=1

    def replay_active(self,count=None):
        # Selection reads the current device-side count, not this host argument.
        self.replay()

    def close(self):
        if self.handle:
            torch.cuda.synchronize(self.device)
            code=self.lib.v61_cg_destroy(self.handle)
            self.handle=ctypes.c_void_p()
            if code:self._raise(code,'graph destroy')
            self.bucket_graphs=();self.route_graph=None;self.keepalive=()

    def __enter__(self):return self
    def __exit__(self,*_):self.close()


def _record_keep(fn,device):
    """Warm on a private stream, retain the raw cudaGraph and its allocator pool."""
    stream=torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        fn();fn()
    torch.cuda.current_stream(device).wait_stream(stream)
    graph=torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        result=fn()
    return graph,result


def capture_frame(model,image,state,rect,capacities,*,library,mark=None):
    """Capture route plus device-selected bucket in one parent graph launch.

    Returns (graph, candidates, info). `image`, `state` and `rect` must remain
    allocated at their original addresses. The caller updates image/rect before
    replay, reads results only after stream synchronization and calls close().
    Capacity zero is required; maximum capacity must cover every physical tile.
    `graph.replay()` has one CUDA Graph launch and does not read a host count.
    """
    if not image.is_cuda or image.shape[0]!=1 or torch.is_grad_enabled():
        raise ValueError('requires B1 CUDA inference/no-grad')
    from v4.decode import topk_static
    from .modern_shallow import read_masked_core
    from .prod_model import _decode_stream_tree
    from .smoke import clone_tree,copy_tree,stream_state_writes
    from .modern_single import STAGES
    update_cached = getattr(model, 'update_cached', None)
    if update_cached is not None:
        from .v62_model import topk_static
    h,w=image.shape[-2:]
    n=(h//32)*(w//32)
    caps=tuple(sorted(set(int(v) for v in capacities)))
    if not caps or caps[0]!=0 or caps[-1]<n or any(c<0 or c>n for c in caps):
        raise ValueError('capacities must include 0 and exactly cover all physical tiles')
    dev=image.device
    back=state['backbone']
    sh=_decode_stream_tree(back['shallow'])
    saved=clone_tree(state)
    th,tw=h//32,w//32
    grid_ids=torch.arange(n,device=dev)
    # The graph reuses the same 2D grid for every frame and capacity.
    position_table=model._sincos(grid_ids//tw,grid_ids%tw,back['memory32'].dtype,th,tw)
    def stamp(label):
        if mark is not None:mark(label)
    route_graph,route=_record_keep(lambda:model.route_preview(image,state),dev)
    copy_tree(route, model.route_preview(image, state))
    # Allocate stable common outputs before capturing any candidate graph.
    c5 = back['c5_det'] if update_cached is not None else back['memory32'].transpose(1,2).reshape(1,384,h//32,w//32)
    initial_features=(sh['c3'],back['c4_blocks']['3'],c5)
    readout = getattr(model, 'readout', None)
    def raw_output(features):
        if readout is not None:
            return readout(state['preds'], features, rect, back)
        return model._raw(state['preds'], features, rect)

    prototype=topk_static(raw_output(initial_features),rect)
    candidates=[{name:value.clone() for name,value in level.items()} for level in prototype]
    diag={'active':route['active'],'active_count':route['active_count'],
          'indices':torch.zeros((1,n),device=dev,dtype=torch.long),
          'valid':torch.zeros((1,n),device=dev,dtype=torch.bool),
          'spikes':torch.zeros((1,n),device=dev,dtype=route['membrane'].dtype),
          'dropped':torch.zeros((1,),device=dev,dtype=torch.long),
          'executed_slots':torch.zeros((),device=dev,dtype=torch.long),
          'bucket':torch.zeros((),device=dev,dtype=torch.long)}
    graphs=[];results=[]
    with stream_state_writes(model):
        for cap in caps:
            copy_tree(state,saved)
            k=min(cap,n)
            def step(cap=cap,k=k):
                stamp('start')
                active=route['active']
                if k:
                    score=route['membrane'].abs().masked_fill(~active,-torch.inf)
                    selected=score.argsort(dim=1,descending=True,stable=True)[:,:k]
                    valid=active.gather(1,selected)
                    ids=torch.where(valid,selected,0)
                else:
                    ids=torch.empty((1,0),device=dev,dtype=torch.long)
                    valid=active[:,:0]
                stamp('prepare')
                for stage,name in enumerate(STAGES):
                    if k:model.shallow.update_stage_masked(stage,image,sh,ids,valid)
                    stamp(name)
                features,updated,info=model.deep_from_committed(
                    image,back,route,ids,valid,cap,position_table=position_table)
                copy_tree(back,updated)
                stamp('deep')
                if k and update_cached is not None:
                    update_cached(features, state, ids, valid, direct=True)
                    stamp('fpn');stamp('head')
                elif k and cap<=512:
                    def gather(field,addresses,tile):
                        patch=read_masked_core(field,addresses,valid,tile)
                        tw=field.shape[-1]//tile
                        d=torch.arange(tile,device=dev)
                        y=(addresses//tw)*tile;x=(addresses%tw)*tile
                        index=((y[...,None,None]+d[:,None])*field.shape[-1]+x[...,None,None]+d[None,:]).reshape(1,k*tile*tile)
                        return patch.permute(0,2,3,1).reshape(1,k,tile*tile,field.shape[1]),index
                    points,indices=model.native_points(features,ids,sample=gather)
                    stamp('fpn');logits=model.native_head(points);stamp('head')
                    model._update_preds(state['preds'],indices,valid,logits,mutable_override=True)
                elif k:
                    dense=model.dense_predictions(features);stamp('fpn')
                    logits,indices=model._gather_dense_predictions(dense,features,ids);stamp('head')
                    model._update_preds(state['preds'],indices,valid,logits,mutable_override=True)
                else:
                    stamp('fpn');stamp('head')
                stamp('prediction_writeback')
                current=topk_static(raw_output(features),rect)
                for dst,src in zip(candidates,current,strict=True):
                    for name in dst:dst[name].copy_(src[name])
                diag['indices'].zero_();diag['valid'].zero_()
                if k:
                    diag['indices'][:,:k].copy_(ids)
                    diag['valid'][:,:k].copy_(valid)
                diag['spikes'].copy_(info['spikes']);diag['dropped'].copy_(info['dropped'])
                diag['executed_slots'].fill_(k);diag['bucket'].fill_(cap)
                stamp('topk')
                return info
            graph,info=_record_keep(step,dev)
            graphs.append(graph);results.append(info)
    copy_tree(state,saved)
    parent=FrameGraph(library,route_graph,graphs,route['active_count'],caps,
                      keepalive=(model,image,state,rect,route,diag,candidates,sh,results,saved,prototype,position_table))
    return parent,candidates,diag
