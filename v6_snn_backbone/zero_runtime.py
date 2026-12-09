"""Graph scheduling for a shared native head on exactly the live physical tiles."""
import torch

from .smoke import clone_tree, copy_tree, stream_state_writes
from v4.decode import topk_static

GROUP = 16


def _record(fn, device):
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        fn()
        fn()
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fn()
    return graph, result


class _ActiveGraph:
    def __init__(self, backbone, main, tails, decode, capacity, workspace):
        self.backbone = backbone
        self.main = main
        self.tails = tails
        self.decode = decode
        self.capacity = capacity
        self.workspace = workspace

    def replay_active(self, count):
        self.backbone.replay()
        count = min(count,self.capacity)
        whole, tail = divmod(count,GROUP)
        if whole:
            self.main[whole*GROUP].replay()
        if tail:
            self.tails[tail].replay()
        self.decode.replay()


def replay_bucket(graph, active):
    if hasattr(graph,'replay_active'):
        graph.replay_active(active)
    else:
        graph.replay()


def capture_buckets(model, image, state, preview, rect, capacities=(0,64,128,256,512)):
    """One backbone graph per capacity; two or fewer native head calls per frame.

    The single route-count read used for backbone dispatch also selects the native
    heads. Their inputs contain only live IDs. No per-shape graphs are built
    during service. Static graph buffers are shared across calls on one stream.
    """
    if image.shape[0] != 1 or not image.is_cuda or torch.is_grad_enabled():
        raise ValueError('graph service requires one CUDA inference stream')
    if any(k not in model.BUCKETS for k in capacities):
        raise ValueError('overflow uses its dedicated full-grid graph')
    h,w=image.shape[-2:]
    limit=min(max(capacities),(h//32)*(w//32))
    device=image.device
    saved=clone_tree(state)
    back=state['backbone']
    features=(back['shallow']['c3'],
              back['memory16'].transpose(1,2).reshape(1,256,h//16,w//16),
              back['memory32'].transpose(1,2).reshape(1,384,h//32,w//32))
    ids=torch.arange(limit,device=device)[None,:]
    offsets=torch.arange(min(GROUP-1,limit),device=device)[None,:]
    tail_ids=offsets.clone()
    coarse={}
    tails={}
    with stream_state_writes(model):
        for n in range(GROUP,limit+1,GROUP):
            selected=ids[:,:n]
            coarse[n],_= _record(lambda: model.native_update(features,state['preds'],selected),device)
        for n in range(1,offsets.numel()+1):
            selected=tail_ids[:,:n]
            tails[n],_= _record(lambda: model.native_update(features,state['preds'],selected),device)
        decode, candidates=_record(lambda: topk_static(model._raw(state['preds'],features,rect),rect),device)
        buckets={}
        for cap in capacities:
            copy_tree(state,saved)
            lanes=min(cap,limit)
            def advance():
                _,updated,info=model.forward_features(image,back,cap,preview)
                copy_tree(back,updated)
                if lanes:
                    selected=info['indices']
                    ids[:,:lanes].copy_(selected)
                    # Active slots are first in the backbone's sorted indices.
                    # The remainder can be obtained on-device without a second host read.
                    count=info['valid'].sum(1,keepdim=True)
                    pos=((count//GROUP)*GROUP+offsets).clamp_max(lanes-1)
                    tail_ids.copy_(selected.gather(1,pos))
                return info
            graph,info=_record(advance,device)
            buckets[cap]=(_ActiveGraph(graph,coarse,tails,decode,lanes,(ids,tail_ids,offsets,features)),candidates,info)
    copy_tree(state,saved)
    return buckets
