"""One complete CUDA graph per fixed-capacity modern bucket, using live masks."""
import torch

from v4.decode import topk_static
from .modern_shallow import read_masked_core
from .prod_model import _decode_stream_tree
from .smoke import clone_tree, copy_tree, stream_state_writes
from .zero_runtime import _record


STAGES = ('stem','s4_block1','s4_block2','s4_block3','downsample','s8_block1','s8_block2','s8_block3')


def capture_buckets(model,image,state,route,rect,capacities,*,mark=None):
    """Outputs use owned static state. One replay includes the final Top-K.

    Native convolutions/linear layers execute at the bucket capacity. Invalid
    shallow or head slots read zeros and cannot commit to any physical tile.
    """
    if image.shape[0]!=1 or not image.is_cuda or torch.is_grad_enabled():
        raise ValueError('one CUDA inference stream is required')
    h,w=image.shape[-2:]
    n=(h//32)*(w//32)
    back=state['backbone']
    sh=_decode_stream_tree(back['shallow'])
    saved=clone_tree(state)
    bank={}
    def stamp(label):
        if mark is not None: mark(label)
    with stream_state_writes(model):
        for cap in sorted(set(capacities)):
            k=min(cap,n)
            copy_tree(state,saved)
            def step():
                stamp('start')
                active=route['active']
                if k:
                    score=route['membrane'].abs().masked_fill(~active,-torch.inf)
                    selected=score.argsort(dim=1,descending=True,stable=True)[:,:k]
                    valid=active.gather(1,selected)
                    # A dummy cannot name an out-of-bounds tile even in
                    # address-only parts of the deep/head arithmetic.
                    ids=torch.where(valid,selected,0)
                else:
                    ids=torch.empty((1,0),device=image.device,dtype=torch.long)
                    valid=active[:,:0]
                stamp('prepare')
                for stage,name in enumerate(STAGES):
                    if k:
                        model.shallow.update_stage_masked(stage,image,sh,ids,valid)
                    stamp(name)
                features,updated,info=model.deep_from_committed(image,back,route,ids,valid,cap)
                copy_tree(back,updated)
                stamp('deep')
                if k and cap<=512:
                    def gather(field,addresses,tile):
                        patch=read_masked_core(field,addresses,valid,tile)
                        tw=field.shape[-1]//tile
                        d=torch.arange(tile,device=image.device)
                        y=(addresses//tw)*tile
                        x=(addresses%tw)*tile
                        index=((y[...,None,None]+d[:,None])*field.shape[-1]+x[...,None,None]+d[None,:]).reshape(1,k*tile*tile)
                        points=patch.permute(0,2,3,1).reshape(1,k,tile*tile,field.shape[1])
                        return points,index
                    points,indices=model.native_points(features,ids,sample=gather)
                    stamp('fpn')
                    logits=model.native_head(points)
                    stamp('head')
                    model._update_preds(state['preds'],indices,valid,logits,mutable_override=True)
                elif k:
                    # Overflow uses the same dense computation as the prior
                    # deployment. Commit only genuine active locations.
                    dense=model.dense_predictions(features)
                    stamp('fpn')
                    logits,indices=model._gather_dense_predictions(dense,features,ids)
                    stamp('head')
                    model._update_preds(state['preds'],indices,valid,logits,mutable_override=True)
                else:
                    stamp('fpn')
                    stamp('head')
                stamp('prediction_writeback')
                cand=topk_static(model._raw(state['preds'],features,rect),rect)
                stamp('topk')
                return cand,info
            graph,(cand,info)=_record(step,image.device)
            bank[cap]=(graph,cand,info)
    copy_tree(state,saved)
    return bank
