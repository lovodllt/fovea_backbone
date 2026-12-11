"""Disposable CMAP original/resident update comparison; never writes checkpoints."""
from contextlib import ExitStack, nullcontext
import time

import torch

from . import train_coco20k_pilot as pilot
from .joint_model import JointBlock
from .static_data import make_static_batch
from .probe_joint import memory
from project_config import CMAP_COCO_HW, SEED

try:
    from .speed_profile import phase
except ImportError:
    def phase(_name): return nullcontext()


def resident_batches(rows,device,microbatch=4,accumulation=4):
    if len(rows)!=microbatch*accumulation:
        raise ValueError('Rows must exactly equal physical batch times accumulation')
    with phase('data'):
        return [make_static_batch(rows[i:i+microbatch],CMAP_COCO_HW,device,epoch=1,augment=True,seed=SEED)[:3]
                for i in range(0,len(rows),microbatch)]


def original_update(model,optimizer,ema,rows,device,use_mass,step=1001,microbatch=4,accumulation=4,*,loader=None):
    device=torch.device(device)
    if len(rows)!=microbatch*accumulation: raise ValueError('Wrong original input batch')
    if loader is None:
        loader=iter([rows[i:i+microbatch] for i in range(0,len(rows),microbatch)])
    counters=dict(optimizer_steps=0,EMA_updates=0)
    selected=dict(microbatch=microbatch,accumulation=accumulation)
    return pilot.update(model,optimizer,ema,loader,step,selected,use_mass,device,counters)


def resident_update(model,optimizer,ema,resident,use_mass,step=1001):
    """Same model/loss/optimizer/EMA, with checks moved outside timing window."""
    model.train(); optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups: group['lr']=pilot.lr_at(step)
    for images,rect,targets in resident:
        with torch.autocast(images.device.type,dtype=torch.bfloat16):
            with phase('forward'):
                raw,details=model(images,rect,use_mass=use_mass,return_details='loss')
            with phase('loss'):
                loss,_=model.loss(raw,targets,rect,details,auxiliary=True,return_records=False)
        with phase('backward'):
            (loss/len(resident)).backward()
        del raw,details,loss
    with phase('optimizer'):
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=False)
        optimizer.step()
    with phase('ema'),torch.no_grad():
        torch._foreach_lerp_(ema,list(model.parameters()),.001)


def _capture(model,callback):
    records=dict(raw=[],loss=[],routes=[])
    def hook(_module,_args,out):
        raw=out[0]
        records['raw'].append([{key:value.detach().float().cpu().clone() for key,value in level.items()} for level in raw])
    def route(_module,args):
        _,_,p,ids,q,valid=args
        records['routes'].append((ids.detach().cpu().clone(),((ids>0)&(p*q>0)&valid).detach().cpu().clone()))
    original=model.loss
    def loss(*args,**kwargs):
        out=original(*args,**kwargs);records['loss'].append(out[0].detach().float().cpu().clone());return out
    with ExitStack() as stack:
        stack.enter_context(model.register_forward_hook(hook))
        for block in model.modules():
            if isinstance(block,JointBlock): stack.enter_context(block.region_read.register_forward_pre_hook(route))
        from unittest.mock import patch
        with patch.object(model,'loss',loss): callback()
    return records


def _compare_tree(a,b,atol,rtol,path='root'):
    if torch.is_tensor(a):
        if a.dtype.is_floating_point: torch.testing.assert_close(a,b,atol=atol,rtol=rtol,msg=path)
        elif not torch.equal(a,b): raise AssertionError(f'{path}: discrete values differ')
    elif isinstance(a,dict):
        if a.keys()!=b.keys(): raise AssertionError(f'{path}: keys differ')
        for k in a: _compare_tree(a[k],b[k],atol,rtol,f'{path}.{k}')
    elif isinstance(a,(list,tuple)):
        if len(a)!=len(b): raise AssertionError(f'{path}: lengths differ')
        for i,(x,y) in enumerate(zip(a,b,strict=True)): _compare_tree(x,y,atol,rtol,f'{path}.{i}')
    elif a!=b: raise AssertionError(f'{path}: values differ')


def paired_parity(model_a,opt_a,ema_a,model_b,opt_b,ema_b,rows,device,use_mass,*,step=1001,atol=2e-6,rtol=1e-5):
    """One disposable update per model, with captured raw/loss/round routes."""
    _compare_tree(model_a.state_dict(),model_b.state_dict(),0,0,'initial_model')
    _compare_tree(opt_a.state_dict(),opt_b.state_dict(),0,0,'initial_optimizer')
    _compare_tree(ema_a,ema_b,0,0,'initial_ema')
    resident=resident_batches(rows,device)
    a=_capture(model_a,lambda:original_update(model_a,opt_a,ema_a,rows,device,use_mass,step))
    b=_capture(model_b,lambda:resident_update(model_b,opt_b,ema_b,resident,use_mass,step))
    _compare_tree(a,b,atol,rtol,'raw_loss_and_routes')
    _compare_tree(model_a.state_dict(),model_b.state_dict(),atol,rtol,'updated_model')
    _compare_tree(opt_a.state_dict(),opt_b.state_dict(),atol,rtol,'updated_optimizer')
    _compare_tree(ema_a,ema_b,atol,rtol,'updated_ema')
    return dict(passed=True,microbatches=len(resident),route_records=len(a['routes']),atol=atol,rtol=rtol,
                includes=['raw','loss','IDs','positive_support','model','optimizer','EMA'])


def validate_outside(model,resident,use_mass):
    """Run expensive ledger/numeric guards outside the timed window."""
    model.train()
    with torch.no_grad(),torch.autocast(resident[0][0].device.type,dtype=torch.bfloat16),phase('diagnostic_sync'):
        for images,rect,targets in resident:
            raw,details=model(images,rect,use_mass=use_mass,return_details='loss')
            loss,_=model.loss(raw,targets,rect,details,auxiliary=True)
            if not bool(loss.isfinite() & pilot.raw_finite(raw) & pilot.ledger_valid(details)):
                raise FloatingPointError('Outside-window loss/raw/ledger validation failed')
        if not all(bool(p.isfinite().all()) for p in model.parameters()):
            raise FloatingPointError('Outside-window nonfinite parameter')
        if not all(bool(p.grad.isfinite().all()) for p in model.parameters() if p.grad is not None):
            raise FloatingPointError('Outside-window nonfinite gradient')


def measure(model,optimizer,ema,rows,device,use_mass,*,path='A',microbatch=4,accumulation=4,warmup=10,repeats=40,
            loader=None,minimum_headroom=None):
    """A/B windows use independent disposable copies and the same physical rows."""
    if path not in ('A','B') or warmup<0 or repeats<1: raise ValueError('Invalid measurement arguments')
    baseline=memory(device)
    resident=resident_batches(rows,device,microbatch,accumulation)
    validate_outside(model,resident,use_mass)
    if path=='A':
        del resident
    def update():
        if path=='A': return original_update(model,optimizer,ema,rows,device,use_mass,1001,microbatch,accumulation,loader=loader)
        return resident_update(model,optimizer,ema,resident,use_mass,1001)
    torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
    def measured_headroom(observed):
        return max(0,min(observed['device_free'],baseline['device_free']+baseline['reserved']-
                         observed['peak_reserved']))/observed['device_total']
    for index in range(warmup):
        update()
        if minimum_headroom is not None:
            torch.cuda.synchronize(device)
            warm=memory(device)
            headroom=measured_headroom(warm)
            if headroom<minimum_headroom:
                return dict(status='blocked_below_headroom',path=path,warmup_updates=index+1,measured_updates=0,
                            peak_headroom_lower_bound_fraction=headroom,memory=warm)
    torch.cuda.synchronize(device)
    start=time.perf_counter()
    for _ in range(repeats): update()
    torch.cuda.synchronize(device);seconds=time.perf_counter()-start
    mem=memory(device)
    headroom=measured_headroom(mem)
    if path=='A': resident=resident_batches(rows,device,microbatch,accumulation)
    validate_outside(model,resident,use_mass)
    return dict(status='blocked_below_headroom' if minimum_headroom is not None and headroom<minimum_headroom else 'complete',
                path=path,warmup_updates=warmup,measured_updates=repeats,seconds=seconds,
                seconds_per_update=seconds/repeats,images_per_second=microbatch*accumulation*repeats/seconds,
                microbatch=microbatch,accumulation=accumulation,effective_batch=microbatch*accumulation,
                checkpoint_blocks=model.checkpoint_blocks,memory=mem,peak_headroom_lower_bound_fraction=headroom,
                peak_includes_warmup=True,
                A_loader='caller-supplied ordered loader' if path=='A' and loader is not None else 'predecoded RAM rows' if path=='A' else None,
                scope='A original trainer; B GPU-resident microbatches and outside-window guards')


def capacity(model,optimizer,ema,rows,device,use_mass,*,microbatch,accumulation,warmup=1,repeats=2):
    """Explicit trial; records actual effective batch and warm-up-inclusive peak.

    Caller owns fresh clones, cleanup and ordered branch pruning. Never adapts batch.
    """
    if len(rows)!=microbatch*accumulation or warmup<1 or repeats<1:
        raise ValueError('Capacity input must equal the declared effective batch')
    resident=resident_batches(rows,device,microbatch,accumulation)
    validate_outside(model,resident,use_mass)
    torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
    samples=[];free_samples=[];blocked=False
    for index in range(warmup+repeats):
        torch.cuda.synchronize(device);started=time.perf_counter()
        resident_update(model,optimizer,ema,resident,use_mass)
        torch.cuda.synchronize(device)
        samples.append(time.perf_counter()-started)
        free_samples.append(torch.cuda.mem_get_info(device)[0])
        if free_samples[-1]/torch.cuda.mem_get_info(device)[1]<.15:
            blocked=True
            break
    mem=memory(device)
    validate_outside(model,resident,use_mass)
    # Device free is the actual remaining memory at the measured peak; caller
    # must preserve the external-process snapshot and avoid concurrent models.
    headroom=min(free_samples)/mem['device_total']
    timed=samples[warmup:]
    return dict(status='blocked_below_headroom' if blocked else 'complete',
                microbatch=microbatch,accumulation=accumulation,effective_batch=microbatch*accumulation,
                checkpoint_blocks=model.checkpoint_blocks,warmup_updates=min(warmup,len(samples)),measured_updates=len(timed),
                samples_seconds=samples,mean_timed_seconds=sum(timed)/len(timed) if timed else None,
                peak_headroom_fraction=headroom,memory=mem,capacity_probe_steps=len(samples),
                capacity_probe_ema_updates=len(samples),
                warning='A non-16 effective batch is a distinct capacity condition, not the B4x4 fairness comparison')
