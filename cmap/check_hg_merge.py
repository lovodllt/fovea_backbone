"""Independent FP64 fixture and isolated RegionRead forward/backward cost."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .joint_state import AMIN, K, RegionRead


def fixture():
    generator=torch.Generator().manual_seed(215)
    h=torch.randn(2,3,2,4,generator=generator)
    e=torch.randn(2,3,2,4,generator=generator)
    h[0,:,0,1]=-h[0,:,0,0]
    e[0,:,0,1]=-e[0,:,0,0]
    cutoff=torch.tensor(AMIN)
    p=torch.tensor([.6,.6,1e-20,1e-35,1e-40,float(cutoff),
                    float(torch.nextafter(cutoff,torch.tensor(float("inf")))),
                    float(torch.nextafter(cutoff,torch.tensor(0.)))])
    p=p.repeat(2,1).reshape(2,1,2,4)
    ids=torch.zeros(2,K,2,4,dtype=torch.long)
    ids[:,0]=torch.tensor([[1,1,2,3],[4,5,6,7]])
    ids[:,1,0,0]=1
    # Second image deliberately shares local IDs but different feature values.
    e[1]*=-3
    q=torch.zeros_like(ids,dtype=torch.float32)
    q[:,0]=1
    q[:,0,0,0]=.5; q[:,1,0,0]=.5
    q[:,2,0,0]=.9  # Ghost ID 0 stays zero even with nonzero q.
    valid=torch.ones(2,1,2,4,dtype=torch.bool)
    valid[1,:,-1,-1]=False
    return h,e,p,ids,q,valid


def independent_fp64(h,e,p,ids,q,valid,weight,bias):
    """Dense small one-hot ownership, not packed scatter/gather."""
    b,_,y,x=h.shape
    n=y*x
    projected=F.conv2d(torch.cat((h,e),1),weight,bias).masked_fill(~valid,0)
    z=projected.flatten(2).transpose(1,2)
    chosen=ids.flatten(2).transpose(1,2)
    onehot=chosen[...,None] == torch.arange(1,n+1)
    weights=(p*q).masked_fill(ids<=0,0).masked_fill(~valid,0)
    edge=weights.flatten(2).transpose(1,2)
    aggregated=(edge[...,None]*onehot).sum(2)
    area=aggregated.sum(1)
    value=aggregated.transpose(1,2)@z
    # Compare the same representable FP32 threshold while using FP64 arithmetic.
    active=area>float(torch.tensor(AMIN,dtype=torch.float32))
    safe=torch.where(active,area,1.)
    region=torch.where(active[...,None],value/safe[...,None],z)
    output=(aggregated@region).transpose(1,2).reshape_as(projected).masked_fill(~valid,0)
    return output,dict(z=projected,weights=weights,area=area,value=value,region=region,active=active)


def objective(out,record):
    signs=(torch.arange(out.numel(),device=out.device).reshape_as(out)%11-5)/11.
    return (signs*out).sum()+.125*record["area"].sum()-.25*record["value"].sum()


def cpu_audit():
    torch.manual_seed(215)
    model=RegionRead(3)
    # Zero bias makes the paired first-image source features exactly opposite.
    with torch.no_grad():
        model.project.bias.zero_()
    h,e,p,ids,q,valid=fixture()
    base=[h,e,p,q,model.project.weight.detach(),model.project.bias.detach()]
    reference=[x.double().requires_grad_() for x in base]
    out_ref,stats_ref=independent_fp64(reference[0],reference[1],reference[2],ids,reference[3],valid,
                                       reference[4],reference[5])
    grad_ref=torch.autograd.grad(objective(out_ref,stats_ref),reference)
    receipt={}
    for merged in (False,True):
        args=[x.clone().requires_grad_() for x in (h,e,p,q)]
        out,stats=model(args[0],args[1],args[2],ids,args[3],valid,merged_k4=merged)
        grads=torch.autograd.grad(objective(out,stats),[*args,*model.project.parameters()])
        fields={}
        for name,got,want in (("G",out,out_ref),*((key,stats[key],stats_ref[key]) for key in stats)):
            if got.dtype==torch.bool:
                if not torch.equal(got,want):
                    raise ValueError(f"Exact support-mask mismatch for {name}")
                fields[name]=0.
            else:
                torch.testing.assert_close(got.double(),want,rtol=1e-5,atol=2e-6)
                fields[name]=float((got.detach().double()-want.detach()).abs().max())
        gradient={}
        for name,got,want in zip(("h_old","e","p","q","projection_weight","projection_bias"),grads,grad_ref,strict=True):
            if not got.isfinite().all() or not got.abs().any():
                raise ValueError(f"Missing or nonfinite continuous gradient: {name}")
            torch.testing.assert_close(got.double(),want,rtol=1e-5,atol=2e-6)
            gradient[name]=float((got.double()-want).abs().max())
        assert (grads[3][ids==0]==0).all()
        assert (stats["value"][0,0]==0).all()  # Signed cancellation at one root.
        assert stats["active"][0].tolist()==[True,False,False,False,False,True,False,False]
        receipt["merged_k4" if merged else "reference"]=dict(fields_max_abs_vs_fp64=fields,
                     gradients_max_abs_vs_fp64=gradient,
                     threshold_branch=stats["active"].tolist(),
                     supports=stats["area"].tolist(),finite_gradients=True)
    return dict(status="PASS",analytic_reference="Dense FP64 one-hot ownership",
                activation_boundary="strict > representable FP32(1e-12), else root feature fallback",
                coverage=["duplicate roots", "ID=0 ghost weights", "isolated batch namespaces", "padding",
                          "signed cancellation","0","1e-20","1e-35","1e-40","threshold below/equal/above"],
                precision="CPU operator sanity only",arms=receipt)


def microbenchmark(device="cuda:0", *, batch=4, channels=96, height=160, width=160, warmup=4, repeats=12,
                   variants=(False,True)):
    """Full H/G projection+ledger only, matched inputs and gradients; no runtime flags changed."""
    dev=torch.device(device)
    if dev.type!="cuda" or warmup<1 or repeats<1:
        raise ValueError("Expected CUDA and positive sample counts")
    generator=torch.Generator().manual_seed(215)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(215)
        module=RegionRead(channels).to(dev)
    shape=(batch,channels,height,width)
    h=torch.randn(shape,generator=generator).to(device=dev,dtype=torch.bfloat16).requires_grad_()
    e=torch.randn(shape,generator=generator).to(device=dev,dtype=torch.bfloat16).requires_grad_()
    p=torch.rand((batch,1,height,width),generator=generator).to(dev).requires_grad_()
    q=torch.rand((batch,K,height,width),generator=generator)
    q=(q/q.sum(1,keepdim=True)).to(dev).requires_grad_()
    ids=torch.randint(0,height*width+1,(batch,K,height,width),generator=generator).to(dev)
    valid=torch.ones_like(p,dtype=torch.bool)
    grad=torch.full((batch,32,height,width),.25,device=dev)
    receipt={}
    for merged in variants:
        samples=[]
        label="merged_k4" if merged else "reference"
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        stream=torch.cuda.current_stream(dev)
        for i in range(warmup+repeats):
            if i==warmup:
                resident=dict(allocated=torch.cuda.memory_allocated(dev),reserved=torch.cuda.memory_reserved(dev))
                torch.cuda.reset_peak_memory_stats(dev)
            start,middle,end=(torch.cuda.Event(enable_timing=True) for _ in range(3))
            start.record(stream)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                output,_=module(h,e,p,ids,q,valid,merged_k4=merged)
            middle.record(stream)
            derivatives=torch.autograd.grad(output,(h,e,p,q,*module.parameters()),grad_outputs=grad)
            end.record(stream)
            end.synchronize()
            if i>=warmup:
                samples.append(dict(forward_ms=start.elapsed_time(middle),backward_ms=middle.elapsed_time(end),
                                    forward_backward_ms=start.elapsed_time(end)))
            if i==warmup+repeats-1 and not all(x.isfinite().all() for x in derivatives):
                raise FloatingPointError("Nonfinite H/G benchmark gradients")
            del output,derivatives,_
        measurements={key:{str(q):float(np.percentile([x[key] for x in samples],q)) for q in (50,95)}
                      for key in samples[0]}
        receipt[label]=dict(samples=samples,percentiles_ms=measurements,resident_bytes=resident,
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(dev),
                            peak_reserved_bytes=torch.cuda.max_memory_reserved(dev),
                            forward_scatter_add_calls_by_construction=1 if merged else 8,
                            forward_root_read_calls_by_construction=1 if merged else 4)
    return dict(scope="Isolated H/G including feature projection and input/parameter autograd; CUDA events. "
                      "Not full-update performance. No forward/backward stage overlap is assumed.",
                dimensions=dict(batch=batch,height=height,width=width,channels=channels,slots=K),
                dtype="BF16 projection, FP32 transport and support",deterministic=torch.are_deterministic_algorithms_enabled(),
                device=torch.cuda.get_device_name(dev),torch=str(torch.__version__),warmup=warmup,repeats=repeats,
                arms=receipt)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    output=json.dumps(cpu_audit(),indent=2,allow_nan=False)+"\n"
    if args.out:
        args.out.write_text(output)
    else:
        print(output,end="")


if __name__=="__main__":
    main()
