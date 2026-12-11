"""Same-level synchronous dynamic CMAP transport and boundary messaging."""
import math
import torch
from torch import nn
from torch.nn import functional as F


# Each slot is an outgoing edge from the source to its (dy, dx) neighbour.
OFFSETS = ((0,0),(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1))


def _neighbour(x, dy, dx):
    """At each source, read its displaced neighbour; outside is zero."""
    h,w=x.shape[-2:]
    return F.pad(x,(1,1,1,1))[...,1+dy:1+dy+h,1+dx:1+dx+w]


class DynamicLayer(nn.Module):
    """One pyramid level. Each call maintains an independent FP32 mass ledger."""
    def __init__(self, channels, epsilon=1e-8):
        super().__init__()
        if channels < 1 or epsilon <= 0:
            raise ValueError('channels and epsilon must be positive')
        self.epsilon=float(epsilon)
        self.center_head=nn.Conv2d(channels,2,1)
        self.retention_head=nn.Conv2d(channels,1,1)
        nn.init.zeros_(self.retention_head.weight)
        nn.init.constant_(self.retention_head.bias,math.log(4.))
        self.message=nn.Conv2d(channels,channels,1,bias=False)
        self.update=nn.Sequential(nn.Conv2d(6*channels+1,2*channels,1),nn.GELU(),
                                  nn.Conv2d(2*channels,channels,1))

    def step(self, evidence, semantic, valid, stride, features, mass, *, use_mass):
        if valid.ndim==3:
            valid=valid[:,None]
        if (evidence.ndim!=4 or semantic.shape!=evidence.shape or features.shape!=evidence.shape
                or valid.shape!=(evidence.shape[0],1,*evidence.shape[-2:])
                or mass.shape!=valid.shape or stride<=0):
            raise ValueError('Expected B,C,H,W evidence/semantic/features, B,1,H,W valid/mass, positive stride')
        valid=valid.bool()
        e=evidence.masked_fill(~valid,0)
        h=features.masked_fill(~valid,0)
        semantic=semantic.masked_fill(~valid,0)
        offsets=self.center_head(h)
        retention_logits=self.retention_head(h)
        messages=self.message(h)
        b,_,height,width=e.shape
        with torch.autocast(e.device.type,enabled=False):
            y,x=torch.meshgrid(torch.arange(height,device=e.device,dtype=torch.float32),
                               torch.arange(width,device=e.device,dtype=torch.float32),indexing='ij')
            xy=torch.stack(((x+.5)*stride,(y+.5)*stride),dim=0)[None].expand(b,-1,-1,-1)
            centers=(xy+stride*offsets.float()).masked_fill(~valid,0)
            retention=torch.sigmoid(retention_logits.float()).masked_fill(~valid,0)
            mass_source=(mass.float() if use_mass else torch.ones_like(mass,dtype=torch.float32)).masked_fill(~valid,0)
            legal=torch.cat([valid & _neighbour(valid,dy,dx) for dy,dx in OFFSETS],dim=1)
            center_neighbours=[_neighbour(centers,dy,dx) for dy,dx in OFFSETS]
            dist=torch.cat([torch.linalg.vector_norm(centers-n,dim=1,keepdim=True) for n in center_neighbours],dim=1)
            source_dist=torch.linalg.vector_norm(xy-centers,dim=1,keepdim=True)
            progress=torch.cat([(source_dist-torch.linalg.vector_norm(xy+xy.new_tensor([dx*stride,dy*stride])[None,:,None,None]-centers,dim=1,keepdim=True))/stride for dy,dx in OFFSETS],dim=1)
            # Explicit self zero avoids roundoff and fixes the contract exactly.
            progress=torch.cat((torch.zeros_like(progress[:,:1]),progress[:,1:]),dim=1).masked_fill(~legal,0)
            affinity=torch.exp(-.5*(dist/stride).square()).masked_fill(~legal,0)
            logits=(-.5*(dist/stride).square()+progress).masked_fill(~legal,-torch.inf)
            # Invalid sources have no edges; supply a harmless self softmax then mask it out.
            safe_logits=torch.where(valid,logits,torch.cat((torch.zeros_like(logits[:,:1]),torch.full_like(logits[:,1:],-torch.inf)),dim=1))
            weights=torch.softmax(safe_logits,dim=1).masked_fill(~legal,0)
            flow=weights*retention*mass_source
            incoming=sum(_neighbour(flow[:,i:i+1],-dy,-dx) for i,(dy,dx) in enumerate(OFFSETS))
            numerator=sum(_neighbour(flow[:,i:i+1]*messages.float(),-dy,-dx) for i,(dy,dx) in enumerate(OFFSETS))
            denominator=incoming+self.epsilon
            inside=(numerator/denominator).masked_fill(~valid,0)
            feedback=(incoming if use_mass else torch.ones_like(incoming)).masked_fill(~valid,0)
            summary=torch.log1p(feedback)
            # At a destination, read the old neighbour and evidence difference using 1-g.
            boundary_num=torch.zeros((b,2*h.shape[1],height,width),device=e.device,dtype=torch.float32)
            degree=torch.zeros_like(incoming)
            for i,(dy,dx) in enumerate(OFFSETS):
                if i==0:
                    continue
                neighbour_valid=valid & _neighbour(valid,dy,dx)
                gate=torch.exp(-.5*(torch.linalg.vector_norm(centers-_neighbour(centers,dy,dx),dim=1,keepdim=True)/stride).square())
                delta=torch.cat((_neighbour(h.float(),dy,dx)-h.float(),_neighbour(e.float(),dy,dx)-e.float()),dim=1)
                boundary_num=boundary_num+(1-gate)*delta*neighbour_valid
                degree=degree+neighbour_valid
            boundary=(boundary_num/degree.clamp_min(1)).masked_fill(~valid,0)
        update_input=torch.cat((e,h,inside.to(e.dtype),semantic,boundary.to(e.dtype),summary.to(e.dtype)),dim=1)
        new=(e+self.update(update_input.to(self.update[0].weight.dtype)).to(e.dtype)).masked_fill(~valid,0)
        details=dict(centers=centers,retention=retention,affinity=affinity,progress=progress,logits=logits,
                     weights=weights,flow=flow,source_mass=mass_source,incoming_mass=incoming,
                     denominator=denominator,incoming_features=inside,feedback_mass=feedback,
                     feedback_summary=summary,boundary=boundary,legal=legal)
        return new,feedback,details

    def forward(self, evidence, semantic, valid, stride, *, use_mass, rounds=2, return_details=False):
        if rounds<1:
            raise ValueError('rounds must be positive')
        if valid.ndim==3:
            valid=valid[:,None]
        features=evidence.masked_fill(~valid.bool(),0)
        mass=valid.float()
        history=[]
        for _ in range(rounds):
            features,mass,detail=self.step(evidence,semantic,valid,stride,features,mass,use_mass=use_mass)
            if return_details:
                history.append(detail)
        return features,mass,history
