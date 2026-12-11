"""Fixed-shape conditional ownership ledger and FP32 region read/write."""
import torch
from torch import nn
from torch.nn import functional as F
from .dynamic import OFFSETS, _neighbour

K=4
AMIN=1e-12


def _valid(valid):
    return (valid[:,None] if valid.ndim==3 else valid).bool()


def cold_start(valid):
    valid=_valid(valid); b,_,h,w=valid.shape
    self_id=torch.arange(1,h*w+1,device=valid.device,dtype=torch.long).view(1,1,h,w).expand(b,-1,-1,-1)
    ids=torch.cat((self_id,torch.zeros((b,3,h,w),device=valid.device,dtype=torch.long)),1).masked_fill(~valid,0)
    q=torch.cat((valid.float(),torch.zeros((b,3,h,w),device=valid.device)),1)
    return valid.float()*.5,ids,q,torch.zeros_like(valid,dtype=torch.float32)


def concentration_of(q, unknown):
    resolved=(1-unknown.float()).clamp_min(0)
    safe=torch.where(resolved>0,resolved,torch.ones_like(resolved))
    concentration=((4*(q.float()/safe).square().sum(1,keepdim=True)-1)/3).clamp(0,1)
    return resolved,torch.where(resolved>0,concentration,torch.zeros_like(concentration))


def identity_gate(p, ids, q, unknown, valid, eta, first_round=False, *, implementation='vectorized'):
    """Return cosine, rho, kappa; scalar path is the original audit reference.

    The vectorized path materializes only one Bx4x4xHxW edge at a time.
    """
    if implementation not in ('vectorized','scalar'):
        raise ValueError('implementation must be vectorized or scalar')
    valid=_valid(valid); q=q.float(); p=p.float(); unknown=unknown.float()
    resolved,concentration=concentration_of(q,unknown)
    norm=torch.linalg.vector_norm(q,dim=1,keepdim=True)
    cs=[]; rs=[]
    height,width=p.shape[-2:]
    padded=[F.pad(x,(1,1,1,1)) for x in (ids,q,norm,p,resolved,concentration,valid)]
    for dy,dx in OFFSETS:
        ni,nq,nnorm,np,nresolved,nconcentration,nvalid=(x[...,1+dy:1+dy+height,1+dx:1+dx+width] for x in padded)
        if implementation=='scalar':
            numerator=torch.zeros_like(p)
            for a in range(K):
                for z in range(K):
                    numerator=numerator+((ids[:,a:a+1]==ni[:,z:z+1]) & (ids[:,a:a+1]>0)).float()*q[:,a:a+1]*nq[:,z:z+1]
        else:
            match=(ids[:,:,None]==ni[:,None,:]) & (ids[:,:,None]>0)
            numerator=(match.to(q.dtype)*q[:,:,None]*nq[:,None,:]).sum(dim=(1,2),keepdim=False)[:,None]
        denominator=norm*nnorm
        safe_den=torch.where(denominator>0,denominator,torch.ones_like(denominator))
        c=torch.where(denominator>0,numerator/safe_den,torch.zeros_like(numerator))
        rho=eta*p*np*resolved*nresolved*concentration*nconcentration
        legal=valid & nvalid
        cs.append(c.masked_fill(~legal,0));rs.append((torch.zeros_like(rho) if first_round else rho).masked_fill(~legal,0))
    return torch.cat(cs,1),torch.cat(rs,1),concentration


def ownership(flow,p,ids,q,unknown,valid,foreground_delta,birth_logits):
    """Merge 9x4 transported IDs at each destination; use fixed tensor shapes."""
    valid=_valid(valid); b,_,h,w=valid.shape; n=h*w
    if flow.shape!=(b,9,h,w) or ids.shape!=(b,K,h,w) or q.shape!=ids.shape:
        raise ValueError('Invalid flow or ownership shape')
    with torch.autocast(p.device.type,enabled=False):
        incoming=[]; candidates=[]; candidate_ids=[]; unknown_parts=[]
        for i,(dy,dx) in enumerate(OFFSETS):
            f=_neighbour(flow[:,i:i+1].float(),-dy,-dx)
            prevp=_neighbour(p.float(),-dy,-dx)
            fg=f*prevp
            incoming.append(f); candidates.append(fg*_neighbour(q.float(),-dy,-dx))
            candidate_ids.append(_neighbour(ids,-dy,-dx)); unknown_parts.append(fg*_neighbour(unknown.float(),-dy,-dx))
        raw=sum(incoming); foreground=sum(x.sum(1,keepdim=True) for x in candidates)+sum(unknown_parts)
        # Use F=sum(f*p), including any tiny ownership arithmetic error, directly.
        fg_in=sum(_neighbour(flow[:,i:i+1].float()*p.float(),-dy,-dx) for i,(dy,dx) in enumerate(OFFSETS))
        safe_raw=torch.where(raw>0,raw,torch.ones_like(raw))
        prior=torch.where(raw>0,fg_in/safe_raw,p.float())
        pnew=torch.sigmoid(torch.logit(prior.clamp(1e-4,1-1e-4))+foreground_delta.float()).masked_fill(~valid,0)
        ci=torch.cat(candidate_ids,1); cm=torch.cat(candidates,1)
        sentinel=n+1
        sortable=torch.where((ci>0)&(cm>0),ci,torch.full_like(ci,sentinel))
        sorted_id,order=torch.sort(sortable,dim=1,stable=True)
        sorted_mass=cm.gather(1,order).masked_fill(sorted_id==sentinel,0)
        starts=torch.cat((torch.ones_like(sorted_id[:,:1],dtype=torch.bool),sorted_id[:,1:]!=sorted_id[:,:-1]),1)
        segment=starts.long().cumsum(1)-1
        merged=torch.zeros_like(sorted_mass).scatter_add(1,segment,sorted_mass)
        segment_ids=torch.full_like(sorted_id,sentinel).scatter_reduce(1,segment,sorted_id,reduce='amin',include_self=True)
        self_id=torch.arange(1,n+1,device=ids.device,dtype=ids.dtype).view(1,1,h,w).expand(b,-1,-1,-1)
        is_self=segment_ids==self_id
        own=(merged*is_self).sum(1,keepdim=True)
        others=merged.masked_fill(is_self | (segment_ids==sentinel),0)
        # Segments are ID-sorted; stable descending sort breaks equal mass by lower ID.
        rank=torch.argsort(others,dim=1,descending=True,stable=True)[:,:3]
        topmass=others.gather(1,rank)
        topid=segment_ids.gather(1,rank).masked_fill(topmass<=0,0)
        dropped=(others.sum(1,keepdim=True)-topmass.sum(1,keepdim=True)).clamp_min(0)
        unknown_in=sum(unknown_parts)
        birth=fg_in*F.softplus(birth_logits.float())
        denom=fg_in+birth
        safe_denom=torch.where(fg_in>0,denom,torch.ones_like(denom))
        next_ids=torch.cat((self_id,topid),1).masked_fill(~valid,0)
        next_q=torch.cat((own+birth,topmass),1)/safe_denom
        next_u=(unknown_in+dropped)/safe_denom
        positive=(fg_in>0)&valid
        next_ids=torch.where(positive, next_ids,ids).masked_fill(~valid,0)
        next_q=torch.where(positive,next_q,q.float()).masked_fill(~valid,0)
        next_u=torch.where(positive,next_u,unknown.float()).masked_fill(~valid,0)
        detail=dict(incoming_mass=raw,foreground_in=fg_in,foreground_prior=prior,birth=birth,
                    unknown_in=unknown_in,dropped=dropped,denominator=denom,merged_ids=segment_ids,
                    merged_mass=merged,ownership_sum=foreground)
        return pnew,next_ids,next_q,next_u,detail


class RegionRead(nn.Module):
    """H and G share exactly the same post-ownership p*q weights."""
    def __init__(self,channels,region_dim=32):
        super().__init__()
        self.project=nn.Conv2d(2*channels,region_dim,1)
        self.merged_k4=False

    def forward(self,h_old,e,p,ids,q,valid,*,merged_k4=None):
        valid=_valid(valid); b,_,height,width=h_old.shape; n=height*width
        z=self.project(torch.cat((h_old,e),1)).float().masked_fill(~valid,0)
        merged_k4=self.merged_k4 if merged_k4 is None else merged_k4
        with torch.autocast(h_old.device.type,enabled=False):
            zflat=z.flatten(2).transpose(1,2); weights=(p.float()*q.float()).masked_fill(ids<=0,0).masked_fill(~valid,0)
            if merged_k4:
                if ids.shape[1]!=K or weights.shape[1]!=K:
                    raise ValueError("Merged readout requires exactly four fixed slots")
                idx=(ids.flatten(2).transpose(1,2).long()-1).clamp(0,n-1)
                key=(idx+torch.arange(b,device=idx.device)[:,None,None]*n).reshape(-1)
                weight=weights.flatten(2).transpose(1,2)[...,None]
                payload=torch.cat((weight,weight*zflat[:,:,None,:]),dim=-1)
                channels=z.shape[1]+1
                packed=z.new_zeros((b*n,channels)).scatter_add(0,key[:,None].expand(-1,channels),
                                                               payload.reshape(-1,channels))
                packed=packed.view(b,n,channels)
                area,value=packed[...,0],packed[...,1:]
            else:
                area=z.new_zeros((b,n)); value=z.new_zeros((b,n,z.shape[1]))
                for k in range(K):
                    idx=(ids[:,k].flatten(1)-1).clamp(0,n-1)
                    wk=weights[:,k].flatten(1)
                    area=area.scatter_add(1,idx,wk)
                    value=value.scatter_add(1,idx[:,:,None].expand(-1,-1,z.shape[1]),wk[:,:,None]*zflat)
            active=area>AMIN
            safe=torch.where(active,area,torch.ones_like(area))
            region=torch.where(active[:,:,None],value/safe[:,:,None],zflat)
            if merged_k4:
                read=region.reshape(b*n,-1).index_select(0,key).reshape(b,n,K,z.shape[1])
                out=(read*weight).sum(dim=2)
            else:
                out=torch.zeros_like(zflat)
                for k in range(K):
                    idx=(ids[:,k].flatten(1)-1).clamp(0,n-1)
                    read=region.gather(1,idx[:,:,None].expand(-1,-1,z.shape[1]))
                    out=out+weights[:,k].flatten(1)[:,:,None]*read
            result=out.transpose(1,2).reshape(b,z.shape[1],height,width).masked_fill(~valid,0)
        return result,dict(z=z,weights=weights,area=area,value=value,region=region,active=active)
