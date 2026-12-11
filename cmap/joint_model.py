"""Single frozen CMAP hierarchy with a region write/read in every round."""

import math
from contextlib import nullcontext
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .dynamic import OFFSETS, _neighbour
from .joint_state import RegionRead, cold_start, concentration_of, identity_gate, ownership
from .static_detector import StaticHead, flat


STRIDES = (4, 8, 16, 32)
WIDTHS = (96, 160, 256, 384)
ROUNDS = (6, 6, 6, 4)
EPSILON = 1e-8


class Snapshot(NamedTuple):
    h: torch.Tensor
    m: torch.Tensor
    p: torch.Tensor
    ids: torch.Tensor
    q: torch.Tensor
    unknown: torch.Tensor


class FeatureProjection(nn.Sequential):
    def forward(self, x):
        result=super().forward(x)
        if torch.is_autocast_enabled(x.device.type):
            result=result.to(torch.get_autocast_dtype(x.device.type))
        return result


def project(in_width, out_width, *, spatial=1, stride=1):
    return FeatureProjection(nn.Conv2d(in_width,out_width,spatial,stride=stride,padding=spatial//2),
                             nn.GroupNorm(8,out_width),nn.SiLU())


def split_scope(active, name):
    return torch.profiler.record_function(name) if active else nullcontext()


def xy_grid(x, stride):
    h,w=x.shape[-2:]
    y,g=torch.meshgrid(torch.arange(h,device=x.device,dtype=torch.float32),
                       torch.arange(w,device=x.device,dtype=torch.float32),indexing="ij")
    return (torch.stack((g,y),dim=0)[None]+.5)*stride


def masked_log(x):
    positive=x>0
    return torch.where(positive,x,torch.ones_like(x)).log().masked_fill(~positive,-torch.inf)


def neighbour_views(x, *, inbound=False):
    height,width=x.shape[-2:]
    padded=F.pad(x,(1,1,1,1))
    offset=-1 if inbound else 1
    return [padded[...,1+offset*dy:1+offset*dy+height,1+offset*dx:1+offset*dx+width] for dy,dx in OFFSETS]


def boundary_messages(h, evidence, fused, legal, *, implementation="vectorized"):
    h,e=h.float(),evidence.float()
    coefficients=(1-fused[:,1:])*legal[:,1:]
    degree=legal[:,1:].sum(1,keepdim=True).clamp_min(1)
    if implementation=="scalar":
        return sum(coefficients[:,i:i+1]*torch.cat((_neighbour(h,dy,dx)-h,_neighbour(e,dy,dx)-e),dim=1)
                   for i,(dy,dx) in enumerate(OFFSETS[1:]))/degree
    parts=[sum(coefficients[:,i:i+1]*(neighbour-values)
               for i,neighbour in enumerate(neighbour_views(values)[1:])) for values in (h,e)]
    return torch.cat(parts,dim=1)/degree


def inflow(flow, messages, implementation):
    messages=messages.float()
    if implementation=="scalar":
        return (sum(_neighbour(flow[:,i:i+1],-dy,-dx) for i,(dy,dx) in enumerate(OFFSETS)),
                sum(_neighbour(messages*flow[:,i:i+1],-dy,-dx) for i,(dy,dx) in enumerate(OFFSETS)))
    inbound=[f[:,i:i+1] for i,f in enumerate(neighbour_views(flow,inbound=True))]
    return sum(inbound),sum(f*z for f,z in zip(inbound,neighbour_views(messages,inbound=True),strict=True))


class JointBlock(nn.Module):
    def __init__(self, width, implementation="vectorized"):
        super().__init__()
        self.center_head=nn.Conv2d(width,2,1)
        self.retention_head=nn.Conv2d(width,1,1)
        self.foreground=nn.Conv2d(2*width,1,1)
        self.birth=nn.Conv2d(4*width,1,1)
        self.message=nn.Conv2d(width,width,1,bias=False)
        self.region_read=RegionRead(width)
        self.kappa_eta=nn.Parameter(torch.zeros(()))
        self.implementation=implementation
        self.update=nn.Sequential(project(6*width+36,2*width),nn.Conv2d(2*width,width,1))
        nn.init.zeros_(self.retention_head.weight)
        nn.init.constant_(self.retention_head.bias,math.log(4.))
        nn.init.zeros_(self.foreground.weight)
        nn.init.zeros_(self.foreground.bias)
        nn.init.constant_(self.birth.bias,-5.)

    def forward(self, old, evidence, semantic, valid, grid, stride, *, use_mass, first_round, profile=False, audit=None):
        h,m,p,ids,q,unknown=old
        offset=self.center_head(h)
        retention_logit=self.retention_head(h)
        messages=self.message(h)
        with torch.autocast(h.device.type,enabled=False):
            centers=(grid+stride*offset.float()).masked_fill(~valid,0)
            retention=retention_logit.float().sigmoid().masked_fill(~valid,0)
            legal=torch.cat([valid & v for v in neighbour_views(valid)],dim=1)
            distance=torch.cat([torch.linalg.vector_norm(centers-c,dim=1,keepdim=True)
                                for c in neighbour_views(centers)],dim=1)
            center_logit=-.5*(distance/stride).square()
            affinity=center_logit.exp().masked_fill(~legal,0)
            source_distance=torch.linalg.vector_norm(grid-centers,dim=1,keepdim=True)
            progress=torch.cat([((source_distance-torch.linalg.vector_norm(
                grid+grid.new_tensor((dx*stride,dy*stride))[None,:,None,None]-centers,dim=1,keepdim=True))/stride)
                for dy,dx in OFFSETS],dim=1).masked_fill(~legal,0)
            cosine,rho,kappa=identity_gate(p,ids,q,unknown,valid,self.kappa_eta.float().sigmoid(),
                                          first_round=first_round,implementation=self.implementation)
            other_p=torch.cat(neighbour_views(p),dim=1)
            # Stable log of the two-way mixture, then log of foreground compatibility.
            spatial=masked_log(1-rho)+center_logit
            identity=masked_log(rho)+masked_log(cosine.clamp(0,1))
            both_zero=~(spatial.isfinite()|identity.isfinite())
            mix=torch.logaddexp(spatial.masked_fill(both_zero,0),identity.masked_fill(both_zero,0)).masked_fill(both_zero,-torch.inf)
            fused_log=mix+masked_log((1-(p-other_p).abs()).clamp_min(0))
            fused=torch.cat((torch.ones_like(fused_log[:,:1]),fused_log[:,1:].exp()),dim=1).masked_fill(~legal,0)
            neighbours=(fused_log+progress)[:,1:]
            logits=torch.cat((torch.zeros_like(progress[:,:1]),neighbours),dim=1)
            edge_mask=torch.cat((torch.ones_like(valid),legal[:,1:]),dim=1)
            transition=logits.masked_fill(~edge_mask,-torch.inf).softmax(1).masked_fill(~legal,0)
            source_mass=(m.float() if use_mass else torch.ones_like(m,dtype=torch.float32)).masked_fill(~valid,0)
            flow=transition*retention*source_mass
            raw_mass,numerator=inflow(flow,messages,self.implementation)
            aggregate=(numerator/(raw_mass+EPSILON)).masked_fill(~valid,0)
            boundary=boundary_messages(h,evidence,fused,legal,implementation=self.implementation)
            new_m=(raw_mass if use_mass else torch.ones_like(raw_mass)).masked_fill(~valid,0)
            summary=new_m.log1p()
        ev=torch.cat((h,evidence),dim=1)
        fg=self.foreground(ev)
        birth=self.birth(torch.cat((ev,boundary.to(h.dtype)),dim=1))
        with split_scope(profile,"cmap.ownership"):
            new_p,new_id,new_q,new_u,ledger=ownership(flow,p,ids,q,unknown,valid,fg,birth)
        with split_scope(profile,"cmap.HG"):
            region,region_ledger=self.region_read(h,evidence,new_p,new_id,new_q,valid)
        new_resolved,new_kappa=concentration_of(new_q,new_u)
        new_resolved=new_resolved.masked_fill(~valid,0)
        new_kappa=new_kappa.masked_fill(~valid,0)
        combined=torch.cat((h,evidence,aggregate.to(h.dtype),boundary.to(h.dtype),semantic.to(h.dtype),
                            region.to(h.dtype),summary.to(h.dtype),new_p.to(h.dtype),
                            new_resolved.to(h.dtype),new_kappa.to(h.dtype)),dim=1)
        next_h=(evidence+self.update(combined).to(evidence.dtype)).masked_fill(~valid,0)
        if audit is not None:
            audit(stride,evidence=evidence,h=h,semantic=semantic,aggregate=aggregate,boundary=boundary,
                  G=region,log1p_mass=summary,p=new_p,resolved=new_resolved,kappa=new_kappa,
                  combined=combined,next_h=next_h)
        return Snapshot(next_h,new_m,new_p,new_id,new_q,new_u), dict(
            **ledger,H=region_ledger["region"],G=region,region=region_ledger,
            weights=region_ledger["weights"],raw_mass=raw_mass,transition=transition,legal=legal,
            centers=centers,retention=retention,kappa=kappa,rho=rho,affinity=affinity,
            fused_gate=fused,boundary=boundary,new_kappa=new_kappa,new_resolved=new_resolved,
            source_mass=source_mass,flow=flow,mass_denominator=raw_mass+EPSILON,feedback_summary=summary,
            foreground_delta=fg,birth_logit=birth,first_round=first_round)


class JointHead(StaticHead):
    def __init__(self,num_classes=10):
        nn.Module.__init__(self)
        self.strides=STRIDES
        self.num_classes=num_classes
        self.ranges=((0,32),(32,64),(64,128),(128,float("inf")))
        self.loss_weights=dict(focal_cls=1.,giou=2.,iou_quality_bce=1.,center_aux_stride_normalized_smooth_l1=.25)
        self.projections=nn.ModuleList(project(width,128) for width in WIDTHS)
        self.class_tower=nn.Sequential(project(128,128),project(128,128))
        self.geometry_tower=nn.Sequential(project(128,128),project(128,128))
        self.classifier=nn.Conv2d(128,num_classes,1)
        self.size=nn.Conv2d(128,2,1)
        self.quality=nn.Conv2d(128,1,1)
        nn.init.constant_(self.classifier.bias,-math.log(99.))

    def forward(self, states, centers, grids):
        out=[]
        for i,(h,center,grid,stride) in enumerate(zip(states,centers,grids,self.strides,strict=True)):
            feature=self.projections[i](h)
            geometric=self.geometry_tower(feature)
            half=F.softplus(self.size(geometric).float())*stride+1e-6
            delta=center-grid
            out.append(dict(cls=self.classifier(self.class_tower(feature)),
                            box=torch.cat((half-delta,half+delta),dim=1),
                            centerness=self.quality(geometric)))
        return out


def core_labels(grid, valid, targets, outside_fallback=None):
    """Offline auxiliary labels, isolated from forward and ownership initialization."""
    indexed=[]
    for i,target in enumerate(targets):
        boxes=target["boxes"].float()
        ignore=target["ignore_boxes"].float()
        pts=grid[0].flatten(1).T
        labels=[]
        for part in pts.split(2048):
            point=part[:,None]
            covered=((point>=boxes[:,:2])&(point<boxes[:,2:])).all(-1)
            hit=covered.sum(1)
            inside_ignore=((point>=ignore[:,:2])&(point<ignore[:,2:])).all(-1).any(1)
            item=torch.where((hit==0)&~inside_ignore,0,-1)
            if len(boxes):
                center=(boxes[:,:2]+boxes[:,2:])*.5
                core=((point-center).abs()<.25*(boxes[:,2:]-boxes[:,:2])).all(-1)
                one=(hit==1)&(core.sum(1)==1)&~inside_ignore
                item=torch.where(one,core.long().argmax(1)+1,item)
            labels.append(item)
        indexed.append(torch.cat(labels).view_as(valid[i]).masked_fill(~valid[i],-1))
    result=torch.stack(indexed)
    return result if outside_fallback is None else result.masked_fill(outside_fallback,-1)


def pair_mask(labels, resolved):
    eligible=(labels>0)&(resolved>0)
    return eligible & torch.cat(neighbour_views(eligible)[1:],dim=1)


def run_two_rounds(block, state, evidence, semantic, valid, grid, stride, use_mass, first):
    for index in range(2):
        state,_=block(state,evidence,semantic,valid,grid,stride,use_mass=use_mass,first_round=first and index==0)
    return state


class JointModel(nn.Module):
    def __init__(self,checkpoint_blocks=False,implementation="vectorized",*,num_classes=10):
        super().__init__()
        self.profile_scopes=False
        self.checkpoint_blocks=checkpoint_blocks
        self.implementation=implementation
        self.dtype_audit=None
        self.stem=nn.Sequential(project(3,32,spatial=3,stride=2),project(32,32,spatial=3))
        self.phase_project=project(176,96)
        self.lower=nn.ModuleList(project(4*source,dest) for source,dest in zip(WIDTHS[:-1],WIDTHS[1:],strict=True))
        self.raise_semantic=nn.ModuleList(project(source,dest) for source,dest in zip(WIDTHS[1:],WIDTHS[:-1],strict=True))
        self.down=nn.ModuleDict({str(s):nn.ModuleList(JointBlock(c,implementation) for _ in range(2)) for s,c in zip(STRIDES,WIDTHS,strict=True)})
        self.up=nn.ModuleDict({str(s):JointBlock(c,implementation) for s,c in zip(STRIDES[:-1],WIDTHS[:-1],strict=True)})
        self.head=JointHead(num_classes)
        self.num_classes=num_classes

    def last_block(self, stride):
        return self.down[str(stride)][-1] if stride==32 else self.up[str(stride)]

    def forward(self, images, rects, *, use_mass, return_details=False):
        if any(x%32 for x in images.shape[-2:]):
            raise ValueError("Joint backbone requires the declared canvas padded to stride 32")
        with split_scope(self.profile_scopes,"cmap.stem"):
            texture=self.stem(images)
            raw_phase=F.pixel_unshuffle(images,4)
            phases=torch.cat((F.pixel_unshuffle(texture,2),raw_phase.to(texture.dtype)),dim=1)
            evidence=self.phase_project(phases)
            if self.dtype_audit is not None:
                self.dtype_audit("stem",rgb=images,texture=texture,raw_phase=raw_phase,phase_input=phases,phase_project=evidence)
        levels={}

        def evolve(block, row, context, *, first=False):
            if self.checkpoint_blocks and self.training and torch.is_grad_enabled() and return_details is not True:
                row["state"]=checkpoint(run_two_rounds,block,row["state"],row["evidence"],context,row["valid"],
                                        row["grid"],row["stride"],use_mass,first,use_reentrant=False)
                return
            for j in range(2):
                with split_scope(self.profile_scopes,f"cmap.S{row['stride']}.step"):
                    row["state"],detail=block(row["state"],row["evidence"],context,row["valid"],row["grid"],row["stride"],
                                               use_mass=use_mass,first_round=first and j==0,profile=self.profile_scopes,
                                               audit=self.dtype_audit)
                if return_details is True:
                    row["rounds"].append(detail)
                    row["last"]=detail

        for i,stride in enumerate(STRIDES):
            grid=xy_grid(evidence,stride)
            lo,hi=rects[:,:2,None,None],rects[:,2:,None,None]
            valid=((grid>=lo)&(grid<hi)).all(dim=1,keepdim=True)
            evidence=evidence.masked_fill(~valid,0)
            p,ids,q,unknown=cold_start(valid)
            row=dict(state=Snapshot(evidence,valid.float(),p,ids,q,unknown),evidence=evidence,
                     valid=valid,grid=grid,stride=stride,rounds=[])
            levels[stride]=row
            zeros=torch.zeros_like(evidence)
            for j,block in enumerate(self.down[str(stride)]):
                evolve(block,row,zeros,first=j==0)
            if stride!=32:
                with split_scope(self.profile_scopes,"cmap.scale_projection"):
                    evidence=self.lower[i](F.pixel_unshuffle(row["state"].h,2))
        for i in range(2,-1,-1):
            stride=STRIDES[i]
            row=levels[stride]
            with split_scope(self.profile_scopes,"cmap.scale_projection"):
                projected=self.raise_semantic[i](levels[STRIDES[i+1]]["state"].h)
                semantic=F.interpolate(projected,size=row["evidence"].shape[-2:],mode="nearest")
                semantic=semantic.to(row["evidence"].dtype).masked_fill(~row["valid"],0)
            evolve(self.up[str(stride)],row,semantic)
        for stride,row in levels.items():
            h_final=row["state"].h
            row["centers_final"]=(row["grid"]+stride*self.last_block(stride).center_head(h_final).float()).masked_fill(~row["valid"],0)
        with split_scope(self.profile_scopes,"cmap.head"):
            raw=self.head([r["state"].h for r in levels.values()],[r["centers_final"] for r in levels.values()],
                          [r["grid"] for r in levels.values()])
        return (raw,levels) if return_details else raw

    def loss(self, raw, targets, rects, details, *, auxiliary=False, return_records=True):
        centers=torch.cat([flat(row["centers_final"]) for row in details.values()],dim=1)
        result=self.head.loss_batch(raw,targets,rects,[centers],include_center_aux=auxiliary,return_assignments=auxiliary,
                                    return_records=return_records)
        if not auxiliary:
            return result
        loss,records,assigned=result
        extra=[]
        for stride,row in details.items():
            state=row["state"]
            labels=core_labels(row["grid"],row["valid"],targets,assigned[stride]["outside_fallback"])
            is_supervised=labels>=0
            with torch.autocast(state.p.device.type,enabled=False):
                fg=F.binary_cross_entropy(state.p.float().clamp(1e-6,1-1e-6),
                                          (labels>0).float(),reduction="none")
            fg=(fg*is_supervised).sum()/is_supervised.sum().clamp_min(1)
            cosine,_,_=identity_gate(state.p,state.ids,state.q,state.unknown,row["valid"],state.p.new_zeros(()),True,
                                      implementation=self.implementation)
            neighbour_labels=torch.cat(neighbour_views(labels)[1:],dim=1)
            pair=pair_mask(labels,1-state.unknown)
            error=(cosine[:,1:]-(labels==neighbour_labels).float()).square()
            ownership_loss=(error*pair).sum()/pair.sum().clamp_min(1)
            extra.append(.25*(fg+ownership_loss))
        return loss+torch.stack(extra).mean(),records
