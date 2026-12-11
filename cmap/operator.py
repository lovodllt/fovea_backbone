"""Synchronous CMAP mass transport and matched mass-feedback control."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn


@dataclass(frozen=True)
class Contract:
    center_scale_px: float = 16.
    retention: float = .8
    epsilon: float = 1e-8

    def __post_init__(self):
        if not (self.center_scale_px>0 and 0<=self.retention<=1 and self.epsilon>0):
            raise ValueError("Specify a positive fixed center scale and epsilon, and a retention in [0,1]")


class State(NamedTuple):
    features: torch.Tensor
    mass: torch.Tensor


class Ledger(NamedTuple):
    transport_weights: torch.Tensor
    source_mass: torch.Tensor
    source_retention: torch.Tensor
    flow: torch.Tensor
    incoming_mass: torch.Tensor
    incoming_features: torch.Tensor
    aggregation_denominator: torch.Tensor
    feedback_mass: torch.Tensor
    feedback_summary: torch.Tensor


def absolute_centers(position_xy, offsets_xy, stride, valid, *, units="grid"):
    """The positions already live in the transformed input canvas, in XY pixels."""
    if units not in ("grid","pixels"):
        raise ValueError("Offset units must be grid or pixels")
    invalid=~valid[:,None]
    position=position_xy.float().masked_fill(invalid,0)
    offset=offsets_xy.float().masked_fill(invalid,0)
    if units=="grid":
        offset=offset*stride.float().reshape(-1,1).masked_fill(invalid,0)
    return position+offset


def center_distance(centers, edges):
    src,dst=edges
    return torch.linalg.vector_norm(centers[src]-centers[dst],dim=-1)


def transport(centers, edges, valid, old, config, *, use_mass, retention=None, messages=None):
    """Edges are src→dst and contain exactly one explicit self edge per node."""
    src,dst=edges
    n=len(centers)
    legal=valid[src]&valid[dst]
    gauge=center_distance(centers,edges)/config.center_scale_px
    affinity=torch.exp(-.5*gauge.square()).masked_fill(~legal,0)
    outgoing=affinity.new_zeros(n).index_add(0,src,affinity)
    # The self edge has affinity one for every valid node.
    weights=affinity/outgoing.masked_fill(~valid,1)[src]
    source=(old.mass.float() if use_mass else affinity.new_ones(n)).masked_fill(~valid,0)
    retained=affinity.new_full((n,),config.retention) if retention is None else retention.float()
    retained=retained.masked_fill(~valid,0)
    flow=weights*retained[src]*source[src]
    raw=flow.new_zeros(n).index_add(0,dst,flow)
    feature_values=(old.features if messages is None else messages).float().masked_fill(~valid[:,None],0)
    numerator=feature_values.new_zeros(feature_values.shape).index_add(0,dst,flow[:,None]*feature_values[src])
    denom=raw+config.epsilon
    averaged=(numerator/denom[:,None]).masked_fill(~valid[:,None],0)
    feedback=(raw if use_mass else raw.new_ones(n)).masked_fill(~valid,0)
    return Ledger(weights,source,retained,flow,raw,averaged,denom,feedback,torch.log1p(feedback))


class CMAPCell(nn.Module):
    """Both arms use one center head, feature updater, and runtime mass switch."""

    def __init__(self, channels, config=Contract()):
        super().__init__()
        self.config=config
        self.center_head=nn.Linear(channels,2)
        self.message=nn.Linear(channels,channels,bias=False)
        self.update=nn.Sequential(nn.Linear(3*channels+1,2*channels),nn.GELU(),nn.Linear(2*channels,channels))

    def forward(self, evidence, position_xy, strides, edges, valid, old, *, use_mass, retention=None):
        invalid=~valid[:,None]
        evidence=evidence.masked_fill(invalid,0)
        old_features=old.features.masked_fill(invalid,0)
        offsets=self.center_head(evidence)
        messages=self.message(old_features.to(self.message.weight.dtype))
        with torch.autocast(evidence.device.type,enabled=False):
            predicted=absolute_centers(position_xy,offsets,strides,valid)
            ledger=transport(predicted,edges,valid,old,self.config,use_mass=use_mass,
                             retention=retention,messages=messages)
        update_input=torch.cat((evidence,old_features,ledger.incoming_features,
                                ledger.feedback_summary[:,None]),dim=-1)
        new_features=evidence+self.update(update_input.to(self.update[0].weight.dtype)).to(evidence.dtype)
        return State(new_features.masked_fill(invalid,0),ledger.feedback_mass),predicted,ledger


def spatial_graph(shapes, strides, *, cross_level=True, device=None):
    """Spatial fixture graph for an input-origin-aligned feature pyramid."""
    if len(shapes)!=len(strides) or any(min(shape)<=0 for shape in shapes):
        raise ValueError("Match every nonempty feature level with its stride")
    positions,scale,indices,edges=[],[],{},[]
    for level,((height,width),stride) in enumerate(zip(shapes,strides,strict=True)):
        for y in range(height):
            for x in range(width):
                indices[level,y,x]=len(positions)
                positions.append(((x+.5)*stride,(y+.5)*stride))
                scale.append(stride)
    for (level,y,x),src in indices.items():
        for dy,dx in ((0,0),(0,1),(0,-1),(1,0),(-1,0)):
            dst=indices.get((level,y+dy,x+dx))
            if dst is not None:
                edges.append((src,dst))
        if cross_level and level+1<len(strides):
            dst=indices.get((level+1,int(positions[src][1]//strides[level+1]),
                                    int(positions[src][0]//strides[level+1])))
            if dst is not None:
                edges.extend(((src,dst),(dst,src)))
    return (torch.tensor(positions,device=device),torch.tensor(scale,device=device),
            torch.tensor(edges,dtype=torch.long,device=device).T.contiguous())
