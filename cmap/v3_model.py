"""CMAP V3.0 detector with fixed support and one refresh per two feature steps."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .dynamic import OFFSETS
from .joint_model import STRIDES, WIDTHS, JointHead, neighbour_views, project, split_scope, xy_grid
from .static_detector import flat
from .v3_regions import FixedRegionSupport, bounded_mass
from .v3_supervision import auxiliary_loss


class State(NamedTuple):
    h: torch.Tensor
    m: torch.Tensor
    p: torch.Tensor
    q: torch.Tensor
    unknown: torch.Tensor
    summary: torch.Tensor


def _source_mass(mass, valid, use_mass):
    return (mass if use_mass else torch.ones_like(mass)).masked_fill(~valid, 0)


def _weighted_neighbours(values, weights, *, inbound=False):
    """Apply scalar edge weights without repeating the channel payload across edges."""
    views = neighbour_views(values, inbound=inbound)
    return sum(weight.to(values.dtype) * view for weight, view in zip(weights.split(1, dim=1), views, strict=True))


def _inbound(flow):
    height, width = flow.shape[-2:]
    padded = F.pad(flow, (1, 1, 1, 1))
    return torch.cat([
        padded[:, i:i + 1, 1 - dy:1 - dy + height, 1 - dx:1 - dx + width]
        for i, (dy, dx) in enumerate(OFFSETS)
    ], dim=1)


def _boundary(values, coeff):
    return _weighted_neighbours(values, coeff) - coeff.sum(dim=1, keepdim=True).to(values.dtype) * values


class JointBlock(nn.Module):
    def __init__(self, width, *, coarse_proposal=False):
        super().__init__()
        self.center_head = nn.Conv2d(width, 2, 1)
        self.retention_head = nn.Conv2d(width, 1, 1)
        self.foreground = nn.Conv2d(2 * width, 1, 1)
        self.coarse_proposal = nn.Conv2d(width, 1, 1) if coarse_proposal else None
        self.message = nn.Conv2d(width, width, 1, bias=False)
        self.kappa_eta = nn.Parameter(torch.zeros(()))
        self.update = nn.Sequential(project(6 * width + 36, 2 * width), nn.Conv2d(2 * width, width, 1))
        self.register_buffer(
            "neighbour_deltas",
            torch.tensor([(dx, dy) for dy, dx in OFFSETS]).view(1, len(OFFSETS), 2, 1, 1),
            persistent=False,
        )
        nn.init.zeros_(self.retention_head.weight)
        nn.init.constant_(self.retention_head.bias, math.log(4.))
        nn.init.zeros_(self.foreground.weight)
        nn.init.zeros_(self.foreground.bias)
        if self.coarse_proposal is not None:
            nn.init.constant_(self.coarse_proposal.bias, -5.)

    def forward(self, state, evidence, context, coarse_valid, valid, legal, grid, stride, regions, *,
                use_mass, first_refresh=False, profile=False, audit=False):
        with split_scope(profile, "cmap.v3.ownership"):
            evidence_pair = torch.cat((state.h, evidence), dim=1)
            arithmetic = state.p.dtype
            local = self.foreground(evidence_pair).to(arithmetic).sigmoid()
            if self.coarse_proposal is not None:
                coarse = self.coarse_proposal(context).to(arithmetic).sigmoid().masked_fill(~coarse_valid, 0)
                proposal = local + (1 - local) * coarse
            else:
                proposal = local
            p = proposal.masked_fill(~valid, 0)
            q, unknown, z = regions.assign(
                state.h, evidence, valid, state.p, state.q, _source_mass(state.m, valid, use_mass), state.summary
            )
        with split_scope(profile, "cmap.v3.HG"):
            region, summary = regions.readout(z, p, q, valid)

        normalized_offset = self.center_head(state.h).to(arithmetic)
        cosine, rho, kappa = regions.identity_gate(
            p, q, unknown, valid, self.kappa_eta.to(arithmetic).sigmoid(), first_refresh=first_refresh
        )
        resolved = (1 - unknown).clamp_min(0).masked_fill(~valid, 0)
        nearby_offset = torch.stack(neighbour_views(normalized_offset), dim=1)
        relative = normalized_offset[:, None] - nearby_offset - self.neighbour_deltas
        affinity = (-.5 * relative.square().sum(dim=2)).exp()
        nearby_p = torch.cat(neighbour_views(p), dim=1)
        fused = (1 - (p - nearby_p).abs()) * ((1 - rho) * affinity + rho * cosine)
        fused = torch.cat((torch.ones_like(fused[:, :1]), fused[:, 1:]), dim=1).masked_fill(~legal, 0)
        progress = (
            torch.linalg.vector_norm(normalized_offset, dim=1, keepdim=True)
            - torch.linalg.vector_norm(normalized_offset[:, None] - self.neighbour_deltas, dim=2)
        )
        edge_strength = torch.cat((valid.to(arithmetic), fused[:, 1:] * progress[:, 1:].exp()), dim=1)
        transition = edge_strength / edge_strength.sum(dim=1, keepdim=True).clamp_min(1)
        coeff = (1 - fused) * legal / legal[:, 1:].sum(dim=1, keepdim=True).clamp_min(1)
        evidence_boundary = _boundary(evidence, coeff)

        h, mass = state.h, state.m
        details = []
        for index in range(2):
            with split_scope(profile, f"cmap.v3.S{stride}.step"):
                retention = self.retention_head(h).to(arithmetic).sigmoid().masked_fill(~valid, 0)
                source_mass = _source_mass(mass, valid, use_mass)
                route = transition * retention
                flow = route * source_mass
                raw_mass = _inbound(flow).sum(dim=1, keepdim=True)
                mass = _source_mass(raw_mass, valid, use_mass)

                competitive = _inbound(route * bounded_mass(source_mass).exp())
                competitive_total = competitive.sum(dim=1, keepdim=True)
                competitive = competitive / torch.where(
                    competitive_total > 0, competitive_total, torch.ones_like(competitive_total)
                )
                aggregate = _weighted_neighbours(self.message(h), competitive, inbound=True)
                boundary = _boundary(h, coeff)
                combined = torch.cat((
                    h, evidence, aggregate, boundary, evidence_boundary, context,
                    region.to(h.dtype), bounded_mass(mass).masked_fill(~valid, 0).to(h.dtype), p.to(h.dtype),
                    resolved.to(h.dtype), kappa.to(h.dtype),
                ), dim=1)
                h = (evidence + self.update(combined).to(evidence.dtype)).masked_fill(~valid, 0)
            if audit:
                details.append(dict(
                    refresh=index == 0, raw_mass=raw_mass, mass=mass, source_mass=source_mass, flow=flow,
                    retention=retention, transition=transition, legal=legal, competitive=competitive,
                    affinity=affinity, fused_gate=fused, cosine=cosine, rho=rho, p=p, q=q, unknown=unknown,
                    centers=(grid + stride * normalized_offset).masked_fill(~valid, 0),
                ))
                if index == 0:
                    details[-1].update(
                        G=region, H=summary, p_local=local.masked_fill(~valid, 0),
                        p_coarse=coarse if self.coarse_proposal is not None else torch.zeros_like(p),
                    )
        return State(h, mass, p, q, unknown, summary), cosine, details


class V3Model(nn.Module):
    def __init__(self, *, num_classes=80):
        super().__init__()
        self.profile_scopes = False
        self.stem = nn.Sequential(project(3, 32, spatial=3, stride=2), project(32, 32, spatial=3))
        self.phase_project = project(176, WIDTHS[0])
        self.lower = nn.ModuleList(
            project(4 * source, dest) for source, dest in zip(WIDTHS[:-1], WIDTHS[1:], strict=True)
        )
        self.raise_semantic = nn.ModuleList(
            project(source, dest) for source, dest in zip(WIDTHS[1:], WIDTHS[:-1], strict=True)
        )
        self.regions = nn.ModuleDict({str(s): FixedRegionSupport(w) for s, w in zip(STRIDES, WIDTHS, strict=True)})
        self.down = nn.ModuleDict({
            str(s): nn.ModuleList(JointBlock(w) for _ in range(2)) for s, w in zip(STRIDES, WIDTHS, strict=True)
        })
        self.up = nn.ModuleDict({
            str(s): JointBlock(w, coarse_proposal=s == 4) for s, w in zip(STRIDES[:-1], WIDTHS[:-1], strict=True)
        })
        self.head = JointHead(num_classes)
        self.head.loss_index_reuse = True
        self.num_classes = num_classes
        self._grids = {}

    def _grid(self, x, stride):
        grid = self._grids.get(stride)
        if grid is None or grid.shape[-2:] != x.shape[-2:] or grid.device != x.device:
            with torch.inference_mode(False):
                grid = xy_grid(x, stride)
            self._grids[stride] = grid
        return grid

    def last_block(self, stride):
        return self.down[str(stride)][-1] if stride == STRIDES[-1] else self.up[str(stride)]

    def forward(self, images, rects, *, use_mass, return_details=False):
        if any(size % STRIDES[-1] for size in images.shape[-2:]):
            raise ValueError("CMAP V3 requires a canvas padded to stride 32")
        audit = return_details is True
        with split_scope(self.profile_scopes, "cmap.v3.stem"):
            texture = self.stem(images)
            phase = torch.cat((F.pixel_unshuffle(texture, 2), F.pixel_unshuffle(images, 4).to(texture.dtype)), dim=1)
            evidence = self.phase_project(phase)
        levels = {}

        def evolve(block, row, context, coarse_valid=None, *, first=False):
            stride = row["stride"]
            row["state"], row["identity_cosine"], history = block(
                row["state"], row["evidence"], context, coarse_valid, row["valid"], row["legal"],
                row["grid"], stride, self.regions[str(stride)], use_mass=use_mass, first_refresh=first,
                profile=self.profile_scopes, audit=audit,
            )
            if audit:
                row["rounds"].extend(history)
                row["last"] = history[-1]

        lo, hi = rects[:, :2, None, None], rects[:, 2:, None, None]
        for i, stride in enumerate(STRIDES):
            grid = self._grid(evidence, stride)
            valid = ((grid >= lo) & (grid < hi)).all(dim=1, keepdim=True)
            evidence = evidence.masked_fill(~valid, 0)
            legal = torch.cat([valid & other for other in neighbour_views(valid)], dim=1)
            q, unknown, summary = self.regions[str(stride)].initialize(evidence, valid)
            mass = valid.to(q.dtype)
            row = dict(
                state=State(evidence, mass, mass * .5, q, unknown, summary), evidence=evidence,
                valid=valid, grid=grid, legal=legal, stride=stride, rounds=[],
            )
            if return_details:
                row["same_core"] = self.regions[str(stride)].same_core_mask(valid)
            levels[stride] = row
            context = torch.zeros_like(evidence)
            for j, block in enumerate(self.down[str(stride)]):
                evolve(block, row, context, first=j == 0)
            if stride != STRIDES[-1]:
                with split_scope(self.profile_scopes, "cmap.v3.scale_projection"):
                    evidence = self.lower[i](F.pixel_unshuffle(row["state"].h, 2))

        for i in reversed(range(len(STRIDES) - 1)):
            stride = STRIDES[i]
            row = levels[stride]
            parent = levels[STRIDES[i + 1]]
            shape = row["valid"].shape[-2:]
            with split_scope(self.profile_scopes, "cmap.v3.scale_projection"):
                context = F.interpolate(self.raise_semantic[i](parent["state"].h), size=shape, mode="nearest")
                context = context.to(row["evidence"].dtype).masked_fill(~row["valid"], 0)
                coarse_valid = F.interpolate(parent["valid"].float(), size=shape, mode="nearest").bool() & row["valid"]
            evolve(self.up[str(stride)], row, context, coarse_valid)

        for stride, row in levels.items():
            center_delta = self.last_block(stride).center_head(row["state"].h)
            row["centers_final"] = (row["grid"] + stride * center_delta.to(row["state"].p.dtype)).masked_fill(
                ~row["valid"], 0
            )
        with split_scope(self.profile_scopes, "cmap.v3.head"):
            raw = self.head(
                [r["state"].h for r in levels.values()], [r["centers_final"] for r in levels.values()],
                [r["grid"] for r in levels.values()],
            )
        return (raw, levels) if return_details else raw

    def loss(self, raw, targets, rects, details, *, auxiliary=False, return_records=True, diagnostics=False,
             statistics=False):
        centers = torch.cat([flat(row["centers_final"]) for row in details.values()], dim=1)
        result = self.head.loss_batch(
            raw, targets, rects, [centers], include_center_aux=auxiliary,
            return_assignments=auxiliary, return_matched=auxiliary, return_records=return_records,
        )
        if not auxiliary:
            return (*result, {}) if diagnostics or statistics else result
        loss, records, assigned = result
        extra, payload = auxiliary_loss(details, targets, assigned, diagnostics=diagnostics, statistics=statistics)
        result = (loss + extra, records)
        return (*result, payload) if diagnostics or statistics else result
