"""V4b low-resolution pretrained semantics with two focal interaction blocks."""

from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import convnext_tiny
from torchvision.ops import StochasticDepth
from v3.backbone import (
    Backbone as V3Backbone,
    DEFAULT_WEIGHTS,
    WEIGHT_SHA,
    sha,
    support,
    interpolate_masked,
    bins,
)
from backbone import FoveaBackbone
from v2.model import gather_cells, put_cells, integrate


class Backbone(V3Backbone):
    """Full arms are exactly V3; focal arms additionally retain official deep stages."""

    def __init__(self, arm, fpn_width=128, k=512, weights_path=None):
        super().__init__(arm, fpn_width=fpn_width, k=k, weights_path=weights_path)
        if arm.startswith("full_"):
            return
        path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS
        if sha(path) != WEIGHT_SHA:
            raise ValueError("official ConvNeXt weight SHA mismatch")
        official = convnext_tiny(weights=None)
        weights = torch.load(path, map_location="cpu", weights_only=True)
        official.load_state_dict(weights, strict=True)
        for module in official.modules():
            if isinstance(module, StochasticDepth):
                module.p = 0.0
        self.features = official.features
        self.blocks = nn.ModuleList(list(self.blocks[:2]))
        del self.to_c4, self.to_c5
        self.residual_c4 = nn.Conv2d(192, 384, 1)
        nn.init.normal_(self.residual_c4.weight, std=0.01)
        nn.init.zeros_(self.residual_c4.bias)
        self.pretrained_info = {
            **self.pretrained_info,
            "reused_feature_keys": len(self.features.state_dict()),
            "scope": "strict official shallow and deep features; semantic branch downsamples C3 before stage 3",
        }

    def semantic(self, c3, valid_rects, weight8=None, weight16=None):
        """Returns native low-semantic C4/C5 and their fractional support masks."""
        b, _, h, w = c3.shape
        if h % 2 or w % 2 or valid_rects.shape != (b, 4):
            raise ValueError("invalid C3 geometry")
        if weight8 is None:
            weight8 = support(valid_rects, h, w, 8, torch.float32, c3.device)
        if weight16 is None:
            weight16 = F.avg_pool2d(weight8, 2, 2)
        pooled = F.avg_pool2d(c3.float() * weight8, 2, 2) / weight16.clamp_min(1e-6)
        pooled = torch.where(weight16 > 0, pooled, torch.zeros_like(pooled)).to(c3.dtype)
        c4 = self.features[5](self.features[4](pooled))
        w4 = support(
            valid_rects, c4.shape[-2], c4.shape[-1], 32, torch.float32, c3.device
        )
        c4 = c4 * (w4 > 0).to(c4.dtype)
        c5 = self.features[7](self.features[6](c4))
        w5 = support(
            valid_rects, c5.shape[-2], c5.shape[-1], 64, torch.float32, c3.device
        )
        c5 = c5 * (w5 > 0).to(c5.dtype)
        return c4, c5, w4, w5

    def focus(self, c3, valid_rects, weight8, weight16, state, return_state):
        b, _, h8, w8 = c3.shape
        H, W = h8 * 8, w8 * 8
        if valid_rects.shape != (b, 4):
            raise ValueError("valid_rects must be Bx4")
        rect = valid_rects.to(c3.device)
        torch._assert_async(
            (
                (rect[:, 0] >= 0)
                & (rect[:, 1] >= 0)
                & (rect[:, 2] >= rect[:, 0])
                & (rect[:, 3] >= rect[:, 1])
                & (rect[:, 2] <= W)
                & (rect[:, 3] <= H)
            ).all(),
            "invalid support bounds",
        )
        gh, gw = h8 // 2, w8 // 2
        n = gh * gw
        wt = weight16.to(c3.dtype)
        info = {"grid_hw": (gh, gw), "valid_rects": rect, "support": wt}
        grid = self.grid(c3)
        weight8 = weight8.to(grid.dtype)
        subweight = (
            weight8.reshape(b, 1, gh, 2, gw, 2)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(b, n, 4)
        )
        coarse, fine, sub = self.salience_head(c3, grid, subweight)
        info.update(logits_coarse=coarse, logits_fine=fine)
        p = torch.stack((coarse.sigmoid(), fine.sigmoid()), -1)
        old = torch.zeros_like(p) if state is None else state["p"]
        v = torch.zeros_like(p) if state is None else state["r"]
        theta = 0.05 if state is None else state["theta12"]
        y, r = integrate(p, old, v, theta, self.arm)
        has_support = wt.flatten(1) > 0
        y = torch.where(has_support[..., None], y, 0.0)
        r = torch.where(has_support[..., None], r, 0.0)
        active = (y != 0).any(-1) & has_support
        score = torch.maximum(p, old).amax(-1).masked_fill(~active, float("-inf"))
        if n < self.k:
            raise ValueError("input must provide at least K grid cells")
        ids = torch.argsort(score, dim=1, descending=True, stable=True)[:, : self.k]
        valid = active.gather(1, ids)
        position = FoveaBackbone._position(self, gh, gw, grid.device, grid.dtype)
        native = grid.flatten(2).transpose(1, 2)
        tokens = gather_cells(native + position, ids)
        context, cmask = bins(grid, wt)
        ctokens = context.flatten(2).transpose(1, 2) + FoveaBackbone._position(
            self, 4, 8, grid.device, grid.dtype
        )
        seq = torch.cat((ctokens, tokens), 1)
        keys = torch.cat((cmask.flatten(1), valid), 1)
        seq = self.blocks[0](seq, keys)
        refined = seq[:, 32:]
        th = (0.05 + 0.15 * torch.tanh(self.feedback(refined).float())).clamp(0.02, 0.2)
        subp = sub.sigmoid()
        now = gather_cells(subp, ids)
        oldsub = (
            torch.zeros_like(now)
            if state is None
            else gather_cells(state["sub_p"], ids)
        )
        oldr = (
            torch.zeros_like(now)
            if state is None
            else gather_cells(state["sub_r"], ids)
        )
        y3, r3 = integrate(now, oldsub, oldr, th, self.arm)
        selected_weight = gather_cells(subweight, ids)
        y3 = torch.where(valid[..., None] & (selected_weight > 0), y3, 0.0)
        r3 = torch.where(selected_weight > 0, r3, 0.0)
        strength = gather_cells(y, ids).abs().sum(-1, keepdim=True)
        gate = (
            0.5
            * (
                strength / (strength + 0.1)
                + (y3.abs() / (y3.abs() + th)).mean(-1, keepdim=True)
            )
            * valid[..., None]
        )
        subfeatures = (
            c3.reshape(b, 192, gh, 2, gw, 2)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(b, n, 4, 192)
        )
        detail = (
            gather_cells(subfeatures, ids)
            * y3[..., None].to(c3.dtype)
            * selected_weight[..., None]
        ).sum(2) / selected_weight.sum(2, keepdim=True).clamp_min(1e-6)
        seq = self.blocks[1](
            torch.cat((seq[:, :32], refined + self.sub_projection(detail)), dim=1), keys
        )
        context = seq[:, :32] * cmask.flatten(1)[..., None]
        proposal = seq[:, 32:]
        base = torch.zeros_like(native) if state is None else state["cache"]
        previous = gather_cells(base, ids)
        written = (previous + gate.to(proposal.dtype) * (proposal - previous)).to(
            base.dtype
        )
        cache = put_cells(base, ids, torch.where(valid[..., None], written, previous))
        context_grid = context.transpose(1, 2).reshape(b, 192, 4, 8)
        if state is not None:
            context_grid = torch.where(
                valid.any(1)[:, None, None, None], context_grid, state["overview"]
            )
        fused = (
            grid
            + interpolate_masked(
                self.overview_projection(context_grid.flatten(2).transpose(1, 2))
                .transpose(1, 2)
                .reshape(b, 192, 4, 8),
                cmask,
                (gh, gw),
            )
            * (wt > 0).to(grid.dtype)
            + cache.transpose(1, 2).reshape(b, 192, gh, gw)
        )
        fused = fused + self.smoother(fused)
        info.update(
            indices=ids,
            valid=valid,
            events_step1=y[..., :1],
            events_step2=y[..., 1:],
            events_step3=y3[..., None],
            theta_step3=th[..., None],
            write_gate=gate,
            overview_valid=cmask,
            overview=context_grid,
        )
        if not return_state:
            return fused, info, None
        base_r = torch.zeros_like(subp) if state is None else 0.75 * state["sub_r"]
        baseth = (
            torch.full_like(p[..., :1], 0.05) if state is None else state["theta12"]
        )
        next_state = {
            "p": p,
            "r": r,
            "sub_p": subp,
            "sub_r": put_cells(
                base_r, ids, torch.where(valid[..., None], r3, 0.75 * oldr)
            ),
            "theta12": put_cells(
                baseth,
                ids,
                torch.where(valid[..., None], th, gather_cells(baseth, ids)),
            ),
            "cache": cache,
            "overview": context_grid,
        }
        return fused, info, next_state

    def deep(self, shallow, valid_rects, state=None, return_state=False):
        if self.arm.startswith("full_"):
            return super().deep(shallow, valid_rects, state, return_state)
        c3 = shallow[1]
        weight8 = support(valid_rects, *c3.shape[-2:], 8, torch.float32, c3.device)
        weight16 = F.avg_pool2d(weight8, 2, 2)
        focal, info, next_state = self.focus(
            c3, valid_rects, weight8, weight16, state, return_state
        )
        semantic4, semantic5, mask4, mask5 = self.semantic(
            c3, valid_rects, weight8, weight16
        )
        high4 = interpolate_masked(semantic4, mask4 > 0, focal.shape[-2:])
        c5_hw = ((focal.shape[-2] + 1) // 2, (focal.shape[-1] + 1) // 2)
        high5 = interpolate_masked(semantic5, mask5 > 0, c5_hw)
        target4 = weight16 > 0
        # Odd high-resolution grids can have an extra border cell at stride 32.
        target5 = mask4 > 0 if mask4.shape[-2:] == c5_hw else (
            support(valid_rects, *c5_hw, 32, torch.float32, c3.device) > 0
        )
        c4 = (high4 + self.residual_c4(focal)) * target4.to(high4.dtype)
        c5 = high5 * target5.to(high5.dtype)
        info.update(
            semantic_c4_hw=tuple(semantic4.shape[-2:]),
            semantic_c5_hw=tuple(semantic5.shape[-2:]),
        )
        combined = (c3, c4, c5, info)
        return (*combined, next_state) if return_state else combined
