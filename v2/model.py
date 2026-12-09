"""Task-supervised, graded-event foveation for cold images and persistent RGB streams."""
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import sigmoid_focal_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backbone import GlobalBlock, FoveaBackbone
from stage1b.fast.model import BatchHead

ARMS = ("cnn_only", "dense", "static", "continuous", "event")
K = 256
LEAK = 0.75
THETA_BASE = 0.05


def pool4x8(grid):
    h, w = grid.shape[-2:]
    if h % 4 == 0 and w % 8 == 0:
        return F.avg_pool2d(grid.contiguous(), (h // 4, w // 8))
    # Exact adaptive bins also work on non-divisible image sizes.
    bins = [grid[..., r*h//4:((r+1)*h+3)//4, c*w//8:((c+1)*w+7)//8].mean((-1,-2))
            for r in range(4) for c in range(8)]
    return torch.stack(bins, dim=-1).reshape(*grid.shape[:-2], 4, 8)


def cells_2x2(feature):
    b, c, h, w = feature.shape
    return feature.reshape(b, c, h//2, 2, w//2, 2).permute(0, 2, 4, 3, 5, 1).reshape(b, h*w//4, 4, c)


def gather_cells(field, indices):
    # Keep each image's local indexing and adjoint independent of other images.
    return torch.stack([row.index_select(0, ids) for row, ids in zip(field, indices, strict=True)])


def put_cells(base, indices, values):
    return torch.stack([row.index_copy(0, ids, value) for row, ids, value in
                        zip(base, indices, values, strict=True)])


def integrate(p, previous, residual, theta, arm):
    u = LEAK * residual + (p - previous)
    if arm == "event":
        y = F.relu(u - theta) - F.relu(-u - theta)
    else:
        y = u * (u.abs() / (u.abs() + theta))
    return y, u - y


class SalienceHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.coarse = nn.Conv2d(width, 1, 1, bias=False)
        self.fine = nn.Conv2d(64, 1, 1, bias=False)
        nn.init.normal_(self.coarse.weight, std=.015)
        nn.init.normal_(self.fine.weight, std=.015)
        self.bias = nn.Parameter(torch.full((2,), math.log(.1 / .9)))

    def forward(self, grid, local8):
        # Add the prior in FP32: a BF16 logit near -2.2 otherwise erases small score differences.
        coarse = self.coarse(grid).flatten(1).float() + self.bias[0]
        sub = cells_2x2(self.fine(local8)).squeeze(-1).float() + self.bias[1]
        return coarse, sub.mean(-1), sub


class Backbone(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.width = 192
        self.stem = nn.Sequential(nn.Conv2d(3,32,3,2,1), nn.GELU(), nn.Conv2d(32,48,3,2,1),
                                  nn.GELU(), nn.Conv2d(48,64,3,2,1), nn.GELU())
        self.tile = nn.Conv2d(64, self.width, 3, 2, 1)
        self.salience_head = SalienceHead(self.width)
        self.blocks = nn.ModuleList(GlobalBlock(self.width, 3) for _ in range(8))
        self.feedback_head = nn.Linear(self.width, 1)
        nn.init.normal_(self.feedback_head.weight, std=.001)
        nn.init.zeros_(self.feedback_head.bias)
        self.fine_projection = nn.Linear(64, self.width, bias=False)
        self.overview_projection = nn.Linear(self.width, self.width, bias=False)
        self.smoother = nn.Conv2d(self.width, self.width, 3, padding=1, groups=self.width, bias=False)
        nn.init.zeros_(self.smoother.weight)
        self.p3_fusion = nn.Conv2d(self.width, 64, 1)
        self.p4_fusion = nn.Conv2d(self.width, 128, 1)
        self.p5 = nn.Conv2d(128, 192, 3, 2, 1)

    _position = FoveaBackbone._position

    def _select(self, p, old, active, gh, gw):
        b, n, _ = p.shape
        if self.arm == "dense":
            ids = torch.arange(n, device=p.device)[None].expand(b, -1)
        elif self.arm == "static":
            rows = min(gh, max(1, round(math.sqrt(K*gh/gw))))
            cols = min(gw, math.ceil(K/rows))
            rows = math.ceil(K/cols)
            k = torch.arange(K, device=p.device)
            ids = (((2*(k//cols)+1)*gh//(2*rows))*gw
                   + ((2*(k%cols)+1)*gw//(2*cols)))[None].expand(b,-1)
        else:
            score = torch.maximum(p, old).amax(-1).masked_fill(~active, float("-inf"))
            ids = torch.argsort(score, dim=1, descending=True, stable=True)[:, :K]
            return ids, active.gather(1, ids)
        return ids, torch.ones_like(ids, dtype=torch.bool)

    def image_pyramid(self, image, state=None, override=None, return_state=False,
                      *, broadcast=True, smooth=True):
        if image.ndim != 4 or image.shape[0] < 1 or image.shape[1] != 3:
            raise ValueError("Expected images [B,3,H,W]")
        b, _, h, w = image.shape
        local8 = self.stem(F.pad(image, (0, (-w)%16, 0, (-h)%16)))
        grid = self.tile(local8)
        gh, gw = grid.shape[-2:]
        n = gh * gw
        if n < K or gh < 4 or gw < 8:
            raise ValueError("Input must have at least 256 stride-16 tiles and a 4x8 overview")
        native = grid.flatten(2).transpose(1, 2)
        routed = self.arm in ("event", "continuous")
        info = {"grid_hw": (gh, gw)}
        if self.training or routed:
            lc, lf, sub_logits = self.salience_head(grid, local8)
            info.update(logits_coarse=lc, logits_fine=lf)
        if self.arm == "cnn_only":
            ids = torch.empty((b,0), dtype=torch.long, device=image.device)
            info.update(indices=ids, valid=ids.bool())
            fused = grid
            next_state = {}
        else:
            if routed:
                p = torch.stack((lc.sigmoid(), lf.sigmoid()), -1)
                sub_p = sub_logits.sigmoid()
                old = torch.zeros_like(p) if state is None else state["p"]
                residual = torch.zeros_like(p) if state is None else state["r"]
                theta = THETA_BASE if state is None else state["theta12"]
                y, r = integrate(p, old, residual, theta, self.arm)
                active = (y != 0).any(-1)
                info.update(events_step1=y[..., :1], events_step2=y[..., 1:])
            else:
                # Only shape and device are used for the geometry-only routes.
                p = old = native[..., :1]
                active = None
            if override is None:
                ids, valid = self._select(p, old, active, gh, gw)
            else:
                ids, valid = override
                if ids.shape != (b,K) or valid.shape != ids.shape or valid.dtype != torch.bool:
                    raise ValueError("Replay requires K source addresses and their boolean validities")
            info.update(indices=ids, valid=valid)
            position = self._position(gh, gw, grid.device, grid.dtype)
            tokens = native + position
            if self.arm != "dense" or override is not None:
                tokens = gather_cells(tokens, ids)
            overview = pool4x8(grid).flatten(2).transpose(1, 2) + self._position(4,8,grid.device,grid.dtype)
            sequence = torch.cat((overview, tokens), 1)
            key_valid = torch.cat((valid.new_ones((b,32)), valid), 1)
            for block in self.blocks:
                sequence = block(sequence, key_valid)
            context, refined = sequence[:, :32], sequence[:, 32:]
            sub = cells_2x2(local8)
            sparse = self.arm != "dense" or override is not None
            if sparse:
                sub = gather_cells(sub, ids)
            if routed:
                theta3 = (THETA_BASE + .15 * torch.tanh(self.feedback_head(refined).float())).clamp(.02,.20)
                sub_now = gather_cells(sub_p, ids)
                if state is None:
                    sub_old = torch.zeros_like(sub_now)
                    sub_r = torch.zeros_like(sub_now)
                else:
                    sub_old = gather_cells(state["sub_p"], ids)
                    sub_r = gather_cells(state["sub_r"], ids)
                y3, r3 = integrate(sub_now, sub_old, sub_r, theta3, self.arm)
                y3 = torch.where(valid[..., None], y3, 0.)
                strength = gather_cells(y, ids).abs().sum(-1, keepdim=True)
                th12 = 2 * (theta if state is None else gather_cells(theta, ids))
                gate = .5 * (strength/(strength + th12) + (y3.abs()/(y3.abs() + theta3)).mean(-1,keepdim=True))
                gate = gate * valid[...,None]
                info.update(events_step3=y3[..., None], theta_step3=theta3[..., None], write_gate=gate)
                detail = (sub * y3[...,None].to(sub.dtype)).mean(2)
            else:
                detail = sub.mean(2)
            proposal = refined + self.fine_projection(detail)
            if routed:
                base_cache = torch.zeros_like(native) if state is None else state["cache"]
                previous = gather_cells(base_cache, ids) if state is not None else torch.zeros_like(proposal)
                written = previous + gate.to(proposal.dtype) * (proposal - previous)
                cache = put_cells(base_cache, ids, written)
                fallback = overview if state is None else state["overview"]
                context = torch.where(valid.any(1)[:,None,None], context, fallback)
            elif sparse:
                cache = put_cells(torch.zeros_like(native), ids, proposal)
            else:
                cache = proposal
            fused = grid
            if broadcast:
                field = self.overview_projection(context).transpose(1,2).reshape(b,self.width,4,8)
                expanded = torch.cat([F.interpolate(v.contiguous(), (gh,gw), mode="bilinear", align_corners=False)
                                      for v in field.split(1)])
                fused = fused + expanded
            fused = fused + cache.transpose(1,2).reshape(b,self.width,gh,gw)
            if return_state:
                next_state = {"cache":cache, "overview":context}
                if routed:
                    base_r = torch.zeros_like(sub_p) if state is None else LEAK * state["sub_r"]
                    base_th = torch.full_like(p[..., :1],THETA_BASE) if state is None else state["theta12"]
                    chosen_r = torch.where(valid[...,None], r3, LEAK * sub_r)
                    next_state.update(p=p, r=r, sub_p=sub_p, sub_r=put_cells(base_r,ids,chosen_r),
                                      theta12=put_cells(base_th,ids,torch.where(valid[...,None],theta3,gather_cells(base_th,ids))))
        if smooth:
            fused = fused + self.smoother(fused.contiguous())
        # Singleton interpolation matches the reference adjoint at crop boundaries.
        projected = self.p3_fusion(fused.contiguous())
        high = torch.cat([F.interpolate(v.contiguous(), local8.shape[-2:], mode="bilinear", align_corners=False)
                          for v in projected.split(1)])
        p3 = (local8 + high)[..., :math.ceil(h/8), :math.ceil(w/8)]
        p4 = self.p4_fusion(fused.contiguous())[..., :math.ceil(h/16), :math.ceil(w/16)]
        p5 = self.p5(p4)[..., :math.ceil(h/32), :math.ceil(w/32)]
        result = ((p3,p4,p5), info)
        return (*result, next_state) if return_state else result


class Detector(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unknown arm: {arm}")
        self.arm = arm
        self.backbone = Backbone(arm)
        self.head = BatchHead()

    def forward(self, image):
        pyramid, info = self.backbone.image_pyramid(image)
        return self.head(pyramid), info


def make_model(arm, seed=215):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return Detector(arm)


def salience_loss(info, targets, image_hw):
    """Per-image positive-normalized binary focal loss; valid centers win over ignored areas."""
    coarse, fine = info["logits_coarse"], info["logits_fine"]
    gh, gw = info["grid_hw"]
    if len(targets) != len(coarse):
        raise ValueError("Batch/target mismatch")
    y, x = torch.meshgrid(torch.arange(gh,device=coarse.device)*16,
                          torch.arange(gw,device=coarse.device)*16, indexing="ij")
    low = torch.stack((x,y),-1).reshape(-1,2)
    bounds = low.new_tensor([image_hw[1], image_hw[0]])
    high = torch.minimum(low+16, bounds)
    terms = []
    for c, f, target in zip(coarse, fine, targets, strict=True):
        boxes = target["boxes"].to(device=c.device, dtype=torch.float32)
        center = .5 * (boxes[:, :2] + boxes[:, 2:])
        ids = (center[:,1]/16).floor().long().clamp(0,gh-1)*gw + (center[:,0]/16).floor().long().clamp(0,gw-1)
        pos = torch.zeros_like(c).scatter_(0,ids,1.)
        ignore = target["ignore_boxes"].to(device=c.device, dtype=torch.float32)
        overlap = ((low[:,None] < ignore[None,:,2:]) & (high[:,None] > ignore[None,:,:2])).all(-1).any(-1)
        valid = (~overlap | pos.bool()) & (high > low).all(-1)
        logits = torch.stack((c,f))
        value = sigmoid_focal_loss(logits, pos.expand_as(logits), alpha=.25, gamma=2, reduction="none")
        terms.append((value * valid).sum() / (2 * pos.sum().clamp_min(1)))
    return torch.stack(terms).mean()
