"""V3 pretrained ConvNeXt and causal event/continuous multi-scale fields."""

import hashlib
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import convnext_tiny
from torchvision.ops import StochasticDepth, sigmoid_focal_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backbone import FoveaBackbone, GlobalBlock
from v2.model import gather_cells, put_cells, integrate

WEIGHT_SHA = "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d"
DEFAULT_WEIGHTS = (
    Path.home() / ".cache/torch/hub/checkpoints/convnext_tiny-983f1562.pth"
)
ARMS = ("full_high", "full_low", "continuous", "event")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def support(rects, h, w, stride, dtype, device):
    """Fraction of each stride-cell covered by actual input pixels."""
    r = rects.to(device=device, dtype=torch.float32)
    y = torch.arange(h, device=device, dtype=torch.float32) * stride
    x = torch.arange(w, device=device, dtype=torch.float32) * stride
    dx = (
        torch.minimum(x[None, :] + stride, r[:, 2, None])
        - torch.maximum(x[None, :], r[:, 0, None])
    ).clamp(0, stride)
    dy = (
        torch.minimum(y[None, :] + stride, r[:, 3, None])
        - torch.maximum(y[None, :], r[:, 1, None])
    ).clamp(0, stride)
    return (dy[:, :, None] * dx[:, None, :] / stride**2).to(dtype)[:, None]


def bins(field, weights):
    """Area-weighted adaptive 4x8 pooling, preserving empty-bin masks."""
    h, w = field.shape[-2:]
    if h % 4 == 0 and w % 8 == 0:
        kernel = (h // 4, w // 8)
        den = F.avg_pool2d(weights, kernel)
        num = F.avg_pool2d(field * weights, kernel)
        return num / den.clamp_min(1e-6), den > 0
    values = []
    mask = []
    for i in range(4):
        for j in range(8):
            y0 = i * h // 4
            y1 = ((i + 1) * h + 3) // 4
            x0 = j * w // 8
            x1 = ((j + 1) * w + 7) // 8
            wt = weights[..., y0:y1, x0:x1]
            den = wt.sum((-2, -1))
            v = (field[..., y0:y1, x0:x1] * wt).sum((-2, -1)) / den.clamp_min(1e-6)
            values.append(v)
            mask.append(den > 0)
    return torch.stack(values, -1).reshape(
        field.shape[0], field.shape[1], 4, 8
    ), torch.stack(mask, -1).reshape(field.shape[0], 1, 4, 8)


def interpolate_masked(x, mask, size):
    m = mask.to(x.dtype)
    numerator = F.interpolate(x * m, size, mode="bilinear", align_corners=False)
    denom = F.interpolate(m, size, mode="bilinear", align_corners=False)
    return torch.where(
        denom > 0, numerator / denom.clamp_min(1e-6), torch.zeros_like(numerator)
    )


class Salience(nn.Module):
    def __init__(self):
        super().__init__()

        def head():
            return nn.Sequential(
                nn.Conv2d(192, 32, 3, padding=1, groups=32),
                nn.GELU(),
                nn.Conv2d(32, 1, 1),
            )

        self.coarse = head()
        self.fine = head()
        for m in (self.coarse[-1], self.fine[-1]):
            nn.init.normal_(m.weight, std=0.015)
            nn.init.constant_(m.bias, math.log(0.1 / 0.9))

    def forward(self, c3, grid, subweight):
        coarse = self.coarse(grid).flatten(1).float()
        fine = self.fine(c3).float()
        b, _, h, w = fine.shape
        fine = (
            fine.reshape(b, 1, h // 2, 2, w // 2, 2)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(b, -1, 4)
        )
        return (
            coarse,
            (fine * subweight).sum(-1) / subweight.sum(-1).clamp_min(1e-6),
            fine,
        )


class Backbone(nn.Module):
    def __init__(self, arm, fpn_width=128, k=256, weights_path=None):
        super().__init__()
        if arm not in ARMS or fpn_width not in (128, 256) or k not in (256, 512):
            raise ValueError("invalid V3 configuration")
        path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS
        if sha(path) != WEIGHT_SHA:
            raise ValueError("official ConvNeXt weight SHA mismatch")
        model = convnext_tiny(weights=None)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint, strict=True)
        for m in model.modules():
            if isinstance(m, StochasticDepth):
                m.p = 0.0
        self.arm, self.k, self.fpn_width = arm, k, fpn_width
        self.width = 192
        self.features = (
            model.features
            if arm.startswith("full_")
            else nn.Sequential(*list(model.features.children())[:4])
        )
        self.grid = nn.Conv2d(192, 192, 3, stride=2, padding=1)
        self.salience_head = Salience()
        if not arm.startswith("full_"):
            self.blocks = nn.ModuleList(GlobalBlock(192, 3) for _ in range(8))
            self.feedback = nn.Linear(192, 1)
            nn.init.normal_(self.feedback.weight, std=0.001)
            nn.init.zeros_(self.feedback.bias)
            self.sub_projection = nn.Linear(192, 192, bias=False)
            self.overview_projection = nn.Linear(192, 192, bias=False)
            self.smoother = nn.Conv2d(192, 192, 3, padding=1, groups=192, bias=False)
            nn.init.zeros_(self.smoother.weight)
            self.to_c4 = nn.Conv2d(192, 384, 1)
            self.to_c5 = nn.Sequential(
                nn.Conv2d(384, 384, 3, stride=2, padding=1, groups=384),
                nn.Conv2d(384, 768, 1),
            )
        # Separate deterministic initialization keeps FPN identical across branches.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(215)
            self.lateral = nn.ModuleList(
                nn.Conv2d(c, fpn_width, 1) for c in (192, 384, 768)
            )
            self.output = nn.ModuleList(
                nn.Conv2d(fpn_width, fpn_width, 3, padding=1) for _ in range(3)
            )
        self.pretrained_info = {
            "file_sha256": WEIGHT_SHA,
            "strict_state_keys": len(checkpoint),
            "reused_feature_keys": len(self.features.state_dict()),
            "official_feature_keys": sum(k.startswith("features.") for k in checkpoint),
            "scope": "official feature weights; shallow shared, full also uses pretrained deep stages",
        }

    def pretrained_parameters(self):
        """Only parameters from the pretrained feature path used by this arm."""
        return self.features.parameters()

    def shallow(self, image):
        if (
            image.ndim != 4
            or image.shape[1] != 3
            or image.shape[-2] % 32
            or image.shape[-1] % 32
        ):
            raise ValueError("expected B3HW padded to 32")
        x = self.features[0](image)
        c2 = self.features[1](x)
        c3 = self.features[3](self.features[2](c2))
        return c2, c3

    def deep(self, shallow, valid_rects, state=None, return_state=False):
        c2, c3 = shallow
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
        wt = support(rect, gh, gw, 16, c3.dtype, c3.device)
        info = {"grid_hw": (gh, gw), "valid_rects": rect, "support": wt}
        if self.arm.startswith("full_") and not self.training:
            c4 = self.features[5](self.features[4](c3))
            c5 = self.features[7](self.features[6](c4))
            info.update(
                indices=torch.empty((b, 0), device=c3.device, dtype=torch.long),
                valid=torch.empty((b, 0), device=c3.device, dtype=torch.bool),
            )
            result = (c3, c4, c5, info)
            return (*result, {}) if return_state else result
        grid = self.grid(c3)
        weight8 = support(rect, h8, w8, 8, grid.dtype, grid.device)
        subweight = (
            weight8.reshape(b, 1, gh, 2, gw, 2)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(b, n, 4)
        )
        coarse, fine, sub = self.salience_head(c3, grid, subweight)
        info.update(logits_coarse=coarse, logits_fine=fine)
        if self.arm.startswith("full_"):
            c4 = self.features[5](self.features[4](c3))
            c5 = self.features[7](self.features[6](c4))
            info.update(
                indices=torch.empty((b, 0), device=c3.device, dtype=torch.long),
                valid=torch.empty((b, 0), device=c3.device, dtype=torch.bool),
            )
            result = (c3, c4, c5, info)
            return (*result, {}) if return_state else result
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
        for block in self.blocks:
            seq = block(seq, keys)
        context = seq[:, :32] * cmask.flatten(1)[..., None]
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
        proposal = refined + self.sub_projection(detail)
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
        c4 = self.to_c4(fused)
        c5 = self.to_c5(c4)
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
        result = (c3, c4, c5, info)
        if not return_state:
            return result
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
        return (*result, next_state)

    def fpn(self, features):
        c3, c4, c5 = features
        p5 = self.lateral[2](c5)
        p4 = self.lateral[1](c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest")
        p3 = self.lateral[0](c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        return tuple(
            layer(x) for layer, x in zip(self.output, (p3, p4, p5), strict=True)
        )

    def forward(self, image, valid_rects, state=None, return_state=False):
        result = self.deep(self.shallow(image), valid_rects, state, return_state)
        pyramid = self.fpn(result[:3])
        return (pyramid, *result[3:])


def salience_loss(info, targets, image_hw):
    coarse, fine = info["logits_coarse"], info["logits_fine"]
    gh, gw = info["grid_hw"]
    rect = info["valid_rects"]
    device = coarse.device
    y, x = torch.meshgrid(
        torch.arange(gh, device=device) * 16,
        torch.arange(gw, device=device) * 16,
        indexing="ij",
    )
    low = torch.stack((x, y), -1).reshape(-1, 2)
    terms = []
    for i, (c, f, target) in enumerate(zip(coarse, fine, targets, strict=True)):
        boxes = target["boxes"].to(device=device, dtype=torch.float32)
        ctr = target.get("centers")
        if ctr is None:
            ctr = (boxes[:, :2] + boxes[:, 2:]) / 2
        else:
            ctr = ctr.to(device=device, dtype=torch.float32)
        inside = (
            (ctr[:, 0] >= rect[i, 0])
            & (ctr[:, 0] < rect[i, 2])
            & (ctr[:, 1] >= rect[i, 1])
            & (ctr[:, 1] < rect[i, 3])
        )
        ctr = ctr[inside]
        ids = (ctr[:, 1] / 16).floor().long().clamp(0, gh - 1) * gw + (
            ctr[:, 0] / 16
        ).floor().long().clamp(0, gw - 1)
        pos = torch.zeros_like(c).scatter_(0, ids, 1.0)
        ignore = target["ignore_boxes"].to(device=device, dtype=torch.float32)
        high = low + 16
        overlap = (
            (
                (low[:, None] < ignore[None, :, 2:])
                & (high[:, None] > ignore[None, :, :2])
            )
            .all(-1)
            .any(-1)
        )
        valid = (info["support"][i, 0].flatten() > 0) & (~overlap | pos.bool())
        values = sigmoid_focal_loss(
            torch.stack((c, f)),
            pos.expand(2, -1),
            alpha=0.25,
            gamma=2,
            reduction="none",
        )
        terms.append((values * valid).sum() / (2 * pos.sum().clamp_min(1)))
    return torch.stack(terms).mean()
