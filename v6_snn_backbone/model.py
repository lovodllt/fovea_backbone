"""Streaming V6 research prototype, 32-pixel physical tile.

No training or deployment performance claim. B=1; caller picks a fixed bucket
from route_preview. Overflow uses a dynamically sized exact-active pack outside the five static graphs.
"""

import torch
from torch import nn
from torch.nn import functional as F
from .shallow import Shallow


class SharedHead(nn.Module):
    def __init__(self, width, classes=10):
        super().__init__()
        self.tower = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.ReLU(),
        )
        self.cls = nn.Conv2d(width, classes, 3, padding=1)
        self.box = nn.Conv2d(width, 4, 3, padding=1)
        self.ctr = nn.Conv2d(width, 1, 3, padding=1)

    def forward(self, pyramid):
        result = []
        for feature, stride in zip(pyramid, (8, 16, 32)):
            b, _, h, w = feature.shape
            x = self.tower(feature)
            y, xx = torch.meshgrid(
                torch.arange(h, device=x.device),
                torch.arange(w, device=x.device),
                indexing="ij",
            )
            points = (
                torch.stack(((xx + 0.5) * stride, (y + 0.5) * stride), -1)
                .reshape(1, -1, 2)
                .expand(b, -1, -1)
            )
            ids = torch.arange(h * w, device=x.device).expand(b, -1)
            result.append(
                {
                    "cls": self.cls(x).flatten(2).transpose(1, 2),
                    "box": (F.softplus(self.box(x).float()) * stride)
                    .flatten(2)
                    .transpose(1, 2),
                    "ctr": self.ctr(x).flatten(1),
                    "points": points.float(),
                    "canonical_ids": ids,
                    "valid": torch.ones_like(ids, dtype=torch.bool),
                    "grid_hw": (h, w),
                }
            )
        return result


class Model(nn.Module):
    """Input float B1 RGB BCHW, range/normalization fixed by caller across frames.

    Spatial H,W must be multiples of 32; decoded boxes are in padded input
    pixel xyxy coordinates. `route_preview` is device-only, mutates no state,
    and returns a count for the caller's graph/bucket dispatch. Cold frame is
    dense. A saturated bucket reports `dropped` and defers it in LIF state.
    """

    BUCKETS = (0, 64, 128, 256, 512)

    def __init__(self, width=64, heads=4, theta=0.05):
        super().__init__()
        self.shallow = Shallow(widths=(32, 64), theta=theta)
        self.p3 = nn.Identity() if width == 64 else nn.Conv2d(64, width, 1)
        self.in16 = nn.Linear(64, width)
        self.self16 = nn.MultiheadAttention(width, heads, batch_first=True)
        self.cross16 = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm16 = nn.LayerNorm(width)
        self.in32 = nn.Linear(width, width)
        self.self32 = nn.MultiheadAttention(width, heads, batch_first=True)
        self.cross32 = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm32 = nn.LayerNorm(width)
        self.head = SharedHead(width)
        self.theta = theta
        self.register_buffer(
            "neighbor_dy",
            torch.tensor((-1, -1, -1, 0, 0, 0, 1, 1, 1)),
            persistent=False,
        )
        self.register_buffer(
            "neighbor_dx",
            torch.tensor((-1, 0, 1, -1, 0, 1, -1, 0, 1)),
            persistent=False,
        )
        self.register_buffer("tile_xy", torch.arange(4), persistent=False)

    @staticmethod
    def _gather(field, ids):
        return field.gather(1, ids[..., None].expand(-1, -1, field.shape[-1]))

    @staticmethod
    def _write(cache, ids, values, valid):
        # Valid IDs are unique. Invalid slots write only their own scratch cell.
        b, n, c = cache.shape
        k = ids.shape[1]
        scratch = torch.arange(k, device=ids.device)[None, :] + n
        address = torch.where(valid, ids, scratch.expand(b, -1))
        padded = F.pad(cache, (0, 0, 0, k))
        return padded.scatter(
            1, address[..., None].expand(-1, -1, c), values.to(dtype=cache.dtype)
        )[:, :n]

    def _neighbors(self, field, ids, height, width):
        """Gather exactly 3x3 addresses per requested tile; zero outside image."""
        y, x = ids // width, ids % width
        dy, dx = self.neighbor_dy, self.neighbor_dx
        yy, xx = y[..., None] + dy, x[..., None] + dx
        inside = (yy >= 0) & (yy < height) & (xx >= 0) & (xx < width)
        flat = yy.clamp(0, height - 1) * width + xx.clamp(0, width - 1)
        b, k = ids.shape
        values = field.gather(
            1, flat.flatten(1)[..., None].expand(-1, -1, field.shape[-1])
        )
        return values.reshape(b, k, 9, -1) * inside[..., None].to(field.dtype)

    def fast_step(self, image, state=None):
        """1/16 grayscale translation search; center wins ties, no host sync."""
        low = F.avg_pool2d(image.float(), 16).mean(1, keepdim=True)
        b, _, lh, lw = low.shape
        n = (lh // 2) * (lw // 2)
        if state is None:
            return {
                "low": low,
                "aligned_residual": low.new_zeros(b, 1, lh, lw),
                "shift_index": torch.zeros(b, dtype=torch.long, device=image.device),
            }
        prev = state["low"]
        # Fixed candidate order gives deterministic center-first ties.
        shifts = (
            (0, 0),
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 1),
        )
        padded = F.pad(prev, (1, 1, 1, 1))
        support = F.pad(torch.ones_like(prev), (1, 1, 1, 1))
        aligned, masks, costs = [], [], []
        for dy, dx in shifts:
            source = padded[..., 1 + dy : 1 + dy + lh, 1 + dx : 1 + dx + lw]
            mask = support[..., 1 + dy : 1 + dy + lh, 1 + dx : 1 + dx + lw]
            aligned.append(source)
            masks.append(mask)
            costs.append(
                ((low - source).abs() * mask).sum((-1, -2, -3))
                / mask.sum((-1, -2, -3)).clamp_min(1)
            )
        choice = torch.stack(costs, 1).argmin(1)
        selector = choice[:, None, None, None, None].expand(-1, 1, 1, lh, lw)
        chosen = torch.stack(aligned, 1).gather(1, selector).squeeze(1)
        mask = torch.stack(masks, 1).gather(1, selector).squeeze(1)
        return {
            "low": low,
            "aligned_residual": (low - chosen) * mask,
            "shift_index": choice,
        }

    def route_preview(self, image, state=None, fast=None):
        """Low-resolution compensated route; no full-resolution difference scan."""
        b, c, h, w = image.shape
        if b < 1 or (state is not None and b != 1) or c != 3 or h % 32 or w % 32:
            raise ValueError(
                "expected RGB with spatial multiples of 32; streaming state requires B1"
            )
        fast = self.fast_step(image, state) if fast is None else fast
        n = (h // 32) * (w // 32)
        if state is None:
            active = torch.ones((b, n), device=image.device, dtype=torch.bool)
            return {
                **fast,
                "active": active,
                "active_count": active.sum(1),
                "threshold": fast["low"].new_full((b, n), self.theta),
                "membrane": fast["low"].new_zeros((b, n)),
            }
        residual = fast["aligned_residual"].reshape(b, 1, h // 32, 2, w // 32, 2)
        residual = residual.permute(0, 2, 4, 1, 3, 5).reshape(b, n, 4)
        drive = residual.gather(2, residual.abs().argmax(2, keepdim=True)).squeeze(2)
        theta = self.theta * (1 + 0.5 * state["heat"].detach())
        membrane = self.shallow.leak * state["shallow"]["residual"] + drive
        active = membrane.abs() > theta
        return {
            **fast,
            "active": active,
            "active_count": active.sum(1),
            "threshold": theta,
            "membrane": membrane,
        }

    def step(
        self, image, state=None, bucket=512, preview=None, *, return_features=False, host_capacity=None
    ):
        if bucket is not None and bucket not in self.BUCKETS:
            raise ValueError("bucket must be 0, 64, 128, 256 or 512")
        preview = self.route_preview(image, state) if preview is None else preview
        b, _, h, w = image.shape
        cold = state is None
        shstate = None if cold else dict(state["shallow"])
        if not cold:
            shstate["threshold"] = preview["threshold"]
        c2, c3, shstate, info = self.shallow(
            image,
            shstate,
            k=bucket,
            threshold=None if cold else preview["threshold"],
            route_precomputed=None if cold else preview,
            host_capacity=host_capacity,
        )
        th, tw = h // 32, w // 32
        w16, h16 = w // 16, h // 16
        n16, n32 = h16 * w16, th * tw
        if cold:
            mem16 = c3.new_zeros((b, n16, self.in16.out_features))
            mem32 = c3.new_zeros((b, n32, self.in16.out_features))
        else:
            mem16, mem32 = state["memory16"], state["memory32"]
        ids, valid = info["indices"], info["valid"]
        k = ids.shape[1]
        if k:
            y, x = ids // tw, ids % tw
            base = y * 2 * w16 + x * 2
            offsets = torch.stack(
                (
                    self.tile_xy[0],
                    self.tile_xy[1],
                    self.tile_xy[0] + w16,
                    self.tile_xy[1] + w16,
                )
            )
            ids16 = (base[..., None] + offsets).reshape(b, k * 4)
            valid16 = valid[..., None].expand(-1, -1, 4).reshape(b, k * 4)
            # Only four stride-16 cells inside each active 32px tile are read.
            yy = y[..., None, None] * 4 + self.tile_xy[None, None, :, None]
            xx = x[..., None, None] * 4 + self.tile_xy[None, None, None, :]
            c3ids = (yy * (w // 8) + xx).reshape(b, k * 16)
            patch = self._gather(c3.flatten(2).transpose(1, 2), c3ids)
            patch = patch.reshape(b, k, 4, 4, -1).permute(0, 1, 2, 4, 3)
            patch = patch.reshape(b * k, 4, -1, 4).permute(0, 2, 1, 3)
            pooled = F.avg_pool2d(patch, 2).flatten(2).transpose(1, 2)
            x16 = self.in16(pooled)
            previous16 = self._gather(mem16, ids16).reshape(b * k, 4, -1)
            z = x16 + self.self16(x16, x16, x16, need_weights=False)[0]
            z = self.norm16(
                z + self.cross16(z, previous16, previous16, need_weights=False)[0]
            )
            mem16 = self._write(mem16, ids16, z.reshape(b, k * 4, -1), valid16)
            x32 = self.in32(z.mean(1)).reshape(b, k, -1)
            local32 = self._neighbors(mem32, ids, th, tw).reshape(b * k, 9, -1)
            # Current active tiles communicate with one another in this frame.
            # An extra sentinel is unmasked only for all-padding batches.
            sentinel = x32.new_zeros((b, 1, x32.shape[-1]))
            keys = torch.cat((x32, sentinel), dim=1)
            key_padding = torch.cat((~valid, valid.any(dim=1, keepdim=True)), dim=1)
            self_update = self.self32(x32, keys, keys, key_padding_mask=key_padding,
                                      need_weights=False)[0]
            q = (x32 + self_update).reshape(b * k, 1, -1)
            z32 = self.norm32(q + self.cross32(q, local32, local32, need_weights=False)[0])
            mem32 = self._write(mem32, ids, z32.reshape(b, k, -1), valid)
        if isinstance(self.p3, nn.Identity):
            p3 = c3
        elif cold:
            p3 = self.p3(c3)
        elif not k:
            p3 = state['p3']
        else:
            # Project selected P3 tile cores only, then update their cache.
            c3patch = self._gather(c3.flatten(2).transpose(1, 2), c3ids)
            projected = self.p3(c3patch.reshape(b*k, 4, 4, 64).permute(0,3,1,2))
            projected = projected.permute(0,2,3,1).reshape(b, k*16, -1)
            oldp3 = state['p3'].flatten(2).transpose(1, 2)
            valid3 = valid[..., None].expand(-1, -1, 16).reshape(b, k*16)
            p3 = self._write(oldp3, c3ids, projected, valid3).transpose(1,2).reshape_as(state['p3'])
        p4 = mem16.transpose(1, 2).reshape(b, -1, h16, w16)
        p5 = mem32.transpose(1, 2).reshape(b, -1, th, tw)
        heat = mem32.float().square().mean(-1).sqrt().clamp(0, 1)
        next_state = {
            "shallow": shstate,
            "low": preview["low"],
            "heat": heat,
            "memory16": mem16,
            "memory32": mem32,
            "p3": p3,
        }
        diagnostics = {
            "active": info["active"],
            "active_count": info["active"].sum(1),
            "indices": ids,
            "valid": valid,
            "spikes": info["spikes"],
            "dropped": info["dropped"],
            "overflow": info["dropped"] > 0,
            "overflow_policy": "exact_active_pack_for_overflow",
            "executed_slots": info["executed_slots"],
            "motion_hint": preview["aligned_residual"],
            "shift_index": preview["shift_index"],
            "threshold_used": preview.get("threshold"),
            "cold": cold,
            "bucket": bucket,
        }
        if return_features:
            return (p3, p4, p5), next_state, diagnostics
        return self.head((p3, p4, p5)), next_state, diagnostics

    forward = step
