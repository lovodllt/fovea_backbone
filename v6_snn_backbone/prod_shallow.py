"""Six independently cached residual convolutions for 32-pixel Tile-LIF."""

import torch
from torch import nn
from torch.nn import functional as F


class Residual(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3)
        self.extra = cout - cin

    def forward(self, x, dense=False):
        core = x if dense else x[..., 1:-1, 1:-1]
        residual = F.pad(core, (0, 0, 0, 0, 0, self.extra)) if self.extra else core
        return F.relu(self.conv(F.pad(x, (1, 1, 1, 1)) if dense else x) + residual)


class ProdShallow(nn.Module):
    TILE = 32
    BUCKETS = (0, 64, 128, 256, 512)

    def __init__(self, widths=(96, 192), theta=0.05, leak=0.75):
        super().__init__()
        self.theta, self.leak = theta, leak
        a, b = widths
        if a < 3 or b < a:
            raise ValueError("Expected increasing shallow widths")
        self.blocks2 = nn.ModuleList((Residual(3, a), Residual(a, a), Residual(a, a)))
        self.blocks3 = nn.ModuleList((Residual(a, b), Residual(b, b), Residual(b, b)))

    def route_preview(self, rgb, state, route_hint=None):
        x = rgb if rgb.dtype == torch.float64 else rgb.float()
        observation = F.avg_pool2d(x, 32)
        drive = (observation - state["previous"]).mean(1).flatten(1)
        if route_hint is not None:
            if route_hint.shape != drive.shape:
                raise ValueError("Expected B × tiles hint")
            drive = drive + route_hint.to(drive.dtype)
        membrane = self.leak * state["residual"] + drive
        return {"membrane": membrane, "active": membrane.abs() > state["threshold"]}

    @staticmethod
    def _addresses(ids, valid, h, w, tile):
        offsets = torch.arange(-1, tile + 1, device=ids.device)
        y = (ids // (w // tile))[..., None, None] * tile + offsets[:, None]
        x = (ids % (w // tile))[..., None, None] * tile + offsets[None, :]
        inside = (
            (y >= 0) & (y < h) & (x >= 0) & (x < w) & valid[..., None, None]
        ).flatten(1)
        halo = (y.clamp(0, h - 1) * w + x.clamp(0, w - 1)).flatten(1)
        core = (y[..., 1:-1, :] * w + x[..., :, 1:-1]).flatten(1)
        mask = valid.repeat_interleave(tile * tile, dim=1)
        core = torch.where(
            mask, core, h * w + torch.arange(core.shape[1], device=ids.device)
        )
        return halo, inside, core

    @staticmethod
    def _dense_stage(layers, field):
        outputs = []
        for block in layers:
            field = block(field, dense=True)
            outputs.append(field)
        return tuple(outputs)

    def _stage(self, layers, field, old, ids, valid, tile, dense_reference):
        b, _, h, w = field.shape
        halo, inside, core = self._addresses(ids, valid, h, w, tile)
        k = ids.shape[1]
        if dense_reference:
            mask = torch.zeros(
                (b, h // tile * w // tile), device=ids.device, dtype=torch.bool
            ).scatter(1, ids, valid)
            mask = (
                mask.reshape(b, h // tile, w // tile)
                .repeat_interleave(tile, 1)
                .repeat_interleave(tile, 2)
            )
        outputs = []
        for block, cached in zip(layers, old, strict=True):
            if dense_reference:
                field = torch.where(
                    mask[:, None], block(field, dense=True).to(cached.dtype), cached
                )
            else:
                c = field.shape[1]
                patch = field.flatten(2).gather(2, halo[:, None].expand(-1, c, -1))
                patch = torch.where(inside[:, None], patch, 0.0).reshape(
                    b, c, k, tile + 2, tile + 2
                )
                patch = patch.transpose(1, 2).reshape(b * k, c, tile + 2, tile + 2)
                update = block(patch).to(cached.dtype)
                channels = update.shape[1]
                value = (
                    update.reshape(b, k, channels, tile * tile)
                    .transpose(1, 2)
                    .flatten(2)
                )
                field = (
                    F.pad(cached.flatten(2), (0, k * tile * tile))
                    .scatter(2, core[:, None].expand(-1, channels, -1), value)[
                        ..., : h * w
                    ]
                    .reshape(b, channels, h, w)
                )
            outputs.append(field)
        return tuple(outputs)

    def forward(
        self,
        rgb,
        state=None,
        k=512,
        threshold=None,
        *,
        route_precomputed=None,
        host_capacity=None,
        route_hint=None,
        dense_reference=False
    ):
        b, c, h, w = rgb.shape
        if c != 3 or h % 32 or w % 32 or (k is not None and k not in self.BUCKETS):
            raise ValueError("Expected spatial multiples of 32 and a supported bucket")
        n = (h // 32) * (w // 32)
        low = F.avg_pool2d(rgb if rgb.dtype == torch.float64 else rgb.float(), 32)
        previous_threshold = (
            low.new_full((b, n), self.theta) if state is None else state["threshold"]
        )
        theta = (
            previous_threshold
            if threshold is None
            else torch.as_tensor(threshold, device=rgb.device, dtype=low.dtype)
            .expand(b, n)
            .clamp_min(torch.finfo(low.dtype).eps)
        )
        if state is None:
            blocks2 = self._dense_stage(self.blocks2, F.avg_pool2d(rgb, 4))
            blocks3 = self._dense_stage(self.blocks3, F.avg_pool2d(blocks2[-1], 2))
            ids = torch.arange(n, device=rgb.device).expand(b, -1)
            active = valid = torch.ones_like(ids, dtype=torch.bool)
            residual = spikes = low.new_zeros(b, n)
        else:
            preview = (
                self.route_preview(rgb, state, route_hint)
                if route_precomputed is None
                else route_precomputed
            )
            active, membrane = preview["active"], preview["membrane"]
            if k is None:
                capacity = (
                    int(active.sum(1).amax().item())
                    if host_capacity is None
                    else int(host_capacity)
                )
                if not 0 <= capacity <= n:
                    raise ValueError("Host capacity outside tile grid")
            else:
                capacity = min(k, n)
            if capacity:
                ids = torch.argsort(
                    membrane.abs().masked_fill(~active, -torch.inf),
                    dim=1,
                    descending=True,
                    stable=True,
                )[:, :capacity]
                valid = active.gather(1, ids)
                transmitted = torch.zeros_like(active).scatter(1, ids, valid)
                blocks2 = self._stage(
                    self.blocks2,
                    F.avg_pool2d(rgb, 4),
                    state["blocks2"],
                    ids,
                    valid,
                    8,
                    dense_reference,
                )
                blocks3 = self._stage(
                    self.blocks3,
                    F.avg_pool2d(blocks2[-1], 2),
                    state["blocks3"],
                    ids,
                    valid,
                    4,
                    dense_reference,
                )
            else:
                ids = torch.empty((b, 0), device=rgb.device, dtype=torch.long)
                valid = active[:, :0]
                transmitted = torch.zeros_like(active)
                blocks2, blocks3 = state["blocks2"], state["blocks3"]
            spikes = torch.where(transmitted, membrane.sign(), 0.0)
            residual = membrane - spikes * previous_threshold
        dropped = active.sum(1) - valid.sum(1)
        c2, c3 = blocks2[-1], blocks3[-1]
        next_state = dict(
            c2=c2,
            c3=c3,
            blocks2=blocks2,
            blocks3=blocks3,
            previous=low,
            residual=residual,
            threshold=theta,
        )
        return (
            c2,
            c3,
            next_state,
            dict(
                indices=ids,
                valid=valid,
                active=active,
                spikes=spikes,
                dropped=dropped,
                overflow=dropped > 0,
                executed_slots=ids.shape[1],
                exact_active_fallback=k is None,
                cold=state is None,
            ),
        )


Shallow = ProdShallow
