"""Two cached stride-4/8 micro-blocks with a shared RGB tile LIF router."""

import torch
from torch import nn
from torch.nn import functional as F


class Shallow(nn.Module):
    TILE = 32
    BUCKETS = (0, 64, 128, 256, 512)

    def __init__(self, widths=(32, 64), theta=0.05, leak=0.75):
        super().__init__()
        if min(widths) <= 0 or not 0 < theta or not 0 <= leak < 1:
            raise ValueError("Invalid width or LIF constants")
        self.theta, self.leak = theta, leak
        self.conv1 = nn.Conv2d(3, widths[0], 3)
        self.conv2 = nn.Conv2d(widths[0], widths[1], 3)

    @staticmethod
    def _dense(conv, field):
        return F.relu(conv(F.pad(field, (1, 1, 1, 1))))

    @staticmethod
    def _read_tiles(field, ids, tile, halo):
        b, c, h, w = field.shape
        pitch = w + 2 * halo
        y, x = (ids // (w // tile)) * tile, (ids % (w // tile)) * tile
        offsets = torch.arange(tile + 2 * halo, device=field.device)
        address = (y * pitch + x)[..., None] + (
            offsets[:, None] * pitch + offsets[None, :]
        ).flatten()
        source = F.pad(field, (halo,) * 4) if halo else field
        return (
            source.flatten(2)
            .gather(2, address.flatten(1)[:, None].expand(-1, c, -1))
            .reshape(b, c, ids.shape[1], tile + 2 * halo, tile + 2 * halo)
            .transpose(1, 2)
        )

    @staticmethod
    def _write_tiles(cache, updates, ids, valid, tile):
        b, c, h, w = cache.shape
        k = ids.shape[1]
        y, x = (ids // (w // tile)) * tile, (ids % (w // tile)) * tile
        offset = torch.arange(tile, device=cache.device)
        address = (y * w + x)[..., None] + (
            offset[:, None] * w + offset[None, :]
        ).flatten()
        address = address.flatten(1)
        # Invalid patch values go to disjoint scratch addresses outside the cache.
        address = torch.where(
            valid.repeat_interleave(tile * tile, 1),
            address,
            h * w + torch.arange(k * tile * tile, device=cache.device),
        )
        value = updates.transpose(1, 2).reshape(b, c, -1).to(dtype=cache.dtype)
        return (
            F.pad(cache.flatten(2), (0, k * tile * tile))
            .scatter(2, address[:, None].expand(-1, c, -1), value)[..., : h * w]
            .reshape_as(cache)
        )

    def _update(self, conv, field, cache, ids, valid, tile, dense_reference):
        if not ids.shape[1]:
            return cache
        if dense_reference:
            updates = self._read_tiles(self._dense(conv, field), ids, tile, halo=0)
        else:
            patch = self._read_tiles(field, ids, tile, halo=1)
            patch = torch.where(valid[..., None, None, None], patch, 0.0)
            b, k, c = patch.shape[:3]
            updates = F.relu(conv(patch.reshape(b * k, c, tile + 2, tile + 2)))
            updates = updates.reshape(b, k, updates.shape[1], tile, tile)
        return self._write_tiles(cache, updates, ids, valid, tile)

    def route_preview(self, rgb, state, route_hint=None):
        """Return the same membrane and active mask used by the selected bucket."""
        b, _, h, w = rgb.shape
        n = (h // self.TILE) * (w // self.TILE)
        observation = rgb if rgb.dtype == torch.float64 else rgb.float()
        pixels = (
            (observation - state["previous"])
            .reshape(b, 3, h // self.TILE, self.TILE, w // self.TILE, self.TILE)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(b, n, -1)
        )
        drive = pixels.gather(2, pixels.abs().argmax(2, keepdim=True)).squeeze(2)
        if route_hint is not None:
            if route_hint.shape != drive.shape:
                raise ValueError("Expected route_hint of shape B×tiles")
            drive = drive + route_hint.to(drive.dtype)
        membrane = self.leak * state["residual"] + drive
        return {"membrane": membrane, "active": membrane.abs() > state["threshold"]}

    def forward(
        self,
        rgb,
        state=None,
        k=512,
        threshold=None,
        *,
        dense_reference=False,
        route_hint=None,
        route_precomputed=None,
        host_capacity=None
    ):
        """Current threshold is supplied by the caller, then used next frame.

        State and routing are per image. A selected stage-2 output reads current
        stage-1 values only where stage 1 wrote, and frozen values elsewhere.
        dense_reference computes each whole level before keeping the same writes.
        k=None packs exact active patches; host_capacity avoids a second scalar sync.
        """
        b, c, h, w = rgb.shape
        if c != 3 or h % 32 or w % 32 or (k is not None and k not in self.BUCKETS):
            raise ValueError(
                "Expected B×3×H×W, spatial multiple of 32 and a supported bucket"
            )
        n = (h // 32) * (w // 32)
        capacity = None if k is None else min(k, n)
        observation = rgb if rgb.dtype == torch.float64 else rgb.float()
        if threshold is None:
            next_theta = (
                observation.new_full((b, n), self.theta)
                if state is None
                else state["threshold"]
            )
        else:
            next_theta = torch.as_tensor(
                threshold, device=rgb.device, dtype=observation.dtype
            )
            next_theta = next_theta.expand(b, n).clamp_min(
                torch.finfo(torch.float32).eps
            )
        if state is None:
            field1 = F.avg_pool2d(rgb, 4)
            c2 = self._dense(self.conv1, field1)
            c3 = self._dense(self.conv2, F.avg_pool2d(c2, 2))
            ids = torch.arange(n, device=rgb.device).expand(b, n)
            valid = torch.ones_like(ids, dtype=torch.bool)
            residual = observation.new_zeros(b, n)
            spikes = residual
            active = valid
        else:
            preview = (self.route_preview(rgb, state, route_hint) if route_precomputed is None
                       else route_precomputed)
            membrane, active = preview["membrane"], preview["active"]
            if k is None:
                if b != 1:
                    raise ValueError("exact overflow packing requires B=1")
                capacity = int(active.sum().item()) if host_capacity is None else int(host_capacity)
                if capacity < 0 or capacity > n:
                    raise ValueError("host_capacity outside physical tile range")
            theta = state["threshold"]
            if k == 0 or (k is None and capacity == 0):
                ids = torch.empty((b, 0), dtype=torch.long, device=rgb.device)
                valid = active[:, :0]
                spikes = torch.zeros_like(membrane)
                residual = membrane
                c2, c3 = state["c2"], state["c3"]
            else:
                ids = torch.argsort(
                    membrane.abs().masked_fill(~active, -torch.inf),
                    dim=1,
                    descending=True,
                    stable=True,
                )[:, :capacity]
                valid = active.gather(1, ids)
                transmitted = torch.zeros_like(active).scatter(1, ids, valid)
                spikes = torch.where(transmitted, membrane.sign(), 0.0)
                residual = membrane - spikes * theta
                c2 = self._update(
                    self.conv1,
                    F.avg_pool2d(rgb, 4),
                    state["c2"],
                    ids,
                    valid,
                    8,
                    dense_reference,
                )
                c3 = self._update(
                    self.conv2,
                    F.avg_pool2d(c2, 2),
                    state["c3"],
                    ids,
                    valid,
                    4,
                    dense_reference,
                )
        new_state = {
            "c2": c2,
            "c3": c3,
            "previous": observation.new_empty((0,)),
            "residual": residual,
            "threshold": next_theta,
        }
        info = {
            "indices": ids,
            "valid": valid,
            "spikes": spikes,
            "active": active,
            "dropped": active.sum(1) - valid.sum(1),
            "overflow": active.sum(1) > valid.sum(1),
            "exact_active_fallback": k is None,
            "executed_slots": ids.shape[1],
            "cold": state is None,
        }
        return c2, c3, new_state, info
