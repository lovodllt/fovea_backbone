"""Static CMAP region addresses, conditional support and structured feedback."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .dynamic import OFFSETS


TILE_SIZE = 4
SLOTS = 2
TILE_OFFSETS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
CANDIDATES = len(TILE_OFFSETS) * SLOTS
CELLS = TILE_SIZE**2
REGION_DIM = 8
STRUCT_DIM = 4 * (1 + REGION_DIM)
MIN_AREA = 1e-12


def _reduction_dtype(x):
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def _tile_shape(height, width):
    return (height + TILE_SIZE - 1) // TILE_SIZE, (width + TILE_SIZE - 1) // TILE_SIZE


def _tiles(x):
    """B,C,H,W to B,tiles_y,tiles_x,16,C, zero-padding partial cores."""
    batch, channels, height, width = x.shape
    tile_y, tile_x = _tile_shape(height, width)
    if height % TILE_SIZE or width % TILE_SIZE:
        x = F.pad(x, (0, tile_x * TILE_SIZE - width, 0, tile_y * TILE_SIZE - height))
    return (x.reshape(batch, channels, tile_y, TILE_SIZE, tile_x, TILE_SIZE)
            .permute(0, 2, 4, 3, 5, 1).reshape(batch, tile_y, tile_x, CELLS, channels))


def _grid(x, height, width):
    batch, tile_y, tile_x, _, channels = x.shape
    x = (x.reshape(batch, tile_y, tile_x, TILE_SIZE, TILE_SIZE, channels)
         .permute(0, 5, 1, 3, 2, 4).reshape(batch, channels, tile_y * TILE_SIZE, tile_x * TILE_SIZE))
    return x[..., :height, :width]


def _tile_neighbors(regions):
    """Shift each tile's slot vector into the nine source-core views."""
    batch, tile_y, tile_x, slots, channels = regions.shape
    tiled = regions.permute(0, 3, 4, 1, 2).reshape(batch, slots * channels, tile_y, tile_x)
    shifted = F.unfold(tiled, 3, padding=1).reshape(batch, slots, channels, 9, tile_y, tile_x)
    return shifted.permute(0, 4, 5, 3, 1, 2).reshape(batch, tile_y, tile_x, slots * 9, channels)


def _tile_accumulate(contributions):
    """Transpose the same nine shifts, summing each slot's incoming tile contributions."""
    batch, tile_y, tile_x, _, slots, channels = contributions.shape
    cols = contributions.permute(0, 4, 5, 3, 1, 2).reshape(batch, slots * channels * 9, tile_y * tile_x)
    value = F.fold(cols, (tile_y, tile_x), 3, padding=1)
    return value.reshape(batch, slots, channels, tile_y, tile_x).permute(0, 3, 4, 1, 2)


def _normalize(numerator, denominator, *, minimum=0.0):
    valid = denominator > minimum
    safe = torch.where(valid, denominator, 1.0)
    return torch.where(valid, numerator / safe, 0.0)


def bounded_mass(source_mass):
    """Fixed beta=1 bias for non-ledger uses of source mass."""
    return (source_mass - 1) / (source_mass + 1)


def _same_core_pairs():
    cell = torch.arange(CELLS)
    y, x = cell // TILE_SIZE, cell % TILE_SIZE
    offsets = torch.tensor(OFFSETS)
    dy, dx = offsets[:, 0], offsets[:, 1]
    ny, nx = y[:, None] + dy, x[:, None] + dx
    inside = (ny >= 0) & (ny < TILE_SIZE) & (nx >= 0) & (nx < TILE_SIZE)
    other = torch.where(inside, ny * TILE_SIZE + nx, cell[:, None])
    return other, inside


def same_core_mask(valid, *, local=None):
    """Geometric B-broadcastable 1,9,H,W mask in dynamic.OFFSETS order."""
    height, width = valid.shape[-2:]
    tile_y, tile_x = _tile_shape(height, width)
    if local is None:
        _, inside = _same_core_pairs()
        local = inside.to(valid.device)
    tiled = local[None, None, None].expand(1, tile_y, tile_x, -1, -1)
    return _grid(tiled, height, width)


def _quadrants():
    """Bilinear soft quadrants from normalized cell centers in each 12x12 window."""
    pos = torch.arange(CELLS, dtype=torch.float64)
    y, x = torch.floor(pos / TILE_SIZE), pos % TILE_SIZE
    offsets = torch.tensor(TILE_OFFSETS).repeat_interleave(SLOTS, dim=0)
    v = (y[:, None] + 0.5 - TILE_SIZE * offsets[:, 0]) / (3 * TILE_SIZE) + 1 / 3
    u = (x[:, None] + 0.5 - TILE_SIZE * offsets[:, 1]) / (3 * TILE_SIZE) + 1 / 3
    return torch.stack(((1 - v) * (1 - u), (1 - v) * u, v * (1 - u), v * u), dim=-1)


class FixedRegionSupport(nn.Module):
    """Share one module per scale so successive summaries share a feature basis."""

    def __init__(self, channels):
        super().__init__()
        self.node_projection = nn.Conv2d(2 * channels, REGION_DIM, 1)
        self.compatibility = nn.Linear(STRUCT_DIM, REGION_DIM, bias=False)
        self.unknown_score = nn.Conv2d(REGION_DIM, 1, 1)
        self.feedback = nn.Linear(STRUCT_DIM, 32, bias=False)
        slot_encoding = torch.tensor([1, -1], dtype=torch.float64)[:, None].expand(-1, REGION_DIM).clone()
        self.register_buffer("slot_encoding", slot_encoding, persistent=False)
        self.register_buffer("quadrants", _quadrants(), persistent=False)
        self.register_buffer("tile_offsets", torch.tensor(TILE_OFFSETS), persistent=False)
        neighbor_index, same_core = _same_core_pairs()
        pair_index = torch.arange(CELLS)[:, None] * CELLS + neighbor_index
        self.register_buffer("local_neighbor_index", neighbor_index.flatten(), persistent=False)
        self.register_buffer("local_pair_index", pair_index.flatten(), persistent=False)
        self.register_buffer("local_same_core", same_core, persistent=False)
        self._candidate_masks = {}
        self._same_core_masks = {}

    def prepare_grid(self, height, width, device):
        tile_y, tile_x = _tile_shape(height, width)
        key = tile_y, tile_x, torch.device(device)
        if key not in self._candidate_masks:
            with torch.inference_mode(False):
                y = torch.arange(tile_y, device=device)[:, None] + self.tile_offsets[:, 0]
                x = torch.arange(tile_x, device=device)[:, None] + self.tile_offsets[:, 1]
                mask = ((y[:, None] >= 0) & (y[:, None] < tile_y)
                        & (x[None] >= 0) & (x[None] < tile_x))
                self._candidate_masks[key] = mask.repeat_interleave(SLOTS, dim=-1)[None, :, :, None]
        return self._candidate_masks[key]

    def same_core_mask(self, valid):
        key = *valid.shape[-2:], valid.device
        if key not in self._same_core_masks:
            with torch.inference_mode(False):
                self._same_core_masks[key] = same_core_mask(valid, local=self.local_same_core)
        return self._same_core_masks[key]

    def initialize(self, evidence, valid):
        """Uniform legal conditional support and a core-only descriptor from the stem."""
        height, width = evidence.shape[-2:]
        mask = self.prepare_grid(height, width, evidence.device)
        z = self.node_projection(torch.cat((evidence, evidence), dim=1))
        with torch.autocast(evidence.device.type, enabled=False):
            dtype = _reduction_dtype(evidence)
            v = _tiles(valid).to(dtype)
            uniform = v / (1 + mask.sum(-1, keepdim=True))
            q = _grid(uniform * mask, height, width)
            unknown = _grid(uniform, height, width)
            center = CANDIDATES // 2
            weighted_basis = v * self.quadrants[:, center].to(dtype)
            values = torch.cat((v, _tiles(z.to(dtype).masked_fill(~valid, 0))), dim=-1)
            totals = weighted_basis.transpose(-1, -2) @ values
            summary = _normalize(totals, v.sum(-2, keepdim=True), minimum=MIN_AREA)
            summary = summary.flatten(-2).unsqueeze(-2).expand(-1, -1, -1, SLOTS, -1)
        return q, unknown, summary

    def assign(self, h, evidence, valid, old_p, old_q, source_mass, old_summary):
        """Refresh conditional supports using old summaries and current source evidence."""
        height, width = h.shape[-2:]
        mask = self.prepare_grid(height, width, h.device)
        z = self.node_projection(torch.cat((h, evidence), dim=1)).masked_fill(~valid, 0)
        slot = self.compatibility(old_summary.to(z.dtype)) + self.slot_encoding.to(z.dtype)
        unknown_logit = _tiles(self.unknown_score(z))
        with torch.autocast(h.device.type, enabled=False):
            dtype = _reduction_dtype(h)
            old_w = _tiles((old_p.to(dtype) * old_q.to(dtype)).masked_fill(~valid, 0))
            mass_bias = bounded_mass(source_mass.to(dtype))
            bias_payload = _tiles(torch.cat((valid.to(dtype), mass_bias.masked_fill(~valid, 0)), dim=1))
            local = old_w.transpose(-1, -2) @ bias_payload
            reduced = _tile_accumulate(local.reshape(*local.shape[:3], 9, SLOTS, 2))
            quality = _normalize(reduced[..., 1:], reduced[..., :1]).clamp(-1.0, 1.0)
            candidate_slot = _tile_neighbors(slot.to(dtype))
            quality_bias = _tile_neighbors(quality).transpose(-1, -2)
            scores = (_tiles(z.to(dtype)) @ candidate_slot.transpose(-1, -2)) / math.sqrt(REGION_DIM)
            foreground = (scores + quality_bias).masked_fill(~mask, -torch.inf)
            probability = torch.cat((foreground, unknown_logit.to(dtype)), dim=-1).softmax(dim=-1)
            probability = _grid(probability, height, width).masked_fill(~valid, 0)
        return probability[:, :CANDIDATES], probability[:, CANDIDATES:], z

    def readout(self, z, p, q, valid):
        """Reduce pq-weighted quadrants, project per slot, then read with the same weights."""
        height, width = z.shape[-2:]
        with torch.autocast(z.device.type, enabled=False):
            dtype = _reduction_dtype(z)
            weights = _tiles((p.to(dtype) * q.to(dtype)).masked_fill(~valid, 0))
            payload = _tiles(torch.cat((valid.to(dtype), z.to(dtype).masked_fill(~valid, 0)), dim=1))
            segmented = (weights[..., None] * self.quadrants.to(dtype)).flatten(-2)
            contributions = segmented.transpose(-1, -2) @ payload
            contributions = contributions.reshape(*contributions.shape[:3], 9, SLOTS, STRUCT_DIM)
            totals = _tile_accumulate(contributions).reshape(*contributions.shape[:3], SLOTS, 4, REGION_DIM + 1)
            area = totals[..., :1].sum(-2, keepdim=True)
            summary = _normalize(totals, area, minimum=MIN_AREA).flatten(-2)
        feedback = self.feedback(summary.to(z.dtype))
        with torch.autocast(z.device.type, enabled=False):
            shifted_feedback = _tile_neighbors(feedback.to(dtype))
            readout = weights @ shifted_feedback
            return _grid(readout, height, width).masked_fill(~valid, 0), summary

    def concentration(self, q, unknown, valid):
        height, width = q.shape[-2:]
        mask = self.prepare_grid(height, width, q.device)
        count = _grid(mask.sum(-1, keepdim=True).expand(-1, -1, -1, CELLS, -1), height, width)
        dtype = _reduction_dtype(q)
        resolved = (1 - unknown.to(dtype)).clamp_min(0).masked_fill(~valid, 0)
        conditional = _normalize(q.to(dtype), resolved)
        scaled = count * conditional.square().sum(1, keepdim=True) - 1
        ordinary = (scaled / (count - 1).clamp_min(1)).clamp(0, 1)
        concentration = torch.where(count == 1, 1.0, ordinary).masked_fill(resolved == 0, 0)
        return resolved, concentration

    def identity_gate(self, p, q, unknown, valid, eta, first_refresh=False):
        """Compare equal candidate channels inside a core tile and zero cross-tile rho."""
        height, width = q.shape[-2:]
        with torch.autocast(q.device.type, enabled=False):
            dtype = _reduction_dtype(q)
            resolved, concentration = self.concentration(q, unknown, valid)
            votes = _tiles(q.to(dtype).masked_fill(~valid, 0))
            direction = _normalize(votes, torch.linalg.vector_norm(votes, dim=-1, keepdim=True))
            pairs = (direction @ direction.transpose(-1, -2)).flatten(-2)
            local = pairs.index_select(-1, self.local_pair_index).unflatten(-1, (CELLS, len(OFFSETS)))
            cosine = local.clamp(0, 1).masked_fill(~self.local_same_core, 0)
            rel = _tiles(p.to(dtype) * resolved * concentration)
            other = rel[..., 0].index_select(-1, self.local_neighbor_index).unflatten(-1, (CELLS, len(OFFSETS)))
            rho = torch.zeros_like(cosine) if first_refresh else (eta * rel * other).masked_fill(~self.local_same_core, 0)
        return _grid(cosine, height, width), _grid(rho, height, width), concentration
