"""Frozen-parameter E48 detector with motion-compensated per-tile references."""

from functools import lru_cache

import torch
from torch.nn import functional as F

from .prod_model import _decode_stream_tree
from .v61_model import V61Downsample
from .v62_frontend import CHECKPOINT_SHA, THETA_BG, Model as Frontend, tile_foreground
from .v62_model import Model as E48, TILES


@lru_cache(maxsize=8)
def motion_offsets(device):
    with torch.inference_mode(False), torch.no_grad():
        offsets = sorted(((y, x) for y in range(-4, 5) for x in range(-4, 5)),
                         key=lambda pair: (abs(pair[0]) + abs(pair[1]), *pair))
        return torch.tensor(offsets, device=device)


@lru_cache(maxsize=8)
def search_geometry(height, width, device):
    with torch.inference_mode(False), torch.no_grad():
        shifts = motion_offsets(device)
        y, x = torch.meshgrid(torch.arange(0, height, 2, device=device),
                              torch.arange(0, width, 2, device=device), indexing="ij")
        sample = (y * width + x).flatten()
        y, x = y.flatten() - shifts[:, :1], x.flatten() - shifts[:, 1:]
        valid = (y >= 0) & (y < height) & (x >= 0) & (x < width)
        index = y.clamp(0, height - 1) * width + x.clamp(0, width - 1)
        return shifts, sample, index.flatten(), valid, valid.sum(1)


def estimate_motion(previous, current):
    """Return prior-to-current displacement in low-resolution (dy, dx) cells."""
    batch, _, height, width = current.shape
    shifts, sample, index, valid, counts = search_geometry(height, width, current.device)
    observed = current.mean(1).flatten(1).index_select(1, sample)
    cached = previous.mean(1).flatten(1).index_select(1, index).reshape(batch, *valid.shape)
    difference = (observed[:, None] - cached).abs().masked_fill(~valid, 0)
    costs = (difference.sum(2) / counts.clamp_min(1)).masked_fill(counts * 4 < sample.numel(), torch.inf)
    best = costs.argmin(1)
    first, second = costs.topk(2, largest=False).values.unbind(1)
    confidence = torch.where(second.isfinite(), (second - first) / second.clamp_min(1e-8), 0)
    return shifts[best], best, confidence


def registered_reference(reference, tile_origin, tile_stamp, camera):
    """Scatter each tile snapshot into the current frame, newest snapshot first."""
    batch, channels, height, width = reference.shape
    pixel = torch.arange(height * width, device=reference.device)
    y, x = pixel // width, pixel % width
    tile = (y // 4) * (width // 4) + x // 4
    delta = (camera[:, None] - tile_origin[:, tile]).to(torch.long)
    moved_y, moved_x = y + delta[..., 0], x + delta[..., 1]
    valid = (moved_y >= 0) & (moved_y < height) & (moved_x >= 0) & (moved_x < width)
    target = (moved_y * width + moved_x).masked_fill(~valid, 0)
    size = height * width
    priority = (tile_stamp[:, tile] * size + pixel + 1).masked_fill(~valid, 0)
    selected = torch.zeros_like(priority).scatter_reduce(1, target, priority, "amax")
    source = (selected - 1).remainder(size)
    pixels = reference.flatten(2).gather(2, source[:, None].expand(batch, channels, size))
    return pixels.view_as(reference), (selected != 0).view(batch, 1, height, width)


class Model(Frontend):
    p3_downsample = V61Downsample

    def fast_step(self, image, state=None):
        current = F.avg_pool2d(image if image.dtype == torch.float64 else image.float(), 8)
        if state is None:
            displacement = torch.zeros((image.shape[0], 2), device=image.device, dtype=torch.long)
            shift_index, confidence = displacement[:, 0], current.new_zeros(image.shape[0])
            camera = displacement.float()
        else:
            back = state.get("backbone", state)
            if current.is_cuda and current.dtype == torch.float32 and not self.training and not torch.is_grad_enabled():
                from .v7_router import estimate_motion as gpu_motion
                displacement, shift_index, confidence = gpu_motion(back["low"], current, motion_offsets(current.device))
            else:
                displacement, shift_index, confidence = estimate_motion(back["low"], current)
            camera = back["camera_offset"] + displacement
        return dict(low=current, cur8=current, shift_index=shift_index, shift_confidence=confidence,
                    p5_shift=-displacement.to(current.dtype) / 4, camera_delta=displacement, camera_offset=camera)

    def route_preview(self, image, state=None, fast=None):
        motion = self.fast_step(image, state) if fast is None else fast
        if state is None:
            return E48.route_preview(self, image, None, motion)
        back = state["backbone"]
        foreground = tile_foreground(state["preds"], image.shape[2] // 32, image.shape[3] // 32)
        current = motion["cur8"]
        if current.is_cuda and current.dtype == torch.float32 and not self.training and not torch.is_grad_enabled():
            from .v7_router import route
            active, threshold, drive = route(back["ref_low8"], current, back["tile_origin"],
                                             back["tile_stamp"], motion["camera_offset"], foreground, self.theta)
            return dict(motion, active=active, active_count=active.sum(1),
                        threshold=threshold, membrane=drive)
        reference, covered = registered_reference(
            back["ref_low8"], back["tile_origin"], back["tile_stamp"], motion["camera_offset"])
        error = (motion["cur8"] - reference).abs().amax(1, keepdim=True)
        drive = F.max_pool2d(error, 4).flatten(1)
        threshold = self.theta * (1.0 - 0.5 * foreground.float())
        uncovered = F.max_pool2d((~covered).float(), 4).flatten(1) > 0
        # Camera and tile origins are FP32 in 8-pixel cells. More than two
        # cells on either axis invalidates this tile's detection snapshot.
        stale = (motion["camera_offset"][:, None] - back["tile_origin"]).abs().amax(-1) > 2
        drive = torch.where(uncovered | stale, torch.maximum(drive, threshold + 1), drive)
        active = drive > threshold
        return dict(motion, active=active, active_count=active.sum(1),
                    threshold=threshold, membrane=drive)

    @staticmethod
    def _commit_reference(back, previous, route, spikes):
        current = route["cur8"]
        batch, _, height, width = current.shape
        camera = route["camera_offset"]
        origins = camera[:, None].expand(batch, (height // 4) * (width // 4), 2)
        back["camera_offset"] = camera
        if previous is None:
            back["ref_low8"] = current
            back["tile_origin"] = origins.clone()
            back["frame_stamp"] = torch.zeros_like(camera[:, :1], dtype=torch.long)
            back["tile_stamp"] = torch.zeros_like(origins[..., 0], dtype=torch.long)
            return
        written = spikes.ne(0)
        mask = written.view(batch, 1, height // 4, width // 4)
        mask = mask.repeat_interleave(4, 2).repeat_interleave(4, 3)
        back["ref_low8"] = torch.where(mask, current, previous["ref_low8"])
        back["tile_origin"] = torch.where(written[..., None], origins, previous["tile_origin"])
        back["frame_stamp"] = previous["frame_stamp"] + written.any(1, keepdim=True)
        back["tile_stamp"] = torch.where(written, back["frame_stamp"], previous["tile_stamp"])

    def readout(self, preds, features, rects, back):
        raw = self._raw(preds, features, rects)
        dy_dx = back["camera_offset"][:, None] - back["tile_origin"]
        xy = dy_dx.flip(-1) * 8
        height, width = features[-1].shape[-2:]
        xy = xy.reshape(len(rects), height, width, 2)
        result = []
        for level, tiles in zip(raw, TILES, strict=True):
            offsets = xy.repeat_interleave(tiles, 1).repeat_interleave(tiles, 2).flatten(1, 2)
            points = level["points"] + offsets
            valid = ((points >= rects[:, None, :2]) & (points < rects[:, None, 2:])).all(-1)
            result.append(dict(level, points=points, valid=valid))
        return tuple(result)

    def step(self, image, state=None, bucket=512, preview=None, *, return_features=False,
             host_capacity=None, valid_rects=None):
        if state is not None and image.shape[0] > 1:
            return E48.step(self, image, state, bucket, preview, return_features=return_features,
                            host_capacity=host_capacity, valid_rects=valid_rects)
        route = self.route_preview(image, state) if preview is None else preview
        if state is not None and bucket is None:
            # Exact eager/train dispatch has no padding and can keep raster order.
            exact_ids = route.get("exact_ids")
            if exact_ids is None:
                exact_ids = torch.where(route["active"][0])[0][None]
            else:
                exact_ids = exact_ids.sort(dim=1).values
            route = dict(route, exact_ids=exact_ids, compact_attention=True)
        features, back, info = self.forward_features(
            image, None if state is None else state["backbone"], bucket, route, host_capacity)
        self._commit_reference(back, None if state is None else state["backbone"], route, info["spikes"])
        if return_features:
            return features, back, info
        if valid_rects is None:
            valid_rects = image.new_tensor([0, 0, image.shape[-1], image.shape[-2]]).expand(len(image), 4)
        if state is None:
            c2 = _decode_stream_tree(back["shallow"])["c2"]
            pyramid = self.fpn(c2, features)
            preds = self.head.dense(pyramid, self.phase_offset(c2))
            pyramid = {f"fpn_p{i+3}": p for i, p in enumerate(pyramid)}
        else:
            direct = image.is_cuda and not torch.is_grad_enabled() and getattr(self, "_v61_direct", False)
            pyramid, preds = self.update_cached(features, dict(state, backbone=back),
                                                info["indices"], info["valid"], direct=direct)
        return self.readout(preds, features, valid_rects, back), dict(backbone=back, fpn=pyramid, preds=preds), info

    def deep_from_committed(self, image, back, preview, ids, valid, bucket, *, position_table=None):
        features, new, info = E48.deep_from_committed(
            self, image, back, preview, ids, valid, bucket, position_table=position_table)
        self._commit_reference(new, back, preview, info["spikes"])
        return features, new, info
