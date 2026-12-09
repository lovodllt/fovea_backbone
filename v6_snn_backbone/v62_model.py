"""Normalized scene memory and tile-local distributional detection for V6.2."""

from functools import lru_cache
import math

import torch
from torch import nn
from torch.nn import functional as F

from v4.decode import MAX_PER_LEVEL, SCORE_THRESHOLD
from v4.detector import PointGroupNorm
from .prod_model import _decode_stream_tree, _merge_tree, _slice_tree
from .v61_model import Model as V61
from .v61_runtime import postprocess_graph_candidates
from .v61_model import enable_deployment
from .wide_route import fast_step, SHIFTS
from project_config import V62_CONF_MIN


STRIDES = (8, 16, 32)
TILES = (4, 2, 1)
REG_MAX = 15


@lru_cache(maxsize=24)
def grid(h, w, stride, device):
    with torch.inference_mode(False):
        ids = torch.arange(h * w, device=device)
        points = (torch.stack((ids % w, ids // w), -1).float() + .5) * stride
    return ids, points


def up(field):
    return F.interpolate(field, scale_factor=2, mode="nearest")


def distances(logits, bins, stride):
    logits = logits.unflatten(-1, (4, REG_MAX + 1))
    if logits.dtype != torch.float64:
        logits = logits.float()
    # Centering the moment reduces FP32 rounding at the short-box initial prior.
    return ((logits.softmax(-1) * (bins - 2)).sum(-1) + 2) * stride


def flat(field):
    return field.flatten(2).transpose(1, 2)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Conv2d(128, 128, 3, groups=128)
        self.context_norm = PointGroupNorm(128)

        def tower():
            return nn.Sequential(*(
                layer for _ in range(3)
                for layer in (nn.Conv2d(128, 128, 1), PointGroupNorm(128), nn.ReLU())
            ))

        self.cls_tower = tower()
        self.box_tower = tower()
        self.classifier = nn.Conv2d(128, 10, 1)
        self.regressor = nn.Conv2d(128, 4 * (REG_MAX + 1), 1)
        nn.init.normal_(self.classifier.weight, std=.01)
        nn.init.constant_(self.classifier.bias, -math.log(99))
        nn.init.normal_(self.regressor.weight, std=.01)
        # Start with a short box. A uniform DFL prior covers most of a P5 image.
        bins = torch.arange(REG_MAX + 1, dtype=torch.float32)
        with torch.no_grad():
            self.regressor.bias.copy_((-.5 * (bins - 2).square()).repeat(4))
        self.register_buffer("bins", bins, persistent=False)

    def context_features(self, field):
        return F.gelu(self.context_norm(self.context(field)))

    def logits(self, context):
        return {
            "cls": flat(self.classifier(self.cls_tower(context))),
            "box_logits": flat(self.regressor(self.box_tower(context))),
        }

    def dense(self, pyramid, phase):
        result = {}
        for level, (field, stride) in enumerate(zip(pyramid, STRIDES, strict=True)):
            pred = self.logits(self.context_features(F.pad(field, (1, 1, 1, 1))))
            pred["box"] = distances(pred["box_logits"], self.bins, stride)
            if level == 0:
                pred["phase"] = phase
                pred["box"] = pred["box"] + torch.cat((-phase, phase), -1)
            result[str(level)] = pred
        return result

    def raw(self, preds, features, rects):
        result = []
        for level, (field, stride) in enumerate(zip(features, STRIDES, strict=True)):
            pred = preds[str(level)]
            h, w = field.shape[-2:]
            ids, points = grid(h, w, stride, field.device)
            valid = ((points >= rects[:, None, :2]) & (points < rects[:, None, 2:])).all(-1)
            result.append(dict(pred, points=points.expand(len(rects), -1, -1),
                               canonical_ids=ids.expand(len(rects), -1), valid=valid,
                               grid_hw=(h, w), stride=stride))
        return tuple(result)

    def predict(self, raw, geometries):
        rects = raw[0]["points"].new_tensor([g.valid_rect for g in geometries])
        levels = topk_static(raw, rects)
        return [postprocess_graph_candidates(
            [{k: v[i:i+1] for k, v in level.items()} for level in levels], geometry
        ) for i, geometry in enumerate(geometries)]


def topk_static(raw, rects):
    if rects.is_cuda and rects.shape == (1, 4) and rects.dtype == torch.float32 and not torch.is_grad_enabled():
        from .v62_topk import topk_static as fused_topk
        return fused_topk(raw, rects)
    return torch_topk_static(raw, rects)


def torch_topk_static(raw, rects):
    """Rank IoU-aware class probabilities with the shared canonical tie order."""
    result = []
    for level in raw:
        score = level["cls"].float().sigmoid()
        ids = level["canonical_ids"]
        eligible = level["valid"][..., None] & torch.isfinite(score) & (score > SCORE_THRESHOLD)
        ordinal = ids[..., None] * 10 + torch.arange(10, device=ids.device)
        bits = score.contiguous().view(torch.int32).long()
        key = torch.where(eligible, (bits << 32) | (4294967295 - ordinal), -1)
        flat_ids = key.flatten(1).topk(min(MAX_PER_LEVEL, key.shape[1] * 10), sorted=True).indices
        point_ids = flat_ids // 10
        p = level["points"].gather(1, point_ids[..., None].expand(-1, -1, 2))
        d = level["box"].float().gather(1, point_ids[..., None].expand(-1, -1, 4))
        boxes = torch.cat((p - d[..., :2], p + d[..., 2:]), -1)
        lo = rects[:, None, :2].repeat(1, 1, 2)
        hi = rects[:, None, 2:].repeat(1, 1, 2)
        boxes = torch.minimum(torch.maximum(boxes, lo), hi)
        valid = eligible.flatten(1).gather(1, flat_ids) & (boxes[..., 2:] > boxes[..., :2]).all(-1)
        result.append(dict(boxes=boxes, scores=score.flatten(1).gather(1, flat_ids),
                           labels=flat_ids % 10 + 1, valid=valid,
                           canonical_ids=ids.gather(1, point_ids)))
    return result


class Model(V61):
    p3_downsample = nn.Conv2d

    def __init__(self, theta=.05, classes=10, expansion=3):
        super().__init__(theta=theta, classes=classes)
        if classes != 10 or expansion != 3:
            raise ValueError("V6.2 requires ten classes and the locked expansion")
        for block in self.stage32:
            block.norm_mem = nn.LayerNorm(384)
        self.c5_out_norm = nn.LayerNorm(384)
        self.c2_to_p3 = self.p3_downsample(96, 128, 2, stride=2)
        # A shared bias on the four subcells cancels in the softmax.
        self.phase = nn.Conv2d(96, 1, 1, bias=False)
        self.register_buffer("p5_shifts", torch.tensor(SHIFTS).float() * .5, persistent=False)
        self.head = Head()

    def enable_inference_kernels(self):
        from .v62_kernels import install_point_norm
        install_point_norm(self, native_moments=True)

    def fast_step(self, image, state=None):
        return fast_step(self, image, state, with_confidence=True)

    def phase_offset(self, c2):
        logits = F.pixel_unshuffle(self.phase(c2), 2)
        probs = (logits if logits.dtype == torch.float64 else logits.float()).softmax(1)
        tl, tr, bl, br = probs.unbind(1)
        return flat(2 * torch.stack(((tr + br) - (tl + bl), (bl + br) - (tl + tr)), 1))

    def _history(self, obs, old, ids, h, w, motion, cold, position_table):
        if not cold and position_table is not None and old.is_cuda and not torch.is_grad_enabled():
            from .v62_history import aligned_history
            return aligned_history(obs,old,ids,h,w,motion,position_table,V62_CONF_MIN)
        y = ids[..., None] // w + self.neighbor_dy
        x = ids[..., None] % w + self.neighbor_dx
        inside = (y >= 0) & (y < h) & (x >= 0) & (x < w)
        index = y.clamp(0, h-1) * w + x.clamp(0, w-1)
        # Advanced indexing reads only the requested K neighborhoods.
        batch = torch.arange(len(ids), device=ids.device)[:, None, None]
        current = obs[batch, index]
        pos = (self._sincos(y, x, obs.dtype, h, w) if position_table is None
               else position_table[index])
        if cold:
            return current, pos, inside, torch.zeros_like(ids, dtype=torch.bool)
        shift = motion["p5_shift"][:, None, None]
        sy, sx = shift[..., 0], shift[..., 1]
        old_y, old_x = y + sy, x + sx
        in_old = (old_y >= 0) & (old_y <= h-1) & (old_x >= 0) & (old_x <= w-1)
        center_ok = (motion["shift_confidence"][:, None] >= V62_CONF_MIN) & in_old[:, :, 4]
        y0, x0 = old_y.floor().long(), old_x.floor().long()
        wy = (sy - sy.floor()).to(old.dtype)[..., None]
        wx = (sx - sx.floor()).to(old.dtype)[..., None]
        def corner(dy, dx):
            idx = (y0 + dy).clamp(0, h-1) * w + (x0 + dx).clamp(0, w-1)
            return old[batch, idx]
        aligned = torch.lerp(torch.lerp(corner(0, 0), corner(0, 1), wx),
                             torch.lerp(corner(1, 0), corner(1, 1), wx), wy)
        prior = torch.where((center_ok[..., None] & in_old)[..., None], aligned, current)
        return prior, pos, inside, center_ok

    def _readout(self, query, prior, position, prior_pos, inside, valid, *, compact=False):
        b, k = valid.shape
        old_mask = (~inside).reshape(b * k, 9)
        if not compact:
            mask = torch.cat((~valid, valid.any(1, keepdim=True)), 1)
            sentinel = query.new_zeros((b, 1, 384))
        for block in self.stage32:
            q = block.norm_self(query)
            qk = q + position
            if compact:
                attended = block.self_attn(qk, qk, q, need_weights=False)[0]
            else:
                attended = block.self_attn(
                    qk, torch.cat((qk, sentinel), 1), torch.cat((q, sentinel), 1),
                    key_padding_mask=mask, need_weights=False,
                )[0]
            query = query + attended
            memory = block.norm_mem(prior)
            q = (block.norm_cross(query) + position).reshape(b * k, 1, 384)
            cross = block.cross_attn(
                q, (memory + prior_pos).reshape(b * k, 9, 384), memory.reshape(b * k, 9, 384),
                key_padding_mask=old_mask, need_weights=False,
            )[0]
            query = query + cross.reshape(b, k, 384)
            query = query + block.ff(block.norm_ff(query))
        return self.c5_out_norm(query)

    def _deep(self, c3, back, ids, valid, cold, *, position_table=None, motion=None):
        down4, blocks4, down5, blocks5, direct = self._spatial_deep(c3, back, ids, valid, cold)
        obs = flat(blocks5[-1])
        b, _, h, w = down5.shape
        # The observation field is a mutable CNN cache. Give the recurrent state its own storage.
        memory = obs.clone() if cold else back["memory32"]
        det = None if cold else back["c5_det"]
        if ids.shape[1]:
            sample = self._gather(obs, ids)
            prior, pos, inside, trusted = self._history(obs, memory, ids, h, w, motion, cold, position_table)
            compact = motion is not None and motion.get("compact_attention", False)
            readout = self._readout(sample, prior, pos[:, :, 4], pos, inside, valid, compact=compact)
            if cold:
                det = readout.transpose(1, 2).reshape(b, 384, h, w)
            else:
                previous = prior[:, :, 4]
                if direct and not compact:
                    from .v62_history import update_memory
                    update_memory(memory, sample, previous, ids, valid, trusted)
                else:
                    alpha = (.4 + .6 * (1 - F.cosine_similarity(sample, previous, dim=-1))).clamp(.4, 1)
                    alpha = torch.where(trusted, alpha, 1.).unsqueeze(-1)
                    updated = torch.lerp(previous, sample, alpha.to(sample.dtype))
                    memory = self._write(memory, ids, updated, valid)
                if direct:
                    self._direct_write(det, readout.reshape(-1, 384, 1, 1), ids, valid, 1)
                else:
                    det = self._write(flat(det), ids, readout, valid).transpose(1, 2).reshape_as(det)
        caches = {"c4_down": down4, "c4_blocks": {str(i): v for i, v in enumerate(blocks4)},
                  "c5_down": down5, "c5_blocks": {str(i): v for i, v in enumerate(blocks5)},
                  "memory32": memory, "c5_det": det}
        return (c3, blocks4[-1], det), caches

    def _project_p4(self, field):
        layer = self.lateral4
        if (not field.is_cuda or not torch.is_autocast_enabled("cuda")
                or torch.get_autocast_dtype("cuda") != torch.bfloat16):
            return layer(field)
        # CUDA chooses different BF16 convolution kernels for the dense grid
        # and 2x2 tiles. Use IEEE FP32 here and round once before the FPN add.
        cudnn = torch.backends.cudnn
        with torch.autocast("cuda", enabled=False), cudnn.flags(
            enabled=cudnn.enabled, benchmark=cudnn.benchmark,
            benchmark_limit=cudnn.benchmark_limit, deterministic=cudnn.deterministic,
            allow_tf32=False,
        ):
            projected = F.conv2d(field.float(), layer.weight.float(), layer.bias.float())
        return projected.to(torch.bfloat16)

    def fpn(self, c2, features):
        c3, c4, c5 = features
        p5 = self.lateral5(c5)
        p4 = self._project_p4(c4) + up(p5)
        p3 = self.lateral3(c3) + self.c2_to_p3(c2) + up(p4)
        return p3, p4, p5

    def _patch(self, field, ids, valid, tile, halo, direct):
        if direct:
            return self._direct_read(field, ids, valid, tile, halo)
        if not halo:
            return self._read_patches(field, ids, valid, tile)
        b, c, h, w = field.shape
        k = ids.shape[1]
        side = tile + 2
        offset = torch.arange(side, device=ids.device)
        y = (ids // (w // tile)) * tile
        x = (ids % (w // tile)) * tile
        index = ((y[..., None, None] + offset[:, None]) * (w + 2)
                 + x[..., None, None] + offset[None, :]).reshape(b, 1, -1)
        patches = F.pad(field, (1, 1, 1, 1)).flatten(2).gather(2, index.expand(-1, c, -1))
        return patches.reshape(b, c, k, side, side).transpose(1, 2).reshape(b * k, c, side, side)

    def update_cached(self, features, state, ids, valid, *, direct):
        c2 = _decode_stream_tree(state["backbone"]["shallow"])["c2"]
        c3, c4, c5 = features
        b, k = ids.shape
        if k == 0:
            return state["fpn"], state["preds"]
        read = lambda x, tile, halo=0: self._patch(x, ids, valid, tile, halo, direct)
        write = self._direct_write if direct else self.shallow._write_core
        p5 = self.lateral5(read(c5, 1))
        p4 = self._project_p4(read(c4, 2)) + up(p5)
        c2_patch = read(c2, 8)
        p3 = self.lateral3(read(c3, 4)) + self.c2_to_p3(c2_patch) + up(p4)
        phase = self.phase_offset(c2_patch)
        pyramid = {key: write(old, patch, ids, valid, tile)
                   for (key, old), patch, tile in zip(state["fpn"].items(), (p3, p4, p5), TILES, strict=True)}
        # All three FPN writes precede halo reads. Pointwise towers share one launch shape.
        context = [flat(self.head.context_features(read(field, tile, 1)))
                   for field, tile in zip(pyramid.values(), TILES, strict=True)]
        packed = torch.cat(context, 1).transpose(1, 2).unsqueeze(-1)
        logits = self.head.logits(packed)
        by_level = {name: value.split((16, 4, 1), dim=1) for name, value in logits.items()}
        preds = {}
        for level, (tile, stride, field) in enumerate(zip(TILES, STRIDES, pyramid.values(), strict=True)):
            pred = {name: parts[level] for name, parts in by_level.items()}
            pred["box"] = distances(pred["box_logits"], self.head.bins, stride)
            if level == 0:
                pred["phase"] = phase
                pred["box"] = pred["box"] + torch.cat((-phase, phase), -1)
            old = state["preds"][str(level)]
            preds[str(level)] = {
                name: flat(write(cache.transpose(1, 2).reshape(b, cache.shape[-1], *field.shape[-2:]),
                                 pred[name].transpose(1, 2).reshape(b * k, cache.shape[-1], tile, tile),
                                 ids, valid, tile))
                for name, cache in old.items()
            }
        return pyramid, preds

    def _raw(self, preds, features, rect):
        return self.head.raw(preds, features, rect)

    def step(self, image, state=None, bucket=512, preview=None, *, return_features=False,
             host_capacity=None, valid_rects=None):
        b, _, h, w = image.shape
        if state is not None and b > 1:
            if host_capacity is not None:
                raise ValueError("warm B>1 uses independent routing capacities")
            rows = [self.step(image[i:i+1], _slice_tree(state, i, b), bucket,
                              _slice_tree(preview, i, b), return_features=return_features,
                              valid_rects=_slice_tree(valid_rects, i, b)) for i in range(b)]
            return _merge_tree([row[0] for row in rows]), _merge_tree([row[1] for row in rows]), [row[2] for row in rows]
        features, back, info = self.forward_features(image, None if state is None else state["backbone"],
                                                     bucket, preview, host_capacity)
        if return_features:
            return features, back, info
        if valid_rects is None:
            valid_rects = image.new_tensor([0, 0, w, h]).expand(b, 4)
        if state is None:
            c2 = _decode_stream_tree(back["shallow"])["c2"]
            pyramid = self.fpn(c2, features)
            preds = self.head.dense(pyramid, self.phase_offset(c2))
            pyramid = {f"fpn_p{i+3}": p for i, p in enumerate(pyramid)}
        else:
            state = dict(state, backbone=back)
            direct = image.is_cuda and not torch.is_grad_enabled() and getattr(self, "_v61_direct", False)
            pyramid, preds = self.update_cached(features, state, info["indices"], info["valid"], direct=direct)
        return self._raw(preds, features, valid_rects), dict(backbone=back, fpn=pyramid, preds=preds), info
