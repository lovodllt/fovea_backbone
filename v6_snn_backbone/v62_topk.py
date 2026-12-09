"""Fused CUDA packing and gathering around the V6.2 FP32 Torch sigmoid and TopK."""

import torch
import triton
import triton.language as tl

from v4.decode import MAX_PER_LEVEL, SCORE_THRESHOLD


@triton.jit
def _pack(
    scores, canonical, point_valid, keys,
    n: tl.constexpr, score_stride: tl.constexpr, class_stride: tl.constexpr,
    id_stride: tl.constexpr, valid_stride: tl.constexpr,
    threshold: tl.constexpr, block: tl.constexpr,
):
    i = tl.program_id(0) * block + tl.arange(0, block)
    point, cls = i // 10, i % 10
    score = tl.load(scores + point * score_stride + cls * class_stride, i < n, other=0.)
    cid = tl.load(canonical + point * id_stride, i < n, other=0)
    valid = tl.load(point_valid + point * valid_stride, i < n, other=False)
    eligible = valid & (score > threshold) & (score < float("inf"))
    ordinal = cid * 10 + cls
    # Sigmoid scores are nonnegative, so the FP32 bit pattern is order preserving.
    bits = score.to(tl.int32, bitcast=True).to(tl.int64)
    key = (bits << 32) | (4294967295 - ordinal)
    tl.store(keys + i, tl.where(eligible, key, -1), i < n)


@triton.jit
def _clip(value, lo, hi):
    return tl.minimum(tl.maximum(value, lo, propagate_nan=tl.PropagateNan.ALL),
                      hi, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _gather(
    indices, sorted_keys, scores, canonical, points, distances, rect,
    out_boxes, out_scores, out_labels, out_valid, out_ids,
    n: tl.constexpr, score_stride: tl.constexpr, class_stride: tl.constexpr,
    id_stride: tl.constexpr, ps: tl.constexpr, pc: tl.constexpr,
    ds: tl.constexpr, dc: tl.constexpr, rect_stride: tl.constexpr,
    block: tl.constexpr,
):
    i = tl.program_id(0) * block + tl.arange(0, block)
    mask = i < n
    flat = tl.load(indices + i, mask, other=0).to(tl.int32)
    eligible = tl.load(sorted_keys + i, mask, other=-1) != -1
    point, cls = flat // 10, flat % 10
    sx, sy = tl.load(points + point * ps, mask, other=0.), tl.load(points + point * ps + pc, mask, other=0.)
    left = tl.load(distances + point * ds, mask, other=0.).to(tl.float32)
    top = tl.load(distances + point * ds + dc, mask, other=0.).to(tl.float32)
    right = tl.load(distances + point * ds + dc * 2, mask, other=0.).to(tl.float32)
    bottom = tl.load(distances + point * ds + dc * 3, mask, other=0.).to(tl.float32)
    x0, y0 = tl.load(rect), tl.load(rect + rect_stride)
    x1, y1 = tl.load(rect + rect_stride * 2), tl.load(rect + rect_stride * 3)
    l = _clip(sx - left, x0, x1)
    t = _clip(sy - top, y0, y1)
    r = _clip(sx + right, x0, x1)
    b = _clip(sy + bottom, y0, y1)
    tl.store(out_boxes + i * 4, l, mask)
    tl.store(out_boxes + i * 4 + 1, t, mask)
    tl.store(out_boxes + i * 4 + 2, r, mask)
    tl.store(out_boxes + i * 4 + 3, b, mask)
    tl.store(out_scores + i, tl.load(scores + point * score_stride + cls * class_stride, mask, other=0.), mask)
    tl.store(out_labels + i, cls + 1, mask)
    tl.store(out_valid + i, eligible & (r > l) & (b > t), mask)
    tl.store(out_ids + i, tl.load(canonical + point * id_stride, mask, other=0), mask)


def topk_static(raw, rects):
    """Opt-in for CUDA B1 deployment. Call the existing Torch path for other inputs."""
    if rects.shape != (1, 4) or not rects.is_cuda or rects.dtype != torch.float32:
        raise ValueError("Fused V6.2 TopK requires CUDA B1 FP32 rectangles")
    result = []
    for level in raw:
        # Preserve Torch's FP32 sigmoid entirely, including BF16-to-FP32 promotion.
        logits = level["cls"]
        if logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[2] != 10:
            raise ValueError("Fused V6.2 TopK requires one batch of ten-class logits")
        scores = logits.float().sigmoid()
        canonical = level["canonical_ids"]
        valid = level["valid"]
        points = level["points"]
        distances = level["box"]
        keys = torch.empty((1, scores.numel()), dtype=torch.int64, device=scores.device)
        _pack[(triton.cdiv(keys.numel(), 256),)](
            scores, canonical, valid, keys, keys.numel(), *scores.stride()[1:],
            canonical.stride(1), valid.stride(1), SCORE_THRESHOLD, 256,
        )
        count = min(MAX_PER_LEVEL, keys.numel())
        key_vals, indices = keys.topk(count, sorted=True)
        options = {"device": scores.device}
        boxes = torch.empty((1, count, 4), dtype=torch.float32, **options)
        selected_scores = torch.empty((1, count), dtype=torch.float32, **options)
        labels = torch.empty((1, count), dtype=torch.int64, **options)
        selected_valid = torch.empty((1, count), dtype=torch.bool, **options)
        ids = torch.empty((1, count), dtype=torch.int64, **options)
        _gather[(triton.cdiv(count, 128),)](
            indices, key_vals, scores, canonical, points, distances, rects,
            boxes, selected_scores, labels, selected_valid, ids,
            count, *scores.stride()[1:], canonical.stride(1), *points.stride()[1:],
            *distances.stride()[1:], rects.stride(1), 128, enable_fp_fusion=False,
        )
        result.append(dict(boxes=boxes, scores=selected_scores, labels=labels,
                           valid=selected_valid, canonical_ids=ids))
    return result
