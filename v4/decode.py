"""Common V4 image-local candidate decoder with exact score/position tie keys."""

import torch
from torchvision.ops import batched_nms
from v3.data import invert_boxes

MAX_PER_LEVEL = 1000
SCORE_THRESHOLD = 0.01


def topk_static(raw, valid_rects):
    """Fixed-capacity GPU result per level; no host reads or dynamic masking.

    Scores are finite nonnegative FP32 probabilities. IEEE-754 bit order then
    exactly matches numeric order. Lower canonical point/class wins an exact tie,
    including ties straddling the top-1000 boundary.
    """
    if len(raw) != 3 or valid_rects.ndim != 2 or valid_rects.shape[1] != 4:
        raise ValueError("expected three levels and Bx4 valid rectangles")
    outputs = []
    for level in raw:
        cls = level["cls"].float()
        ctr = level["ctr"].float()
        if ctr.ndim == 3 and ctr.shape[-1] == 1:
            ctr = ctr[..., 0]
        boxes = level["box"].float()
        points = level["points"].float()
        ids = level["canonical_ids"].long()
        valid = level["valid"].bool()
        if (
            cls.ndim != 3
            or cls.shape[-1] != 10
            or ctr.shape != cls.shape[:2]
            or boxes.shape != (*cls.shape[:2], 4)
            or points.shape != (*cls.shape[:2], 2)
            or ids.shape != cls.shape[:2]
            or valid.shape != cls.shape[:2]
        ):
            raise ValueError("raw shape contract mismatch")
        if cls.shape[0] != valid_rects.shape[0]:
            raise ValueError("batch mismatch")
        rect = valid_rects.to(device=points.device, dtype=points.dtype)
        inside = ((points >= rect[:, None, :2]) & (points < rect[:, None, 2:])).all(-1)
        score = (cls.sigmoid() * ctr.sigmoid()[..., None]).sqrt()
        eligible = (
            valid[..., None]
            & inside[..., None]
            & torch.isfinite(score)
            & (score > SCORE_THRESHOLD)
        )
        ordinal = ids[..., None] * 10 + torch.arange(
            10, device=ids.device, dtype=torch.long
        )
        torch._assert_async(
            ((ids >= 0) & (ids < 429496729)).all(),
            "canonical id outside packed key range",
        )
        bits = score.contiguous().view(torch.int32).to(torch.int64)
        key = (bits << 32) | (4294967295 - ordinal)
        key = torch.where(eligible, key, torch.full_like(key, -1))
        b, n, _ = score.shape
        count = min(MAX_PER_LEVEL, n * 10)
        _, flat = key.reshape(b, -1).topk(count, dim=1, sorted=True)
        pi = torch.div(flat, 10, rounding_mode="floor")
        labels = (flat % 10) + 1
        take = pi[..., None].expand(-1, -1, 2)
        p = points.gather(1, take)
        d = boxes.gather(1, pi[..., None].expand(-1, -1, 4))
        decoded = torch.cat((p - d[..., :2], p + d[..., 2:]), -1)
        decoded = torch.minimum(
            torch.maximum(decoded, rect[:, None, :2].repeat(1, 1, 2)),
            rect[:, None, 2:].repeat(1, 1, 2),
        )
        chosen = eligible.reshape(b, -1).gather(1, flat) & (
            decoded[..., 2:] > decoded[..., :2]
        ).all(-1)
        outputs.append(
            {
                "boxes": decoded,
                "scores": score.reshape(b, -1).gather(1, flat),
                "labels": labels,
                "valid": chosen,
                "canonical_ids": ids.gather(1, pi),
            }
        )
    return outputs


@torch.no_grad()
def decode_candidates(raw, valid_rects):
    """Dynamic post-Graph materialization of fixed-capacity candidates on GPU."""
    return materialize_static(topk_static(raw, valid_rects))


@torch.no_grad()
def materialize_static(levels):
    """Filter Graph-produced candidates using dynamic masks outside capture."""
    result = []
    for i in range(levels[0]["valid"].shape[0]):
        row = {}
        for name in ("boxes", "scores", "labels"):
            row[name] = torch.cat(
                [lev[name][i][lev["valid"][i]] for lev in levels], dim=0
            )
        result.append(row)
    return result


@torch.no_grad()
def postprocess_candidates(candidates, geometries):
    result = []
    for c, geom in zip(candidates, geometries, strict=True):
        keep = batched_nms(c["boxes"], c["scores"], c["labels"], 0.6)[:500]
        result.append(
            {
                "boxes": invert_boxes(c["boxes"][keep], geom).cpu(),
                "scores": c["scores"][keep].cpu(),
                "labels": c["labels"][keep].cpu(),
            }
        )
    return result


@torch.no_grad()
def predict(raw, geometries):
    rects = torch.tensor(
        [g.valid_rect for g in geometries],
        device=raw[0]["cls"].device,
        dtype=torch.float32,
    )
    return postprocess_candidates(decode_candidates(raw, rects), geometries)
