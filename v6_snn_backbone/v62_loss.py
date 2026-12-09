"""Quality-aware detection supervision for the V6.2 cold-frame head."""

import torch
from torch.nn import functional as F

STAT_KEYS = ("positive_points", "qfl", "giou", "dfl", "phase")
REG_MAX = 15


def overlaps(boxes, target):
    left = torch.maximum(boxes[..., :2], target[..., :2])
    right = torch.minimum(boxes[..., 2:], target[..., 2:])
    intersection = (right - left).clamp_min(0).prod(-1)
    union = ((boxes[..., 2:] - boxes[..., :2]).clamp_min(0).prod(-1)
             + (target[..., 2:] - target[..., :2]).clamp_min(0).prod(-1)
             - intersection)
    enclosing = (torch.maximum(boxes[..., 2:], target[..., 2:])
                 - torch.minimum(boxes[..., :2], target[..., :2])).clamp_min(0).prod(-1)
    iou = intersection / union.clamp_min(1e-7)
    return iou, iou - (enclosing - union) / enclosing.clamp_min(1e-7)


def inside(points, boxes):
    return ((points >= boxes[..., :2]) & (points < boxes[..., 2:])).all(-1)


@torch.no_grad()
def assign(logits, points, boxes, gt_boxes, labels, valid):
    eligible = valid[None, :] & inside(points[None, :, :], gt_boxes[:, None, :])
    iou, _ = overlaps(boxes[None, :, :], gt_boxes[:, None, :])
    alignment = logits[:, labels].T.sigmoid().sqrt() * iou.pow(6)
    selected = alignment.masked_fill(~eligible, -1).topk(min(10, len(points)), dim=1).indices
    candidate = torch.zeros_like(eligible).scatter_(1, selected, True) & eligible
    # Max IoU resolves conflicts; torch.max picks the lowest GT index on ties.
    best, matched = iou.masked_fill(~candidate, -1).max(0)
    return matched, best >= 0


def detection_loss(raw, targets, rects):
    batch = raw[0]["cls"].shape[0]
    if len(targets) != batch or rects.shape != (batch, 4):
        raise ValueError("Batch, targets and valid rectangles must have matching lengths")
    logits = torch.cat([level["cls"] for level in raw], dim=1).float()
    box_logits = torch.cat([level["box_logits"] for level in raw], dim=1).float()
    points = torch.cat([level["points"] for level in raw], dim=1).float()
    distances = torch.cat([level["box"] for level in raw], dim=1).float()
    boxes = torch.cat((points - distances[..., :2], points + distances[..., 2:]), dim=-1)
    strides = torch.cat([
        points.new_full((level["cls"].shape[1],), level["stride"]) for level in raw
    ])
    phase = raw[0]["phase"].float()
    p3_count = phase.shape[1]
    offsets = F.pad(phase.detach(), (0, 0, 0, points.shape[1] - p3_count))
    rows = []
    for i, target in enumerate(targets):
        gt = target["boxes"].to(points, non_blocking=True)
        labels = target["labels"].to(device=points.device, dtype=torch.long, non_blocking=True) - 1
        ignored = target["ignore_boxes"].to(points, non_blocking=True)
        valid = inside(points[i], rects[i])
        excluded = inside(points[i, None, :, :], ignored[:, None, :]).any(0)
        if len(gt):
            matched, positive = assign(logits[i], points[i], boxes[i], gt, labels, valid)
            assigned = gt[matched]
            quality, giou = overlaps(boxes[i], assigned)
            class_target = F.one_hot(labels[matched], logits.shape[-1]) * (
                quality.detach() * positive
            )[:, None]
            moved = points[i] + offsets[i]
            ltrb = torch.cat((moved - assigned[:, :2], assigned[:, 2:] - moved), dim=-1)
            ltrb = (ltrb / strides[:, None]).clamp(0, REG_MAX)
            lower = ltrb.long()
            upper = (lower + 1).clamp_max(REG_MAX)
            weight = ltrb - lower
            log_prob = box_logits[i].unflatten(-1, (4, REG_MAX + 1)).log_softmax(-1)
            low = log_prob.gather(-1, lower.unsqueeze(-1)).squeeze(-1)
            high = log_prob.gather(-1, upper.unsqueeze(-1)).squeeze(-1)
            dfl_loss = (-torch.lerp(low, high, weight).mean(-1) * positive).sum()
            giou_loss = ((1 - giou) * positive).sum()
            p3_positive = positive[:p3_count]
            centers = (assigned[:p3_count, :2] + assigned[:p3_count, 2:]) * .5
            desired_phase = (centers - points[i, :p3_count]).clamp(-2, 2)
            phase_error = F.smooth_l1_loss(phase[i], desired_phase, reduction="none")
            phase_loss = (phase_error.mean(-1) * p3_positive).sum() / p3_positive.sum().clamp_min(1)
        else:
            positive = torch.zeros_like(valid)
            class_target = torch.zeros_like(logits[i])
            giou_loss = boxes[i].sum() * 0
            dfl_loss = box_logits[i].sum() * 0
            phase_loss = phase[i].sum() * 0
        supervised = valid & (~excluded | positive)
        qfl = F.binary_cross_entropy_with_logits(logits[i], class_target, reduction="none")
        qfl = (qfl * (logits[i].sigmoid() - class_target).square()).sum(-1)
        count = positive.sum()
        normalizer = count.clamp_min(1)
        rows.append(torch.stack((
            count, (qfl * supervised).sum() / normalizer, giou_loss / normalizer,
            dfl_loss / normalizer, phase_loss,
        )))
    stats = torch.stack(rows)
    return (stats[:, 1:] * stats.new_tensor((1., 2., .5, .05))).sum(-1).mean(), stats.detach()
