"""Detection-derived foreground and same-tile identity targets for CMAP V3."""

import torch
from torch.nn import functional as F

from .joint_model import neighbour_views


@torch.no_grad()
def core_labels(grid, valid, targets, assignment, *, diagnostics=False):
    """Return assigned GT index plus one, clear background zero, or ignore -1."""
    points = grid[0].flatten(1).T
    rows, overlaps = [], []
    for index, target in enumerate(targets):
        boxes = target["boxes"].to(points)
        ignore = target["ignore_boxes"].to(points)
        matched = assignment["assigned_gt"][index].flatten()
        outside = assignment["outside_fallback"][index].flatten()
        labels, conflicts = [], []
        for part, gt_index, fallback_outside in zip(
            points.split(2048), matched.split(2048), outside.split(2048), strict=True
        ):
            point = part[:, None, :]
            covered = ((point >= boxes[:, :2]) & (point < boxes[:, 2:])).all(-1)
            ignored = ((point >= ignore[:, :2]) & (point < ignore[:, 2:])).all(-1).any(-1)
            eligible = ~(ignored | fallback_outside)
            label = torch.where(eligible & ~covered.any(-1), 0, -1)
            if len(boxes):
                chosen = boxes[gt_index.clamp_min(0)]
                center = (chosen[:, :2] + chosen[:, 2:]) * 0.5
                in_core = ((part - center).abs() < 0.25 * (chosen[:, 2:] - chosen[:, :2])).all(-1)
                label = torch.where(eligible & (gt_index >= 0) & in_core, gt_index + 1, label)
            labels.append(label)
            if diagnostics:
                centers = (boxes[:, :2] + boxes[:, 2:]) * 0.5
                cores = ((point - centers).abs() < 0.25 * (boxes[:, 2:] - boxes[:, :2])).all(-1)
                conflicts.append(torch.stack((covered.sum(-1) > 1, cores.sum(-1) > 1)))
        rows.append(torch.cat(labels).view_as(valid[index]))
        if diagnostics:
            overlaps.append(torch.cat(conflicts, dim=1).reshape(2, *valid.shape[-2:]))
    return torch.stack(rows).masked_fill(~valid, -1), overlaps


def identity_pairs(cosine, unknown, labels, same_tile, *, statistics=False):
    """Reuse the last region refresh's cosine and count each edge once."""
    eligible = (labels > 0) & (unknown < 1)
    # The last four offsets enumerate one direction of each distinct edge.
    neighbor_labels = torch.cat(neighbour_views(labels)[5:], dim=1)
    neighbor_eligible = torch.cat(neighbour_views(eligible)[5:], dim=1)
    pairs = eligible & neighbor_eligible & same_tile[:, 5:]
    error = (cosine[:, 5:] - (labels == neighbor_labels).to(cosine.dtype)).square()
    numerator, count = (error * pairs).sum(), pairs.sum()
    denominator = count.clamp_min(1)
    result = numerator / denominator, pairs
    if statistics:
        labeled = ((labels > 0) & (neighbor_labels > 0) & same_tile[:, 5:]).sum()
        return (*result, (numerator.detach(), denominator, labeled, count))
    return result


@torch.no_grad()
def _level_counts(targets, assignment, labels, pairs, overlaps):
    inbound = [view[:, index:index + 1] for index, view in enumerate(neighbour_views(pairs, inbound=True)[5:])]
    pair_points = pairs.any(1, keepdim=True) | torch.cat(inbound, dim=1).any(1, keepdim=True)
    rows = []
    for index, target in enumerate(targets):
        matched = assignment["assigned_gt"][index, 0]
        chosen = labels[index, 0] - 1
        detection = matched >= 0
        auxiliary = chosen >= 0
        counts = []
        for assignments, mask in (
            (matched, detection),
            (chosen, auxiliary),
            (chosen, pair_points[index, 0]),
            (matched, detection & assignment["outside_fallback"][index, 0]),
            (chosen, auxiliary & overlaps[index][0]),
            (chosen, auxiliary & overlaps[index][1]),
        ):
            counts.append(torch.bincount(assignments[mask], minlength=len(target["boxes"])))
        rows.append(torch.stack(counts, dim=1))
    return rows


@torch.no_grad()
def _coverage_report(targets, levels):
    report = {stride: {} for stride in levels}
    no_core = 0
    for index, target in enumerate(targets):
        boxes = target["boxes"]
        inner, outer = boxes[:, None, :], boxes[None, :, :]
        enclosed = ((inner[..., :2] >= outer[..., :2]).all(-1)
                    & (inner[..., 2:] <= outer[..., 2:]).all(-1)
                    & (inner != outer).any(-1))
        nested_ids = enclosed.any(1).nonzero(as_tuple=True)[0].tolist()
        category_ids = target["labels"].tolist()
        counts = torch.stack([rows[index] for rows in levels.values()]).cpu()
        by_target = counts.sum(0)
        no_core += int(((by_target[:, 0] > 0) & (by_target[:, 1] == 0)).sum())
        for stride, level in zip(levels, counts.tolist(), strict=True):
            for gt_index in nested_ids:
                det, fg, pair, fallback, boxes_overlap, cores_overlap = level[gt_index]
                fields = {
                    "nested_targets": 1,
                    "detection_covered_targets": int(det > 0),
                    "auxiliary_covered_targets": int(fg > 0),
                    "pair_covered_targets": int(pair > 0),
                    "detection_positive_points": det,
                    "auxiliary_positive_points": fg,
                    "identity_pair_points": pair,
                    "outside_fallback_points": fallback,
                    "overlapping_box_core_points": boxes_overlap,
                    "overlapping_gt_core_points": cores_overlap,
                }
                category = report[stride].setdefault(category_ids[gt_index], dict.fromkeys(fields, 0))
                for key, value in fields.items():
                    category[key] += value
    return {"nested_by_stride_and_class": report, "detected_targets_without_auxiliary_core": no_core}


SUPERVISION_COLUMNS = (
    "foreground_numerator", "foreground_denominator", "foreground_points",
    "identity_numerator", "identity_denominator", "identity_labeled_pairs", "identity_loss_pairs",
)


def auxiliary_loss(details, targets, assignments, *, diagnostics=False, statistics=False):
    """Reuse the detector's ordering, scale selection and fallback decisions."""
    foreground, identity, coverage = [], [], {}
    sufficient = []
    for stride, row in details.items():
        state, valid = row["state"], row["valid"]
        labels, overlaps = core_labels(row["grid"], valid, targets, assignments[stride], diagnostics=diagnostics)
        supervised = labels >= 0
        with torch.autocast(state.p.device.type, enabled=False):
            fg = F.binary_cross_entropy(state.p.float().clamp(1e-6, 1 - 1e-6), (labels > 0).float(), reduction="none")
            fg_numerator = (fg * supervised).sum()
            fg_count = supervised.sum()
            fg_denominator = fg_count.clamp_min(1)
            foreground.append(fg_numerator / fg_denominator)
            owner, pairs, *pair_stats = identity_pairs(
                row["identity_cosine"], state.unknown, labels, row["same_core"], statistics=statistics
            )
            identity.append(owner)
            if statistics:
                sufficient.append(torch.stack((fg_numerator.detach(), fg_denominator, fg_count, *pair_stats[0])))
        if diagnostics:
            coverage[stride] = _level_counts(targets, assignments[stride], labels, pairs, overlaps)
    fg = torch.stack(foreground).mean()
    owner = torch.stack(identity).mean()
    report = {}
    if diagnostics:
        report = _coverage_report(targets, coverage)
        report.update(foreground=float(fg.detach()), ownership=float(owner.detach()))
    if statistics:
        report["supervision"] = torch.stack(sufficient)
    return 0.25 * (fg + owner), report
