"""Fixed-sample CMAP V3 learning diagnostics without a training update."""

from math import isfinite, sqrt

import numpy as np
import torch

from .diagnostic_state import scalar_statistics
from .joint_model import STRIDES
from .static_data import make_static_batch
from .static_detector import flat
from .v3_regions import CANDIDATES, MIN_AREA, SLOTS, TILE_OFFSETS, TILE_SIZE, _tile_accumulate, _tiles
from .v3_supervision import auxiliary_loss, core_labels


def _stats(values):
    values = values.detach().cpu().numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite fixed-sample diagnostic state")
    return scalar_statistics(values)


def _fraction(numerator, denominator):
    return numerator / denominator if denominator > 0 else None


def _cross_gt_support(weights, core, labels, area_shape):
    """Sum per-GT support at each fixed slot, retaining the image in every slot key."""
    batch, tile_h, tile_w, slots = area_shape
    b, y, x = core[:, 0].nonzero(as_tuple=True)
    values = weights.permute(0, 2, 3, 1)[b, y, x].cpu().numpy()
    gt = labels[b, 0, y, x].cpu().numpy()
    b, y, x = (v.cpu().numpy()[:, None] for v in (b, y, x))
    offsets = np.repeat(np.asarray(TILE_OFFSETS), SLOTS, axis=0)
    tile_y, tile_x = y // TILE_SIZE + offsets[:, 0], x // TILE_SIZE + offsets[:, 1]
    channel = np.tile(np.arange(SLOTS), len(TILE_OFFSETS))
    roots = ((b * tile_h + tile_y) * tile_w + tile_x) * slots + channel
    legal = (tile_y >= 0) & (tile_y < tile_h) & (tile_x >= 0) & (tile_x < tile_w)
    roots = roots[legal]
    gt = np.broadcast_to(gt[:, None], legal.shape)[legal]
    values = values[legal]
    total_slots = batch * tile_h * tile_w * slots
    counts = np.zeros(total_slots, dtype=np.int64)
    total_core = np.zeros(total_slots)
    largest_core = np.zeros(total_slots)
    if len(roots):
        order = np.lexsort((gt, roots))
        roots, gt, values = roots[order], gt[order], values[order]
        start = np.flatnonzero(np.r_[True, (roots[1:] != roots[:-1]) | (gt[1:] != gt[:-1])])
        contribution = np.add.reduceat(values.astype(np.float64, copy=False), start)
        use = contribution > MIN_AREA
        root, mass = roots[start][use], contribution[use]
        np.add.at(total_core, root, mass)
        np.maximum.at(largest_core, root, mass)
        np.add.at(counts, root, 1)
    occupied = int(np.count_nonzero(counts))
    multiple = int(np.count_nonzero(counts >= 2))
    total = float(total_core.sum())
    mixed_mass = float((total_core - largest_core).sum())
    return dict(core_contributing_slots=occupied, multi_core_slots=multiple,
                multi_core_fraction_of_core_slots=_fraction(multiple, occupied),
                counted_core_support=total, support_outside_dominant_core=mixed_mass,
                weighted_core_impurity=_fraction(mixed_mass, total))


@torch.no_grad()
def _state_diagnostics(model, details, targets, assignments):
    result = {}
    for stride, row in details.items():
        valid, state = row["valid"], row["state"]
        labels, overlaps = core_labels(row["grid"], valid, targets, assignments[stride], diagnostics=True)
        conflict = torch.stack(overlaps).any(1, keepdim=True)
        core = (labels > 0) & ~conflict
        masks = {"valid": valid, "unambiguous_gt_core": core, "clear_background": labels == 0}
        last = row["rounds"][-1]
        refresh = next(phase for phase in reversed(row["rounds"]) if phase["refresh"])
        _, concentration = model.regions[str(stride)].concentration(state.q, state.unknown, valid)
        metrics = dict(mass=state.m, incoming_mass=last["raw_mass"], retention=last["retention"],
                       foreground_p=state.p, unknown=state.unknown, concentration=concentration,
                       G_channel_rms=refresh["G"].float().square().mean(1, keepdim=True).sqrt())
        strata = {key: {name: _stats(value[mask].float()) for name, value in metrics.items()}
                  for key, mask in masks.items()}

        weights = state.p.float() * state.q.float()
        local = _tiles(weights).sum(-2)
        valid_cells = _tiles(valid.float()).sum(-2)
        shape = (*local.shape[:3], CANDIDATES // SLOTS, SLOTS, 1)
        area = _tile_accumulate(local.reshape(shape)).squeeze(-1)
        eligible = _tile_accumulate(valid_cells.expand_as(local).reshape(shape)).squeeze(-1) > 0
        active = eligible & (area > MIN_AREA)
        if not bool(torch.isfinite(area).all()):
            raise FloatingPointError("Nonfinite fixed-sample support area")
        active_count, eligible_count = int(active.sum()), int(eligible.sum())
        support = dict(eligible_slots=eligible_count, active_slots=active_count,
                       active_ratio=_fraction(active_count, eligible_count), area=_stats(area[eligible]),
                       H_channel_rms=_stats(refresh["H"].float().square().mean(-1).sqrt()[active]),
                       **_cross_gt_support(weights, core, labels, area.shape))
        result[f"S{stride}"] = dict(strata=strata, support=support,
                                    excluded_ambiguous_valid_points=int((valid & ~core & (labels != 0)).sum()))
    return result


def _parameter_group(name):
    fields = name.split(".")
    root = fields[0]
    if root in ("stem", "phase_project"):
        return "stem", "S4"
    if root == "lower":
        return "feature_update", f"S{STRIDES[int(fields[1]) + 1]}"
    if root == "raise_semantic":
        return "feature_update", f"S{STRIDES[int(fields[1])]}"
    if root == "head":
        if fields[1] == "projections":
            return "shared_readout", f"S{STRIDES[int(fields[2])]}"
        if fields[1] in ("classifier", "class_tower"):
            return "classification_readout", "shared"
        return "box_quality_readout", "shared"
    if root == "regions":
        group = "ownership" if fields[2] in ("compatibility", "unknown_score") else "H_G"
        return group, f"S{fields[1]}"
    if root in ("down", "up"):
        branch = fields[3] if root == "down" else fields[2]
        group = {"foreground": "birth", "coarse_proposal": "birth", "retention_head": "retention",
                 "kappa_eta": "ownership", "center_head": "box_quality_readout",
                 "update": "feature_update", "message": "feature_update"}[branch]
        return group, f"S{fields[1]}"
    raise ValueError(f"Unclassified V3 diagnostic parameter: {name}")


def _gradient_diagnostics(model, loss):
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, [p for _, p in named], allow_unused=True)
    present = [(grad.detach().float().norm(), grad.count_nonzero()) for grad in grads if grad is not None]
    values = iter(torch.stack([torch.stack((norm.double(), nonzero.double()))
                              for norm, nonzero in present]).cpu().tolist() if present else [])
    groups = {}
    for (name, p), grad in zip(named, grads, strict=True):
        group, level = _parameter_group(name)
        norm, nonzero = next(values) if grad is not None else (0., 0)
        if not isfinite(norm):
            raise FloatingPointError(f"Nonfinite diagnostic gradient: {name}")
        by_level = groups.setdefault(group, {})
        for key in ("all", level):
            item = by_level.setdefault(key, dict(parameter_tensors=0, parameter_scalars=0,
                                                none_tensors=0, zero_tensors=0, nonzero_scalars=0, sum_squares=0.))
            item["parameter_tensors"] += 1
            item["parameter_scalars"] += p.numel()
            item["none_tensors"] += int(grad is None)
            item["zero_tensors"] += int(grad is not None and not nonzero)
            item["nonzero_scalars"] += int(nonzero)
            item["sum_squares"] += norm**2
    for levels in groups.values():
        for item in levels.values():
            total = item.pop("sum_squares")
            item.update(l2=sqrt(total), rms=sqrt(total / item["parameter_scalars"]))
    return groups


def learning_diagnostics(model, rows, *, canvas, device, use_mass, step):
    """Evaluate the fixed training cohort at a committed-update boundary."""
    if len(rows) != 4 or step not in (0, 500, 1000):
        raise ValueError("V3 learning diagnostics expect four fixed rows at step 0, 500, or 1000")
    device = torch.device(device)
    modules = [(module, module.training) for module in model.modules()]
    rng_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    try:
        model.eval()
        with torch.inference_mode(False), torch.random.fork_rng(devices=rng_devices), torch.enable_grad():
            images, rects, targets, _ = make_static_batch(rows, canvas, device, augment=False)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                raw, details = model(images, rects, use_mass=use_mass, return_details=True)
                centers = torch.cat([flat(row["centers_final"]) for row in details.values()], dim=1)
                detection, records, assignments = model.head.loss_batch(
                    raw, targets, rects, [centers], include_center_aux=True,
                    return_assignments=True, return_matched=True,
                )
                aux, supervision = auxiliary_loss(details, targets, assignments, diagnostics=True)
                loss = detection + aux
            if not bool(loss.isfinite()):
                raise FloatingPointError("Nonfinite fixed-sample diagnostic loss")
            scales = _state_diagnostics(model, details, targets, assignments)
            del raw, details, assignments, centers
            gradients = _gradient_diagnostics(model, loss)
        return dict(
            status="complete", optimizer_step=step, arm="ON" if use_mass else "OFF",
            image_ids=[int(target["image_id"] if "image_id" in target else target["id"]) for target in targets],
            batch_size=len(rows), canvas=list(canvas), weights="current_raw", augment=False,
            loss=dict(total=float(loss.detach()), detection=float(detection.detach()), auxiliary=float(aux.detach())),
            detection_by_image=records, supervision=supervision, scales=scales, gradients=gradients,
            definitions=dict(
                state_timing="Final state and transport step per scale; H and G from its latest refresh.",
                unambiguous_gt_core="Assigned central half-width/height core outside ignore and fallback, with no box/core overlap.",
                clear_background="Valid point outside all legal GT and ignore boxes, excluding outside fallback positives.",
                region_support="Area=sum(p*q). Eligible slot intersects a valid cell; active area is strictly above the threshold.",
                region_area_threshold=MIN_AREA,
                core_impurity="For each slot count each distinct per-image GT contribution above the area threshold. Weighted impurity is sum(core support minus largest GT support) divided by total counted core support.",
                gradient="Unclipped total diagnostic loss. RMS uses all trainable parameter scalars in the group, including unused; no optimizer/EMA update. H_G includes the shared node projection; birth includes local foreground and coarse proposal.",
            ),
        )
    finally:
        for module, training in modules:
            module.training = training
