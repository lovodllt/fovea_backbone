"""Replay failing VID clips and isolate BF16 errors on their affected points."""

import argparse
import json
from pathlib import Path

import torch

from project_config import DET_HW, V61_BUCKETS, V62_BACKBONE, VID_VAL
from .modern_checkpoint import capture_v61_frame
from .modern_video_parity import bf16_step_at_magnitude, ulp_order
from .prod_model import _decode_stream_tree
from .smoke import copy_tree
from .stream_smoke import choose_sequences
from .v61_model import enable_deployment
from .v62_check import configure_ieee, image_frame, load_locked
from .v62_model import Model, flat
from .v62_reference import features_from_state, prediction_reference
from .wide_route import overflow_capacity


CLIPS = {
    "uav0000086_00000_v",
    "uav0000137_00458_v",
    "uav0000268_05773_v",
    "uav0000305_00000_v",
}


def bad_points(actual, expected, mask, probability):
    actual, expected = actual.float(), expected.float()
    difference = (actual - expected).abs()
    exceed = difference > torch.maximum(bf16_step_at_magnitude(actual, expected),
                                         torch.full_like(difference, 2.**-7))
    if probability:
        actual, expected = actual.sigmoid(), expected.sigmoid()
        exceed |= (actual - expected).abs() > bf16_step_at_magnitude(actual, expected)
        exceed |= (ulp_order(actual) - ulp_order(expected)).abs() > 1
    return torch.where(exceed[0] & mask[0, :, None])


def sparse_trace(model, state, ids, valid):
    """Reconstruct the exact eager sparse head against the committed graph FPN."""
    head = model.head
    traces = []
    for tile, field in zip((4, 2, 1), state["fpn"].values(), strict=True):
        patch = model._patch(field, ids, valid, tile, 1, True)
        conv = head.context(patch)
        context = torch.nn.functional.gelu(head.context_norm(conv))
        traces.append({"context.conv": flat(conv), "context.output": flat(context)})
    packed = torch.cat([level["context.output"] for level in traces], 1).transpose(1, 2).unsqueeze(-1)
    handles = []

    def attach(module, name):
        def watch(_, inputs, value):
            for trace, part in zip(traces, flat(value).split((16, 4, 1), dim=1), strict=True):
                trace[name] = part
        handles.append(module.register_forward_hook(watch))

    for name, tower in (("cls", head.cls_tower), ("box", head.box_tower)):
        for index, module in enumerate(tower):
            if index % 3 != 1:
                attach(module, f"{name}.{index}")
    attach(head.classifier, "cls")
    attach(head.regressor, "box_logits")
    try:
        head.logits(packed)
    finally:
        for handle in handles:
            handle.remove()
    return traces


def stage_rows(model, state, active, ids, valid, expected_trace, failures):
    fpn = state["fpn"]
    th, tw = fpn["fpn_p5"].shape[-2:]
    features = features_from_state(state)
    c2 = _decode_stream_tree(state["backbone"]["shallow"])["c2"]
    actual_trace = {}
    prediction_reference(model, c2, features, active, trace=actual_trace, committed_pyramid=fpn)
    sparse = sparse_trace(model, state, ids, valid)
    rows = []
    for level, field, points, channels in failures:
        tile = (4, 2, 1)[level]
        width = tw * tile
        y, x = points // width, points % width
        target_ids = (y // tile) * tw + x // tile
        slots = (target_ids[:, None] == ids[0]) & valid[0]
        if not bool((slots.sum(1) == 1).all()):
            raise RuntimeError("each failing point must map to exactly one valid graph tile")
        slot = slots.long().argmax(1)
        local = (y % tile) * tile + x % tile
        stages = {}
        branch = "cls" if field == "cls" else "box"
        for key, reference in expected_trace[level].items():
            if not (key.startswith(("context", branch)) or key == field):
                continue
            a = actual_trace[level][key][0, points].float()
            b = reference[0, points].float()
            c = sparse[level][key][slot, local].float()
            stages[key] = {"reference_fpn_vs_committed_fpn_max": float((a-b).abs().max()),
                           "committed_dense_vs_eager_sparse_max": float((a-c).abs().max())}
        graph_logits = state["preds"][str(level)][field][0, points, channels]
        sparse_logits = sparse[level][field][slot, local, channels]
        rows.append(dict(level=level+3, field=field, points=points.tolist(),
                         channels=channels.tolist(), graph=graph_logits.tolist(),
                         sparse_eager=sparse_logits.tolist(),
                         reference=expected_trace[level][field][0, points, channels].tolist(),
                         stages=stages))
    return rows


@torch.inference_mode()
def projection_comparison(model, state, ids, valid):
    """Compare full and deployed tile shapes on their exact common inputs."""
    from torch.nn import functional as F

    c3, c4, c5 = features_from_state(state)
    c2 = _decode_stream_tree(state["backbone"]["shallow"])["c2"]
    cases = (("lateral5", c5, model.lateral5, 1, 1), ("lateral4", c4, model.lateral4, 2, 2),
             ("lateral3", c3, model.lateral3, 4, 4), ("c2_to_p3", c2, model.c2_to_p3, 8, 4))

    def project(x, layer, method):
        conv = lambda value, weight, bias: F.conv2d(value, weight, bias, stride=layer.stride)
        if method == "native":
            return layer(x)
        if method == "channels_last":
            return layer(x.contiguous(memory_format=torch.channels_last))
        if method == "bf16_rounded_bias":
            output = conv(x, layer.weight, None)
            return (output.float() + layer.bias.float()[None, :, None, None]).to(output.dtype)
        weight = layer.weight.float()
        x = x.float()
        with torch.autocast("cuda", enabled=False):
            if method == "fp32_matmul":
                kh, kw = layer.kernel_size
                sh, sw = layer.stride
                cells = x.unfold(2, kh, sh).unfold(3, kw, sw)
                b, _, h, w, _, _ = cells.shape
                rows = cells.permute(0, 2, 3, 1, 4, 5).reshape(b, h*w, -1)
                output = F.linear(rows, weight.flatten(1), layer.bias.float())
                output = output.transpose(1, 2).reshape(b, -1, h, w)
            else:
                output = conv(x, weight, layer.bias.float())
        return output.to(torch.bfloat16)

    def compare(a, b):
        difference = (a.float() - b.float()).abs()
        return {"different": int(difference.count_nonzero()), "max_abs": float(difference.max())}

    def fp(x):
        return x[valid.flatten()]

    modes = ("native", "channels_last", "bf16_rounded_bias", "fp32", "fp32_matmul")
    projections = {}
    for name, field, layer, source_tile, dest_tile in cases:
        patch = model._patch(field, ids, valid, source_tile, 0, True)
        projections[name] = {}
        for method in modes:
            dense = project(field, layer, method)
            sparse = project(patch, layer, method)
            target = model._patch(dense, ids, valid, dest_tile, 0, True)
            projections[name][method] = compare(fp(sparse), fp(target))
        dense = project(field, layer, "fp32_matmul")
        sparse = project(patch, layer, "fp32")
        target = model._patch(dense, ids, valid, dest_tile, 0, True)
        projections[name]["sparse_fp32_vs_dense_fp32_matmul"] = compare(fp(sparse), fp(target))
    return projections


@torch.inference_mode()
def run(output, source, lock, *, projections=False):
    device = torch.device("cuda", 0)
    torch.set_num_threads(1)
    configure_ieee()
    torch.manual_seed(215)
    model = load_locked(Model(), lock).to(device=device, memory_format=torch.channels_last).eval()
    enable_deployment(model)
    results = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        seqs = [(name, frames) for name, frames in choose_sequences(source) if name in CLIPS]
        sample, rect = image_frame(seqs[0][1][0][1].read_bytes(), DET_HW, device)
        image = sample.contiguous(memory_format=torch.channels_last)
        _, state, _ = model.step(image, valid_rects=rect)
        n = image.shape[-2] // 32 * (image.shape[-1] // 32)
        capacities = (*V61_BUCKETS, *sorted({overflow_capacity(k, n) for k in range(513, n+1)}))
        graph, _, info = capture_v61_frame(model, image, state, rect, capacities)
        try:
            for sequence, frames in seqs:
                rows, previous = [], None
                for ordinal, (frame, path) in enumerate(frames):
                    new_image, new_rect = image_frame(path.read_bytes(), DET_HW, device)
                    image.copy_(new_image)
                    rect.copy_(new_rect)
                    if ordinal == 0:
                        _, cold, cold_info = model.step(image, valid_rects=rect)
                        copy_tree(state, cold)
                        active = cold_info["active"]
                    else:
                        graph.replay()
                        active = info["active"]
                    c2 = _decode_stream_tree(state["backbone"]["shallow"])["c2"]
                    features = features_from_state(state)
                    gold = prediction_reference(model, c2, features, active, previous)
                    failures = []
                    for level, tile in enumerate((4, 2, 1)):
                        mask = active.reshape(1, image.shape[-2] // 32, image.shape[-1] // 32)
                        mask = mask.repeat_interleave(tile, 1).repeat_interleave(tile, 2).flatten(1)
                        for field in ("cls", "box_logits"):
                            a, b = state["preds"][str(level)][field], gold["preds"][str(level)][field]
                            points, channels = bad_points(a, b, mask, field == "cls")
                            if points.numel():
                                failures.append((level, field, points, channels))
                    if failures:
                        trace = {}
                        prediction_reference(model, c2, features, active, previous, trace=trace)
                        if ordinal == 0:
                            raise RuntimeError(f"Cold full-canvas path disagrees with reference: {sequence}/{frame}")
                        cap = int(info["executed_slots"])
                        report = stage_rows(model, state, active, info["indices"][:, :cap],
                                            info["valid"][:, :cap], trace, failures)
                        row = dict(frame=frame, active=int(active.sum()), failures=report)
                        if projections:
                            row["projections"] = projection_comparison(
                                model, state, info["indices"][:, :cap], info["valid"][:, :cap])
                        rows.append(row)
                    previous = gold
                results[sequence] = rows
                output.write_text(json.dumps(results, indent=2) + "\n")
        finally:
            graph.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--vid-root", default=VID_VAL, type=Path)
    parser.add_argument("--lock", default=V62_BACKBONE, type=Path)
    parser.add_argument("--projections", action="store_true")
    args = parser.parse_args()
    run(args.output, args.vid_root, args.lock, projections=args.projections)


if __name__ == "__main__":
    main()
