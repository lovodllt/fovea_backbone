"""Independent valid-token and per-tile reference for canonical V6."""

import copy

import torch
from torch.nn import functional as F


def reference(model, c3, state, ids, valid):
    _, _, h, w = c3.shape
    rows, cols = h // 4, w // 4
    old16 = state["memory16"].reshape(rows * 2, cols * 2, -1)
    old32 = state["memory32"].reshape(rows, cols, -1)
    updated16, updated32 = {}, {}
    for tile in ids[0, valid[0]].tolist():
        y, x = divmod(tile, cols)
        rgb_feature = c3[:, :, 4 * y : 4 * y + 4, 4 * x : 4 * x + 4]
        pooled = F.avg_pool2d(rgb_feature, 2).flatten(2).transpose(1, 2)
        current = model.in16(pooled)
        previous = old16[2 * y : 2 * y + 2, 2 * x : 2 * x + 2].reshape(1, 4, -1)
        z = current + model.self16(current, current, current, need_weights=False)[0]
        z = model.norm16(
            z + model.cross16(z, previous, previous, need_weights=False)[0]
        )
        updated16[tile] = z.reshape(2, 2, -1)
        updated32[tile] = model.in32(z.mean(1))[0]
    if updated32:
        tokens = torch.stack(list(updated32.values()))[None]
        for tile, token in tuple(updated32.items()):
            y, x = divmod(tile, cols)
            neighbors = torch.stack(
                [
                    (
                        old32[i, j]
                        if 0 <= i < rows and 0 <= j < cols
                        else torch.zeros_like(old32[0, 0])
                    )
                    for i in range(y - 1, y + 2)
                    for j in range(x - 1, x + 2)
                ]
            )[None]
            q = token.reshape(1, 1, -1)
            current = q + model.self32(q, tokens, tokens, need_weights=False)[0]
            updated32[tile] = model.norm32(
                current
                + model.cross32(current, neighbors, neighbors, need_weights=False)[0]
            )[0, 0]
    if not updated16:
        return state["memory16"], state["memory32"]
    new16, new32 = [], []
    for y in range(rows):
        row16, row32 = [], []
        for x in range(cols):
            tile = y * cols + x
            row16.append(
                updated16.get(tile, old16[2 * y : 2 * y + 2, 2 * x : 2 * x + 2])
            )
            row32.append(updated32.get(tile, old32[y, x]))
        new16.append(torch.cat(row16, dim=1))
        new32.append(torch.stack(row32))
    return torch.cat(new16, dim=0).reshape_as(state["memory16"]), torch.stack(
        new32
    ).reshape_as(state["memory32"])


@torch.inference_mode(False)
@torch.enable_grad()
def check(model, first, second, bucket=64, dtype=torch.float64):
    """Compare one warm B1 step. Input gradients refer to the current RGB frame."""
    model = copy.deepcopy(model).to(device=first.device, dtype=dtype).eval()
    first = first.detach().to(dtype)
    second = second.detach().to(dtype)
    with torch.no_grad():
        _, state, _ = model.step(first)
    params = [
        p
        for name, p in model.named_parameters()
        if name.split(".")[0]
        in (
            "in16",
            "self16",
            "cross16",
            "norm16",
            "in32",
            "self32",
            "cross32",
            "norm32",
        )
    ]
    a = second.clone().requires_grad_()
    actual_preview = model.route_preview(a, state)
    _, actual, info = model.step(a, state, bucket=bucket, preview=actual_preview)
    b = second.clone().requires_grad_()
    hint = model.route_preview(b, state)
    shallow_state = {**state["shallow"], "threshold": hint["threshold"]}
    _, c3, _, route = model.shallow(
        b,
        shallow_state,
        k=bucket,
        threshold=hint["threshold"],
        route_precomputed=hint,
    )
    same_route = all(torch.equal(info[key], route[key]) for key in ("indices", "valid"))
    selected = int(route["valid"].sum())
    if not selected:
        return {
            "passed": False,
            "reason": "no selected tile in this pair",
            "valid_tiles": 0,
        }
    expected = reference(model, c3, state, route["indices"], route["valid"])
    actual = actual["memory16"], actual["memory32"]
    # Identical non-symmetric probe prevents layer norm sums from cancelling gradients.
    probes = tuple(
        torch.arange(p.numel(), device=p.device, dtype=dtype).sin().reshape_as(p)
        for p in expected
    )
    ga = torch.autograd.grad(
        sum((x * w).sum() for x, w in zip(actual, probes)), [a, *params]
    )
    gb = torch.autograd.grad(
        sum((x * w).sum() for x, w in zip(expected, probes)), [b, *params]
    )

    def compare(left, right):
        differences = [(x.detach() - y.detach()).double() for x, y in zip(left, right)]
        l2 = sum(x.square().sum() for x in differences).sqrt()
        norm = sum(x.detach().double().square().sum() for x in right).sqrt()
        return {
            "max_abs": max(float(x.abs().max()) for x in differences),
            "relative_l2": float(l2 / norm.clamp_min(1e-30)),
        }

    errors = {
        "p4": compare(actual[:1], expected[:1]),
        "p5": compare(actual[1:], expected[1:]),
        "input_gradient": compare(ga[:1], gb[:1]),
        "parameter_gradient": compare(ga[1:], gb[1:]),
    }
    tolerance = 1e-10 if dtype == torch.float64 else 1e-4
    return {
        "passed": same_route
        and all(v["relative_l2"] <= tolerance for v in errors.values()),
        "same_route": same_route,
        "valid_tiles": selected,
        "slots": info["valid"].numel(),
        "dtype": str(dtype),
        "relative_l2_tolerance": tolerance,
        **errors,
    }
