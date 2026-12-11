"""Check fixed CMAP V3 region assignments and feedback against scalar FP64 math."""

import argparse
from itertools import product
import json
from math import sqrt
from pathlib import Path

import torch
from torch.nn import functional as F

from .v3_regions import FixedRegionSupport


def support_graph(valid):
    """Enumerate geometric edges from the fixed address contract."""
    batch, _, height, width = valid.shape
    th, tw = (height + 3) // 4, (width + 3) // 4
    slots = list(product(range(batch), range(th), range(tw), range(2)))
    entries = {slot: [] for slot in slots}
    candidates = {}
    for b, _, y, x in valid.nonzero().tolist():
        node = b, y, x
        candidates[node] = []
        for i, (dy, dx, s) in enumerate(product((-1, 0, 1), (-1, 0, 1), range(2))):
            slot = b, y // 4 + dy, x // 4 + dx, s
            if slot in entries:
                entries[slot].append((node, i))
                candidates[node].append((slot, i))
    return candidates, entries


def scalar_fp64(model, h, e, p, old_p, old_q, mass, old_h, candidates, entries):
    """Compute each dot product and read/write through explicit node and slot keys."""
    features = F.conv2d(torch.cat((h, e), dim=1), model.node_projection.weight, model.node_projection.bias)
    unknown = F.conv2d(features, model.unknown_score.weight, model.unknown_score.bias)
    p, old_p, mass = p[:, 0], old_p[:, 0], mass[:, 0]
    old_q = old_q.permute(0, 2, 3, 1)
    features = features.permute(0, 2, 3, 1)
    old_keys = F.linear(old_h, model.compatibility.weight)
    quality = {}
    for slot, edges in entries.items():
        if not edges:
            continue
        old_w = torch.stack([old_p[node] * old_q[node][i] for node, i in edges])
        bias = torch.stack([(mass[node] - 1) / (mass[node] + 1) for node, _ in edges])
        quality[slot] = torch.dot(old_w, bias) / old_w.sum()

    probability = {}
    impossible = h.new_full((), -torch.inf)
    for node, edges in candidates.items():
        b, y, x = node
        scores = [impossible] * 18 + [unknown[b, 0, y, x]]
        for slot, i in edges:
            key = old_keys[slot] + (1 - 2 * slot[-1])
            scores[i] = torch.dot(features[node], key) / sqrt(8) + quality[slot]
        probability[node] = torch.stack(scores).softmax(0)

    weight = {node: p[node] * q[:18] for node, q in probability.items()}
    summaries = {}
    for slot, edges in entries.items():
        _, ty, tx, _ = slot
        area_parts, feature_parts = [], []
        for node, i in edges:
            _, y, x = node
            v, u = (y + .5 - (4 * ty - 4)) / 12, (x + .5 - (4 * tx - 4)) / 12
            basis = h.new_tensor(((1 - v) * (1 - u), (1 - v) * u, v * (1 - u), v * u))
            payload = torch.cat((h.new_ones(1), features[node]))
            area_parts.append(weight[node][i])
            feature_parts.append(weight[node][i] * basis[:, None] * payload)
        summaries[slot] = ((sum(feature_parts) / sum(area_parts)).flatten()
                           if edges else h.new_zeros(36))

    projected = {slot: F.linear(value, model.feedback.weight) for slot, value in summaries.items()}
    feedback = {node: sum(weight[node][i] * projected[slot] for slot, i in edges)
                for node, edges in candidates.items()}
    return probability, summaries, feedback


def max_error(value, expected, *, atol=2e-13):
    torch.testing.assert_close(value, expected, atol=atol, rtol=2e-12)
    return float((value.detach() - expected.detach()).abs().max())


def cpu_audit():
    rng = torch.Generator().manual_seed(143)
    dtype = torch.float64
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(143)
        model = FixedRegionSupport(3).double()
    batch, height, width = 3, 9, 10
    valid = torch.ones(batch, 1, height, width, dtype=torch.bool)
    valid[0, :, 0] = False
    valid[0, :, 4, 4] = False
    valid[1] = False
    valid[1, :, :3, :6] = True
    valid[2] = False
    candidates, entries = support_graph(valid)
    h, e = (torch.randn((batch, 3, height, width), generator=rng, dtype=dtype).requires_grad_() for _ in range(2))
    p, old_p, mass = (torch.rand(valid.shape, generator=rng, dtype=dtype).requires_grad_() for _ in range(3))
    mass = mass * 7

    # First inference followed by differentiation exercises the cached candidate mask.
    with torch.inference_mode():
        model.initialize(e, valid)
    old_q, initial_unknown, old_h = model.initialize(e, valid)
    initial = torch.zeros_like(torch.cat((old_q, initial_unknown), 1))
    for (b, y, x), edges in candidates.items():
        channels = [i for _, i in edges] + [18]
        initial[b, channels, y, x] = 1 / len(channels)
    torch.testing.assert_close(torch.cat((old_q, initial_unknown), 1), initial, atol=0, rtol=0)
    assert old_h[2].count_nonzero() == 0

    old_q, old_h = old_q.detach().requires_grad_(), old_h.detach().requires_grad_()
    q, unknown, z = model.assign(h, e, valid, old_p, old_q, mass, old_h)
    g, summary = model.readout(z, p, q, valid)
    probability, summaries, feedback = scalar_fp64(model, h, e, p, old_p, old_q, mass, old_h, candidates, entries)
    slots = list(entries)
    node_indices = tuple(zip(*candidates))
    slot_indices = tuple(zip(*slots))
    actual_q = torch.cat((q, unknown), 1).permute(0, 2, 3, 1)
    actual_g = g.permute(0, 2, 3, 1)
    assert actual_q[initial.permute(0, 2, 3, 1) == 0].count_nonzero() == 0
    assert g.masked_select(~valid).count_nonzero() == 0
    expected_g = torch.stack(list(feedback.values()))
    expected_h = torch.stack([summaries[slot] for slot in slots])
    errors = dict(
        q_and_unknown=max_error(actual_q[node_indices], torch.stack(list(probability.values()))),
        H=max_error(summary[slot_indices], expected_h),
        G=max_error(actual_g[node_indices], expected_g),
    )
    occupancy = summary[slot_indices][..., ::9].sum(-1)
    torch.testing.assert_close(occupancy, occupancy.new_tensor([bool(edges) for edges in entries.values()]))

    inputs = (h, e, p, old_p, old_q, mass, old_h, *model.parameters())
    actual_objective = g.square().sum() + summary.square().sum()
    expected_objective = expected_g.square().sum() + expected_h.square().sum()
    actual_grad = torch.autograd.grad(actual_objective, inputs)
    expected_grad = torch.autograd.grad(expected_objective, inputs)
    assert all(grad.isfinite().all() and grad.abs().any() for grad in actual_grad)
    errors["gradients"] = max(max_error(a, b) for a, b in zip(actual_grad, expected_grad, strict=True))

    zero_p = torch.zeros_like(p, requires_grad=True)
    z, q = z.detach().requires_grad_(), q.detach().requires_grad_()
    zero_g, zero_h = model.readout(z, zero_p, q, valid)
    assert zero_g.count_nonzero() == zero_h.count_nonzero() == 0
    zero_grad = torch.autograd.grad(zero_g.sum() + zero_h.sum(), (z, zero_p, q))
    assert all(grad.isfinite().all() for grad in zero_grad)
    return dict(status="PASS", dtype="FP64", shape=[batch, height, width], valid_nodes=len(candidates),
                slots=len(slots), candidate_counts=sorted({len(edges) for edges in candidates.values()}),
                max_abs_error=errors, zero_support_finite_gradients=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write the JSON receipt to this path")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    result = json.dumps(cpu_audit(), indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
