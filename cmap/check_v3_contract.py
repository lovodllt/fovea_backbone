"""Exercise CMAP V3.0 geometry, transport, auxiliary labels and gradients."""

import json

import torch

from .v3_model import V3Model


def check_rounds(details, use_mass):
    counts = []
    max_mass_error = 0.
    seam_edges = 0
    for stride, row in details.items():
        valid, rounds = row["valid"], row["rounds"]
        counts.append((len(rounds), sum(step["refresh"] for step in rounds)))
        masses = None
        for index, step in enumerate(rounds):
            transition = step["transition"]
            torch.testing.assert_close(transition.sum(1, keepdim=True), valid.float(), atol=5e-7, rtol=0)
            torch.testing.assert_close(
                step["q"].sum(1, keepdim=True) + step["unknown"], valid.float(), atol=5e-7, rtol=0,
            )
            assert not step["flow"].masked_select(~step["legal"]).any()
            assert not step["raw_mass"].masked_select(~valid).any()
            source = step["source_mass"]
            torch.testing.assert_close(source, masses if use_mass and index else valid.float())
            flow = transition * step["retention"] * source
            torch.testing.assert_close(step["flow"], flow, atol=0, rtol=0)
            transported = (step["retention"] * source).sum((1, 2, 3))
            measured = step["raw_mass"].sum((1, 2, 3))
            torch.testing.assert_close(measured, transported, atol=1e-4, rtol=0)
            max_mass_error = max(max_mass_error, float((transported - measured).detach().abs().max()))
            masses = step["raw_mass"]
            torch.testing.assert_close(step["mass"], masses if use_mass else valid.float())
            if step["refresh"]:
                seam = step["legal"] & ~row["same_core"]
                assert not step["rho"].masked_select(seam).any()
                assert (step["fused_gate"].masked_select(seam) > 0).all()
                seam_edges += int(seam.sum())
                if stride == 4:
                    local, coarse = step["p_local"], step["p_coarse"]
                    assert (step["p"] >= local).all()
                    torch.testing.assert_close(step["p"], local + (1 - local) * coarse)
    assert counts == [(6, 3), (6, 3), (6, 3), (4, 2)]
    assert seam_edges > 0
    return {"transport_steps": 22, "ownership_and_hg_refreshes": 11,
            "cross_core_edges_checked": seam_edges, "max_mass_error": max_mass_error}


def check_support_phases():
    # Scan every one-pixel shift, including both canvas boundaries, along both axes.
    # A window that contains each axis independently exists because all tile pairs exist.
    windows = [(16 * (tile - 1), 16 * (tile + 2)) for tile in range(40)]
    for length in range(6, 33):
        for start in range(641 - length):
            assert any(lo <= start and start + length <= hi for lo, hi in windows)


def run(use_mass):
    torch.manual_seed(7)
    model = V3Model()
    images = torch.rand(2, 3, 32, 64)
    rects = torch.tensor([[0., 0., 64., 32.], [4., 4., 60., 28.]])
    targets = [
        dict(boxes=torch.tensor([[0., 0., 26., 26.], [4., 4., 18., 18.],
                                 [28.25, 15.25, 28.5, 15.5], [40., 0., 52., 12.]]),
             ignore_boxes=torch.tensor([[40., 0., 56., 16.]]), labels=torch.arange(4)),
        dict(boxes=torch.empty(0, 4), ignore_boxes=torch.tensor([[8., 8., 16., 16.]]),
             labels=torch.empty(0, dtype=torch.long)),
    ]
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        assert all(level["cls"].shape[0] == 1 for level in model(images[:1], rects[:1], use_mass=use_mass))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        raw, details = model(images, rects, use_mass=use_mass, return_details=True)
        loss, records, report = model.loss(raw, targets, rects, details, auxiliary=True, diagnostics=True)
    geometry = check_rounds(details, use_mass)
    assert all(level["cls"].shape[0] == 2 for level in raw)
    assert bool(loss.isfinite())
    nested = report["nested_by_stride_and_class"][4][1]
    assert (nested["detection_positive_points"], nested["auxiliary_positive_points"],
            nested["identity_pair_points"]) == (9, 4, 4)
    assert records[0]["represented_targets"] == 4
    assert report["detected_targets_without_auxiliary_core"] == 2
    s4 = details[4]
    center_loss = (s4["centers_final"] - s4["grid"]).masked_select(s4["valid"]).square().mean()
    g_grad, = torch.autograd.grad(center_loss, s4["rounds"][-2]["G"], retain_graph=True)
    assert bool(g_grad.isfinite().all() & (g_grad.abs().max() > 0))
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    return dict(geometry, nested_s4=nested, loss=float(loss.detach()), grad_norm=float(grad_norm),
                final_center_to_g_grad_norm=float(g_grad.norm()))


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    check_support_phases()
    print(json.dumps({"support_phase_lengths_px": [6, 32], "OFF": run(False), "ON": run(True)},
                     indent=2, allow_nan=False))
