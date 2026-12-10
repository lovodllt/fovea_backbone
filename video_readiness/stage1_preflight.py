#!/usr/bin/env python3
"""Numerical preflight checks, not a trained detector or GPU benchmark.

The cache model is F(h; b) = tanh(b + A @ h), with A[receiver, sender].
All cache states use FP32; the independent fixed-point reference uses FP64.
Run: python stage1_preflight.py --output stage1_results.json
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np


SEED = 20261210
F32 = np.float32


class CachedGraph:
    """Small exact-delta reference implementation with source-only messages.

    Read modifies b only. Relax uses one frozen Jacobi microbatch, records
    consumed b/aggregate snapshots, and only then publishes outgoing deltas.
    Geometry/edge edits must occur outside relax(); they update the aggregate.
    """

    def __init__(self, matrix, b, q=0.8, max_out=2):
        self.A = np.asarray(matrix, dtype=F32).copy()
        self.b = np.asarray(b, dtype=F32).copy()
        self.n = len(self.b)
        self.q = float(q)
        self.max_out = int(max_out)
        self._validate(self.A)
        self.h = np.zeros(self.n, dtype=F32)
        self.aggregate = self.A @ self.h
        self.bar_b = np.zeros_like(self.b)
        self.bar_aggregate = np.zeros_like(self.aggregate)
        self.b_version = np.zeros(self.n, dtype=np.int64)
        self.consumed_b_version = np.zeros(self.n, dtype=np.int64)
        self.graph_version = 0

    def _validate(self, a):
        if a.shape != (self.n, self.n) or not np.all(np.isfinite(a)):
            raise ValueError("Invalid influence matrix.")
        if not 0 < self.q < 1 or self.max_out < 1:
            raise ValueError("Need 0 < q < 1 and positive maximum out-degree.")
        if np.any(a < 0) or np.any(a > self.q / self.max_out + 1e-7):
            raise ValueError("Each nonnegative source weight must be <= q/D.")
        if np.any(np.count_nonzero(a, axis=0) > self.max_out):
            raise ValueError("Out-degree exceeds D.")
        if np.any(a.sum(axis=0) > self.q + 1e-6):
            raise ValueError("Full map is not certified contractive in l1.")

    def _ids(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        if ids.ndim != 1 or len(np.unique(ids)) != len(ids):
            raise ValueError("A microbatch needs unique one-dimensional ids.")
        if np.any(ids < 0) or np.any(ids >= self.n):
            raise ValueError("Node id out of range.")
        return ids

    def read(self, ids, values):
        ids = self._ids(ids)
        values = np.asarray(values, dtype=F32)
        if values.shape != ids.shape or not np.all(np.isfinite(values)):
            raise ValueError("Read requires one finite value per node.")
        self.b[ids] = values
        self.b_version[ids] += 1
        # Crucially, do not touch bar_b, h, or the consumed versions.

    def relax(self, ids):
        ids = self._ids(ids)
        # Phase 1: freeze all inputs before any state/message mutation.
        old_h = self.h[ids].copy()
        read_b = self.b[ids].copy()
        read_aggregate = self.aggregate[ids].copy()
        read_versions = self.b_version[ids].copy()
        # Phase 2: evaluate the selected nonlinear states.
        new_h = np.tanh(read_b + read_aggregate)
        # Phase 3: record exactly the inputs consumed, then commit states.
        self.bar_b[ids] = read_b
        self.bar_aggregate[ids] = read_aggregate
        self.consumed_b_version[ids] = read_versions
        self.h[ids] = new_h
        # Phase 4: publish new messages after recording consumed snapshots.
        self.aggregate += self.A[:, ids] @ (new_h - old_h)

    def set_edge(self, sender, receiver, weight):
        candidate = self.A.copy()
        candidate[receiver, sender] = F32(weight)
        self._validate(candidate)
        delta = candidate[receiver, sender] - self.A[receiver, sender]
        self.A = candidate
        self.aggregate[receiver] += delta * self.h[sender]
        self.graph_version += 1

    def exact_defect(self):
        return np.abs(np.tanh(self.b + self.A @ self.h) - self.h)

    def cached_bound(self):
        # Valid here because h == tanh(bar_b + bar_aggregate).
        return np.abs(self.b - self.bar_b) + np.abs(
            self.aggregate - self.bar_aggregate
        )

    def check_invariants(self):
        np.testing.assert_allclose(
            self.aggregate, self.A @ self.h, atol=3e-6, rtol=3e-6
        )
        np.testing.assert_allclose(
            self.h, np.tanh(self.bar_b + self.bar_aggregate), atol=2e-6
        )
        assert np.all(self.exact_defect() <= self.cached_bound() + 5e-6)


def fixed_point_reference(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    h = np.zeros_like(b)
    for _ in range(2000):
        nxt = np.tanh(b + a @ h)
        if np.max(np.abs(nxt - h)) < 1e-13:
            return nxt
        h = nxt
    raise AssertionError("Reference did not converge.")


def test_read_creates_internal_debt():
    g = CachedGraph([[0]], [0])
    old_aggregate = g.aggregate.copy()
    g.read([0], [1])
    np.testing.assert_array_equal(g.aggregate, old_aggregate)
    assert g.h[0] == 0 and g.bar_b[0] == 0
    assert g.b_version[0] != g.consumed_b_version[0]
    deficit = float(g.exact_defect()[0])
    assert deficit > 0.76
    assert float(abs(g.aggregate[0] - g.bar_aggregate[0])) == 0
    g.check_invariants()
    g.relax([0])
    assert float(g.exact_defect()[0]) < 1e-6
    return {"message_only_debt": 0.0, "actual_defect_after_read": deficit,
            "correct_input_debt_bound": 1.0}


def test_microbatch_commit_preserves_new_messages():
    g = CachedGraph([[0, .3], [.3, 0]], [.8, -.4])
    expected = np.tanh(g.b + g.A @ g.h)
    g.relax([0, 1])
    np.testing.assert_allclose(g.h, expected, atol=1e-7)
    g.check_invariants()
    pending = g.aggregate - g.bar_aggregate
    assert np.linalg.norm(pending) > .1
    first_pending = pending.tolist()
    expected = np.tanh(g.b + g.A @ g.h)
    g.relax([0, 1])
    np.testing.assert_allclose(g.h, expected, atol=2e-7)
    g.check_invariants()
    return {"new_messages_still_pending_after_first_microbatch": first_pending}


def test_cancelled_messages():
    a = np.zeros((3, 3), dtype=F32)
    a[2, 0] = a[2, 1] = .2
    g = CachedGraph(a, [1, -1, 0])
    g.relax([0, 1])
    g.check_invariants()
    assert abs(g.aggregate[2]) < 1e-7 and g.exact_defect()[2] < 1e-7
    norm_sum = float(.2 * (abs(g.h[0]) + abs(g.h[1])))
    assert norm_sum > .3
    return {"net_receiver_defect": float(g.exact_defect()[2]),
            "sum_of_message_norms": norm_sum}


def test_edge_insertion_and_deletion():
    g = CachedGraph(np.zeros((3, 3)), [1, -.5, 0])
    g.relax([0, 1])
    g.set_edge(0, 2, .3)
    g.check_invariants()
    with_edge = float(g.aggregate[2])
    assert with_edge > .2
    g.set_edge(0, 2, 0)
    g.check_invariants()
    assert abs(g.aggregate[2]) < 1e-7
    return {"aggregate_after_insert": with_edge,
            "aggregate_after_delete": float(g.aggregate[2])}


def test_random_cache_vs_dense_recomputation():
    rng = np.random.default_rng(SEED)
    n = 7
    a = np.zeros((n, n), dtype=F32)
    slots = []
    for sender in range(n):
        for receiver in rng.choice(n, size=2, replace=False):
            slots.append((sender, int(receiver)))
            a[receiver, sender] = rng.uniform(0, .35)
    g = CachedGraph(a, rng.normal(size=n))
    for _ in range(400):
        action = int(rng.integers(3))
        if action == 0:
            ids = rng.choice(n, size=2, replace=False)
            g.read(ids, rng.normal(size=2))
        elif action == 1:
            g.relax(rng.choice(n, size=3, replace=False))
        else:
            sender, receiver = slots[int(rng.integers(len(slots)))]
            g.set_edge(sender, receiver, rng.uniform(0, .35))
        g.check_invariants()
    reference = fixed_point_reference(g.A, g.b)
    for _ in range(100):
        g.relax(range(n))
    np.testing.assert_allclose(g.h, reference, atol=3e-6, rtol=3e-6)
    return {"mixed_operations_checked": 400,
            "final_max_reference_error": float(np.max(abs(g.h - reference)))}


def test_frozen_map_residual_descent():
    rng = np.random.default_rng(SEED + 1)
    margins = []
    for _ in range(100):
        a = rng.uniform(0, .22, (3, 3)).astype(F32)
        g = CachedGraph(a, rng.normal(size=3), q=.75, max_out=3)
        g.relax([0, 2])
        before = g.exact_defect()
        selected = [0, 1]
        g.relax(selected)
        after = float(g.exact_defect().sum())
        ceiling = float(before.sum() - (1 - g.q) * before[selected].sum())
        assert after <= ceiling + 3e-6
        margins.append(ceiling - after)
    return {"trials": 100, "minimum_descent_bound_slack": min(margins)}


def test_nonlocal_resolvent_certificate():
    a = np.array([[0, 0, 0], [.5, 0, 0], [0, .5, 0]], dtype=float)
    b = np.array([1, 0, 0], dtype=float)
    h = np.array([1, 0, 0], dtype=float)
    star = np.linalg.solve(np.eye(3) - a, b)
    defect = abs(b + a @ h - h)
    bound = np.linalg.solve(np.eye(3) - a, defect)
    assert defect[2] == 0 and abs(star[2] - h[2]) == .25
    np.testing.assert_allclose(abs(star - h), bound)
    return {"local_defect": defect.tolist(), "actual_error": abs(star-h).tolist(),
            "resolvent_bound": bound.tolist()}


def test_observation_plus_internal_global_bound():
    a = np.array([[0, .2, 0], [.25, 0, .2], [.15, .2, 0]], dtype=F32)
    g = CachedGraph(a, [.2, -.4, .6])
    g.relax([0, 1])
    true_b = np.array([.8, -.1, -.5], dtype=F32)
    star = fixed_point_reference(a, true_b)
    omega = abs(np.tanh(true_b + a @ g.h) - np.tanh(g.b + a @ g.h))
    bound = np.linalg.solve(np.eye(3)-a, g.cached_bound()+omega)
    error = abs(star-g.h)
    assert np.all(error <= bound + 3e-6)
    return {"actual_error": error.tolist(), "oracle_omega": omega.tolist(),
            "bound": bound.tolist(), "oracle_omega_is_not_available_online": True}


def test_valid_preposterior_mean_innovation():
    rng = np.random.default_rng(SEED + 2)
    pc = np.diag([4., 1.]).astype(F32)
    a = np.array([[1., .5]], dtype=F32)
    noise = F32(.25)
    ph = np.linalg.inv(np.linalg.inv(pc) + a.T @ a / noise)
    delta = pc - ph
    encoder = np.array([[.7, -1.3]], dtype=F32)
    predicted = float(np.trace(encoder @ delta @ encoder.T))
    n = 200000
    theta = (rng.normal(size=(n, 2)) @ np.linalg.cholesky(pc).T).astype(F32)
    y = theta @ a.T + rng.normal(0, np.sqrt(noise), (n, 1)).astype(F32)
    gain = pc @ a.T @ np.linalg.inv(a @ pc @ a.T + np.array([[noise]]))
    mu_h = y @ gain.T
    observed = float(np.mean((mu_h @ encoder.T) ** 2))
    assert abs(observed-predicted) / predicted < .015
    return {"samples": n, "predicted_squared_linear_encoding_change": predicted,
            "monte_carlo_squared_change": observed,
            "reference": "same_model_completed_observation_posterior_encoding"}


def test_task_weight_is_not_encoder_weight():
    delta = np.diag([0., .5])
    task_w = np.diag([1., 0.])
    encoder = np.array([[0., 1.]])
    task_gain = float(np.trace(task_w @ delta))
    encoder_change = float(np.trace(encoder @ delta @ encoder.T))
    assert task_gain == 0 and encoder_change == .5
    return {"task_weighted_gain": task_gain,
            "expected_squared_encoder_change": encoder_change}


def test_covariance_input_needs_its_own_term():
    pc, ph = 100., 50.
    gain = pc-ph
    # E(mu, P)=P is 1-Lipschitz in its covariance input.
    actual = (pc-ph)**2
    repaired = (0*np.sqrt(gain) + 1*abs(pc-ph))**2
    assert actual > gain and repaired == actual
    return {"L_squared_times_gain": gain, "actual_squared_encoding_change": actual,
            "repaired_covariance_aware_bound": repaired}


def test_current_truth_risk_is_not_action_gain():
    pc = np.diag([100., 1.])
    a = np.array([[0., 1.]])
    ph = np.linalg.inv(np.linalg.inv(pc) + a.T @ a)
    w = np.diag([1., 0.])
    risk = float(np.trace(w @ pc))
    gain = float(np.trace(w @ (pc-ph)))
    assert risk == 100 and gain == 0
    return {"risk_relative_to_true_latent": risk,
            "reducible_risk_for_this_action": gain}


def test_same_frame_conditional_information():
    ah = np.array([[1, 1], [1, -1]], dtype=F32)
    c = np.array([[.5, .5]], dtype=F32)
    ac = c @ ah
    rc = c @ c.T
    ih = ah.T @ ah
    ic = ac.T @ np.linalg.solve(rc, ac)
    extra = ih - ic
    np.testing.assert_allclose(extra, np.diag([0, 2]))
    l0 = np.eye(2, dtype=F32)*.01
    pc = np.linalg.inv(l0+ic)
    ph = np.linalg.inv(np.linalg.inv(pc)+extra)
    direct = np.linalg.inv(l0+ih)
    np.testing.assert_allclose(ph, direct, atol=1e-6)
    return {"extra_information": extra.tolist(),
            "correct_final_variance": np.diag(ph).tolist(),
            "double_counted_variance": np.diag(np.linalg.inv(l0+ih+ic)).tolist()}


def test_fp32_directional_observations():
    a1 = np.array([[1, 0, -.5], [1, 0, .5]], dtype=F32)
    l1 = np.eye(3, dtype=F32)*.01 + a1.T @ a1
    ax = np.array([1, .5, 0], dtype=F32)
    ay = np.array([1, 0, .5], dtype=F32)
    initial = np.diag(np.linalg.inv(l1))
    newx = np.diag(np.linalg.inv(l1 + np.outer(ax, ax)))
    newy = np.diag(np.linalg.inv(l1 + np.outer(ay, ay)))
    assert abs(initial[1]-100) < 1e-4 and abs(newx[1]-5.65152) < 1e-4
    assert abs(newx[2]-initial[2]) < 1e-6 and abs(newy[1]-100) < 1e-4
    return {"initial": initial.tolist(), "new_x": newx.tolist(),
            "new_y": newy.tolist()}


def test_six_coefficient_nullspace():
    coords = np.array([-.75, -.25, .25, .75])
    x, y = np.meshgrid(coords, coords)
    a = np.stack([np.ones_like(x), x, y, x*x+1/48,
                  x*y, y*y+1/48], axis=-1).reshape(16, 6)
    plus = np.tile([.4, .8, .2, .6], (4, 1)).ravel()
    minus = np.tile([.6, .2, .8, .4], (4, 1)).ravel()
    np.testing.assert_allclose(a.T @ plus, a.T @ minus, atol=1e-12)
    assert np.argmax(plus[:4]) != np.argmax(minus[:4])
    return {"max_statistic_difference": float(np.max(abs(a.T@plus-a.T@minus))),
            "bright_column_plus": int(np.argmax(plus[:4])+1),
            "bright_column_minus": int(np.argmax(minus[:4])+1),
            "scope": "cannot_bound_an_arbitrary_raw_pixel_encoder_from_six_stats"}


def test_affine_coefficient_and_metric_transport():
    rng = np.random.default_rng(SEED + 3)
    a, b, c, d, tx, ty = 0., -1.2, .8, 0., .15, -.1
    m = np.array([
        [1, 0, 0, 0, 0, 0],
        [tx, a, b, 0, 0, 0],
        [ty, c, d, 0, 0, 0],
        [tx*tx, 2*tx*a, 2*tx*b, a*a, 2*a*b, b*b],
        [tx*ty, a*ty+c*tx, b*ty+d*tx, a*c, a*d+b*c, b*d],
        [ty*ty, 2*ty*c, 2*ty*d, c*c, 2*c*d, d*d],
    ], dtype=F32)
    p = np.linalg.inv(m.T)
    mean = rng.normal(size=6).astype(F32)
    transformed_mean = p @ mean
    u = rng.uniform(-1, 1, (100, 2)).astype(F32)
    transformed_u = u @ np.array([[a, b], [c, d]], dtype=F32).T
    transformed_u += np.array([tx, ty], dtype=F32)
    def basis(points):
        x, y = points.T
        return np.stack([np.ones_like(x), x, y, x*x, x*y, y*y], axis=1)
    value_error = float(np.max(abs(
        basis(u) @ mean - basis(transformed_u) @ transformed_mean
    )))
    assert value_error < 3e-6
    v = rng.normal(size=(6, 6)).astype(F32)
    sigma = v @ v.T + np.eye(6, dtype=F32)
    j = rng.normal(size=(3, 6)).astype(F32)
    w = j.T @ j
    sigma_new = p @ sigma @ p.T
    w_new = m @ w @ m.T
    old_risk = float(np.trace(w @ sigma))
    new_risk = float(np.trace(w_new @ sigma_new))
    assert abs(old_risk-new_risk) <= 1e-5*max(1, abs(old_risk))
    return {"max_signal_transport_error_fp32": value_error,
            "weighted_risk_before": old_risk, "weighted_risk_after": new_risk,
            "scope": "global_polynomial_coordinate_change_not_patch_handoff"}


TESTS = [
    test_read_creates_internal_debt,
    test_microbatch_commit_preserves_new_messages,
    test_cancelled_messages,
    test_edge_insertion_and_deletion,
    test_random_cache_vs_dense_recomputation,
    test_frozen_map_residual_descent,
    test_nonlocal_resolvent_certificate,
    test_observation_plus_internal_global_bound,
    test_valid_preposterior_mean_innovation,
    test_task_weight_is_not_encoder_weight,
    test_covariance_input_needs_its_own_term,
    test_current_truth_risk_is_not_action_gain,
    test_same_frame_conditional_information,
    test_fp32_directional_observations,
    test_six_coefficient_nullspace,
    test_affine_coefficient_and_metric_transport,
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = []
    for test in TESTS:
        try:
            details = test()
            results.append({"name": test.__name__, "status": "PASS", "details": details})
        except Exception as exc:
            results.append({"name": test.__name__, "status": "FAIL",
                            "error": f"{type(exc).__name__}: {exc}"})
    failed = sum(r["status"] != "PASS" for r in results)
    report = {
        "artifact_version": "0.1", "seed": SEED,
        "scope": "CPU numerical checks only; no V7, dataset, AP or GPU timing",
        "python": platform.python_version(), "numpy": np.__version__,
        "passed": len(results)-failed, "failed": failed, "tests": results,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
