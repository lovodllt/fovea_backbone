"""Graph-safe radius-two motion routing and explicit exact overflow capacity."""

from functools import lru_cache
from types import MethodType

import torch
from torch.nn import functional as F

INNER = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
SHIFTS = INNER + tuple(
    (dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if max(abs(dy), abs(dx)) == 2
)


@lru_cache(maxsize=8)
def _geometry(h, w, device):
    # Torch allocation is outside the graph during warmup; cached tensors have no grad.
    with torch.inference_mode(False), torch.no_grad():
        index = torch.arange(h * w, device=device)
        shift = torch.tensor(SHIFTS, device=device)
        y = (index // w)[None, :] + shift[:, 0, None]
        x = (index % w)[None, :] + shift[:, 1, None]
        valid = (y >= 0) & (y < h) & (x >= 0) & (x < w)
        gather = (y.clamp(0, h - 1) * w + x.clamp(0, w - 1)).flatten()
        return gather, valid, valid.sum(1).clamp_min(1)


def fast_step(self, image, state=None, *, with_confidence=False):
    """Same ABI/normalization as the original; shift_index indexes SHIFTS."""
    low = F.avg_pool2d(image.float(), 16).mean(1, keepdim=True)
    b, _, h, w = low.shape
    if state is None:
        result = {
            "low": low,
            "aligned_residual": torch.zeros_like(low),
            "shift_index": torch.zeros(b, dtype=torch.long, device=image.device),
        }
        if with_confidence:
            result.update(p5_shift=low.new_zeros(b, 2), shift_confidence=low.new_zeros(b))
        return result
    previous = state.get("backbone", state)["low"]
    if previous.shape != low.shape:
        raise ValueError("Stream canvas changed; reset its state")
    index, valid, coverage = _geometry(h, w, image.device)
    shifted = previous.flatten(1).index_select(1, index).reshape(b, len(SHIFTS), h * w)
    residual = (low.flatten(1)[:, None] - shifted).masked_fill(~valid[None], 0.0)
    cost = residual.abs().sum(2) / coverage
    if with_confidence:
        cost = cost.masked_fill(~valid.any(1), torch.inf)
    best = cost.argmin(1)
    aligned = residual.gather(1, best[:, None, None].expand(b, 1, h * w)).reshape_as(
        low
    )
    result = {"low": low, "aligned_residual": aligned, "shift_index": best}
    if with_confidence:
        first, second = cost.topk(2, dim=1, largest=False).values.unbind(1)
        result["shift_confidence"] = (second-first) / second.clamp_min(1e-8) * (coverage[best] / (h*w))
        result["p5_shift"] = self.p5_shifts.index_select(0, best)
    return result


def enable_wide_route(model):
    model.fast_step = MethodType(fast_step, model)
    return model


def overflow_capacity(active_count, n_tiles):
    """Host-side dispatch for active counts above the ordinary 512 lanes."""
    if not 512 < active_count <= n_tiles:
        raise ValueError("Overflow selection requires 512 < active_count <= n_tiles")
    return next(c for c in (768, 1024, 1536, n_tiles) if active_count <= c <= n_tiles)


@torch.inference_mode()
def check_route(first, second):
    """Independent per-offset scoring reference, usable on CPU or CUDA."""
    old = fast_step(None, first)
    actual = fast_step(None, second, old)
    current = actual["low"]
    h, w = current.shape[-2:]
    ref = []
    costs = []
    for dy, dx in SHIFTS:
        dy0, dy1 = max(0, -dy), min(h, h - dy)
        dx0, dx1 = max(0, -dx), min(w, w - dx)
        delta = torch.zeros_like(current)
        if dy0 < dy1 and dx0 < dx1:
            delta[..., dy0:dy1, dx0:dx1] = (
                current[..., dy0:dy1, dx0:dx1]
                - old["low"][..., dy0 + dy : dy1 + dy, dx0 + dx : dx1 + dx]
            )
        ref.append(delta)
        costs.append(delta.abs().flatten(1).sum(1) / max(1, (dy1 - dy0) * (dx1 - dx0)))
    best = torch.stack(costs, 1).argmin(1)
    expected = torch.stack(ref, 1)[torch.arange(len(best), device=best.device), best]
    still = fast_step(None, first, old)
    static = not bool(still["aligned_residual"].any()) and not bool(
        still["shift_index"].any()
    )
    return {
        "passed": static
        and torch.equal(best, actual["shift_index"])
        and torch.equal(expected, actual["aligned_residual"]),
        "static_center_zero": static,
        "shifts": [SHIFTS[i] for i in best.tolist()],
        "residual_max_abs_error": float(
            (expected - actual["aligned_residual"]).abs().max()
        ),
    }


@torch.inference_mode()
def check_overflow(model, image, state, preview):
    """Validate fixed host-capacity updates and inactive memories on a B1 route.

    Must be given a genuine >512 active route with the production model for
    formal overflow proof. No timing or graph capture is performed here.
    """
    active = preview["active"]
    if active.shape[0] != 1:
        raise ValueError("Streaming overflow check expects B1")
    count = int(active.sum())
    capacity = overflow_capacity(count, active.shape[1])
    from .smoke import clone_tree

    exact_before, fixed_before = clone_tree(state), clone_tree(state)
    _, a, ra = model.step(
        image, exact_before, None, preview=preview, host_capacity=count
    )
    _, b, rb = model.step(
        image, fixed_before, None, preview=preview, host_capacity=capacity
    )
    ids = active[0].nonzero().flatten().sort().values
    tracked = rb["indices"][rb["valid"]].sort().values
    same_ids = torch.equal(ids, tracked)
    both = all(int(r["dropped"].sum()) == 0 for r in (ra, rb))
    a, b, original = (tree.get("backbone", tree) for tree in (a, b, state))
    unchanged = torch.equal(b["memory32"][~active], original["memory32"][~active])
    errors = {k: float((a[k] - b[k]).abs().max()) for k in ("memory16", "memory32")}
    return {
        "active": count,
        "capacity": capacity,
        "all_ids_match": same_ids,
        "no_dropped": both,
        "inactive_p5_exact": unchanged,
        "exact_vs_bucket_max_abs": errors,
    }
