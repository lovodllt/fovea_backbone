"""V3 fixed-image cold B1 graph timing and preregistered speed-only selection."""

import argparse, gc, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
from torchvision.ops import batched_nms

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "stage1")]
from stage1b.speed import load_inputs, model_state_sha
from stage1.speed import compare_tree
from stage1b.data import file_sha256

EXPECTED = "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d"
HEIGHTS = (540, 720, 810, 900, 990)
ARMS = ("full_high", "continuous", "event")


def stats(a):
    return {
        "n": len(a),
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "samples_ms": a,
    }


def capture_fn(fn, device):
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(5):
            fn()
    stream.synchronize()
    torch.cuda.current_stream(device).wait_stream(stream)
    g = torch.cuda.CUDAGraph()
    start = time.perf_counter()
    with torch.cuda.graph(g):
        out = fn()
    torch.cuda.synchronize(device)
    return g, out, (time.perf_counter() - start) * 1000


def elapsed(fn):
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record()
    fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)


def make_bundle(model, sample, visible, device):
    from v3.data import eval_geometry, prepare_rgb

    geom = eval_geometry(sample.original_hw, visible)
    pin = torch.empty_like(sample.rgb, pin_memory=True)
    pin.copy_(sample.rgb)
    gpu = torch.empty_like(sample.rgb, device=device)
    gpu.copy_(pin, non_blocking=True)
    rect = torch.tensor([geom.valid_rect], device=device, dtype=torch.float32)

    def pre():
        return prepare_rgb(gpu, geom)

    def full():
        image = pre()
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            return model(image, rect)

    graph, (raw, info), capture = capture_fn(full, device)
    prep, im, cp = capture_fn(pre, device)

    def sh():
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            return model.backbone.shallow(im)

    sg, shallow, cs = capture_fn(sh, device)

    def dp():
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            return model.backbone.deep(shallow, rect)

    dg, deep, cd = capture_fn(dp, device)

    def fp():
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            return model.backbone.fpn(deep[:3])

    fg, pyr, cf = capture_fn(fp, device)

    def head():
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            return model.head(pyr)

    hg, raw2, ch = capture_fn(head, device)
    return {
        "geom": geom,
        "pin": pin,
        "gpu": gpu,
        "rect": rect,
        "graph": graph,
        "raw": raw,
        "info": info,
        "prep": prep,
        "sg": sg,
        "dg": dg,
        "fg": fg,
        "hg": hg,
        "raw2": raw2,
        "capture_ms": {
            "full": capture,
            "resize": cp,
            "shallow": cs,
            "deep": cd,
            "fpn": cf,
            "head": ch,
        },
    }


def run_case(model, samples, visible, device, n):
    bundles = {}
    rows = []
    parity = []
    with torch.inference_mode():
        for sample in samples:
            key = tuple(sample.rgb.shape)
            if key not in bundles:
                bundles[key] = make_bundle(model, sample, visible, device)
        for sample in samples:
            b = bundles[tuple(sample.rgb.shape)]
            b["pin"].copy_(sample.rgb)
            b["gpu"].copy_(b["pin"], non_blocking=True)
            b["graph"].replay()
            torch.cuda.synchronize(device)
            from v3.data import prepare_rgb

            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                eager, einfo = model(prepare_rgb(b["gpu"], b["geom"]), b["rect"])
            if not compare_tree(eager, b["raw"]) or not compare_tree(einfo, b["info"]):
                raise RuntimeError("eager vs full graph raw/info differs")
            b["prep"].replay()
            b["sg"].replay()
            b["dg"].replay()
            b["fg"].replay()
            b["hg"].replay()
            torch.cuda.synchronize(device)
            if not compare_tree(b["raw2"], b["raw"]):
                raise RuntimeError("separate graph raw differs")
            parity.append(
                {
                    "id": sample.identity["id"],
                    "full_eager_equal": True,
                    "split_equal": True,
                    "valid_slots": (
                        int(einfo["valid"].sum()) if "valid" in einfo else None
                    ),
                }
            )
        for i in range(5):
            sample = samples[i % len(samples)]
            b = bundles[tuple(sample.rgb.shape)]
            b["pin"].copy_(sample.rgb)
            b["gpu"].copy_(b["pin"], non_blocking=True)
            b["graph"].replay()
            model.head.predict(b["raw"], [b["geom"]])
            torch.cuda.synchronize(device)
        replay_candidates = None
        for i in range(n):
            sample = samples[i % len(samples)]
            b = bundles[tuple(sample.rgb.shape)]
            start = time.perf_counter_ns()
            b["pin"].copy_(sample.rgb)
            b["gpu"].copy_(b["pin"], non_blocking=True)
            b["graph"].replay()
            candidates = model.head.decode_candidates(b["raw"], [b["geom"]])
            cpu = model.head.postprocess_candidates(candidates, [b["geom"]])
            torch.cuda.synchronize(device)
            wall = (time.perf_counter_ns() - start) / 1e6
            if replay_candidates is None:
                replay_candidates = {
                    k: v.detach().cpu().tolist()
                    for k, v in candidates[0].items()
                    if k in ("boxes", "scores", "labels")
                }
            b["pin"].copy_(sample.rgb)
            pre_ms = elapsed(
                lambda: (
                    b["gpu"].copy_(b["pin"], non_blocking=True),
                    b["prep"].replay(),
                )
            )
            shallow_ms = elapsed(b["sg"].replay)
            deep_ms = elapsed(b["dg"].replay)
            fpn_ms = elapsed(b["fg"].replay)
            head_ms = elapsed(b["hg"].replay)
            ts = time.perf_counter_ns()
            candidate = model.head.decode_candidates(b["raw2"], [b["geom"]])
            decoded = model.head.postprocess_candidates(candidate, [b["geom"]])
            torch.cuda.synchronize(device)
            post_ms = (time.perf_counter_ns() - ts) / 1e6
            if not compare_tree(cpu, decoded):
                raise RuntimeError("split decode differs")
            rows.append(
                {
                    "id": sample.identity["id"],
                    "wall_ms": wall,
                    "h2d_resize_gpu_ms": pre_ms,
                    "shallow_gpu_ms": shallow_ms,
                    "deep_gpu_ms": deep_ms,
                    "fpn_gpu_ms": fpn_ms,
                    "head_gpu_ms": head_ms,
                    "decode_nms_d2h_wall_ms": post_ms,
                    "candidates": len(candidates[0]["boxes"]),
                    "detections": len(cpu[0]["boxes"]),
                }
            )
        keys = (
            "wall_ms",
            "h2d_resize_gpu_ms",
            "shallow_gpu_ms",
            "deep_gpu_ms",
            "fpn_gpu_ms",
            "head_gpu_ms",
            "decode_nms_d2h_wall_ms",
        )
        return {
            "parity": parity,
            "rows": rows,
            "summary": {k: stats([x[k] for x in rows]) for k in keys},
            "candidates_median": float(np.median([r["candidates"] for r in rows])),
            "candidate_replay_sample": replay_candidates,
            "capture_ms": {str(k): v["capture_ms"] for k, v in bundles.items()},
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }


def aggregate(records, arm, width, k, height):
    matching = [
        r
        for r in records
        if (r["arm"], r["width"], r["k"], r["height"]) == (arm, width, k, height)
        and r["status"] == "ok"
    ]
    if {r["round"] for r in matching} != {1, 2}:
        return None
    rows = [row for r in matching for row in r["result"]["rows"]]
    return {
        "p50": float(np.percentile([x["wall_ms"] for x in rows], 50)),
        "p95": float(np.percentile([x["wall_ms"] for x in rows], 95)),
        "median_candidates": float(np.median([x["candidates"] for x in rows])),
    }


def select_high(records):
    qualifies = True
    for arm in ARMS:
        for k in (256, 512):
            a = aggregate(records, arm, 128, k, 1080)
            b = aggregate(records, arm, 256, k, 1080)
            if not a or not b or any(b[q] > 1.1 * a[q] for q in ("p50", "p95")):
                qualifies = False
    width = 256 if qualifies else 128
    for k in (512, 256):
        a = aggregate(records, "full_high", width, k, 1080)
        e = aggregate(records, "event", width, k, 1080)
        c = aggregate(records, "continuous", width, k, 1080)
        if (
            a
            and e
            and c
            and a["p50"] / e["p50"] >= 1.2
            and a["p95"] / e["p95"] >= 1.1
            and all(1 / 1.1 <= e[q] / c[q] <= 1.1 for q in ("p50", "p95"))
        ):
            return {
                "status": "selected",
                "width": width,
                "k": k,
                "width256_passed": qualifies,
            }
    return {
        "status": "no_qualifying_k_review_required",
        "width": width,
        "width256_passed": qualifies,
    }


def bracket_midpoint(widths, observed, target):
    """Highest adjacent measured P50 bracket, rounded to a 16-pixel long side."""
    brackets = [(a, b) for a, b in zip(widths, widths[1:])
                if b-a > 16 and observed(a) and observed(b)
                and (observed(a)['p50']-target)*(observed(b)['p50']-target) <= 0]
    if not brackets:
        return None
    lo, hi = brackets[-1]
    mid = ((lo+hi)//32)*16
    return mid if lo < mid < hi else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--samples-per-round", type=int, default=30)
    a = p.parse_args()
    if a.samples_per_round < 30 or a.samples_per_round % 6:
        p.error("at least 30 samples, divisible by six")
    if a.output.exists():
        raise FileExistsError(a.output)
    if file_sha256(a.weights) != EXPECTED:
        raise ValueError("official pretrained SHA mismatch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native BF16 required")
    from v3.detector import Detector

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(a.device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    samples = load_inputs(a.data)
    records = []
    start = time.perf_counter()
    shared_hashes = {}

    def sweep(cases):
        for turn, order in enumerate((cases, list(reversed(cases))), 1):
            for arm, width, k, height in order:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(a.device)
                entry = {
                    "arm": arm,
                    "width": width,
                    "k": k,
                    "height": height,
                    "round": turn,
                }
                model = None
                try:
                    model = (
                        Detector(arm, width, k, a.weights, seed=215)
                        .to(a.device)
                        .eval()
                        .requires_grad_(False)
                    )
                    state = model.state_dict()
                    shared = {
                        name: t
                        for name, t in state.items()
                        if name.startswith(
                            (
                                "backbone.features.0.",
                                "backbone.features.1.",
                                "backbone.features.2.",
                                "backbone.features.3.",
                                "head.",
                            )
                        )
                    }
                    if not shared:
                        raise ValueError("expected shared pretrained stages and head")
                    shared_sha = model_state_sha(shared)
                    if width in shared_hashes and shared_hashes[width] != shared_sha:
                        raise ValueError(
                            "shared pretrained stages/head differ across arms"
                        )
                    shared_hashes[width] = shared_sha
                    entry["shared_state_sha256"] = shared_sha
                    visible = (height, round(height * 16 / 9))
                    entry.update(
                        status="ok",
                        result=run_case(
                            model,
                            samples,
                            visible,
                            torch.device(a.device),
                            a.samples_per_round,
                        ),
                    )
                except Exception as exc:
                    entry.update(
                        status="error", error_type=type(exc).__name__, error=str(exc)
                    )
                records.append(entry)
                print(turn, arm, width, k, height, entry["status"], flush=True)
                del model
                gc.collect()
                torch.cuda.empty_cache()

    sweep([(arm, w, k, 1080) for w in (128, 256) for k in (256, 512) for arm in ARMS])
    selection = select_high(records)
    low = None
    if selection["status"] == "selected":
        w = selection["width"]
        k = selection["k"]
        sweep([("full_low", w, k, h) for h in HEIGHTS])
        e = aggregate(records, "event", w, k, 1080)
        # Bisect only a measured adjacent bracket of event P50, in 16-pixel
        # long-side increments. Every candidate remains a real timing point.
        measured_widths = sorted(round(h * 16 / 9) for h in HEIGHTS)
        def observed(width):
            return aggregate(records, "full_low", w, k, width * 9 // 16)
        def matching():
            return [width for width in measured_widths if observed(width)
                    and .95 * e["p50"] <= observed(width)["p50"] <= 1.05 * e["p50"]
                    and .9 * e["p95"] <= observed(width)["p95"] <= 1.1 * e["p95"]]
        if not matching():
            for _ in range(8):
                mid=bracket_midpoint(measured_widths, observed, e["p50"])
                if mid is None:break
                sweep([("full_low",w,k,mid*9//16)])
                measured_widths.append(mid);measured_widths.sort()
                if observed(mid) is None:break
                if matching():break
        low=[{"height":width*9//16,"width":width,"timing":observed(width)} for width in measured_widths]
        match=[x for x in low if x['width'] in matching()]
        selection["full_low"] = max(match, key=lambda x: x["width"]) if match else None
        selection["full_low_status"] = (
            "selected" if match else "no_matched_point_retain_measured_neighbors"
        )
    # Candidate load diagnostic, only when medians differ by more than 2x.
    medians = [r["result"]["candidates_median"] for r in records if r["status"] == "ok"]
    replay = {
        "required": bool(medians and max(medians) > 2 * min(medians)),
        "status": "not_required",
    }
    if replay["required"]:
        example = next(
            r["result"]["candidate_replay_sample"]
            for r in records
            if r["status"] == "ok"
        )
        boxes = torch.tensor(example["boxes"], device=a.device, dtype=torch.float32)
        scores = torch.tensor(example["scores"], device=a.device, dtype=torch.float32)
        labels = torch.tensor(example["labels"], device=a.device, dtype=torch.long)
        timings = []
        for _ in range(30):
            timings.append(elapsed(lambda: batched_nms(boxes, scores, labels, 0.6)))
        replay.update(
            status="measured_fixed_shared_candidate_set",
            source="first successful fixed image/case",
            gpu_nms=stats(timings),
            candidate_count=len(scores),
        )
    for rec in records:
        if rec["status"] == "ok":
            payload = rec["result"].pop("candidate_replay_sample")
            rec["result"]["candidate_replay_sample_sha256"] = hashlib.sha256(
                json.dumps(payload, separators=(",", ":")).encode()
            ).hexdigest()
    output = {
        "shared_stages_and_head_sha256": shared_hashes,
        "status": (
            "complete"
            if all(r["status"] == "ok" for r in records)
            else "partial_errors"
        ),
        "scope": "untrained seeded B1 detector, fixed RGB, no accuracy; separate graph stage timings are not additive",
        "weights_sha256": EXPECTED,
        "samples": [s.identity for s in samples],
        "records": records,
        "selection": selection,
        "low_sweep": low,
        "nms_replay": replay,
        "source_sha256": {
            name: file_sha256(ROOT / name)
            for name in (
                "v3/PLAN_V3.md",
                "v3/gate_speed.py",
                "v3/backbone.py",
                "v3/detector.py",
                "v3/data.py",
            )
        },
        "elapsed_seconds": time.perf_counter() - start,
        "samples_per_round": a.samples_per_round,
        "gpu": torch.cuda.get_device_name(a.device),
        "device": a.device,
        "torch": str(torch.__version__),
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(output, allow_nan=False) + "\n")
    if output["status"] != "complete" or selection["status"] != "selected":
        raise SystemExit("speed gate incomplete or review required")


if __name__ == "__main__":
    main()
