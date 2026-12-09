"""V6.1 deployment acceptance with its own ten-minute GPU window and chain."""

import argparse
import gc
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from functools import partial
from unittest.mock import patch

if __package__:
    from .device_job import put
else:
    from device_job import put

from project_config import (
    COCO, DET, DET_HW, SPEED_TARGET as TARGET, VID_VAL as DATA,
    FULL_HIGH_CHECKPOINT as CHECKPOINT, FULL_HIGH_SHA as FULL_SHA, TEACHER,
)

PREFIX = "v6_v61"


def path_for(out, kind):
    return out / f"{PREFIX}_{kind}.json"


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def stage(out, name, call):
    path = path_for(out, name)
    try:
        call(path)
    finally:
        if path.is_file():
            put(path, path.name)


def invoke(function, arguments, allow_finite_failure=False):
    with patch.object(sys, "argv", arguments):
        try:
            function()
        except SystemExit as exc:
            if not exc.code:
                return
            artifact = Path(arguments[arguments.index("--output") + 1])
            if (
                not allow_finite_failure
                or not artifact.is_file()
                or json.loads(artifact.read_text()).get("error")
            ):
                raise


def audit_buckets(
    out, *, model, image, state, cold, route, route_graph, buckets, device
):
    import torch
    from v6_snn_backbone.modern_graph_check import scenario_route, trace_one
    from v6_snn_backbone.modern_video_parity import silent_shallow_counts
    from v6_snn_backbone.smoke import copy_tree

    rows = []
    previous = 0
    th, tw = image.shape[-2] // 32, image.shape[-1] // 32
    for capacity, (graph, _, info) in sorted(buckets.items()):
        if not isinstance(graph, torch.cuda.CUDAGraph):
            raise TypeError("V6.1 bucket must be one native CUDAGraph")
        count = min(capacity, previous + 1) if capacity else 0
        ids = list(range(count))
        if count:
            ids[-1] = th * tw - 1
        copy_tree(state, cold)
        scenario_route(route, ids)
        torch.cuda.synchronize(device)
        trace = trace_one(graph, count, out / f"{PREFIX}_k{capacity}.trace.json")
        silent = silent_shallow_counts(
            spatial_cache(state, th, tw),
            spatial_cache(cold, th, tw),
            route["active"],
            th,
            tw,
        )
        real = int(info["valid"].sum())
        drops = int(info["dropped"].sum())
        if int(info["executed_slots"]) != capacity:
            raise ValueError(f"K{capacity} did not execute its declared capacity")
        rows.append(
            dict(
                capacity=capacity,
                valid=real,
                dropped=drops,
                silent_spatial_changes=silent,
                **trace,
                passed=trace["host_graph_launches"] == 1
                and not drops
                and real == count
                and not sum(silent.values()),
            )
        )
        previous = capacity
    from v6_snn_backbone.modern_graph_check import compare_tree
    from v6_snn_backbone.smoke import clone_tree

    copy_tree(state, cold)
    quiet, _, quiet_info = buckets[0]
    route_graph.replay()
    quiet.replay()
    settled = clone_tree(state)
    spikes = torch.zeros((), dtype=torch.long, device=device)
    for _ in range(32):
        route_graph.replay()
        quiet.replay()
        spikes += quiet_info["spikes"].count_nonzero() + quiet_info["dropped"].sum()
    torch.cuda.synchronize(device)
    static_errors = [
        row["path"] for row in compare_tree(settled, state) if not row.get("exact")
    ]
    static_ok = not static_errors and not int(spikes)
    return {
        "passed": bool(rows) and all(row["passed"] for row in rows) and static_ok,
        "buckets": rows,
        "static_frames": 32,
        "static_nonzero_or_dropped": int(spikes),
        "static_state_changed": static_errors,
    }


def features_from_state(state, th, tw):
    from v6_snn_backbone.v61_model import features_from_state as read

    return read(state, th, tw)


def spatial_cache(state, th, tw):
    from v6_snn_backbone.modern_video_parity import shallow_cache

    back = state["backbone"]
    caches = shallow_cache(back["shallow"])
    for level in ("c4", "c5"):
        caches[f"{level}_down"] = back[f"{level}_down"]
        for name, value in back[f"{level}_blocks"].items():
            caches[f"{level}_block{name}"] = value
    # C5 attention memory is the final prediction feature, flattened in state.
    caches["c5_attention_memory"] = features_from_state(state, th, tw)[2]
    return caches


def inspect_frame(out, *, model, image, state, cold, rect, whole, next_path, device):
    import torch
    from v3.data import eval_geometry, prepare_rgb
    from v6_snn_backbone.modern_graph_check import compare_tree, trace_one
    from v6_snn_backbone.modern_video_parity import silent_shallow_counts
    from v6_snn_backbone.smoke import clone_tree, copy_tree
    from v6_snn_backbone.stream_smoke import load_rgb

    graph, candidates, info = whole
    copy_tree(state, cold)
    graph.replay()
    stationary = clone_tree(state)
    spikes = torch.zeros((), dtype=torch.long, device=device)
    for _ in range(32):
        graph.replay()
        spikes += info["spikes"].count_nonzero() + info["dropped"].sum()
    torch.cuda.synchronize(device)
    drift = [
        row["path"] for row in compare_tree(stationary, state) if not row.get("exact")
    ]
    quiet = trace_one(graph, 0, out / f"{PREFIX}_frame_k0.trace.json")
    quiet_ok = quiet["host_graph_launches"] == 1 and int(info["active_count"]) == 0

    rgb = load_rgb(next_path)
    geom = eval_geometry(rgb.shape[:2], DET_HW)
    image.copy_(prepare_rgb(torch.from_numpy(rgb).to(device), geom))
    rect.copy_(torch.tensor([geom.valid_rect], device=device, dtype=rect.dtype))
    copy_tree(state, cold)
    expected = model.route_preview(image, cold)["active"]
    torch.cuda.synchronize(device)
    real = trace_one(graph, 0, out / f"{PREFIX}_frame_real.trace.json")
    th, tw = image.shape[-2] // 32, image.shape[-1] // 32
    silent = silent_shallow_counts(
        spatial_cache(state, th, tw), spatial_cache(cold, th, tw), expected, th, tw
    )
    real_count, selected = int(info["active_count"]), int(info["executed_slots"])
    real_ok = (
        real["host_graph_launches"] == 1
        and real_count > 0
        and real_count <= selected
        and int(info["valid"].sum()) == real_count
        and torch.equal(expected, info["active"])
        and int(info["dropped"].sum()) == 0
        and not sum(silent.values())
    )
    return {
        "passed": quiet_ok and real_ok and not drift and int(spikes) == 0,
        "route_and_bucket_in_same_graph": True,
        "quiet": quiet,
        "real": real,
        "real_count": real_count,
        "real_slots": selected,
        "static_frames": 32,
        "static_state_changes": drift,
        "static_nonzero_or_dropped": int(spikes),
        "silent_spatial_changes": silent,
    }


def profile_speed_failure(model, sample):
    import torch
    from v6_snn_backbone.smoke import clone_tree, copy_tree, percentile
    from v6_snn_backbone.v61_runtime import capture_buckets

    sequence, frame, image, rect, prior, route, capacity = sample
    state = clone_tree(prior)
    markers = {}

    def mark(name):
        if name not in markers:
            markers[name] = torch.cuda.Event(enable_timing=True, external=True)
        markers[name].record()

    graph, candidates, info = capture_buckets(
        model, image, state, route, rect, (capacity,), mark=mark
    )[capacity]
    ordered = list(markers.items())
    timings = {name: [] for name, _ in ordered[1:]}
    for _ in range(10):
        copy_tree(state, prior)
        graph.replay()
        torch.cuda.synchronize(image.device)
        for (_, left), (phase, right) in zip(ordered, ordered[1:]):
            timings[phase].append(left.elapsed_time(right))
    return {
        "status": "complete",
        "scope": "Resident bucket only; route and NMS remain separate service times",
        "sequence": sequence,
        "frame": frame,
        "real_live": int(info["valid"].sum()),
        "gpu_slots": int(info["executed_slots"]),
        "segments_ms": {
            phase: percentile(samples) for phase, samples in timings.items()
        },
    }


def measure(out, diagnostic):
    import torch
    from v6_snn_backbone import (
        modern_real_b2,
        modern_video_parity,
        stream_smoke,
        v61_reference,
    )
    from v6_snn_backbone.modern_checkpoint import v61_sources
    from v6_snn_backbone.v61_model import Model, enable_deployment

    from v6_snn_backbone.modern_checkpoint import capture_v61_frame, v61_library

    if not diagnostic:
        from v6_snn_backbone.v61_conditional_probe import main as probe
        stage(out, "routing", lambda path: invoke(
            probe, ["v61_routing", "--library", str(v61_library()), "--output", str(path)]))

    clip = DATA / "sequences/uav0000086_00000_v"
    first, second = (clip / f"{frame:07}.jpg" for frame in (233, 234))
    sources = v61_sources()

    def gradients(path):
        def factory(*, expansion):
            return Model()

        with patch.object(modern_real_b2, "Model", factory):
            invoke(
                modern_real_b2.main,
                [
                    "v61_real_b2",
                    "--device",
                    "cuda:0",
                    "--vid-root",
                    str(DATA),
                    "--output",
                    str(path),
                ],
                allow_finite_failure=True,
            )
        result = json.loads(path.read_text())
        result.pop("expansion", None)
        result["model_sources"] = sources
        result["architecture"] = "v61"
        write(path, result)

    stage(out, "real_b2", gradients)
    gc.collect()
    torch.cuda.empty_cache()
    for dtype in (torch.float64, torch.float32):

        def full(path):
            result = v61_reference.fullframe_crosscheck(
                torch.device("cuda", 0), first, second, dtype
            )
            write(path, {"architecture": "v61", "v61_sources": sources, **result})

        stage(out, f"full_{str(dtype).removeprefix('torch.')}", full)
        gc.collect()
        torch.cuda.empty_cache()

    def stream(path):
        with patch.object(
            sys,
            "argv",
            [
                "v61_stream",
                "--vid-root",
                str(DATA),
                "--checkpoint",
                str(CHECKPOINT),
                "--checkpoint-sha256",
                FULL_SHA,
                "--official-weights",
                str(TEACHER),
                "--output",
                str(path),
            ],
        ):
            stream_smoke.main(
                Model,
                fixed_bucket_profile=diagnostic,
                configure=enable_deployment,
                channels_last=True,
                overflow_graphs=True,
                architecture="v61",
                single_graph=True,
                inspect_buckets=partial(audit_buckets, out) if diagnostic else None,
                failure_profile=profile_speed_failure,
                capture_frame=None if diagnostic else capture_v61_frame,
                inspect_frame=None if diagnostic else partial(inspect_frame, out),
                audit_video=partial(
                    modern_video_parity.verify_stream,
                    read_features=features_from_state,
                    read_spatial_cache=spatial_cache,
                ),
            )

    stage(out, "stream", stream)


def assess(out, rc, admission, elapsed, diagnostic=False):
    def read(kind):
        path = path_for(out, kind)
        return json.loads(path.read_text()) if path.is_file() else {}

    stream = read("stream")
    summary = stream.get("summary", {})
    band = summary.get("in_band", {})
    ratio = band.get("full_over_v6", {})
    overflow = summary.get("overflow", {})
    video = stream.get("video_math", {})
    bucket = stream.get("bucket_inspection", {})
    rows = stream.get("frames", [])
    dropped = sum(row.get("dropped", 0) for row in rows)
    checks = {
        "fp64": read("full_float64").get("passed") is True,
        "fp32": read("full_float32").get("passed") is True,
        "real_b2": read("real_b2").get("passed") is True,
        "video": video.get("passed") is True
        and video.get("warm_frames") == 441
        and video.get("cold_frames") == 7,
    }
    speed = all(ratio.get(key, 0) >= TARGET for key in ("p50_ms", "p95_ms"))
    shape = (
        stream.get("status") == "complete"
        and stream.get("single_bucket_graph") is True
        and stream.get("channels_last_both") is True
        and len(rows) == 448
        and summary.get("cold_frames") == 7
        and summary.get("continuous_frames") == 441
        and band.get("frames", 0) > 0
        and dropped == 0
        and overflow.get("frames") == overflow.get("graph_dispatches")
    )
    one = (
        not diagnostic
        and stream.get("full_frame_launch_pass") is True
        and sum(row.get("graph_launches_per_warm_frame") == 1 for row in rows) == 441
    )
    full_launch_scope = (
        "router and bucket require separate host graph launches"
        if diagnostic
        else "route, update and TopK in one host Graph launch"
    )
    result = dict(
        architecture="v61",
        passed=rc == 0
        and admission.get("exclusive") is True
        and elapsed <= 600
        and all(checks.values())
        and speed
        and shape
        and one,
        exit=rc,
        exclusive=admission.get("exclusive") is True,
        wall_seconds=elapsed,
        math_pass=all(checks.values()),
        checks=checks,
        one_launch_pass=one,
        bucket_only_launch_pass=bucket.get("passed") is True,
        frame_inspection=stream.get("frame_inspection"),
        diagnostic_only=diagnostic,
        launch_scope=full_launch_scope,
        speed_pass=speed,
        band_ratio=ratio,
        band_frames=band.get("frames", 0),
        all_ratio=summary.get("full_over_v6", {}),
        frames=summary.get("continuous_frames", 0),
        dropped=dropped,
        model_sha256=stream.get("model_sha256"),
        shallow_sha256=stream.get("shallow_sha256"),
        v61_sources=stream.get("v61_sources"),
        timing_breakdown={
            k: summary.get(k)
            for k in (
                "v6_ms",
                "full_ms",
                "fast_graph_ms",
                "route_graph_and_host_sync_ms",
                "controlled_full_candidates",
                "overflow",
                "per_sequence",
            )
        },
        bucket_resident_ms=stream.get("bucket_graph_ms"),
        failure_profile=stream.get("speed_failure_profile"),
        errors=stream.get("errors", []),
    )
    if stream:
        from hashlib import sha256

        result["stream_sha256"] = sha256(
            path_for(out, "stream").read_bytes()
        ).hexdigest()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int)
    p.add_argument("--chain-run", type=Path)
    p.add_argument("--two-graph-diagnostic", action="store_true")
    p.add_argument("--graph-library", type=Path)
    p.add_argument("--measure", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    out = Path(os.environ["VID_RUN"]).resolve()
    if a.graph_library:
        from stage1b.data import file_sha256

        library = a.graph_library.resolve(strict=True)
        os.environ["V61_CONDITIONAL_LIBRARY"] = str(library)
        os.environ["V61_CONDITIONAL_SHA256"] = file_sha256(library)
    if not a.two_graph_diagnostic and not os.environ.get("V61_CONDITIONAL_LIBRARY"):
        p.error("Full-frame gate requires --graph-library")
    if a.measure:
        measure(out, a.two_graph_diagnostic)
        return
    if a.two_graph_diagnostic and a.chain_run:
        p.error("The two-Graph diagnostic cannot launch training")
    if a.gpu is None:
        p.error("--gpu is required")
    gate = path_for(out, "gate")
    # run.py holds the project run lock. Reuse the same gate directory on a retry.
    if (out / "chain.log").exists() and a.chain_run and a.chain_run.exists():
        p.error("Existing training run: resume through run.py train")
    for path in out.glob(f"{PREFIX}_*.json"):
        path.unlink()
    if a.chain_run and (a.chain_run.exists() or a.chain_run.resolve() == out):
        p.error("--chain-run must be a fresh directory separate from this gate")
    out.mkdir(parents=True, exist_ok=True)
    begin = time.monotonic()
    diagnostics = ["--two-graph-diagnostic"] if a.two_graph_diagnostic else []
    child = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "device_job",
            str(a.gpu),
            PREFIX,
            "v61_gate",
            "--measure",
        ]
        + diagnostics,
        start_new_session=True,
    )
    try:
        rc = child.wait(timeout=594)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        rc = -1
    device = path_for(out, "device")
    result = assess(
        out,
        rc,
        json.loads(device.read_text()) if device.is_file() else {},
        time.monotonic() - begin,
        a.two_graph_diagnostic,
    )
    result["graph_library_sha256"] = (
        os.environ.get("V61_CONDITIONAL_SHA256") if not a.two_graph_diagnostic else None
    )
    write(gate, result)
    put(gate, gate.name)
    print(json.dumps(result), flush=True)
    if not result["passed"]:
        raise SystemExit(2)
    if a.chain_run:
        from hashlib import sha256

        cmd = [
            sys.executable,
            "-m",
            "prod_chain",
            "--architecture",
            "v61",
            "--gate",
            str(gate),
            "--gate-sha256",
            sha256(gate.read_bytes()).hexdigest(),
            "--run",
            str(a.chain_run.resolve()),
            "--coco-root",
            str(COCO),
            "--teacher",
            str(TEACHER),
            "--det-root",
            str(DET),
            "--vid-root",
            str(DATA),
            "--video-gpu",
            str(a.gpu),
        ]
        with (out / "chain.log").open("a") as log:
            raise SystemExit(
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
            )


if __name__ == "__main__":
    main()
