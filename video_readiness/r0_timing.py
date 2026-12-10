"""Convert frozen VID runner timings to the R0 replay ledger and summary."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np


def install_stage_tap(stack, runner, output):
    """Instrument an audit replay. The reported GPU and host stages may overlap."""
    import torch

    sync = runner.sync_time
    prepare_rgb = runner.prepare_rgb
    write_predictions = runner.write_predictions
    current = None
    pending = {}

    def measure(device, forward):
        nonlocal current
        markers = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        current = {}

        def forward_with_marks():
            current["markers"] = markers
            markers[0].record()
            return forward()

        try:
            elapsed, result = sync(device, forward_with_marks)
            first, prepared, pre_nms = markers
            stages = {
                "gpu_transfer_and_resize": first.elapsed_time(prepared),
                "gpu_graph_input_copy_forward_and_topk": prepared.elapsed_time(pre_nms),
                "host_postprocess_including_gpu_wait": current["host_postprocess_ms"],
            }
            key = "full_high" if forward.__name__ == "baseline_inference" else "model"
            pending[key] = {"audit_total_ms": elapsed, "stages_ms": stages}
            return elapsed, result
        finally:
            current = None

    def prepare(*args, **kwargs):
        image = prepare_rgb(*args, **kwargs)
        if current is not None:
            current["markers"][1].record()
        return image

    def after_graph(postprocess):
        def wrapped(*args, **kwargs):
            if current is None:
                return postprocess(*args, **kwargs)
            current["markers"][2].record()
            before = perf_counter()
            prediction = postprocess(*args, **kwargs)
            current["host_postprocess_ms"] = (perf_counter() - before) * 1000
            return prediction
        return wrapped

    def write(file, frame, prediction):
        write_predictions(file, frame, prediction)
        path = Path(file.name)
        for key, stage_data in pending.items():
            row = {"sequence_id": path.stem, "frame_id": frame,
                   "mode": path.parent.name if key == "model" else key,
                   "timing_scope": "instrumented_audit", **stage_data}
            output.write(json.dumps(row, allow_nan=False) + "\n")
        pending.clear()

    stack.enter_context(patch.object(runner, "sync_time", measure))
    stack.enter_context(patch.object(runner, "prepare_rgb", prepare))
    stack.enter_context(patch.object(runner, "write_predictions", write))
    for name in ("postprocess_graph_candidates", "postprocess_candidates"):
        stack.enter_context(patch.object(runner, name, after_graph(getattr(runner, name))))


def latency_rows(run, run_id, deadline_ms, timing_scope):
    status = json.loads((run / "status.json").read_text())
    if status["status"] not in {"inference_complete", "complete"}:
        raise ValueError("VID inference has not completed")
    for mode in ("dense", "event"):
        expected_sequences = status["sequence_counts"]
        frame_ids = defaultdict(list)
        with (run / f"{mode}.timing.jsonl").open() as source:
            for line in source:
                row = json.loads(line)
                sequence, frame = row["sequence"], row["frame"]
                seen = frame_ids[sequence]
                if row["mode"] != mode or (seen and frame != seen[-1] + 1):
                    raise ValueError(f"Unexpected or unsorted timing row: {mode}, {sequence}, {frame}")
                first = not seen
                seen.append(frame)
                ledger = {
                    "run_id": run_id,
                    "sequence_id": sequence,
                    "frame_id": frame,
                    "checkpoint": status["checkpoint_sha256"],
                    "mode": mode,
                    "fallback": row["fallback"],
                    "startup": first,
                    "runtime_warmup": False,
                    "state_startup": mode == "event" and first,
                    "cold_model_path": row["cold"],
                    "total_ms": row["elapsed_ms"],
                    "stages_ms": row.get("stages_ms"),
                    "active_tiles": row["active"],
                    "dropped_tiles": row["dropped"],
                    "timing_scope": timing_scope,
                    "deadline_ms": deadline_ms,
                }
                yield ledger
                if mode == "event":
                    yield ledger | {
                        "mode": "full_high",
                        "checkpoint": status["full_high_reference"]["checkpoint_sha256"],
                        "fallback": False,
                        "state_startup": False,
                        "cold_model_path": True,
                        "total_ms": row["full_high_ms"],
                        "stages_ms": row.get("full_high_stages_ms"),
                        "active_tiles": None,
                        "dropped_tiles": None,
                    }
        if {name: len(frames) for name, frames in frame_ids.items()} != expected_sequences:
            raise ValueError(f"{mode} timing does not cover the declared sequences")


def summarize(rows, deadline_ms):
    groups = defaultdict(list)
    for row in rows:
        mode, total = row["mode"], row["total_ms"]
        if not math.isfinite(total) or total < 0:
            raise ValueError(f"Invalid total_ms for {mode}: {total}")
        groups[mode, "all"].append(total)
        groups[mode, "first_frame" if row["startup"] else "subsequent"].append(total)
        if mode == "event" and not row["startup"]:
            groups[mode, "fallback" if row["fallback"] else "no_fallback"].append(total)
    for (mode, group), values in groups.items():
        p50, p95, p99 = np.percentile(values, (50, 95, 99))
        yield {
            "mode": mode,
            "group": group,
            "frames": len(values),
            "p50_ms": p50,
            "p95_ms": p95,
            "p99_ms": p99,
            "over_deadline": sum(value > deadline_ms for value in values),
            "deadline_ms": deadline_ms,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Production VID output directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--scope", choices=("exclusive", "shared_diagnostic"), required=True)
    parser.add_argument("--deadline-ms", type=float, default=1000 / 30)
    args = parser.parse_args()
    if not math.isfinite(args.deadline_ms) or args.deadline_ms <= 0:
        parser.error("deadline must be finite and positive")
    rows = list(latency_rows(args.run, args.run_id, args.deadline_ms, args.scope))
    summary = list(summarize(rows, args.deadline_ms))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "latency.jsonl").open("x") as target:
        for row in rows:
            target.write(json.dumps(row, allow_nan=False) + "\n")
    with (args.output / "latency_summary.csv").open("x", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    print(dict(Counter(row["mode"] for row in rows)))


if __name__ == "__main__":
    main()
