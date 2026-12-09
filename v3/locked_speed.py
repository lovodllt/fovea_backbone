"""Measure counterordered frozen V3 B1 latency and retain GPU occupation evidence."""

import argparse
import gc
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Event, Thread
import time
import xml.etree.ElementTree as ET

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "stage1")]
from stage1b.speed import load_inputs
from stage1b.data import file_sha256
from train import state_sha
from v3.gate_speed import run_case, stats
from v3.backbone import WEIGHT_SHA
from v3.evaluate import ARMS, load_json, locked_path


def locked_checkpoint(root, entry, arm, epoch):
    path = locked_path(root, entry, "checkpoint")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("epoch") != epoch or ck["identity"].get("arm") != arm:
        raise ValueError(f"{arm} epoch/arm mismatch")
    if state_sha(ck["model"]) != entry["state_sha256"]:
        raise ValueError(f"{arm} state SHA mismatch")
    return ck


def option(command, name):
    return command[command.index(name) + 1] if name in command else None


def local_pids():
    pids = {os.getpid()}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("NSpid:"):
            pids.update(map(int, line.split()[1:]))
    return sorted(pids)


def gpu_process_sample(uuid):
    began = time.monotonic()
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "-q", "-x", "-i", uuid], timeout=3, stderr=subprocess.STDOUT
        )
        gpus = ET.fromstring(raw).findall("gpu")
        if len(gpus) != 1 or gpus[0].findtext("uuid") != uuid:
            raise ValueError("wrong GPU in nvidia-smi process query")
        processes = gpus[0].find("processes")
        if processes is None or (processes.text or "").strip().lower() == "n/a":
            raise ValueError("NVML process table unavailable")
        rows = [
            {
                "pid": int(p.findtext("pid")),
                "type": p.findtext("type"),
                "name": p.findtext("process_name"),
                "memory": p.findtext("used_memory"),
            }
            for p in processes
        ]
        if any(p["type"] not in ("C", "G", "C+G", "G+C") for p in rows):
            raise ValueError("unrecognized process table entry")
        return {"begin": began, "end": time.monotonic(), "processes": rows}
    except (
        OSError,
        subprocess.SubprocessError,
        ET.ParseError,
        ValueError,
        TypeError,
    ) as exc:
        return {"begin": began, "end": time.monotonic(), "error": str(exc)}


def process_monitor(uuid, stop, observations):
    while not stop.is_set():
        observations.append(gpu_process_sample(uuid))
        stop.wait(0.75)


def verify_exclusivity(receipt, uuid, own_pids, before, during, after, windows):
    """An operational sampled check, with explicit unknown PID and gap handling."""
    reasons = []
    samples = receipt.get("samples", []) if receipt else []
    current = receipt.get("current", {}) if receipt else {}
    if not (
        receipt
        and receipt.get("gpu_uuid") == uuid
        and len(samples) == 13
        and receipt.get("memory_fraction", 0) >= 0.97
        and samples[-1]["monotonic"] - samples[0]["monotonic"] >= 60
        and all(
            r.get("uuid") == uuid and r["used"] <= 128 and r["util"] <= 5
            for r in samples
        )
        and current.get("uuid") == uuid
        and current.get("used", 999) <= 128
        and current.get("util", 999) <= 5
    ):
        reasons.append("missing or invalid idle admission evidence")
    all_rows = [before, *during, after]
    if any("processes" not in row for row in all_rows):
        reasons.append("GPU process accounting unavailable in one or more samples")
    seen = {p["pid"] for row in all_rows for p in row.get("processes", [])}
    if seen - set(own_pids):
        reasons.append(
            "foreign GPU process or host PID could not be linked to this process"
        )
    if len(seen & set(own_pids)) != 1:
        reasons.append("own CUDA process was not uniquely observed")
    times = [row["begin"] for row in all_rows]
    if not all(0 <= b - a <= 3 for a, b in zip(times, times[1:])):
        reasons.append("process polling gap exceeds 3 seconds")
    for begin, end in windows:
        if not any(
            row["begin"] >= begin
            and row["end"] <= end
            and any(p["pid"] in own_pids for p in row.get("processes", []))
            for row in all_rows
        ):
            reasons.append("a timing round/case lacks its own observed GPU process")
            break
    return not reasons, reasons


def admission_receipt(path, freeze, output, uuid):
    if path is None:
        return None
    record = load_json(path)
    command = record.get("command", [])
    if (
        "v3.locked_speed" not in command
        or record.get("host") != socket.gethostname()
        or record.get("gpu_uuid") != uuid
        or not option(command, "--freeze")
        or not option(command, "--output")
        or Path(option(command, "--freeze")).resolve() != freeze.resolve()
        or Path(option(command, "--output")).resolve() != output.resolve()
        or not 0 <= time.time() - record.get("started", 0) <= 60
    ):
        raise ValueError(
            "Admission receipt does not identify this locked speed process"
        )
    return record


def summarize(records, arms, n):
    out = {}
    for arm in arms:
        candidates = [
            record
            for record in records
            if record["arm"] == arm and record["status"] == "ok"
        ]
        if len(candidates) != 2:
            continue
        rows = [x for record in candidates for x in record["result"]["rows"]]
        if len(rows) != 2 * n:
            raise ValueError(f"wrong pooled sample count for {arm}")
        keys = tuple(candidates[0]["result"]["summary"])
        pooled = {key: stats([r[key] for r in rows]) for key in keys}
        out[arm] = {
            **{key: pooled["wall_ms"][key] for key in ("p50_ms", "p95_ms")},
            "stages": {key: pooled[key] for key in keys if key != "wall_ms"},
            "checkpoint_sha256": arms[arm]["checkpoint_sha256"],
            "state_sha256": arms[arm]["state_sha256"],
            "repeats": [
                {
                    key: rec["result"]["summary"]["wall_ms"][key]
                    for key in ("p50_ms", "p95_ms")
                }
                for rec in candidates
            ],
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "weights", "freeze", "output", "panel"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--panel-sha256", required=True)
    parser.add_argument("--admission-receipt", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples-per-round", type=int, default=30)
    args = parser.parse_args()
    if args.samples_per_round < 30 or args.samples_per_round % 6:
        parser.error("Require at least 30 samples divisible by six")
    if args.output.exists():
        raise FileExistsError(args.output)
    lock, freeze_sha = load_json(args.freeze), file_sha256(args.freeze)
    if lock.get("epoch") != 12 or set(lock.get("arms", {})) != set(ARMS):
        raise ValueError("Expected four-arm E12 freeze")
    if file_sha256(args.data / "val_manifest.json") != lock["val_manifest_sha256"]:
        raise ValueError("Validation manifest mismatch")
    if file_sha256(args.weights) != WEIGHT_SHA:
        raise ValueError("Official pretrained file SHA mismatch")
    if (
        file_sha256(args.panel) != args.panel_sha256
        or lock["panel_sha256"] != args.panel_sha256
    ):
        raise ValueError("Fixed panel SHA does not match freeze")
    samples = load_inputs(args.data)
    if [s.identity for s in samples] != load_json(args.panel)["samples"]:
        raise ValueError("Actual image panel differs from the sampled configuration")

    from v3.detector import Detector

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid)
    if not uuid.startswith("GPU-"):
        uuid = "GPU-" + uuid
    receipt = admission_receipt(args.admission_receipt, args.freeze, args.output, uuid)
    if receipt:
        torch.cuda.set_per_process_memory_fraction(receipt["memory_fraction"], device)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native CUDA BF16 required")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    # Preserve arm/reverse-arm ordering in the prior V3 locked-speed implementation.
    order = ("full_high", "full_low", "event", "continuous")
    started = time.perf_counter()
    before = gpu_process_sample(uuid)
    observations, records = [], []
    stop = Event()
    monitor = Thread(
        target=process_monitor, args=(uuid, stop, observations), daemon=True
    )
    monitor.start()
    try:
        for turn, arms_in_order in enumerate((order, tuple(reversed(order))), 1):
            for arm in arms_in_order:
                begin = time.monotonic()
                entry = lock["arms"][arm]
                ck = locked_checkpoint(args.freeze.parent, entry, arm, lock["epoch"])
                ident = ck["identity"]
                if (
                    ident["seed"],
                    ident["official_sha256"],
                    ident["width"],
                    ident["k"],
                    ident["visible_hw"],
                ) != (
                    215,
                    WEIGHT_SHA,
                    lock["fpn_width"],
                    lock["k"],
                    entry["visible_hw"],
                ):
                    raise ValueError(f"Frozen configuration mismatch for {arm}")
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                model = Detector(
                    arm, ident["width"], ident["k"], args.weights, seed=215
                )
                model.load_state_dict(ck["model"], strict=True)
                if state_sha(model.state_dict()) != entry["state_sha256"]:
                    raise ValueError(f"Loaded state mismatch for {arm}")
                del ck
                model = model.to(device).eval().requires_grad_(False)
                rec = dict(
                    arm=arm,
                    round=turn,
                    checkpoint_sha256=entry["checkpoint_sha256"],
                    visible_hw=ident["visible_hw"],
                    begin=begin,
                )
                try:
                    rec["result"] = run_case(
                        model,
                        samples,
                        tuple(ident["visible_hw"]),
                        device,
                        args.samples_per_round,
                    )
                    rec["result"].pop("candidate_replay_sample", None)
                    rec["status"] = "ok"
                except Exception as exc:
                    rec.update(
                        status="error", error_type=type(exc).__name__, error=str(exc)
                    )
                rec["end"] = time.monotonic()
                records.append(rec)
                print(turn, arm, rec["status"], flush=True)
                del model
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        stop.set()
        monitor.join()
    torch.cuda.synchronize(device)
    after = gpu_process_sample(uuid)
    own_pids = local_pids()
    windows = [(record["begin"], record["end"]) for record in records]
    exclusive, reasons = verify_exclusivity(
        receipt, uuid, own_pids, before, observations, after, windows
    )
    arms = summarize(records, lock["arms"], args.samples_per_round)
    result = {
        "freeze_sha256": freeze_sha,
        "epoch": lock["epoch"],
        "arms": arms,
        "records": records,
        "exclusive_gpu_verified": exclusive,
        "exclusive_gpu_evidence": {
            "scope": "sampled process occupation; checks do not observe activity between samples",
            "reasons": reasons,
            "same_device_uuid": uuid,
            "local_process_ids": own_pids,
            "admission_sha256": (
                file_sha256(args.admission_receipt) if receipt else None
            ),
            "admission": receipt,
            "before": before,
            "during": observations,
            "after": after,
        },
        "scope": "locked B1, BF16, two counterordered rounds, decoded host RGB to CPU boxes",
        "samples": [s.identity for s in samples],
        "panel_sha256": args.panel_sha256,
        "samples_per_round": args.samples_per_round,
        "gpu": props.name,
        "gpu_uuid": uuid,
        "torch_version": torch.__version__,
        "source_sha256": {
            str(p.relative_to(ROOT)): file_sha256(p)
            for p in (
                Path(__file__),
                ROOT / "v3/gate_speed.py",
                ROOT / "v3/backbone.py",
                ROOT / "v3/detector.py",
                ROOT / "v3/data.py",
            )
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    if file_sha256(args.freeze) != freeze_sha:
        raise ValueError("Freeze changed during timing")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    if len(arms) != 4:
        raise SystemExit("Locked timing incomplete")


if __name__ == "__main__":
    main()
