"""Gate and evaluate the frozen V6.2 E48 frontend on official VID."""
import argparse
import hashlib
import json
import os
import re
from collections import Counter
from functools import partial
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from project_config import FULL_HIGH_CHECKPOINT, FULL_HIGH_SHA, TEACHER, VID_VAL, V62_GEMINI_SESSION
from stage1b.data import file_sha256
from v6_snn_backbone.modern_checkpoint import v61_library, v62_sources
from . import v61_gate, v62_gate
from .device_job import put

PREFIX = "v62_frozen_frontend"
STATE_SHA = "163a5b7eb051fd9eb7dca7951b6d2fe61bf981c02025a7ae21df2b86a08a37a7"


def read(path):
    return json.loads(path.read_text())


def deployment_sources():
    from v6_snn_backbone import v62_frontend

    return {
        **v62_sources(),
        "v6_snn_backbone/v62_frontend.py": file_sha256(Path(v62_frontend.__file__)),
        "vid_firstday/v62_frontend.py": file_sha256(Path(__file__)),
    }


def identity(checkpoint):
    from v6_snn_backbone import v62_frontend

    if file_sha256(checkpoint) != v62_frontend.CHECKPOINT_SHA:
        raise ValueError("Expected locked V6.2 E48 detector EMA")
    revision = os.environ.get("V62_CODE_REVISION", "")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Set V62_CODE_REVISION to the deployed Git revision")
    return dict(release=PREFIX, code_revision=revision, checkpoint_sha256=v62_frontend.CHECKPOINT_SHA,
                ema_state_sha256=STATE_SHA, theta=v62_frontend.THETA_BG,
                graph_library_sha256=file_sha256(v61_library()),
                sources=deployment_sources())


def verify_state(ck):
    from stage1.train import state_sha

    if (ck.get("epoch") != 48 or ck.get("identity", {}).get("architecture") != "v62"
        or not ck["identity"].get("v62_sources") or state_sha(ck["model"]) != STATE_SHA):
        raise ValueError("V6.2 E48 checkpoint state or training identity mismatch")


def measure(args, out):
    checkpoint = args.checkpoint
    import torch
    from v6_snn_backbone import modern_video_parity, stream_smoke, v62_reference
    from v6_snn_backbone.v61_model import enable_deployment
    from v6_snn_backbone.modern_checkpoint import capture_v61_frame
    from v6_snn_backbone.v62_frontend import Model, THETA_BG

    if "5090" not in torch.cuda.get_device_name(0):
        raise ValueError("An exclusive RTX 5090 is required")
    deployment = identity(checkpoint)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    verify_state(ck)
    stream = out / "stream.json"
    with patch.object(sys, "argv", [
        PREFIX, "--vid-root", str(args.vid_root), "--checkpoint", str(args.full_high_checkpoint),
        "--checkpoint-sha256", FULL_HIGH_SHA, "--official-weights", str(args.official_weights),
        "--output", str(stream),
    ]), patch.object(v61_gate, "spatial_cache", v62_reference.spatial_cache):
        stream_smoke.main(
            Model, configure=enable_deployment, channels_last=True, overflow_graphs=True,
            architecture="v62", single_graph=True, theta=THETA_BG,
            initialize=lambda model: model.load_state_dict(ck["model"], strict=True),
            capture_frame=capture_v61_frame,
            inspect_frame=partial(v61_gate.inspect_frame, out),
            stability_check=v62_gate.deployment_stability,
            audit_video=partial(
                modern_video_parity.verify_stream, read_spatial_cache=v62_reference.spatial_cache,
                read_gold=v62_reference.video_gold, raw_keys=("cls", "box_logits", "phase"),
                probability_key="cls",
            ),
        )
    if deployment != identity(checkpoint):
        raise RuntimeError("Deployment identity changed during measurement")
    v61_gate.write(out / "measured_identity.json", deployment)


def assess(out, rc, label):
    stream_path = out / "stream.json"
    stream = read(stream_path) if stream_path.exists() else {}
    device_path = out / f"{label}_device.json"
    device = read(device_path) if device_path.exists() else {}
    measured = out / "measured_identity.json"
    frames = stream.get("frames", [])
    warm = [row for row in frames if not row["cold"]]
    stable = stream.get("stability", {})
    parity = stream.get("video_math", {})
    ratio = stream.get("summary", {}).get("in_band", {}).get("full_over_v6", {})
    coverage = Counter(row["sequence"] for row in frames)
    fractions = {}
    for seq in coverage:
        rows = [row for row in warm if row["sequence"] == seq]
        tiles = sum(row["tiles"] for row in rows)
        if tiles:
            fractions[seq] = sum(row["active"] for row in rows) / tiles
    expected = {
        "uav0000086_00000_v", "uav0000117_02622_v", "uav0000137_00458_v",
        "uav0000182_00000_v", "uav0000268_05773_v", "uav0000305_00000_v", "uav0000339_00001_v",
    }
    checks = {
        "completed": rc == 0 and measured.exists() and stream.get("status") == "complete",
        "exclusive_5090": device.get("exclusive") is True and "5090" in stream.get("gpu", ""),
        "bf16_448": stream.get("precision") == "BF16 autocast" and len(frames) == 448 and len(warm) == 441,
        "seven_clips": coverage == dict.fromkeys(expected, 64),
        "0268_active": fractions.get("uav0000268_05773_v", 0) > .088,
        "one_launch": stream.get("full_frame_launch_pass") is True and all(
            row.get("graph_launches_per_warm_frame") == 1 and row.get("smallest_bucket") is True
            for row in warm),
        "zero_drop": bool(warm) and all(row.get("dropped") == 0 for row in warm) and parity.get("dropped_tiles") == 0,
        "stability": stable.get("passed") is True and stable.get("warm_frames") == 100
        and stable.get("deployment_graph") is True and stable.get("min_active_tiles", 0) > 0,
        "video_parity": parity.get("passed") is True and parity.get("warm_frames") == 441
        and parity.get("cold_frames") == 7,
        "full_speed": (stream.get("summary", {}).get("full_over_v6", {}).get("p50_ms", 0) >= v61_gate.TARGET
                       and stream.get("summary", {}).get("full_over_v6", {}).get("p95_ms", 0) > 1),
        "speed": all(ratio.get(key, 0) >= v61_gate.TARGET for key in ("p50_ms", "p95_ms")),
    }
    result = dict(passed=all(checks.values()), checks=checks, band_ratio=ratio, stability=stable,
                  all_warm_ratio=stream.get("summary", {}).get("full_over_v6", {}),
                  active_fraction_by_sequence=fractions, frames_by_sequence=dict(coverage),
                  deployment=read(measured) if measured.exists() else None,
                  stream_sha256=file_sha256(stream_path) if stream_path.exists() else None)
    v61_gate.write(out / "gate.json", result)
    print(json.dumps(result), flush=True)
    return result["passed"]


def infer(args, out):
    checkpoint, meta, gate, review = args.checkpoint, args.checkpoint_meta, args.gate, args.gemini_review
    from v6_snn_backbone import prod_video

    deployment = identity(checkpoint)
    gate_sha = file_sha256(gate)
    gate_result = read(gate)
    review_result = read(review)
    if (gate_result.get("passed") is not True or gate_result.get("deployment") != deployment
        or gate_result.get("stream_sha256") != file_sha256(gate.with_name("stream.json"))
        or review_result.get("verdict") != "green"
        or review_result.get("code_revision") != deployment["code_revision"]
        or review_result.get("gemini_session") != V62_GEMINI_SESSION
        or review_result.get("v62_sources") != deployment["sources"]):
        raise ValueError("Production requires the matching passed frozen gate and Gemini approval")

    def verify(args, ck):
        verify_state(ck)
        if Path(args.checkpoint) != checkpoint:
            raise ValueError("Frozen deployment checkpoint differs")

    verify.identity = dict(frozen_deployment=deployment, gate_sha256=gate_sha,
                           gemini_review_sha256=file_sha256(review))
    prod_video.main([
        "--architecture", "v62", "--inference-only", "--vid-root", str(args.vid_root),
        "--full-high-checkpoint", str(args.full_high_checkpoint),
        "--full-high-official-weights", str(args.official_weights),
        "--checkpoint", str(checkpoint), "--checkpoint-sha256", deployment["checkpoint_sha256"],
        "--state-sha256", STATE_SHA, "--checkpoint-meta", str(meta), "--output", str(out / "video"),
    ], frozen=verify)


def package(out, checkpoint_meta, admission):
    import tarfile

    video = out / "video"
    status = read(video / "status.json")
    chain = out / "chain_identity.json"
    v61_gate.write(chain, dict(frozen_deployment=status["frozen_deployment"],
                               gate_sha256=status["gate_sha256"],
                               gemini_review_sha256=status["gemini_review_sha256"]))
    exclusive = out / "exclusive.json"
    v61_gate.write(exclusive, dict(passed=True, admission=read(admission)))
    members = {"status.json": video / "status.json", "best_ema.json": checkpoint_meta,
               "exclusive.json": exclusive, "chain_identity.json": chain}
    for mode in ("dense", "event"):
        members[f"{mode}.timing.jsonl"] = video / f"{mode}.timing.jsonl"
        members.update({f"{mode}/{p.name}": p for p in (video / mode).glob("*.txt")})
    manifest = dict(architecture=PREFIX, checkpoint_sha256=status["checkpoint_sha256"],
                    state_sha256=status["ema_state_sha256"],
                    members={name: dict(sha256=file_sha256(path), bytes=path.stat().st_size)
                             for name, path in members.items()})
    manifest_path = out / "transfer_manifest.json"
    v61_gate.write(manifest_path, manifest)
    archive = out / "video_predictions.tar.gz"
    with tarfile.open(archive, "x:gz") as tar:
        for name, path in members.items():
            tar.add(path, arcname=name, recursive=False)
        tar.add(manifest_path, arcname=manifest_path.name, recursive=False)
    archive_sha = file_sha256(archive)
    remote = f"v6_{PREFIX}_video_{archive_sha[:16]}.tar.gz"
    receipt = out / "awaiting_official_score.json"
    v61_gate.write(receipt, dict(status="awaiting_official_score", archive_sha256=archive_sha,
                                 archive_bytes=archive.stat().st_size, remote_filename=remote,
                                 members=manifest["members"]))
    put(archive, remote)
    put(receipt, remote + ".json")
    print(json.dumps(dict(chain_sha256=file_sha256(chain), archive=remote)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("gate", "infer"))
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--graph-library", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vid-root", type=Path, default=VID_VAL)
    parser.add_argument("--full-high-checkpoint", type=Path, default=FULL_HIGH_CHECKPOINT)
    parser.add_argument("--official-weights", type=Path, default=TEACHER)
    parser.add_argument("--checkpoint-meta", type=Path)
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--gemini-review", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.phase == "infer" and not all((args.checkpoint_meta, args.gate, args.gemini_review)):
        parser.error("infer requires --checkpoint-meta, --gate and --gemini-review")
    out = args.output.resolve()
    if args.worker:
        if os.environ.get("VID_RUN") != str(out) or not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-"):
            parser.error("worker requires an admitted GPU from device_job")
        if args.phase == "gate":
            measure(args, out)
        else:
            infer(args, out)
        return
    library = args.graph_library.resolve(strict=True)
    env = dict(os.environ, VID_RUN=str(out), V61_CONDITIONAL_LIBRARY=str(library),
               V61_CONDITIONAL_SHA256=file_sha256(library))
    out.mkdir(parents=True, exist_ok=False)
    run_id = hashlib.sha256(str(out).encode()).hexdigest()[:12]
    label = f"v6_{PREFIX}_{args.phase}_{run_id}"
    rc = subprocess.run([sys.executable, "-m", "vid_firstday.device_job", str(args.gpu), label,
                         "vid_firstday.v62_frontend", *sys.argv[1:], "--worker"], env=env).returncode
    if args.phase == "gate":
        raise SystemExit(0 if assess(out, rc, label) else 2)
    admission = out / f"{label}_device.json"
    if rc or read(admission).get("exclusive") is not True:
        raise RuntimeError("Official VID inference failed or lost GPU exclusivity")
    package(out, args.checkpoint_meta, admission)


if __name__ == "__main__":
    main()
