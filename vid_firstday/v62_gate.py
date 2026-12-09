"""V6.2 locked-weight deployment gate on one isolated 5090."""

import argparse
from functools import partial
import gc
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from unittest.mock import patch

from project_config import DET_HW, FULL_HIGH_CHECKPOINT, FULL_HIGH_SHA, TEACHER
from project_config import V62_BACKBONE, V62_BACKBONE_SHA, VID_VAL
from stage1b.data import file_sha256
from . import v61_gate as previous

PREFIX = "v6_v62"


def path_for(out, kind):
    return out / f"{PREFIX}_{kind}.json"


def measure(out):
    import torch
    from v6_snn_backbone import modern_video_parity, stream_smoke, v62_reference
    from v6_snn_backbone.modern_checkpoint import v61_library, v62_sources
    from v6_snn_backbone.v61_conditional import capture_frame
    from v6_snn_backbone.v61_conditional_probe import main as probe
    from v6_snn_backbone.v61_model import enable_deployment
    from v6_snn_backbone.v62_check import configure_ieee, load_locked, real_b2
    from v6_snn_backbone.v62_model import Model

    configure_ieee()
    device = torch.device("cuda:0")
    if "5090" not in torch.cuda.get_device_name(device):
        raise ValueError("V6.2 gate requires one exclusive RTX 5090")
    sources = v62_sources()
    previous.stage(out, "routing", lambda path: previous.invoke(
        probe, ["v62_routing", "--switch", "--library", str(v61_library()), "--output", str(path)]))

    def factory(dtype=torch.float32):
        torch.manual_seed(215)
        return load_locked(Model(), V62_BACKBONE).to(device=device, dtype=dtype)

    def gradients(path):
        result = real_b2(factory().to(memory_format=torch.channels_last).train(), VID_VAL, device)
        previous.write(path, dict(result, architecture="v62", v62_sources=sources))

    previous.stage(out, "real_b2", gradients)
    for dtype in (torch.float64, torch.float32):
        gc.collect()
        torch.cuda.empty_cache()

        def full(path):
            model = factory(dtype).eval()
            if dtype == torch.float32:
                model.to(memory_format=torch.channels_last)
                enable_deployment(model)
            result = v62_reference.fullframe_crosscheck(model, VID_VAL, DET_HW, device, dtype)
            previous.write(path, dict(result, architecture="v62", v62_sources=sources))

        previous.stage(out, f"full_{str(dtype).removeprefix('torch.')}", full)
    gc.collect()
    torch.cuda.empty_cache()

    def stream(path):
        with patch.object(sys, "argv", [
            "v62_stream", "--vid-root", str(VID_VAL),
            "--checkpoint", str(FULL_HIGH_CHECKPOINT), "--checkpoint-sha256", FULL_HIGH_SHA,
            "--official-weights", str(TEACHER), "--output", str(path),
        ]):
            stream_smoke.main(
                Model, configure=enable_deployment, channels_last=True, overflow_graphs=True,
                architecture="v62", single_graph=True, initialize=lambda m: load_locked(m, V62_BACKBONE),
                capture_frame=partial(capture_frame, library=v61_library()),
                inspect_frame=partial(previous.inspect_frame, out),
                stability_check=deployment_stability,
                audit_video=partial(modern_video_parity.verify_stream,
                                    read_spatial_cache=v62_reference.spatial_cache,
                                    read_gold=v62_reference.video_gold,
                                    raw_keys=("cls", "box_logits", "phase"), probability_key="cls"),
            )

    previous.stage(out, "stream", stream)


def deployment_stability(*, model, source, target_hw, device, whole, image, rect, state):
    from v6_snn_backbone.smoke import copy_tree
    from v6_snn_backbone.v62_check import stability

    graph, _, info = whole

    def deploy(current, valid_rect, cold):
        if cold is not None:
            copy_tree(state, cold)
        image.copy_(current)
        rect.copy_(valid_rect)
        launches = graph.launches
        graph.replay()
        if graph.launches - launches != 1:
            raise RuntimeError("Stability frame did not use exactly one deployment graph launch")
        return state, info

    return stability(model, source, target_hw, device, deployment=deploy)


def read(out, kind):
    path = path_for(out, kind)
    return json.loads(path.read_text()) if path.is_file() else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--graph-library", type=Path)
    parser.add_argument("--measure", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = Path(os.environ["VID_RUN"]).resolve()
    if args.graph_library:
        library = args.graph_library.resolve(strict=True)
        os.environ["V61_CONDITIONAL_LIBRARY"] = str(library)
        os.environ["V61_CONDITIONAL_SHA256"] = file_sha256(library)
    if not os.environ.get("V61_CONDITIONAL_LIBRARY"):
        parser.error("V6.2 gate requires --graph-library")
    with patch.object(previous, "PREFIX", PREFIX):
        if args.measure:
            from v6_snn_backbone.v62_reference import spatial_cache
            with patch.object(previous, "spatial_cache", spatial_cache):
                measure(out)
            return
        if args.gpu is None:
            parser.error("--gpu is required")
        out.mkdir(parents=True, exist_ok=True)
        old_receipts = sorted(out.glob(f"{PREFIX}_*.json"))
        if old_receipts:
            archive = out / f"attempt-{time.time_ns()}"
            archive.mkdir()
            for path in old_receipts:
                path.rename(archive / path.name)
        begin = time.monotonic()
        child = subprocess.Popen([
            sys.executable, "-m", "vid_firstday.device_job", str(args.gpu),
            PREFIX, "vid_firstday.v62_gate", "--measure",
        ], start_new_session=True)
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
        result = previous.assess(out, rc, read(out, "device"), time.monotonic() - begin)
    stream = read(out, "stream")
    stable = stream.get("stability", {})
    checks = result["checks"]
    checks["stability"] = (stable.get("passed") is True and stable.get("warm_frames") == 100
                           and stable.get("deployment_graph") is True)
    checks["smallest_bucket"] = bool(stream.get("frames")) and all(
        row.get("smallest_bucket") is True for row in stream["frames"] if not row["cold"])
    result.update(architecture="v62", v62_sources=stream.get("v62_sources"),
                  code_revision=os.environ.get("V62_CODE_REVISION"),
                  backbone_sha256=V62_BACKBONE_SHA,
                  graph_library_sha256=os.environ.get("V61_CONDITIONAL_SHA256"),
                  stability=stable, math_pass=all(checks.values()),
                  passed=result["passed"] and all(checks.values()))
    result.pop("v61_sources", None)
    path = path_for(out, "gate")
    previous.write(path, result)
    previous.put(path, path.name)
    print(json.dumps(result), flush=True)
    raise SystemExit(0 if result["passed"] else 2)


if __name__ == "__main__":
    main()
