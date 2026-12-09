"""Shared version and clean backbone-checkpoint contract for V6 modern."""

import json
import os
from pathlib import Path
from stage1b.data import file_sha256

SHARED_SOURCES = (
    "modern_model.py", "modern_shallow.py", "modern_single.py", "zero_model.py",
    "zero_runtime.py", "zero_ops.py", "prod_model.py", "prod_shallow.py",
    "prod_fast.py", "model.py", "shallow.py", "wide_route.py",
)


def architecture_args(parser, choices=("v61", "v62")):
    parser.add_argument("--architecture", choices=choices, default="v61")



V61_ROUTES = ("v61_model.py", "v61_runtime.py")


def v61_sources():
    root = Path(__file__).resolve().parent
    names = (*V61_ROUTES, *SHARED_SOURCES, "v61_reference.py", "modern_check.py")
    names += tuple(name for name in ("v61_conditional.py", "v61_conditional.cu") if (root / name).exists())
    actual = {name: file_sha256(root / name) for name in names}
    actual["project_config.py"] = file_sha256(root.parent / "project_config.py")
    binding = os.environ.get("V61_GATE_SOURCES")
    if binding is None:
        return actual
    if json.loads(binding) != actual:
        raise ValueError("V6.1 source set changed after its gate")
    return actual


def v62_sources():
    from project_config import REPO

    model_files = (*V61_ROUTES, *SHARED_SOURCES, "v62_model.py", "v62_loss.py",
                   "v62_kernels.py", "v62_history.py", "v62_topk.py",
                   "v62_check.py", "v62_reference.py", "modern_real_b2.py",
                   "modern_video_parity.py", "stream_smoke.py", "smoke.py",
                   "v61_conditional_probe.py",
                   "v61_conditional.py", "v61_conditional.cu", "modern_checkpoint.py",
                   "modern_check.py", "v61_reference.py", "finetune.py", "prod_video.py")
    paths = [f"v6_snn_backbone/{name}" for name in model_files]
    paths += [
        "project_config.py", "run.py", "stage1b/data.py", "stage1b/schedule.py",
        "stage1b/fast/data.py", "stage1b/fast/runner.py",
        "v3/data.py", "v3/locked_speed.py", "v3/runner.py", "v4/decode.py", "v4/detector.py",
        "v5/ddp_train.py", "v5/model.py",
        "vid_firstday/device_job.py",
        "vid_firstday/v61_gate.py", "vid_firstday/v62_gate.py",
        "vid_firstday/prod_chain.py", "vid_firstday/return_route_results.py",
        "vid_firstday/score_final.py",
    ]
    actual = {name: file_sha256(REPO / name) for name in paths}
    binding = os.environ.get("V62_GATE_SOURCES")
    if binding is not None and json.loads(binding) != actual:
        raise ValueError("V6.2 source set changed after its gate")
    return actual


def model_for_v61(**kwargs):
    from .v61_model import Model

    return Model(**kwargs)


def backbone_keys():
    return ("shallow.", "c4_down.", "c4_norm.", "c4_blocks.",
            "c5_down.", "c5_norm.", "c5_blocks.", "stage32.")


def v61_library():
    path = Path(os.environ["V61_CONDITIONAL_LIBRARY"]).resolve(strict=True)
    expected = os.environ.get("V61_CONDITIONAL_SHA256")
    if expected is not None and file_sha256(path) != expected:
        raise ValueError("V6.1 one-launch library SHA changed")
    return path


def capture_v61_frame(model, image, state, rect, capacities):
    from .v61_conditional import capture_frame

    return capture_frame(model, image, state, rect, capacities, library=v61_library())

def v7_sources():
    from project_config import REPO
    additional = ("v6_snn_backbone/v7_model.py", "v6_snn_backbone/v7_router.py",
                  "v6_snn_backbone/v62_frontend.py",
                  "v6_snn_backbone/v7_data.py", "v6_snn_backbone/v7_train.py",
                  "vid_firstday/v7_gate.py", "vid_firstday/v7_reference.py",
                  "vid_firstday/v7_chain.py")
    return {**v62_sources(), **{name: file_sha256(REPO / name) for name in additional}}
