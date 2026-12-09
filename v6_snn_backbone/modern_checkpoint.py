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


def architecture_args(parser):
    parser.add_argument("--architecture", choices=("v61",), default="v61")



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
