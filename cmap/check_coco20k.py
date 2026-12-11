"""Run CMAP's existing numerical gate on the shared 80-class initialization."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from functools import partial
from pathlib import Path
import sys

import torch
from torch import nn

from project_config import CMAP_COCO_CLASSES, CMAP_COCO_DATASET, CMAP_COCO_HW, SEED
from v3.data import eval_geometry

from .check_joint import ATOL, RTOL, detector_fixture, sha, state_hash, try_check
from .check_runtime_switch import MODEL_FILES, REPEATS, local_checks, repeat_models
from .joint_model import STRIDES, WIDTHS, JointModel
from .probe_joint import atomic_json
from .runtime_switch import configure_runtime


FACTORY = partial(JointModel, num_classes=CMAP_COCO_CLASSES)


def fixture():
    images, rects, targets, alternate = detector_fixture()
    targets[0]["labels"] = torch.tensor([0, 47, 79])
    alternate[0]["labels"] = torch.tensor([1, 48, 78])
    return images, rects, targets, alternate


def describe_model(device):
    torch.manual_seed(SEED)
    model = FACTORY().to(device).eval()
    macs = defaultdict(int)
    dtypes = defaultdict(list)
    height, width = CMAP_COCO_HW
    image = torch.zeros(1, 3, height, width, device=device)
    rect = torch.tensor([[0, 0, width, height]], device=device, dtype=torch.float32)
    initial = state_hash(model)

    def hook(name):
        def record(module, args, output):
            kh, kw = module.kernel_size
            macs[name] += output.numel() * (module.in_channels // module.groups) * kh * kw
        return record

    def dtype_record(stride, **tensors):
        dtypes[str(stride)].append({name: str(tensor.dtype) for name, tensor in tensors.items()})

    with ExitStack() as stack:
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                stack.enter_context(module.register_forward_hook(hook(name)))
        model.dtype_audit = dtype_record
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
            raw = model(image, rect, use_mass=True)
        model.dtype_audit = None
    rounds = (6, 6, 6, 4)
    for stride, count in zip(STRIDES, rounds, strict=True):
        observed = dtypes[str(stride)]
        assert len(observed) == count
        for row in observed:
            assert all(row[k] == "torch.bfloat16" for k in ("evidence", "h", "semantic", "combined", "next_h"))
            assert all(row[k] == "torch.float32" for k in ("aggregate", "boundary", "G", "log1p_mass", "p", "resolved", "kappa"))
    assert all(level["cls"].shape[1] == CMAP_COCO_CLASSES for level in raw)
    parameters = sum(t.numel() for t in model.parameters())
    if parameters != 10_288_661 or initial != state_hash(model):
        raise ValueError(f"Unexpected 80-class model parameter count or changed initialization: {parameters}")
    return dict(dataset=CMAP_COCO_DATASET, num_classes=CMAP_COCO_CLASSES, image_hw=list(CMAP_COCO_HW),
                classifier_channels=128, parameters=parameters, conv_macs=sum(macs.values()),
                conv_macs_by_module=dict(macs), mac_scope="Conv2d only, all actual 640 calls, batch one",
                strides=STRIDES, channels=WIDTHS, rounds=rounds, slots=4, region_channels=32,
                initialization_sha256=initial, seed=SEED, representation_dtypes=dict(dtypes),
                training_checkpoint="11 non-reentrant two-round blocks", presized_model_updates=0)


def class_path(device):
    torch.manual_seed(SEED)
    model = FACTORY().to(device).train()
    images, rects, targets, _ = fixture()
    images, rects = images.to(device), rects.to(device)
    targets = [{name: tensor.to(device) for name, tensor in target.items()} for target in targets]
    with torch.autocast(device.type, dtype=torch.bfloat16):
        raw, state = model(images, rects, use_mass=True, return_details="loss")
        loss, _ = model.loss(raw, targets, rects, state, auxiliary=False)
    weight = model.head.classifier.weight
    derivative, = torch.autograd.grad(loss, weight)
    if not loss.isfinite() or not derivative.isfinite().all() or not derivative[[0, 79]].flatten(1).any(1).all():
        raise ValueError("Detection-only loss did not give finite gradients to both boundary classes")
    # Explicit score fixture supplies the largest category index independently of random detector scores.
    with torch.no_grad():
        forced = [{name: tensor.clone() for name, tensor in item.items()} for item in raw]
        for item in forced:
            item["cls"].fill_(-30.)
        forced[0]["cls"][0, 79, 4, 5] = 15.
        forced[0]["centerness"][0, 0, 4, 5] = 15.
        predicted, = model.head.predict(forced, [eval_geometry((64, 96), (64, 96))])
    if predicted["labels"].tolist() != [79] or not predicted["boxes"].isfinite().all():
        raise ValueError("Could not decode the highest internal COCO class index")
    return dict(classification_channels=[int(item["cls"].shape[1]) for item in raw],
                target_labels=targets[0]["labels"].tolist(), finite_detection_loss=float(loss.detach()),
                first_and_last_class_nonzero_gradient=True, decoded_label=79,
                decoded_original_xyxy=predicted["boxes"].tolist())


def run(device, output):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    source_files = (*MODEL_FILES, "check_runtime_switch.py", "check_coco20k.py", "runtime_switch.py")
    hashes = {f"cmap/{name}": sha(Path(__file__).with_name(name)) for name in source_files}
    hashes["project_config.py"] = sha(Path(__file__).resolve().parents[1] / "project_config.py")
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    receipt = dict(dataset=CMAP_COCO_DATASET, seed=SEED, device=dict(name=name, type=device.type),
                   model_source_sha256=hashes, tolerance=dict(atol=ATOL, rtol=RTOL),
                   repetitions_per_arm=REPEATS, optimizer_steps=0, EMA_updates=0, modes={}, command=sys.argv)
    output.parent.mkdir(parents=True, exist_ok=True)
    configure_runtime(True)
    receipt["model_config"] = describe_model(device)
    receipt["initialization_sha256"] = receipt["model_config"]["initialization_sha256"]
    for enabled in (True, False):
        mode = "deterministic_on" if enabled else "deterministic_off"
        runtime = configure_runtime(enabled)
        trial = dict(runtime=runtime, passed=False, training_allowed=False, arms={}, blocking_failures=[])
        receipt["modes"][mode] = trial
        trial["small_operator_checks"] = local_checks(device)
        trial["class_path"] = try_check(lambda: class_path(device))
        failed = trial["blocking_failures"]
        failed.extend(key for key, result in trial["small_operator_checks"].items() if not result["passed"])
        if trial["class_path"]["verdict"] != "PASS":
            failed.append(trial["class_path"]["error"])
        try:
            repeat_models(device, trial, make_model=FACTORY, fixture=fixture,
                          expected_initialization=receipt["initialization_sha256"])
        except (AssertionError, RuntimeError, ValueError) as exc:
            failed.append(str(exc))
        trial["passed"] = not failed
        trial["training_allowed"] = trial["passed"] and "RTX 5090" in name
        print(mode, trial["passed"], failed, flush=True)
        atomic_json(output, receipt)
    runtime_on, runtime_off = (trial["runtime"] for trial in receipt["modes"].values())
    if {key for key in runtime_on if runtime_on[key] != runtime_off[key]} != {"deterministic_algorithms"}:
        raise ValueError("More than the deterministic-algorithms flag changed")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run(torch.device(args.device), args.output)
