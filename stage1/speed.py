"""Measure Stage 1 detection latency from pageable RGB to CPU detections."""

import argparse
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import socket
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from data import INPUT_HW, member_paths, read_manifest
from data import preprocess as reference_preprocess

ARMS = ("dense", "static", "continuous", "event")
WARMUP = 5
SEED = 20261207
IMAGE_COUNT = 6
REPLICATES = 1000


@dataclass(frozen=True)
class Sample:
    rgb: torch.Tensor
    identity: dict

    @property
    def original_hw(self):
        return tuple(self.rgb.shape[:2])


@dataclass
class Captured:
    pinned_rgb: torch.Tensor
    device_rgb: torch.Tensor
    graph: torch.cuda.CUDAGraph
    raw: object


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_detector(arm, path, device):
    from model import Detector as Model

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a checkpoint dictionary for {arm}")
    if payload.get("arm", arm) != arm:
        raise ValueError(f"Checkpoint arm does not match {arm}")
    state = payload.get("model", payload.get("state_dict", payload))
    if (
        not isinstance(state, dict)
        or not state
        or not all(torch.is_tensor(value) for value in state.values())
    ):
        raise ValueError(f"Expected detector state tensors for {arm}")
    model = Model(arm)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False), {
        "file": str(path.resolve()),
        "sha256": digest_file(path),
        "arm": arm,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", action="append", required=True, metavar="ARM=PATH"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples-per-round", type=int, default=30)
    args = parser.parse_args()
    if args.samples_per_round < 30 or args.samples_per_round % IMAGE_COUNT:
        parser.error("--samples-per-round must be at least 30 and a multiple of six")
    checkpoints = {}
    for argument in args.checkpoint:
        key, separator, value = argument.partition("=")
        if not separator or key not in ARMS or key in checkpoints or not value:
            parser.error(
                f"Expected a single {ARMS} arm assignment, received {argument!r}"
            )
        checkpoints[key] = Path(value)
    if set(checkpoints) != set(ARMS):
        parser.error("Supply one checkpoint for each of the four arms")
    args.checkpoints = checkpoints
    return args


def load_inputs(root):
    directory, manifest = read_manifest(root, "train")
    samples = []
    for row in manifest["images"][:IMAGE_COUNT]:
        path, _ = member_paths(directory, row)
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != row["image_sha256"]:
            raise ValueError(f"Packed RGB SHA mismatch for {row['id']}")
        with Image.open(io.BytesIO(payload)) as image:
            rgb = torch.from_numpy(np.array(image.convert("RGB"), dtype=np.uint8))
        if tuple(rgb.shape) != (row["height"], row["width"], 3) or rgb.is_pinned():
            raise ValueError(f"Expected native pageable CPU RGB for {row['id']}")
        samples.append(
            Sample(
                rgb,
                {
                    "id": row["id"],
                    "jpeg_sha256": row["image_sha256"],
                    "rgb_sha256": hashlib.sha256(rgb.numpy().tobytes()).hexdigest(),
                    "original_hw": list(rgb.shape[:2]),
                    "decoded_bytes": rgb.numel(),
                },
            )
        )
    return samples


def percentiles(values):
    return {
        "n": len(values),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
    }


def cluster_intervals(event, control, draws):
    """Keep all repetitions for an image together in paired bootstrap ratios."""
    groups_event = {i: [] for i in range(IMAGE_COUNT)}
    groups_control = {i: [] for i in range(IMAGE_COUNT)}
    for a, b in zip(event, control, strict=True):
        if a["sample_index"] != b["sample_index"] or a["round"] != b["round"]:
            raise ValueError("Latency rows are not paired in image and round")
        groups_event[a["sample_index"]].append(a["host_to_cpu_ms"])
        groups_control[b["sample_index"]].append(b["host_to_cpu_ms"])
    samples = []
    for choice in draws:
        event_values = [
            ms for image_index in choice for ms in groups_event[image_index]
        ]
        control_values = [
            ms for image_index in choice for ms in groups_control[image_index]
        ]
        samples.append(
            np.percentile(event_values, [50, 95])
            / np.percentile(control_values, [50, 95])
        )
    limits = np.percentile(samples, [2.5, 97.5], axis=0)
    return {
        "p50_event_over_control_ci95": limits[:, 0].tolist(),
        "p95_event_over_control_ci95": limits[:, 1].tolist(),
    }


def capture(model, samples, device, normalization):
    captures = {}
    started = {}
    for sample in samples:
        shape = tuple(sample.rgb.shape)
        if shape in captures:
            continue
        pinned = torch.empty(shape, dtype=torch.uint8, pin_memory=True)
        if not pinned.is_pinned():
            raise RuntimeError("Expected page-locked input staging")
        gpu = torch.empty(shape, dtype=torch.uint8, device=device)
        pinned.copy_(sample.rgb)
        gpu.copy_(pinned, non_blocking=True)
        if not torch.equal(
            preprocess_device(gpu, normalization), reference_preprocess(gpu, device)
        ):
            raise RuntimeError(
                f"GPU eager preprocessing changed for source shape {shape}"
            )
        side = torch.cuda.Stream(device=device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            for _ in range(WARMUP):
                forward_raw(model, gpu, normalization)
        side.synchronize()
        torch.cuda.current_stream(device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        then = time.perf_counter()
        with torch.cuda.graph(graph):
            raw = forward_raw(model, gpu, normalization)
        torch.cuda.synchronize(device)
        started[str(shape)] = (time.perf_counter() - then) * 1000
        captures[shape] = Captured(pinned, gpu, graph, raw)
    return captures, started


def make_normalization(device):
    # Materialize the two host literals before entering any capture stream.
    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32)
    return mean[None, :, None, None], std[None, :, None, None]


def preprocess_device(rgb, normalization):
    mean, std = normalization
    x = rgb.permute(2, 0, 1).unsqueeze(0).float().div_(255)
    x = F.interpolate(x, INPUT_HW, mode="bilinear", align_corners=False, antialias=True)
    return ((x - mean) / std).contiguous()


def forward_raw(model, gpu_rgb, normalization):
    rgb = preprocess_device(gpu_rgb, normalization)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        raw, _ = model(rgb)
    return raw


def run_image(model, sample, bundle, device):
    start = time.perf_counter_ns()
    bundle.pinned_rgb.copy_(sample.rgb)
    bundle.device_rgb.copy_(bundle.pinned_rgb, non_blocking=True)
    bundle.graph.replay()
    cpu_result = decode_cpu(model, bundle.raw, sample.original_hw)
    torch.cuda.synchronize(device)
    return cpu_result, (time.perf_counter_ns() - start) / 1e6


def decode_cpu(model, raw, original_hw):
    return model.head.predict(raw, original_hw, image_hw=INPUT_HW)


def count_boxes(detection):
    boxes = detection["boxes"]
    scores, labels = detection["scores"], detection["labels"]
    count = len(boxes)
    if (
        boxes.shape != (count, 4)
        or scores.shape != (count,)
        or labels.shape != (count,)
        or count > 500
        or any(tensor.device.type != "cpu" for tensor in (boxes, scores, labels))
    ):
        raise ValueError("Expected at most 500 original-coordinate CPU detections")
    return count


def output_shapes(raw):
    result = []
    for level, stride in zip(raw, (8, 16, 32), strict=True):
        dims = [(value + stride - 1) // stride for value in INPUT_HW]
        channels = {"cls": 10, "box": 4, "centerness": 1}
        if set(level) != set(channels) or any(
            list(level[key].shape) != [1, count, *dims]
            for key, count in channels.items()
        ):
            raise ValueError(f"Unexpected FCOS outputs at stride {stride}")
        result.append(
            {
                "stride": stride,
                "shapes": {key: list(value.shape) for key, value in level.items()},
                "dtypes": {key: str(value.dtype) for key, value in level.items()},
            }
        )
    return result


def compare_tree(a, b):
    if torch.is_tensor(a) and torch.is_tensor(b):
        return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(compare_tree(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(compare_tree(x, y) for x, y in zip(a, b))
    return a == b


def verify_replays(model, samples, bundles, device, normalization):
    evidence = []
    for sample in samples:
        bundle = bundles[tuple(sample.rgb.shape)]
        actual, _ = run_image(model, sample, bundle, device)
        eager = forward_raw(model, bundle.device_rgb, normalization)
        expected = decode_cpu(model, eager, sample.original_hw)
        torch.cuda.synchronize(device)
        if not compare_tree(eager, bundle.raw) or not compare_tree(expected, actual):
            raise RuntimeError(f"Eager and Graph disagree for {sample.identity['id']}")
        evidence.append(
            {
                "id": sample.identity["id"],
                "same_raw_and_detections": True,
                "detections": count_boxes(actual),
            }
        )
    return evidence


def run_arm(arm, path, round_id, samples, args, device, normalization):
    model, identity = load_detector(arm, path, device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION]), torch.inference_mode():
        graph, capture_once_ms = capture(model, samples, device, normalization)
        shapes = output_shapes(next(iter(graph.values())).raw)
        parity = verify_replays(model, samples, graph, device, normalization)
        for j in range(WARMUP):
            sample = samples[j % IMAGE_COUNT]
            run_image(model, sample, graph[tuple(sample.rgb.shape)], device)
        rows = []
        for j in range(args.samples_per_round):
            index = j % IMAGE_COUNT
            sample = samples[index]
            outcome, elapsed = run_image(
                model, sample, graph[tuple(sample.rgb.shape)], device
            )
            rows.append(
                {
                    "round": round_id,
                    "sample_index": index,
                    "id": sample.identity["id"],
                    "host_to_cpu_ms": elapsed,
                    "detections": count_boxes(outcome),
                }
            )
        peak = torch.cuda.max_memory_allocated(device)
        reserved = torch.cuda.max_memory_reserved(device)
    return {
        "arm": arm,
        "round": round_id,
        "checkpoint": identity,
        "capture_once_ms": capture_once_ms,
        "original_eager_preprocess_bitwise_equal_for_capture_shapes": True,
        "peak_cuda_allocated_bytes": peak,
        "peak_cuda_reserved_bytes": reserved,
        "outputs": shapes,
        "parity": parity,
        "raw": rows,
        "summary": percentiles([r["host_to_cpu_ms"] for r in rows]),
    }


def summarize(records):
    by_arm = {
        arm: [
            row for record in records if record["arm"] == arm for row in record["raw"]
        ]
        for arm in ARMS
    }
    pooled = {
        arm: {
            **percentiles([row["host_to_cpu_ms"] for row in rows]),
            "detections": [row["detections"] for row in rows],
        }
        for arm, rows in by_arm.items()
    }
    draws = np.random.default_rng(SEED).integers(
        0, IMAGE_COUNT, size=(REPLICATES, IMAGE_COUNT)
    )
    ratios = {}
    for control in ("dense", "static", "continuous"):
        ratio = {
            p: pooled["event"][p] / pooled[control][p] for p in ("p50_ms", "p95_ms")
        }
        ratios[control] = {
            **ratio,
            **cluster_intervals(by_arm["event"], by_arm[control], draws),
            "rounds": [
                {
                    "round": n,
                    **{
                        p: next(
                            r["summary"][p]
                            for r in records
                            if r["arm"] == "event" and r["round"] == n
                        )
                        / next(
                            r["summary"][p]
                            for r in records
                            if r["arm"] == control and r["round"] == n
                        )
                        for p in ("p50_ms", "p95_ms")
                    },
                }
                for n in (1, 2)
            ],
            "pooled_p50_and_p95_within_1_10": max(ratio.values()) <= 1.10,
        }
    return pooled, ratios


def main():
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("The actual speed measurement requires CUDA")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    device = torch.device("cuda", torch.cuda.current_device())
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    props = torch.cuda.get_device_properties(device)
    if not getattr(props, "uuid", None):
        raise RuntimeError("Expected a physical GPU UUID")
    samples = load_inputs(args.data)
    normalization = make_normalization(device)
    order = (ARMS, tuple(reversed(ARMS)))
    records = []
    for round_id, schedule in enumerate(order, 1):
        for arm in schedule:
            torch.cuda.empty_cache()
            record = run_arm(
                arm,
                args.checkpoints[arm],
                round_id,
                samples,
                args,
                device,
                normalization,
            )
            earlier = next((row for row in records if row["arm"] == arm), None)
            if earlier is not None and (
                record["checkpoint"] != earlier["checkpoint"]
                or record["outputs"] != earlier["outputs"]
                or record["parity"] != earlier["parity"]
            ):
                raise RuntimeError(
                    f"Checkpoint or output contract changed between rounds: {arm}"
                )
            records.append(record)
            print(round_id, arm, record["summary"], flush=True)
    pooled, ratios = summarize(records)
    report = {
        "scope": "Stage1 B=1 1080p detection, first six locked hashed train RGBs, no GT scoring.",
        "timing_boundary": "In-memory pageable native uint8 RGB → pinned staging → H2D → GPU AA resize and ImageNet normalization → captured BF16-autocast backbone and FCOS head → common decode and dynamic NMS → original-coordinate CPU results and sync. JPEG decode and disk I/O outside.",
        "bootstrap_scope": "Paired image-cluster percentile CI (1000 draws, 6 fixed images, both rounds and all repeats retained per image). Technical variability under this image set; it does not establish population or hardware-exclusivity confidence.",
        "device": {
            "host": socket.gethostname(),
            "uuid": str(props.uuid),
            "name": props.name,
            "device": str(device),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
        },
        "precision": "FP32 preprocessing/parameters; BF16 autocast network; evaluator's own decoder arithmetic.",
        "admission_scope": "GPU process/admission evidence is collected by the outer run; this probe records the selected physical UUID.",
        "input_size_hw": list(INPUT_HW),
        "batch": 1,
        "inputs": [s.identity for s in samples],
        "orders": order,
        "warmup_each_arm_round": WARMUP,
        "samples_per_arm_round": args.samples_per_round,
        "source_sha256": {
            name: digest_file(Path(__file__).with_name(name))
            for name in ("speed.py", "data.py", "train.py", "detector.py")
        },
        "rounds": records,
        "pooled": pooled,
        "event_over_comparator": ratios,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
