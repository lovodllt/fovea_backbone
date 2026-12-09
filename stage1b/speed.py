"""Stage 1B five-arm frozen detector speed with the Stage 1 wall timer."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import socket

import numpy as np
from PIL import Image
import torch

from .data import DetectionData, INPUT_HW, file_sha256
from .model import Detector
from stage1 import speed as shared

ARMS = ("cnn_only", *shared.ARMS)
STAGE1_SPEED_RECEIPT_SHA = (
    "182cb115491ff6475affb76266a525d679c04b9a818d12da454ffe2d33ea290a"
)
LOCKED_INPUTS = (
    (
        "9999956_00000_d_0000017",
        "55a8dad7c6e2e92f85d4081acce0d38c841e95997e662423c0a3581dcc2269e8",
    ),
    (
        "0000157_00651_d_0000083",
        "63bf5daf69fa8d11f0a7c6b1d03aa8bd02b95f01d85cd353ec62b70fe8ec9e4f",
    ),
    (
        "0000220_02800_d_0000009",
        "ff4c3885863a0ef843a533507d02bcefef136630f304fbfe6f64042f6b8a2204",
    ),
    (
        "9999942_00000_d_0000268",
        "df17052035466852d30772e5d920608ee93df86f639a9ec73faec4d25837a88b",
    ),
    (
        "0000260_00001_d_0000103",
        "b25bd37451a94b9457a2ab47e77897497b73bef5326c1652904ef52e6e7ac311",
    ),
    (
        "9999956_00000_d_0000037",
        "657a3b76c5af136938f7a5cdd0026eee1635b4524fd46539d00a5fd47df241e0",
    ),
)


def model_state_sha(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(
            tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        )
    return digest.hexdigest()


def read_formal_lock(path, epoch):
    lock = json.loads(path.read_text())
    if lock.get("epoch") != epoch or set(lock.get("arms", {})) != set(ARMS):
        raise ValueError("formal lock epoch or arm set mismatch")
    for arm, record in lock["arms"].items():
        for key in (
            "weights_sha256",
            "weight_state_sha256",
            "prediction_sha256",
            "metrics_sha256",
        ):
            value = record.get(key)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(c not in "0123456789abcdef" for c in value)
            ):
                raise ValueError("formal lock missing/invalid SHA: " + arm)
        if arm != "cnn_only":
            value = record.get("coverage_sha256")
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(c not in "0123456789abcdef" for c in value)
            ):
                raise ValueError("formal lock missing coverage: " + arm)
    return lock


def parse_assignments(parser, values):
    out = {}
    for value in values:
        arm, separator, argument = value.partition("=")
        if not separator or arm not in ARMS or arm in out or not argument:
            parser.error(f"Expected one value for each arm, got {value!r}")
        out[arm] = argument
    if set(out) != set(ARMS):
        parser.error("Assign all five arms")
    return out


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", action="append", metavar="ARM=PATH", required=True)
    p.add_argument(
        "--checkpoint-sha256", action="append", metavar="ARM=SHA", required=True
    )
    p.add_argument("--epoch", type=int, required=True)
    p.add_argument(
        "--lock", type=Path, help="formal freeze.py lock; omit for non-formal use"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--samples-per-round", type=int, default=30)
    args = p.parse_args()
    if args.epoch < 1:
        p.error("Expected a common locked epoch")
    if args.samples_per_round < 30 or args.samples_per_round % shared.IMAGE_COUNT:
        p.error("Use at least 30 samples per round and a multiple of six")
    args.checkpoint = parse_assignments(p, args.checkpoint)
    args.checkpoint_sha256 = parse_assignments(p, args.checkpoint_sha256)
    return args


def load_inputs(root):
    data = DetectionData(root, "train")
    try:
        samples = []
        for row, expected in zip(
            data.rows[: shared.IMAGE_COUNT], LOCKED_INPUTS, strict=True
        ):
            payload = (data.split_root / row["image"]).read_bytes()
            actual = hashlib.sha256(payload).hexdigest()
            if (row["id"], actual) != expected or actual != row["image_sha256"]:
                raise ValueError("Stage 1B input differs from the locked Stage 1 image")
            with Image.open(io.BytesIO(payload)) as image:
                rgb = torch.from_numpy(np.array(image.convert("RGB"), dtype=np.uint8))
            if rgb.shape != (row["height"], row["width"], 3) or rgb.is_pinned():
                raise ValueError("Expected original pageable RGB")
            samples.append(
                shared.Sample(
                    rgb,
                    {
                        "id": row["id"],
                        "jpeg_sha256": actual,
                        "original_hw": [row["height"], row["width"]],
                        "rgb_sha256": hashlib.sha256(rgb.numpy().tobytes()).hexdigest(),
                        "decoded_bytes": rgb.numel(),
                    },
                )
            )
        return samples
    finally:
        data.close()


def load_checkpoint(path, expected, arm, epoch, device, lock=None):
    digest = file_sha256(path)
    if digest != expected.lower():
        raise ValueError(f"Checkpoint SHA mismatch for {arm}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("arm") != arm or payload.get("epoch") != epoch:
        raise ValueError(f"Checkpoint is outside the declared common epoch for {arm}")
    state_hash = model_state_sha(payload["model"])
    if lock is not None:
        locked = lock["arms"][arm]
        if (
            digest != locked["weights_sha256"]
            or state_hash != locked["weight_state_sha256"]
        ):
            raise ValueError(f"Formal lock weight/state mismatch for {arm}")
    model = Detector(arm)
    model.load_state_dict(payload["model"], strict=True)
    if model_state_sha(model.state_dict()) != state_hash:
        raise ValueError(f"Loaded model state mismatch for {arm}")
    return model.to(device).eval().requires_grad_(False), {
        "arm": arm,
        "sha256": digest,
        "state_sha256": state_hash,
        "epoch": epoch,
    }


def run_arm(arm, round_id, samples, args, device, normalization):
    model, identity = load_checkpoint(
        Path(args.checkpoint[arm]),
        args.checkpoint_sha256[arm],
        arm,
        args.epoch,
        device,
        args.formal_lock,
    )
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    with shared.sdpa_kernel(
        [shared.SDPBackend.FLASH_ATTENTION]
    ), torch.inference_mode():
        graphs, capture_times = shared.capture(model, samples, device, normalization)
        shapes = shared.output_shapes(next(iter(graphs.values())).raw)
        parity = shared.verify_replays(model, samples, graphs, device, normalization)
        for sample in samples[: shared.WARMUP]:
            shared.run_image(model, sample, graphs[tuple(sample.rgb.shape)], device)
        time_rows = []
        for index in range(args.samples_per_round):
            image_index = index % shared.IMAGE_COUNT
            sample = samples[image_index]
            prediction, elapsed = shared.run_image(
                model, sample, graphs[tuple(sample.rgb.shape)], device
            )
            time_rows.append(
                {
                    "round": round_id,
                    "sample_index": image_index,
                    "id": sample.identity["id"],
                    "host_to_cpu_ms": elapsed,
                    "detections": shared.count_boxes(prediction),
                }
            )
        peak = torch.cuda.max_memory_allocated(device)
        reserved = torch.cuda.max_memory_reserved(device)
    return {
        "arm": arm,
        "round": round_id,
        "checkpoint": identity,
        "capture_once_ms": capture_times,
        "original_eager_preprocess_bitwise_equal_for_capture_shapes": True,
        "outputs": shapes,
        "parity": parity,
        "raw": time_rows,
        "peak_cuda_allocated_bytes": peak,
        "peak_cuda_reserved_bytes": reserved,
        "summary": shared.percentiles([r["host_to_cpu_ms"] for r in time_rows]),
    }


def summarize(records):
    pooled, ratios = shared.summarize(records)
    cnn_rows = [
        row
        for record in records
        if record["arm"] == "cnn_only"
        for row in record["raw"]
    ]
    event_rows = [
        row for record in records if record["arm"] == "event" for row in record["raw"]
    ]
    pooled["cnn_only"] = {
        **shared.percentiles([x["host_to_cpu_ms"] for x in cnn_rows]),
        "detections": [x["detections"] for x in cnn_rows],
    }
    draws = np.random.default_rng(shared.SEED).integers(
        0, shared.IMAGE_COUNT, size=(shared.REPLICATES, shared.IMAGE_COUNT)
    )
    ratios["cnn_only"] = {
        p: pooled["event"][p] / pooled["cnn_only"][p] for p in ("p50_ms", "p95_ms")
    }
    ratios["cnn_only"].update(shared.cluster_intervals(event_rows, cnn_rows, draws))
    ratios["cnn_only"]["rounds"] = [
        {
            "round": round_id,
            **{
                p: next(
                    r["summary"][p]
                    for r in records
                    if r["arm"] == "event" and r["round"] == round_id
                )
                / next(
                    r["summary"][p]
                    for r in records
                    if r["arm"] == "cnn_only" and r["round"] == round_id
                )
                for p in ("p50_ms", "p95_ms")
            },
        }
        for round_id in (1, 2)
    ]
    return pooled, ratios


def main():
    args = arguments()
    args.formal_lock = read_formal_lock(args.lock, args.epoch) if args.lock else None
    if args.formal_lock is not None:
        for arm in ARMS:
            if (
                args.checkpoint_sha256[arm].lower()
                != args.formal_lock["arms"][arm]["weights_sha256"]
            ):
                raise ValueError("CLI SHA differs from formal lock: " + arm)
        for split in ("train", "val"):
            if file_sha256(
                args.data / f"{split}_manifest.json"
            ) != args.formal_lock.get(f"{split}_manifest_sha256"):
                raise ValueError("formal lock data manifest mismatch: " + split)
    if args.output.exists():
        raise FileExistsError(args.output)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("End-to-end measurement requires CUDA")
    device = torch.device(
        "cuda",
        device.index if device.index is not None else torch.cuda.current_device(),
    )
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 is required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    props = torch.cuda.get_device_properties(device)
    if not getattr(props, "uuid", None):
        raise RuntimeError("Expected a physical GPU UUID")
    samples = load_inputs(args.data)
    normalization = shared.make_normalization(device)
    orders = (ARMS, tuple(reversed(ARMS)))
    records = []
    for round_id, order in enumerate(orders, 1):
        for arm in order:
            torch.cuda.empty_cache()
            result = run_arm(arm, round_id, samples, args, device, normalization)
            first = next((r for r in records if r["arm"] == arm), None)
            if first is not None and any(
                result[k] != first[k] for k in ("checkpoint", "outputs", "parity")
            ):
                raise ValueError(f"Output or checkpoint contract changed for {arm}")
            records.append(result)
            print(round_id, arm, result["summary"], flush=True)
    pooled, ratios = summarize(records)
    out = {
        "scope": "Stage 1B common-epoch frozen detector speed, no task scoring",
        "common_epoch": args.epoch,
        "formal_lock_used": args.formal_lock is not None,
        "formal_lock_sha256": file_sha256(args.lock) if args.lock else None,
        "batch": 1,
        "input_hw": list(INPUT_HW),
        "precision": "FP32 preprocessing and parameters; BF16 autocast forward.",
        "timing_boundary": "Reused Stage 1 timer: pageable decoded RGB → pinned staging/H2D → GPU AA resize and ImageNet normalization → captured backbone and FCOS head → common dynamic decode, NMS and original-coordinate CPU output, including final sync. File I/O and JPEG decode outside.",
        "bootstrap_scope": "Paired six-image cluster bootstrap. Intervals only describe the specified test panel.",
        "stage1_matching_input_receipt_sha256": STAGE1_SPEED_RECEIPT_SHA,
        "inputs": [s.identity for s in samples],
        "orders": orders,
        "warmup_each_arm_round": shared.WARMUP,
        "samples_per_arm_round": args.samples_per_round,
        "device": {
            "host": socket.gethostname(),
            "uuid": str(props.uuid),
            "name": props.name,
            "logical": str(device),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
        },
        "source_sha256": {
            p: file_sha256(Path(__file__).resolve().parent.parent / p)
            for p in (
                "stage1/speed.py",
                "stage1/model.py",
                "stage1/data.py",
                "stage1/detector.py",
                "stage1b/speed.py",
                "stage1b/model.py",
                "stage1b/data.py",
                "stage1b/assets.json",
                "backbone.py",
                "deterministic_pool.py",
            )
        },
        "rounds": records,
        "pooled": pooled,
        "event_over_comparator": ratios,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(out, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
