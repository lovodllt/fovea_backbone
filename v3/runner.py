"""Train one V3 comparison arm or measure a disposable, full-path BF16 probe."""

import argparse
import hashlib
import json
import math
import os
import random
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np
import torch

from stage1b.fast.runner import (
    append_json,
    atomic_json,
    compile_arm,
    epoch_order,
    evaluate,
    loader,
    order_hash,
    prepare_image,
    read_gt,
    save_atomic,
    seed_everything,
    selected_gpu_uuid,
    state_sha,
    truncate_epochs,
)
from stage1b.data import file_sha256
from v3.backbone import ARMS, WEIGHT_SHA, salience_loss
from v3.data import NativeData, augmentation_parameters, make_batch
from v3.detector import Detector

TRAIN_SIZE, VAL_SIZE, EFFECTIVE_BATCH = 6471, 548, 16
STEPS = math.ceil(TRAIN_SIZE / EFFECTIVE_BATCH)
PLAN_SHA = "5983144576be701a96b66949bf87ea574ff93170849e93c29dee48f1eef62351"


def lr_factor(step, epochs):
    if not 1 <= step <= epochs * STEPS:
        raise ValueError("Update outside the frozen schedule")
    if step <= STEPS:
        return step / STEPS
    phase = (step - STEPS) / ((epochs - 1) * STEPS)
    return 0.1 + 0.45 * (1 + math.cos(math.pi * phase))


def configure_optimizer(model):
    pretrained = list(model.backbone.pretrained_parameters())
    ids = {id(p) for p in pretrained}
    new = [p for p in model.parameters() if p.requires_grad and id(p) not in ids]
    return torch.optim.AdamW(
        [
            {"params": pretrained, "peak_lr": 1e-4},
            {"params": new, "peak_lr": 5e-4},
        ],
        lr=0.0,
        weight_decay=0.05,
    )


def run_identity(args):
    here = Path(__file__).resolve().parent
    files = ["runner.py", "data.py", "backbone.py", "detector.py", "PLAN_V3.md"]
    sources = {name: file_sha256(here / name) for name in files}
    if sources["PLAN_V3.md"] != PLAN_SHA:
        raise ValueError("Plan differs from approved V3 SHA")
    return dict(
        arm=args.arm,
        seed=215,
        width=args.width,
        k=args.k,
        visible_hw=list(args.hw),
        epochs=args.epochs,
        physical_batch=args.batch,
        effective_batch=EFFECTIVE_BATCH,
        official_sha256=WEIGHT_SHA,
        sources_sha256=sources,
        manifests={
            s: file_sha256(args.data / f"{s}_manifest.json") for s in ("train", "val")
        },
        contract_sha256=file_sha256(args.contract) if args.contract else None,
    )


def coverage(info, target):
    small = target["small"]
    centers = target["centers"][small].to(info["indices"].device)
    gh, gw = info["grid_hw"]
    xy = (centers / 16).floor().long()
    if not bool(((xy >= 0) & (xy < xy.new_tensor((gw, gh)))).all()):
        raise ValueError("Center outside the input grid")
    valid = info["valid"][0]
    ids = info["indices"][0, valid]
    hit = torch.isin(xy[:, 1] * gw + xy[:, 0], ids).sum().item()
    gate = info["write_gate"][0, valid]
    written = (gate.flatten(1) != 0).any(1).sum().item()
    return dict(
        hit=int(hit), total=len(xy), valid_slots=int(valid.sum()), written=int(written)
    )


@torch.inference_mode()
def validate(model, data, args, epoch, ident):
    model.eval()
    predictions, cov, images = {}, {}, []
    for index in range(len(data)):
        x, rects, targets, geoms = make_batch([data[index]], args.hw, args.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw, info = model(x, rects)
        pred = model.head.predict(raw, geoms)[0]
        target = targets[0]
        boxes = pred["boxes"].clone()
        boxes[:, 2:] -= boxes[:, :2]
        rows = [
            [*box, score, label]
            for box, score, label in zip(
                boxes.tolist(),
                pred["scores"].tolist(),
                pred["labels"].tolist(),
                strict=True,
            )
        ]
        predictions[target["id"]] = rows
        if args.arm in ("event", "continuous"):
            cov[target["id"]] = coverage(info, target)
        images.append(
            prepare_image(
                read_gt(data.raw_annotation(index)),
                np.asarray(rows, dtype=np.float64).reshape(-1, 6),
                *target["original_hw"],
            )
        )
    if len(predictions) != VAL_SIZE:
        raise ValueError("Incomplete validation predictions")
    points, classes = evaluate(
        compile_arm(images), np.ones(VAL_SIZE, dtype=np.int64), include_classes=True
    )
    pred_path = args.out / f"pred_e{epoch:03}.json"
    atomic_json(pred_path, predictions)
    if cov:
        atomic_json(args.out / f"coverage_e{epoch:03}.json", cov)
    metrics = {
        "epoch": epoch,
        "updates": epoch * STEPS,
        "images": len(data),
        **dict(
            zip(
                ("AP", "AP50", "AP_small", "AP50_small"),
                (100 * float(x) for x in points),
                strict=True,
            )
        ),
        "per_class_fraction": classes,
        "coverage": (
            {k: sum(v[k] for v in cov.values()) for k in ("hit", "total")}
            if cov
            else None
        ),
        "boxes": sum(map(len, predictions.values())),
        "state_sha256": state_sha(model.state_dict()),
        "prediction_sha256": file_sha256(pred_path),
        "identity": ident,
    }
    atomic_json(args.out / f"metrics_e{epoch:03}.json", metrics)
    if epoch == 3 and metrics["boxes"] == 0:
        raise RuntimeError("E3 has zero detections on full validation")


def production_lock(args):
    if args.probe:
        return
    if args.contract is None:
        raise ValueError(
            "Production needs the speed, math and measured throughput contract"
        )
    lock = json.loads(args.contract.read_text())
    if lock.get("plan_sha256") != PLAN_SHA or not lock.get("go"):
        raise ValueError("No valid gate decision")
    if lock.get("selection_policy") == "accuracy_first_e12":
        expected = "f904dc186ca6dcd23731af796fecac0c9eb4a087e2e24922fa10665fcf89e012"
        if (
            lock.get("accuracy_plan_sha256") != expected
            or file_sha256(Path(__file__).with_name("PLAN_V3_ACCURACY.md")) != expected
            or lock.get("epochs") != 12
        ):
            raise ValueError("Accuracy-first authorization identity mismatch")
    current = run_identity(args)
    if (
        lock.get("sources_sha256") != current["sources_sha256"]
        or lock.get("manifests") != current["manifests"]
        or file_sha256(args.weights) != WEIGHT_SHA
    ):
        raise ValueError("Contract source, manifests or pretrained weights mismatch")
    cfg = lock["arms"][args.arm]
    requested = (list(args.hw), args.width, args.k, args.batch, args.epochs)
    admitted = (
        cfg["visible_hw"],
        lock["fpn_width"],
        lock["k"],
        cfg["physical_batch"],
        lock["epochs"],
    )
    if requested != admitted:
        raise ValueError(
            f"Arguments differ from admitted configuration: {requested} vs {admitted}"
        )


def train_loss(model, x, rects, targets):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        raw, info = model(x, rects)
    det, counts = model.head.loss_batch(raw, targets, rects)
    aux = salience_loss(info, targets, x.shape[-2:])
    return raw, info, det, aux, counts


def bf16_tail_probe(args, model, optimizer, data, dev, identity):
    """One disposable production-path AdamW update on the genuine E1 final group."""
    receipt = {
        "kind": "v3_production_bf16_tail_v1",
        "identity": identity,
        "gpu_uuid": selected_gpu_uuid(dev),
        "epoch_sample_order": 1,
        "physical_batch": 7,
        "precision": "bf16",
        "optimizer": "AdamW",
        "initial_state_sha256": state_sha(model.state_dict()),
        "disposable": True,
        "optimizer_updates": 0,
    }
    try:
        data.verify_each_read = True
        order = epoch_order(len(data), 1)[-7:]
        group = [
            (torch.from_numpy(rgb).pin_memory(), target)
            for rgb, target in (data[i] for i in order)
        ]
        x, rects, targets, geoms = make_batch(
            group, args.hw, dev, epoch=1, augment=True
        )
        receipt["images"] = [
            dict(
                id=t["id"],
                flip=flip,
                image_sha256=data.rows[i]["image_sha256"],
                annotation_sha256=data.rows[i]["annotation_sha256"],
                geometry=g.identity(),
            )
            for (i, flip), t, g in zip(order, targets, geoms, strict=True)
        ]
        receipt["actual_input_shape"] = list(x.shape)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        raw, info, det, aux, counts = train_loss(model, x, rects, targets)
        receipt["classification_dtype"] = str(raw[0]["cls"].dtype)
        receipt["losses"] = {"det": float(det.detach()), "aux": float(aux.detach())}
        receipt["positive_counts"] = [row["positive_points"] for row in counts]
        (det + aux).backward()
        grad = model.head.regressor.weight.grad
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        receipt["gradient_norm"] = float(norm)
        receipt["regressor_gradient_norm"] = (
            float(grad.float().norm()) if grad is not None else 0.0
        )
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            changed = x.clone()
            changed[-1] = -changed[-1] + 0.5
            other, changed_info = model(changed, rects)
            raw_equal = all(
                torch.equal(level[key][:-1], changed_level[key][:-1])
                for level, changed_level in zip(raw, other, strict=True)
                for key in level
            )
            route_equal = all(
                torch.equal(info[key][:-1], changed_info[key][:-1])
                for key in ("indices", "valid")
            )
            input_changed = not torch.equal(x[-1], changed[-1])
        isolated = raw_equal and route_equal and input_changed
        receipt["isolation"] = dict(
            passed=isolated,
            compared_images=6,
            replaced_index=6,
            outputs_equal=raw_equal,
            routes_equal=route_equal,
            perturbed_input_changed=input_changed,
        )
        del x, raw, info, changed, other, changed_info
        before = model.head.regressor.weight.detach().clone()
        for pg in optimizer.param_groups:
            pg["lr"] = pg["peak_lr"] * lr_factor(1, args.epochs)
        optimizer.step()
        torch.cuda.synchronize(dev)
        receipt["optimizer_updates"] = 1
        receipt["regressor_changed_elements"] = int(
            (before != model.head.regressor.weight.detach()).count_nonzero()
        )
        receipt["updated_state_sha256"] = state_sha(model.state_dict())
        receipt["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(dev)
        passed = (
            isolated
            and receipt["actual_input_shape"][0] == 7
            and receipt["classification_dtype"] == "torch.bfloat16"
            and sum(receipt["positive_counts"]) > 0
            and receipt["gradient_norm"] > 0
            and math.isfinite(receipt["regressor_gradient_norm"])
            and receipt["regressor_gradient_norm"] > 0
            and all(math.isfinite(v) for v in receipt["losses"].values())
            and receipt["regressor_changed_elements"] > 0
            and receipt["updated_state_sha256"] != receipt["initial_state_sha256"]
        )
        receipt["status"] = "pass" if passed else "fail"
    except (RuntimeError, ValueError) as exc:
        receipt.update(
            status="oom" if isinstance(exc, torch.cuda.OutOfMemoryError) else "fail",
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        data.verify_each_read = False
        atomic_json(args.out / "bf16_tail.json", receipt)
    if receipt["status"] != "pass":
        raise RuntimeError("Production BF16 B7 failed; see bf16_tail.json")
    return receipt


def train(args):
    production_lock(args)
    seed_everything()
    torch.set_num_threads(1)
    dev = torch.device(args.device)
    if dev.type != "cuda":
        raise ValueError("The production/probe path requires a GPU")
    if args.memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, dev)
    if args.min_reserved_bytes:
        total = torch.cuda.get_device_properties(dev).total_memory
        if (args.memory_fraction or 1.0) * total < args.min_reserved_bytes:
            raise RuntimeError("Admitted allocator cap is below measured probe peak")
    args.out.mkdir(parents=True, exist_ok=True)
    ident = run_identity(args)
    train_data = NativeData(args.data, "train")
    val_data = None if args.probe else NativeData(args.data, "val")
    if len(train_data) != TRAIN_SIZE or (
        val_data is not None and len(val_data) != VAL_SIZE
    ):
        raise ValueError("Incomplete split")
    ckpt = args.out / "last.pt"
    if args.probe and (args.out / "probe.json").exists():
        raise FileExistsError(args.out / "probe.json")
    if (
        not args.probe
        and not args.resume
        and (ckpt.exists() or (args.out / "epochs.jsonl").exists())
    ):
        raise FileExistsError("Use --resume for a committed run")
    model = Detector(args.arm, args.width, args.k, args.weights, seed=215).to(dev)
    optimizer = configure_optimizer(model)
    start = 0
    if args.resume:
        saved = torch.load(ckpt, map_location="cpu", weights_only=False)
        if saved["identity"] != ident or saved["updates"] != saved["epoch"] * STEPS:
            raise ValueError("Resume identity mismatch")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        if "torch_rng" in saved:
            torch.set_rng_state(saved["torch_rng"])
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
            random.setstate(saved["python_rng"])
            np.random.set_state(saved["numpy_rng"])
        start = saved["epoch"]
        truncate_epochs(args.out / "epochs.jsonl", start)
        if start and start % 3 == 0:
            weight_path = args.out / f"weights_e{start:03}.pt"
            metric_path = args.out / f"metrics_e{start:03}.json"
            pred_path = args.out / f"pred_e{start:03}.json"
            if not metric_path.exists():
                if weight_path.exists():
                    frozen = torch.load(
                        weight_path, map_location="cpu", weights_only=True
                    )
                    if (
                        frozen["epoch"] != start
                        or frozen["identity"] != ident
                        or state_sha(frozen["model"]) != state_sha(model.state_dict())
                    ):
                        raise ValueError("Uncommitted validation weight mismatch")
                else:
                    save_atomic(
                        weight_path,
                        dict(model=model.state_dict(), epoch=start, identity=ident),
                    )
                validate(model, val_data, args, start, ident)
            else:
                metric = json.loads(metric_path.read_text())
                frozen = torch.load(weight_path, map_location="cpu", weights_only=True)
                if (
                    metric["epoch"] != start
                    or metric["identity"] != ident
                    or metric["state_sha256"] != state_sha(model.state_dict())
                    or metric["prediction_sha256"] != file_sha256(pred_path)
                    or frozen["epoch"] != start
                    or frozen["identity"] != ident
                    or state_sha(frozen["model"]) != metric["state_sha256"]
                ):
                    raise ValueError("Committed validation identity mismatch")
    tail_receipt = None
    if args.probe_tail_bf16:
        torch.cuda.reset_peak_memory_stats(dev)
        tail_receipt = bf16_tail_probe(args, model, optimizer, train_data, dev, ident)
        del model, optimizer
        torch.cuda.empty_cache()
        seed_everything()
        model = Detector(args.arm, args.width, args.k, args.weights, seed=215).to(dev)
        optimizer = configure_optimizer(model)
        if state_sha(model.state_dict()) != tail_receipt["initial_state_sha256"]:
            raise ValueError("Initial state changed after disposable B7")
    torch.cuda.reset_peak_memory_stats(dev)
    probe_start = None
    steady_images = steady_steps = 0
    probe_wait = 0.0
    for epoch in range(start + 1, args.epochs + 1):
        model.train()
        order = epoch_order(TRAIN_SIZE, epoch)
        seq = hashlib.sha256()
        stats = torch.zeros(5, device=dev)
        loop_start = time.perf_counter()
        batches = iter(loader(train_data, order, EFFECTIVE_BATCH))
        waited = time.perf_counter() - loop_start
        updates = seen = 0
        for step in range(1, STEPS + 1):
            mark = time.perf_counter()
            group = list(next(batches))
            wait = time.perf_counter() - mark
            waited += wait
            if probe_start is not None:
                probe_wait += wait
            actual = len(group)
            optimizer.zero_grad(set_to_none=True)
            for i in range(0, actual, args.batch):
                rows = group[i : i + args.batch]
                if not args.probe:
                    for _, t in rows:
                        identity = (t["id"], asdict(augmentation_parameters(t, epoch)))
                        seq.update(
                            json.dumps(
                                identity, sort_keys=True, separators=(",", ":")
                            ).encode()
                            + b"\n"
                        )
                x, rects, targets, _ = make_batch(
                    rows, args.hw, dev, epoch, augment=True
                )
                raw, info, det, aux, counts = train_loss(model, x, rects, targets)
                ((det + aux) * (len(rows) / actual)).backward()
                stats[0] += det.detach() * len(rows)
                stats[1] += aux.detach() * len(rows)
                stats[2] += sum(row["positive_points"] for row in counts)
            reg_grad = model.head.regressor.weight.grad
            if reg_grad is None:
                raise RuntimeError("Missing FCOS regressor gradient")
            stats[4] += reg_grad.detach().abs().amax() > 0
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            stats[3] += norm.detach()
            update = (epoch - 1) * STEPS + step
            for pg in optimizer.param_groups:
                pg["lr"] = pg["peak_lr"] * lr_factor(update, args.epochs)
            optimizer.step()
            if step % 32 == 0:
                with torch.no_grad():
                    norms = torch.stack(
                        torch._foreach_norm(list(model.parameters()), float("inf"))
                    )
                    if not torch.isfinite(norms).all():
                        raise FloatingPointError(
                            "Nonfinite parameter after an optimizer update"
                        )
            updates += 1
            seen += actual
            if args.probe:
                torch.cuda.synchronize(dev)
                now = time.perf_counter()
                if probe_start is None:
                    if updates == 3:
                        probe_start = now
                    continue
                steady_images += actual
                steady_steps += 1
                elapsed = now - probe_start
                if elapsed >= args.probe:
                    atomic_json(
                        args.out / "probe.json",
                        dict(
                            status="ok",
                            identity=ident,
                            steady_seconds=elapsed,
                            steady_images=steady_images,
                            steady_updates=steady_steps,
                            images_per_second=steady_images / elapsed,
                            worker_wait_seconds=probe_wait,
                            peak_reserved_bytes=torch.cuda.max_memory_reserved(dev),
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(dev),
                            gpu_uuid=selected_gpu_uuid(dev),
                            bf16_tail=tail_receipt,
                        ),
                    )
                    return
            elif step % 32 == 0:
                atomic_json(
                    args.out / "progress.json",
                    dict(epoch=epoch, step=step, updates=update, images=seen),
                )
        if seen != TRAIN_SIZE or updates != STEPS or actual != 7:
            raise ValueError("Incorrect optimizer or tail-batch accounting")
        if args.probe:
            continue
        det, aux, positive, norm, live_regression_steps = stats.cpu().tolist()
        if not positive:
            raise ValueError("No matched points in a complete epoch")
        append_json(
            args.out / "epochs.jsonl",
            dict(
                epoch=epoch,
                updates=updates,
                total_updates=update,
                images=seen,
                tail=actual,
                det_loss=det / seen,
                aux_loss=aux / seen,
                positive_points=positive,
                mean_grad_norm=norm / updates,
                regressor_nonzero_grad_steps=int(live_regression_steps),
                lr=[pg["lr"] for pg in optimizer.param_groups],
                elapsed=time.perf_counter() - loop_start,
                data_wait_seconds=waited,
                order_sha256=order_hash(train_data.rows, order),
                augmentation_sha256=seq.hexdigest(),
            ),
        )
        if epoch <= 3 and live_regression_steps == 0:
            raise RuntimeError(
                "Positive targets but zero regressor gradients for an entire epoch"
            )
        state = dict(model=model.state_dict(), epoch=epoch, identity=ident)
        save_atomic(
            ckpt,
            dict(
                **state,
                optimizer=optimizer.state_dict(),
                updates=update,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all(),
                python_rng=random.getstate(),
                numpy_rng=np.random.get_state(),
            ),
        )
        if epoch % 3 == 0:
            save_atomic(args.out / f"weights_e{epoch:03}.pt", state)
            validate(model, val_data, args, epoch, ident)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--hw", type=int, nargs=2, default=(1080, 1920))
    p.add_argument("--width", type=int, choices=(128, 256), required=True)
    p.add_argument("--k", type=int, choices=(256, 512), required=True)
    p.add_argument("--batch", type=int, choices=(8, 16), required=True)
    p.add_argument("--epochs", type=int, choices=(12, 18), default=18)
    for flag in ("data", "out", "weights"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--contract", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--probe",
        type=float,
        default=0.0,
        help="Steady wall seconds after three full optimizer steps",
    )
    p.add_argument("--probe-tail-bf16", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--memory-fraction", type=float)
    p.add_argument("--min-reserved-bytes", type=int, default=0)
    args = p.parse_args()
    if args.probe_tail_bf16 and (not args.probe or args.resume):
        p.error("BF16 tail evidence only runs within a disposable probe")
    if args.probe and (args.probe < 120 or args.resume):
        p.error("Use an isolated, at least 120s probe")
    if args.memory_fraction is not None and not 0 < args.memory_fraction <= 1:
        p.error("Invalid memory fraction")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        train(args)
    except torch.cuda.OutOfMemoryError:
        if args.probe:
            atomic_json(
                args.out / "probe.json",
                dict(
                    status="oom", identity=run_identity(args), physical_batch=args.batch
                ),
            )
        raise


if __name__ == "__main__":
    main()
