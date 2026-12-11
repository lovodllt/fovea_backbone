"""Run the bounded CMAP V3.0 B8x2 paired COCO20k learning probe."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone, timedelta
from hashlib import sha256
import json
from pathlib import Path
import signal
import sys
from time import monotonic

import torch

from project_config import (
    CMAP_COCO_HW, CMAP_V3_DATA, CMAP_V3_EFFECTIVE_BATCH, CMAP_V3_MANIFEST_SHA256,
    CMAP_V3_MIN_HEADROOM, CMAP_V3_PROBE_SHA256, COCO, SEED,
)
from stage1b.data import file_sha256
from .coco20k import CocoRows, write_json
from .probe_joint import model_hash
from .probe_v3_resources import configure_resource_runtime, ledger_valid
from .static_data import make_static_batch
from .train_coco20k_pilot import batches, dev_ground_truth, lr_at, raw_finite, restore_rng, rng_state, seed_all
from .v3_learning_diagnostics import learning_diagnostics
from .v3_learning_eval import evaluate_dev, MAX_DETECTIONS, NMS_IOU, SCORE_THRESHOLD, TOPK_PER_LEVEL
from .v3_model import V3Model
from .v3_supervision import SUPERVISION_COLUMNS


MICRO, ACCUMULATION, STEPS = 8, 2, 1000
ARMS, ENDPOINTS, LOG_EVERY = ("OFF", "ON"), (500, 1000), 25
WALL_BUDGET, SAVE_RESERVE = 90 * 60, 45
STRIDES = (4, 8, 16, 32)
SPEC_SHA = "68d219d622f9556c0ee8ab226ee6563e3606dc0b7c783fff510510781fc33eed"
V2_CONFIGURATION_SHA = "8d40c6ce4eab550c8ace55eb0679f7781f9c9d5433bcd72de1f34ed344659dce"
V2_DIAGNOSTIC_SHA = "685950cb5fee9ac06c12ab7642a69606ca9bdf7a225323c73578b16e4a4e52b3"
MODEL_PROBE_COMMIT = "1caaa9b127879d887b37d1a12e9a355772b93161"
TZ = timezone(timedelta(hours=8))


def now():
    return datetime.now(TZ).isoformat(timespec="seconds")


def read_json(path):
    return json.loads(path.read_bytes())


def append_csv(path, row):
    exists = path.is_file()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def read_inputs(args):
    inputs = args.output / "inputs"
    spec, recipe_path = inputs / "spec_v1_1.md", inputs / "v2_pilot_config.json"
    dev_annotation = inputs / "instances_dev2k.json"
    dev_cohort = inputs / "dev_diagnostic_manifest.json"
    source_paths = (
        Path(__file__).resolve().parent / "train_coco20k_pilot.py",
        args.manifest, args.probe_manifest, spec, recipe_path, dev_cohort,
    )
    expected = (
        "f03a2953f98dea2cfdad21180f2f43d324db5334fdf978fe135a67c2217e50f9",
        CMAP_V3_MANIFEST_SHA256, CMAP_V3_PROBE_SHA256, SPEC_SHA, V2_CONFIGURATION_SHA, V2_DIAGNOSTIC_SHA,
    )
    for path, digest in zip(source_paths, expected, strict=True):
        if file_sha256(path) != digest:
            raise ValueError(f"Frozen input hash differs at {path.name}")
    recipe = read_json(recipe_path)
    fields = ("EMA_interpolation", "base_lr", "initial_lr", "linear_warmup", "weight_decay", "betas",
              "eps", "clip_norm", "seed", "exposure_order_sha256", "subset_ground_truth_sha256")
    if any(recipe["OFF"][key] != recipe["ON"][key] for key in fields):
        raise ValueError("Archived V2 arm schedules differ")
    recipe = recipe["OFF"]
    if file_sha256(dev_annotation) != recipe["subset_ground_truth_sha256"]:
        raise ValueError("Official development annotations differ")
    splits = read_json(args.manifest)["splits"]
    ids = {}
    for split, size in (("train20k", 20000), ("dev2k", 2000), ("val2017", 5000)):
        file = args.manifest.parent / splits[split]["ids_file"]
        rows = [int(text) for text in file.read_text().splitlines()]
        ids[split] = set(rows)
        if file_sha256(file) != splits[split]["ids_sha256"] or len(rows) != size or len(ids[split]) != size:
            raise ValueError(f"Unexpected frozen IDs for {split}")
    if sum(map(len, ids.values())) != len(set.union(*ids.values())):
        raise ValueError("Frozen splits overlap")
    train, dev = (CocoRows(args.data, args.manifest, name) for name in ("train20k", "dev2k"))
    if train.store.mode() != "native_folder" or dev.store.mode() != "native_folder":
        raise ValueError("The formal probe requires unpacked COCO images")
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED)).tolist()
    order = order[:STEPS * CMAP_V3_EFFECTIVE_BATCH]
    exposure = "".join(f"{train.rows[i]['image_id']}\n" for i in order)
    if sha256(exposure.encode()).hexdigest() != recipe["exposure_order_sha256"]:
        raise ValueError("Formal V3 exposures differ from the frozen V2 common stream")
    lookup = {row["image_id"]: index for index, row in enumerate(train.rows)}
    probes = read_json(args.probe_manifest)["splits"]
    fixed_train = probes["train20k"][:4]
    for row in fixed_train:
        rgb = train.store.folder / train.rows[lookup[row["image_id"]]]["file_name"]
        if file_sha256(rgb) != row["image_sha256"]:
            raise ValueError(f"Fixed diagnostic image differs at {row['image_id']}")
    train_diag = [row["image_id"] for row in fixed_train]
    fixed_dev = read_json(dev_cohort)["groups"]["dev2k"]["rows"][:32]
    dev_diag = [row["image_id"] for row in fixed_dev]
    if len(set(dev_diag)) != 32 or len(dev_diag) != 32 or not set(dev_diag) <= ids["dev2k"]:
        raise ValueError("The frozen dev candidate-funnel cohort differs")
    dev_files = {row["image_id"]: row["file_name"] for row in dev.rows}
    for row in fixed_dev:
        if file_sha256(dev.store.folder / dev_files[row["image_id"]]) != row["raw_jpeg_sha256"]:
            raise ValueError(f"Frozen development diagnostic image differs at {row['image_id']}")
    dev_ground_truth(dev_annotation, sorted(ids["dev2k"]))
    return recipe, train, dev, order, exposure, train_diag, dev_diag, lookup


def write_checkpoint(folder, model, optimizer, ema, arm, step, init_hash):
    path = folder / f"step_{step:04d}.pt"
    if path.exists():
        raise FileExistsError(path)
    pending = path.with_suffix(".tmp")
    torch.save(dict(arm=arm, step=step, exposure_cursor=step * CMAP_V3_EFFECTIVE_BATCH,
                    initialization_sha256=init_hash, model=model.state_dict(), optimizer=optimizer.state_dict(),
                    ema=ema, scheduler={"completed_updates": step, "last_lr": lr_at(step)},
                    rng=rng_state()), pending)
    pending.replace(path)
    return dict(path=str(path.relative_to(folder.parent.parent)), step=step, sha256=file_sha256(path),
                initialization_sha256=init_hash, exposure_cursor=step * CMAP_V3_EFFECTIVE_BATCH,
                optimizer=True, scheduler=True, EMA=True, RNG=True)


def train_update(model, optimizer, ema, loader, step, device, use_mass, recipe):
    begun = monotonic()
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group["lr"] = lr_at(step)
    input_seconds = 0.
    losses = defaultdict(float)
    counters = defaultdict(float)
    for _ in range(ACCUMULATION):
        before_input = monotonic()
        rows = next(loader)
        if len(rows) != MICRO:
            raise ValueError("Incomplete formal training microbatch")
        images, rect, truth, _ = make_static_batch(rows, CMAP_COCO_HW, device, epoch=1, augment=True, seed=SEED)
        input_seconds += monotonic() - before_input
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw, details = model(images, rect, use_mass=use_mass, return_details="loss")
            loss, records, stats = model.loss(raw, truth, rect, details, auxiliary=True, statistics=True)
        if not bool(loss.detach().isfinite() & raw_finite(raw) & ledger_valid(details)):
            raise FloatingPointError(f"Nonfinite or invalid V3 state at formal update {step}")
        measurements = stats["supervision"].tolist()
        losses["total"] += float(loss.detach()) / ACCUMULATION
        for record in records:
            for key, value in record["losses"].items():
                losses[key] += value / CMAP_V3_EFFECTIVE_BATCH
        for stride, row in zip(STRIDES, measurements, strict=True):
            for key, value in zip(SUPERVISION_COLUMNS, row, strict=True):
                counters[f"s{stride}_{key}"] += value
            fg_num, fg_den, _, owner_num, owner_den, _, _ = row
            losses["aux_foreground"] += fg_num / fg_den / (ACCUMULATION * len(STRIDES))
            losses["aux_identity"] += owner_num / owner_den / (ACCUMULATION * len(STRIDES))
        (loss / ACCUMULATION).backward()
        del raw, details, loss, stats
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), recipe["clip_norm"], error_if_nonfinite=True)
    optimizer.step()
    with torch.no_grad():
        if not bool(torch.stack([p.isfinite().all() for p in model.parameters()]).all()):
            raise FloatingPointError(f"AdamW produced a nonfinite parameter at update {step}")
        torch._foreach_lerp_(ema, list(model.parameters()), recipe["EMA_interpolation"])
    torch.cuda.synchronize(device)
    losses["gradient_norm_before_clip"] = float(norm)
    return monotonic() - begun, input_seconds, losses, counters


def run(args):
    opened = monotonic()
    deadline = opened + WALL_BUDGET - SAVE_RESERVE
    root = args.output
    if (root / "progress.json").exists():
        raise FileExistsError("Formal output already belongs to a run")
    status = dict(status="PREPARING", started_at=now(), arms={a: dict(optimizer_steps=0, EMA_updates=0, images_seen=0)
                                                           for a in ARMS})
    stop = False

    def terminate(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, terminate)

    def publish():
        status.update(updated_at=now(), wall_seconds=monotonic() - opened)
        write_json(root / "progress.json", status)
        print(json.dumps(status, allow_nan=False), flush=True)

    publish()
    try:
        torch.set_num_threads(2)
        runtime = configure_resource_runtime()
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(.82, device)
        recipe, train, dev, order, exposure, train_diag, dev_diag, lookup = read_inputs(args)
        resources = [read_json(args.resource_dir / f"{a.lower()}_b8/resource_probe.json") for a in ARMS]
        current_runtime = {k: v for k, v in runtime.items() if k != "cuda_visible_devices"}
        for arm, resource in zip(ARMS, resources, strict=True):
            historical_runtime = {k: v for k, v in resource["runtime"].items() if k != "cuda_visible_devices"}
            if (resource["arm"] != arm or resource["status"] != "complete" or resource["microbatch"] != MICRO
                    or resource["effective_batch"] != CMAP_V3_EFFECTIVE_BATCH or not resource["enough_headroom"]
                    or historical_runtime != current_runtime):
                raise ValueError("Current B8x2 runtime differs from the admitted resource probe")
        gpu = torch.cuda.get_device_properties(device)
        if gpu.name != resources[0]["gpu"]["name"] or str(torch.__version__) != resources[0]["gpu"]["torch"]:
            raise ValueError("GPU type or PyTorch differs from the admitted resource probe")
        free, capacity = torch.cuda.mem_get_info(device)
        if free - max(r["peak_reserved_bytes"] for r in resources) < capacity * CMAP_V3_MIN_HEADROOM:
            raise RuntimeError("GPU availability would violate the common 15% memory headroom")
        seed_all()
        initial = V3Model()
        init_hash = model_hash(initial)
        if any(r["initialization_sha256"] != init_hash for r in resources):
            raise ValueError("Clean initialization differs from the paired V3 resource reference")
        if any(isinstance(layer, torch.nn.modules.batchnorm._BatchNorm) for layer in initial.modules()):
            raise ValueError("Unexpected microbatch-dependent normalization")
        initial_rng = rng_state()
        config = dict(
            source_revision=args.revision, model_probe_revision=MODEL_PROBE_COMMIT, command=sys.argv,
            input={
                "resolution": CMAP_COCO_HW, "data": str(args.data), "manifest": str(args.manifest),
                "dataset_manifest_sha256": CMAP_V3_MANIFEST_SHA256, "probe_manifest_sha256": CMAP_V3_PROBE_SHA256,
                "exposure_order_sha256": recipe["exposure_order_sha256"],
                "dev_annotations_sha256": recipe["subset_ground_truth_sha256"],
                "dev_funnel_source_sha256": V2_DIAGNOSTIC_SHA,
                "seed": SEED, "train_step_diagnostics_ids": train_diag, "dev_funnel_ids": dev_diag,
            },
            gpu=dict(name=gpu.name, uuid=str(gpu.uuid), torch=str(torch.__version__), cuda=torch.version.cuda,
                     free_before_bytes=free, total_bytes=capacity, allocator_fraction=.82, exclusive=True),
            runtime=runtime, checkpoint_blocks=False, microbatch=MICRO, accumulation=ACCUMULATION,
            effective_batch=CMAP_V3_EFFECTIVE_BATCH, train_workers=1, dev_workers=1, bf16=True,
            arms=list(ARMS), target_optimizer_steps_per_arm=STEPS, initialization_sha256=init_hash,
            normalization="GroupNorm; no BatchNorm", detection_weights=initial.head.loss_weights,
            loss_normalization={
                "detection": "Each image divides by max(positive points,1), then mean over eight images",
                "center": "The final center sum divides by twice max(positive points,1), then image mean",
                "auxiliary": "Per stride and microbatch, divide by max(supervised points or pairs,1). "
                             "Mean over four strides independently for foreground and identity, then .25*(FG+ID)",
                "accumulation": "Each complete microbatch loss divided by 2 before backward",
                "labeled_pairs": "Both endpoints have positive auxiliary labels and share a core tile",
                "loss_pairs": "Labeled pairs with unknown < 1 at both endpoints",
            },
            optimizer=dict(name="AdamW", implementation="PyTorch defaults from V3 B8x2",
                           **{key: recipe[key] for key in ("weight_decay", "betas", "eps", "clip_norm",
                                                          "EMA_interpolation", "initial_lr", "base_lr", "linear_warmup")}),
            schedule=dict(source_sha256=V2_CONFIGURATION_SHA, schedule_implementation_sha256=
                          recipe["pilot_source_sha256"], unit="completed optimizer updates",
                          description="linear update 1 to 100 inclusive, then frozen base LR"),
            scoring=dict(weights="current_raw_model", dev_batch_size=4, iou=NMS_IOU, score_gt=SCORE_THRESHOLD,
                         topk_per_level=TOPK_PER_LEVEL, maxDets=[1, 10, MAX_DETECTIONS], steps=list(ENDPOINTS)),
            wall_budget_seconds=WALL_BUDGET, save_reserve_seconds=SAVE_RESERVE, long_training_authorized=False,
        )
        write_json(root / "run_config.json", config)
        (root / "exposure_order.ids").write_text(exposure)
        write_json(root / "evaluation_sample_ids.json", dict(train=train_diag, dev=dev_diag))
        checkpoints = {arm: [] for arm in ARMS}
        diagnostic_rows = [train[lookup[image_id]] for image_id in train_diag]
        status["status"] = "RUNNING"

        for end in ENDPOINTS:
            for arm in ARMS:
                start, use_mass = end - ENDPOINTS[0], arm == "ON"
                folder = root / arm
                saved, diag = folder / "checkpoints", folder / "diagnostics"
                saved.mkdir(parents=True, exist_ok=True)
                diag.mkdir(exist_ok=True)
                if stop or monotonic() >= deadline:
                    raise TimeoutError("Stopped before the next training segment")
                arm_status = status["arms"][arm]
                status.update(active_arm=arm, phase="initializing_segment", segment_end=end)
                model = V3Model()
                model.load_state_dict(initial.state_dict())
                model.to(device).train()
                optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["initial_lr"],
                                              betas=tuple(recipe["betas"]), eps=recipe["eps"],
                                              weight_decay=recipe["weight_decay"])
                if start:
                    entry = checkpoints[arm][-1]
                    path = root / entry["path"]
                    if file_sha256(path) != entry["sha256"]:
                        raise ValueError(f"{arm} checkpoint changed before resumption")
                    parent = torch.load(path, map_location="cpu", weights_only=True)
                    if (parent["arm"] != arm or parent["step"] != start
                            or parent["initialization_sha256"] != init_hash
                            or parent["scheduler"]["completed_updates"] != start
                            or parent["scheduler"]["last_lr"] != lr_at(start)
                            or parent["exposure_cursor"] != start * CMAP_V3_EFFECTIVE_BATCH):
                        raise ValueError(f"{arm} checkpoint resume binding differs")
                    model.load_state_dict(parent["model"])
                    optimizer.load_state_dict(parent["optimizer"])
                    ema = [value.to(device) for value in parent["ema"]]
                    restore_rng(parent["rng"])
                    del parent
                else:
                    restore_rng(initial_rng)
                    ema = [p.detach().clone() for p in model.parameters()]
                    status["phase"] = "diagnostics_step_0"
                    publish()
                    write_json(diag / "step_0000.json", learning_diagnostics(
                        model, diagnostic_rows, canvas=CMAP_COCO_HW, device=device, use_mass=use_mass, step=0
                    ))
                loader = batches(train, order[start * CMAP_V3_EFFECTIVE_BATCH:end * CMAP_V3_EFFECTIVE_BATCH], MICRO, 1)
                torch.cuda.reset_peak_memory_stats(device)
                status["phase"] = "training"
                publish()
                window_losses, window_counts = defaultdict(float), defaultdict(float)
                window_seconds = 0.
                window = 0
                for step in range(start + 1, end + 1):
                    if stop or monotonic() >= deadline:
                        last = arm_status["optimizer_steps"]
                        if last > start and (not checkpoints[arm] or checkpoints[arm][-1]["step"] != last):
                            checkpoints[arm].append(write_checkpoint(saved, model, optimizer, ema, arm, last, init_hash))
                            write_json(folder / "checkpoints.json", checkpoints[arm])
                        raise TimeoutError("Graceful stop at complete update boundary")
                    seconds, input_seconds, losses, counts = train_update(
                        model, optimizer, ema, loader, step, device, use_mass, recipe
                    )
                    arm_status.update(optimizer_steps=step, EMA_updates=step, images_seen=step * CMAP_V3_EFFECTIVE_BATCH)
                    append_csv(folder / "step_times.csv", dict(
                        arm=arm, optimizer_step=step, images_seen=arm_status["images_seen"],
                        update_wall_seconds=seconds, input_wall_seconds=input_seconds,
                        lr_warmup=int(step <= recipe["linear_warmup"]), segment_cold_start=int(step == start + 1),
                    ))
                    window += 1
                    window_seconds += seconds
                    for key, value in losses.items():
                        window_losses[key] += value
                    for key, value in counts.items():
                        window_counts[key] += value
                    if step == start + 1 or step % LOG_EVERY == 0:
                        peak = torch.cuda.max_memory_reserved(device)
                        free_now, _ = torch.cuda.mem_get_info(device)
                        arm_status.update(last_update_seconds=seconds, last_loss=losses["total"],
                                          peak_reserved_bytes=peak, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                          free_device_bytes=free_now)
                        write_json(folder / "progress.json", arm_status)
                        publish()
                        if free_now < capacity * CMAP_V3_MIN_HEADROOM:
                            raise RuntimeError("GPU free memory dropped below the common 15% floor")
                    if step % LOG_EVERY == 0:
                        append_csv(folder / "training_curves.csv", dict(
                            arm=arm, optimizer_step=step, microbatch_count=step * ACCUMULATION,
                            images_seen=arm_status["images_seen"], aggregation_updates=window,
                            lr=lr_at(step), gradient_clip=recipe["clip_norm"], EMA_updates=step,
                            training_wall_seconds=window_seconds, peak_reserved_bytes=peak,
                            **{name: value / window for name, value in window_losses.items()}, **window_counts,
                        ))
                        window_losses.clear()
                        window_counts.clear()
                        window = 0
                        window_seconds = 0.
                    if step % 250 == 0:
                        checkpoints[arm].append(write_checkpoint(saved, model, optimizer, ema, arm, step, init_hash))
                        write_json(folder / "checkpoints.json", checkpoints[arm])
                del loader
                if stop or monotonic() >= deadline:
                    raise TimeoutError("Checkpoint saved; evaluation deferred at the run deadline")
                status["phase"] = "diagnostics"
                publish()
                write_json(diag / f"step_{end:04d}.json", learning_diagnostics(
                    model, diagnostic_rows, canvas=CMAP_COCO_HW, device=device, use_mass=use_mass, step=end
                ))
                status["phase"] = "evaluation"
                publish()
                report = evaluate_dev(
                    model, dev, dev_annotation=root / "inputs/instances_dev2k.json",
                    step=end, use_mass=use_mass, device=device, workers=1, batch_size=4, output=folder,
                    diagnostic_ids=dev_diag if end == STEPS else (), deadline=deadline,
                )
                arm_status.setdefault("evaluations", {})[str(end)] = report["AP_points"]
                write_json(folder / "progress.json", arm_status)
                publish()
                del model, optimizer, ema
                torch.cuda.empty_cache()
        status.update(status="COMPLETED", phase="finished", active_arm=None)
        publish()
    except Exception as error:
        steps = sum(arm["optimizer_steps"] for arm in status["arms"].values())
        status.update(status="STOPPED" if steps else "NOT_STARTED", error=f"{type(error).__name__}: {error}")
        publish()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--resource-dir", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=COCO)
    parser.add_argument("--manifest", type=Path, default=CMAP_V3_DATA / "dataset_manifest.json")
    parser.add_argument("--probe-manifest", type=Path, default=CMAP_V3_DATA / "probe_images.json")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
