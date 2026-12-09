"""Four-card native-B4 V5 BF16 probe and fixed E12 training."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
from threading import Event, Thread
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.elastic.multiprocessing.errors import record
from torch.nn.parallel import DistributedDataParallel as DDP

from stage1b.data import file_sha256
from stage1b.fast.data import collate
from stage1b.fast.runner import (
    append_json,
    atomic_json,
    epoch_order,
    order_hash,
    save_atomic,
    seed_everything,
    selected_gpu_uuid,
    state_sha,
    truncate_epochs,
)
from stage1b.schedule import gpu_snapshot
from v3.backbone import WEIGHT_SHA, salience_loss
from v3.data import NativeData, augmentation_parameters, make_batch
from v3.runner import configure_optimizer, lr_factor, validate
from v5.model import Detector, STAT_KEYS, VARIANTS

ROOT = Path(__file__).resolve().parents[1]
from project_config import (
    GPU_COUNT as WORLD, DET_MICROBATCH as PER_RANK, DET_EFFECTIVE_BATCH as EFFECTIVE,
    DET_TRAIN_IMAGES as TRAIN, DET_VAL_IMAGES as VAL, DET_STEPS_PER_EPOCH as STEPS,
    DET_TAIL_IMAGES, DET_HW as HW, SEED,
)

EPOCHS = 12
MILESTONES = (3, 6, 9, 12)


def split_groups(order, rank):
    """Contiguous physical rank slices preserving the exact V4b effective order."""
    if not 0 <= rank < WORLD:
        raise ValueError("Bad rank")
    for begin in range(0, len(order), EFFECTIVE):
        group = order[begin : begin + EFFECTIVE]
        q, remainder = divmod(len(group), WORLD)
        size = q + (rank < remainder)
        offset = q * rank + min(rank, remainder)
        if not size:
            raise ValueError("Each DDP rank must have at least one distinct sample")
        yield group[offset : offset + size]


def rank_mean_scale(local_count, global_count):
    if not 1 <= local_count <= PER_RANK or global_count not in (EFFECTIVE, DET_TAIL_IMAGES):
        raise ValueError("Unexpected DDP group shape")
    return WORLD * local_count / global_count


def batches(dataset, groups, workers):
    options = (
        {
            "prefetch_factor": 1,
            "multiprocessing_context": "spawn",
            "persistent_workers": True,
        }
        if workers
        else {}
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_sampler=groups,
        collate_fn=collate,
        num_workers=workers,
        pin_memory=True,
        generator=torch.Generator().manual_seed(0),
        **options,
    )


def augmentation_hash(rows, order, epoch, *, augmentation=None):
    augmentation = augmentation or {}
    seq = hashlib.sha256()
    for index, flip in order:
        row = rows[index]
        target = {
            "id": row["id"],
            "row_index": index,
            "requested_flip": flip,
            "original_hw": (row["height"], row["width"]),
        }
        parameters = augmentation_parameters(target, epoch, **augmentation)
        payload = (row["id"], asdict(parameters))
        seq.update(
            (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()
        )
    return seq.hexdigest()


def sources(args):
    names = (
        "v5/ddp_train.py",
        "v5/model.py",
        "v4b/backbone.py",
        "v4/detector.py",
        "v4/decode.py",
        "v3/backbone.py",
        "v3/data.py",
        "v3/runner.py",
        "stage1b/fast/data.py",
        "stage1b/fast/runner.py",
    )
    result = {name: file_sha256(ROOT / name) for name in names}
    result[str(args.plan.resolve().relative_to(ROOT))] = file_sha256(args.plan)
    return result


def identity(args):
    if file_sha256(args.weights) != WEIGHT_SHA:
        raise ValueError("Official ConvNeXt pretrained SHA mismatch")
    return dict(
        arm=args.arm,
        epochs=EPOCHS,
        seed=SEED,
        width=128,
        k=512,
        visible_hw=list(HW),
        per_rank_batch=PER_RANK,
        physical_batch=PER_RANK,
        effective_batch=EFFECTIVE,
        world_size=WORLD,
        accumulation_steps=1,
        official_sha256=WEIGHT_SHA,
        plan_sha256=file_sha256(args.plan),
        sources_sha256=sources(args),
        manifests={
            s: file_sha256(args.data / f"{s}_manifest.json") for s in ("train", "val")
        },
        contract_sha256=file_sha256(args.contract) if args.contract else None,
    )


def check_contract(args, ident):
    if not args.contract or args.contract_sha256 != ident["contract_sha256"]:
        raise ValueError("An explicit authenticated V5 training contract is required")
    lock = json.loads(args.contract.read_bytes())
    if (
        lock.get("go") is not True
        or lock.get("epochs") != EPOCHS
        or any(
            lock.get(k) != ident[k]
            for k in (
                "plan_sha256",
                "sources_sha256",
                "manifests",
                "effective_batch",
                "seed",
                "width",
                "k",
                "official_sha256",
            )
        )
        or set(lock["arms"]) != set(VARIANTS)
    ):
        raise ValueError("V5 contract identity mismatch")
    row = lock["arms"][args.arm]
    if (
        row.get("world_size"),
        row.get("per_rank_batch", row.get("physical_batch")),
        row.get("effective_batch"),
    ) != (WORLD, PER_RANK, EFFECTIVE):
        raise ValueError("V5 fixes four native B4 ranks, effective B16")
    proof = row.get("probe_sha256")
    if (
        not isinstance(proof, str)
        or len(proof) != 64
        or any(c not in "0123456789abcdef" for c in proof)
    ):
        raise ValueError("Expected the measured BF16 probe SHA for this arm")
    return lock


def rng_state(device):
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device),
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }


def restore_rng(state, device):
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"], device)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])


def backend_flags():
    return {
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
    }


def training_backend(device, cap):
    flags = backend_flags()
    memory = torch.cuda.memory
    snapshot = memory._snapshot()
    configured = snapshot["allocator_settings"]["expandable_segments"]
    allocator = memory.get_allocator_backend()
    actual_cap = memory.get_per_process_memory_fraction(device)
    if (
        not all(
            flags[key]
            for key in ("cudnn_benchmark", "cudnn_allow_tf32", "matmul_allow_tf32")
        )
        or flags["deterministic_algorithms"]
        or allocator != "native"
        or configured is not True
        or not math.isclose(actual_cap, cap, rel_tol=0, abs_tol=1e-9)
    ):
        raise RuntimeError(
            f"V5 backend mismatch: flags={flags}, allocator={allocator}, "
            f"expandable_segments={configured}, actual_cap={actual_cap}, requested_cap={cap}"
        )
    return {
        **flags,
        "allocator": allocator,
        "expandable_segments": configured,
        "allocator_memory_fraction": actual_cap,
        "expandable_segment_count": sum(
            bool(s.get("is_expandable")) for s in snapshot["segments"]
        ),
    }


def one_step(
    ddp, optimizer, rows, requested, dataset, device, epoch, update, global_count
):
    if len(rows) != len(requested):
        raise ValueError("Actual rank loader group differs from the locked shard")
    for (_, target), (index, flip) in zip(rows, requested, strict=True):
        expected = dataset.rows[index]
        if (
            target["id"],
            target["row_index"],
            target["requested_flip"],
            target["original_hw"],
        ) != (
            expected["id"],
            index,
            flip,
            (expected["height"], expected["width"]),
        ):
            raise ValueError(
                "Actual RGB order, source dimensions, or augmentation changed"
            )
    x, rects, targets, _ = make_batch(rows, HW, device, epoch=epoch, augment=True)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        raw, info = ddp(x, rects)
    if raw[0]["cls"].dtype != torch.bfloat16:
        raise RuntimeError(
            "Production path must emit native BF16 classification logits"
        )
    det, stats = ddp.module.head.loss_batch_device(raw, targets, rects)
    aux = salience_loss(info, targets, x.shape[-2:])
    ((det + aux) * rank_mean_scale(len(rows), global_count)).backward()
    norm = torch.nn.utils.clip_grad_norm_(
        ddp.parameters(), 1.0, error_if_nonfinite=True
    )
    grads = [
        (
            p.grad.detach().abs().amax()
            if p.grad is not None
            else torch.zeros((), device=device)
        )
        for p in ddp.module.head.regressor_parameters()
    ]
    nonzero = torch.stack(grads) > 0
    for group in optimizer.param_groups:
        group["lr"] = group["peak_lr"] * lr_factor(update, EPOCHS)
    optimizer.step()
    scalars = torch.stack(
        (
            det.detach() * len(rows),
            aux.detach() * len(rows),
            norm.detach(),
            nonzero[:2].any().float(),
            nonzero[2:].any().float(),
        )
    )
    return torch.cat((scalars, stats.detach().sum(0))), list(x.shape)


def gather(value):
    output = [None] * WORLD
    dist.all_gather_object(output, value)
    return output


def agreed_state(model):
    hashes = gather(state_sha(model.state_dict()))
    if len(set(hashes)) != 1:
        raise RuntimeError("Rank parameter/buffer state differs")
    return hashes[0]


def monitor_cards(stop, readings, uuids):
    while not stop.is_set():
        try:
            snapshot = gpu_snapshot()
            mark = time.monotonic()
            readings.append((mark, {u: snapshot[u] for u in uuids if u in snapshot}))
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            pass
        stop.wait(1)


def probe_accounting(reports, updates, elapsed, required):
    """Check a B4-only steady panel and distinct real tail evidence."""
    if len(reports) != WORLD or not updates or elapsed < required:
        return False
    ordered = sorted(reports, key=lambda row: row["rank"])
    return (
        [r["rank"] for r in ordered] == list(range(WORLD))
        and len({r["gpu_uuid"] for r in ordered}) == WORLD
        and [r["tail_shape"][0] for r in ordered] == [2, 2, 2, 1]
        and [len(r["tail_images"]) for r in ordered] == [2, 2, 2, 1]
        and len({i["id"] for r in ordered for i in r["tail_images"]}) == 7
        and sum(r["tail_local_positive_points"] for r in ordered) > 0
        and all(
            r["steady_updates"] == updates
            and r["local_images"] == PER_RANK * updates
            and r["tail_clip_gradient_norm"] > 0
            and r["tail_classifier_changed_elements"] > 0
            and r["utilization_samples"]
            for r in ordered
        )
        and len({r["initial_state_sha256"] for r in ordered}) == 1
        and len({r["post_tail_state_sha256"] for r in ordered}) == 1
        and len({r["steady_start_state_sha256"] for r in ordered}) == 1
        and len({r["updated_state_sha256"] for r in ordered}) == 1
        and ordered[0]["initial_state_sha256"] != ordered[0]["post_tail_state_sha256"]
        and ordered[0]["steady_start_state_sha256"]
        != ordered[0]["updated_state_sha256"]
    )


def probe(args, ident, model, opt, dataset, rank, dev, uuid):
    if args.probe_seconds < 30 or not math.isfinite(args.probe_seconds):
        raise ValueError("Probe requires at least 30 seconds of true BF16 updates")
    order = epoch_order(len(dataset), 1)
    groups = list(split_groups(order, rank))
    model.train()
    initial = agreed_state(model.module)
    # Verify the genuine final seven source files, each loaded by its own rank.
    dataset.verify_each_read = True
    try:
        tail_rows = list(collate([dataset[i] for i in groups[-1]]).pin_memory())
    finally:
        dataset.verify_each_read = False
    ids = [
        {
            "id": dataset.rows[i]["id"],
            "image_sha256": dataset.rows[i]["image_sha256"],
            "annotation_sha256": dataset.rows[i]["annotation_sha256"],
        }
        for i, _ in groups[-1]
    ]
    # Measure the first real tail update separately, including any cold B2/B1 kernel selection.
    classifier = model.module.head.classifier.weight
    tail_before = classifier.detach().clone()
    torch.cuda.reset_peak_memory_stats(dev)
    torch.cuda.synchronize(dev)
    dist.barrier()
    tail_began = time.monotonic()
    tail_evidence, tail_shape = one_step(
        model, opt, tail_rows, groups[-1], dataset, dev, 1, 1, 7
    )
    torch.cuda.synchronize(dev)
    tail_seconds = time.monotonic() - tail_began
    tail_peak_reserved = torch.cuda.max_memory_reserved(dev)
    tail_peak_allocated = torch.cuda.max_memory_allocated(dev)
    tail_changed = (tail_before != classifier.detach()).count_nonzero()
    del tail_rows, tail_before
    post_tail = agreed_state(model.module)

    steady_loader = iter(batches(dataset, groups[:-1], args.workers))
    torch.cuda.reset_peak_memory_stats(dev)
    warmup = 3
    for i in range(warmup):
        _, shape = one_step(
            model, opt, list(next(steady_loader)), groups[i], dataset, dev, 1, i + 2, 16
        )
        if shape[0] != PER_RANK:
            raise RuntimeError("Warmup must use real full B4 on every rank")
    torch.cuda.synchronize(dev)
    warmup_peak_reserved = torch.cuda.max_memory_reserved(dev)
    warmup_peak_allocated = torch.cuda.max_memory_allocated(dev)
    before = agreed_state(model.module)
    uuids = gather(uuid)
    readings = []
    stop = Event()
    monitor = Thread(target=monitor_cards, args=(stop, readings, uuids), daemon=True)
    if rank == 0:
        monitor.start()
    counted = updates = 0
    wait = 0.0
    finish = torch.zeros((), dtype=torch.int32, device=dev)
    torch.cuda.reset_peak_memory_stats(dev)
    torch.cuda.synchronize(dev)
    dist.barrier()
    began = end = time.monotonic()
    try:
        for i in range(warmup, len(groups) - 1):
            start = time.monotonic()
            group = list(next(steady_loader))
            wait += time.monotonic() - start
            if len(group) != PER_RANK:
                raise RuntimeError(
                    "Steady interval cannot contain the true tail or a partial rank"
                )
            one_step(model, opt, group, groups[i], dataset, dev, 1, i + 2, 16)
            updates += 1
            counted += len(group)
            torch.cuda.synchronize(dev)
            end = time.monotonic()
            if rank == 0 and end - began >= args.probe_seconds:
                finish.fill_(1)
            dist.broadcast(finish, 0)
            if bool(finish):
                break
    finally:
        stop.set()
        if rank == 0:
            monitor.join()
    steady_peak_reserved = torch.cuda.max_memory_reserved(dev)
    steady_peak_allocated = torch.cuda.max_memory_allocated(dev)
    final = agreed_state(model.module)
    report = {
        "rank": rank,
        "memory_fraction": args.memory_fractions[rank],
        "training_backend": training_backend(dev, args.memory_fractions[rank]),
        "gpu_uuid": uuid,
        "local_images": counted,
        "steady_updates": updates,
        "steady_seconds": end - began,
        "worker_wait_seconds": wait,
        "peak_allocated_bytes": max(
            tail_peak_allocated, warmup_peak_allocated, steady_peak_allocated
        ),
        "peak_reserved_bytes": max(
            tail_peak_reserved, warmup_peak_reserved, steady_peak_reserved
        ),
        "steady_peak_allocated_bytes": steady_peak_allocated,
        "steady_peak_reserved_bytes": steady_peak_reserved,
        "warmup_peak_allocated_bytes": warmup_peak_allocated,
        "warmup_peak_reserved_bytes": warmup_peak_reserved,
        "tail_peak_allocated_bytes": tail_peak_allocated,
        "tail_peak_reserved_bytes": tail_peak_reserved,
        "tail_shape": tail_shape,
        "tail_wall_seconds": tail_seconds,
        "tail_images": ids,
        "tail_local_positive_points": int(
            tail_evidence[5 + STAT_KEYS.index("positive_points")]
        ),
        "tail_clip_gradient_norm": float(tail_evidence[2]),
        "tail_classifier_changed_elements": int(tail_changed),
        "initial_state_sha256": initial,
        "post_tail_state_sha256": post_tail,
        "steady_start_state_sha256": before,
        "updated_state_sha256": final,
    }
    reports = gather(report)
    go = True
    if rank == 0:
        elapsed = max(r["steady_seconds"] for r in reports)
        images = sum(r["local_images"] for r in reports)
        utilization = defaultdict(list)
        for mark, panel in readings:
            if began <= mark <= end:
                for u, card in panel.items():
                    utilization[u].append(
                        (mark - began, card["util"], card["used"], card["index"])
                    )
        for r in reports:
            samples = utilization[r["gpu_uuid"]]
            r["utilization_samples"] = [
                {"elapsed": t, "util_percent": u, "used_mib": m, "physical_index": i}
                for t, u, m, i in samples
            ]
            r["mean_gpu_util_percent"] = (
                float(np.mean([v[1] for v in samples])) if samples else None
            )
            r["images_per_second"] = r["local_images"] / elapsed
        go = probe_accounting(reports, updates, end - began, args.probe_seconds)
        atomic_json(
            args.out / "probe.json",
            {
                "status": "ok" if go else "partial",
                "identity": ident,
                "precision": "bf16",
                "steady_seconds": elapsed,
                "steady_images": images,
                "steady_updates": updates,
                "images_per_second": images / elapsed,
                "peak_reserved_bytes": max(r["peak_reserved_bytes"] for r in reports),
                "tail_global_size": 7,
                "tail_optimizer_updates": 1,
                "tail_in_steady": False,
                "steady_global_batch": EFFECTIVE,
                "steady_local_batch": PER_RANK,
                "steady_timing_scope": "Full B16 only after true tail and full-B4 warmup; excludes state hashing and initialization",
                "rank_state_identical": True,
                "ranks": reports,
                "order_sha256": order_hash(dataset.rows, order),
                "augmentation_sha256": augmentation_hash(dataset.rows, order, 1),
                "warmup_updates": warmup,
                "model_updates_nonzero": final != before,
            },
        )
    payload = [go]
    dist.broadcast_object_list(payload, 0)
    if not payload[0]:
        raise RuntimeError("Incomplete four-card BF16 probe")


def rank_zero_validation(args, ident, model, dev, epoch, rank):
    error = None
    if rank == 0:
        try:
            frozen = args.out / f"weights_e{epoch:03}.pt"
            metric = args.out / f"metrics_e{epoch:03}.json"
            model_state = model.state_dict()
            actual = state_sha(model_state)
            if frozen.is_file():
                saved = torch.load(frozen, map_location="cpu", weights_only=True)
                if (
                    saved["epoch"] != epoch
                    or saved["identity"] != ident
                    or state_sha(saved["model"]) != actual
                ):
                    raise ValueError(
                        "Existing numbered checkpoint does not match phase state"
                    )
            else:
                save_atomic(
                    frozen, dict(model=model_state, epoch=epoch, identity=ident)
                )
            if metric.is_file():
                previous = json.loads(metric.read_bytes())
                if (
                    previous["identity"] != ident
                    or previous["state_sha256"] != actual
                    or previous["prediction_sha256"]
                    != file_sha256(args.out / f"pred_e{epoch:03}.json")
                ):
                    raise ValueError(
                        "Existing validation does not match committed state"
                    )
            else:
                data = NativeData(args.data, "val")
                if len(data) != VAL:
                    raise ValueError("Validation needs 548 fixed images")
                # The shared evaluator is keyed by event for coverage; ident keeps the V5 arm.
                previous = (
                    torch.backends.cudnn.benchmark,
                    torch.backends.cudnn.allow_tf32,
                    torch.backends.cuda.matmul.allow_tf32,
                )
                deterministic = torch.are_deterministic_algorithms_enabled()
                warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
                try:
                    torch.backends.cudnn.benchmark = False
                    torch.backends.cudnn.allow_tf32 = False
                    torch.backends.cuda.matmul.allow_tf32 = False
                    torch.use_deterministic_algorithms(True)
                    validate(
                        model,
                        data,
                        SimpleNamespace(arm="event", out=args.out, hw=HW, device=dev),
                        epoch,
                        ident,
                    )
                finally:
                    (
                        torch.backends.cudnn.benchmark,
                        torch.backends.cudnn.allow_tf32,
                        torch.backends.cuda.matmul.allow_tf32,
                    ) = previous
                    torch.use_deterministic_algorithms(
                        deterministic, warn_only=warn_only
                    )
                    training_backend(dev, args.memory_fractions[rank])
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    payload = [error]
    dist.broadcast_object_list(payload, 0)
    if payload[0]:
        raise RuntimeError(f"Rank-0 validation E{epoch}: {payload[0]}")


def train(args, ident, model, opt, dataset, rank, dev, uuid):
    last = args.out / "last.pt"
    hist = args.out / "epochs.jsonl"
    if not args.resume and (last.exists() or hist.exists()):
        raise FileExistsError("Use --resume for committed state")
    start = 0
    if args.resume:
        old = torch.load(last, weights_only=False, map_location="cpu")
        if (
            old["identity"] != ident
            or old["updates"] != old["epoch"] * STEPS
            or len(old["rng_by_rank"]) != WORLD
        ):
            raise ValueError("Resume contract or step identity drift")
        start = old["epoch"]
        model.module.load_state_dict(old["model"], strict=True)
        opt.load_state_dict(old["optimizer"])
        restore_rng(old["rng_by_rank"][rank], dev)
        del old
        if rank == 0:
            truncate_epochs(hist, start)
        if start in MILESTONES:
            rank_zero_validation(args, ident, model.module, dev, start, rank)
    groups = []
    training_loader = batches(dataset, groups, args.workers)
    for epoch in range(start + 1, EPOCHS + 1):
        model.train()
        began = time.monotonic()
        order = epoch_order(len(dataset), epoch)
        groups[:] = split_groups(order, rank)
        batches_ = iter(training_loader)
        stats = torch.zeros(5 + len(STAT_KEYS), device=dev)
        seen = local_seen = 0
        input_wait = 0.0
        for step, requested in enumerate(groups, 1):
            mark = time.monotonic()
            rows = list(next(batches_))
            input_wait += time.monotonic() - mark
            group_n = 7 if step == STEPS else 16
            update = (epoch - 1) * STEPS + step
            values, last_shape = one_step(
                model, opt, rows, requested, dataset, dev, epoch, update, group_n
            )
            stats += values
            local_seen += len(rows)
            seen += group_n
            if step % 32 == 0 and rank == 0:
                if not torch.isfinite(
                    torch.stack(
                        torch._foreach_norm(list(model.parameters()), float("inf"))
                    )
                ).all():
                    raise FloatingPointError("Nonfinite DDP production parameter")
                atomic_json(
                    args.out / "progress.json",
                    dict(epoch=epoch, step=step, updates=update, images=seen),
                )
        if (seen, step, local_seen, last_shape[0]) != (
            TRAIN,
            STEPS,
            sum(map(len, groups)),
            [2, 2, 2, 1][rank],
        ):
            raise ValueError("Incomplete epoch or incorrect real tail")
        dist.reduce(stats, 0)
        rank_identity = gather(
            {
                "rank": rank,
                "gpu_uuid": uuid,
                "local_images": local_seen,
                "tail": last_shape[0],
                "input_wait_seconds": input_wait,
                "training_backend": training_backend(dev, args.memory_fractions[rank]),
            }
        )
        saved_rng = gather(rng_state(dev))
        if rank == 0:
            values = stats.cpu().tolist()
            counters = dict(zip(STAT_KEYS, values[5:], strict=True))
            if counters["positive_points"] <= 0 or values[3] <= 0 or values[4] <= 0:
                raise RuntimeError(
                    "Missing positive points or active dense/local regression for an epoch"
                )
            append_json(
                hist,
                dict(
                    epoch=epoch,
                    updates=step,
                    total_updates=update,
                    images=seen,
                    tail=7,
                    det_loss=values[0] / seen,
                    aux_loss=values[1] / seen,
                    mean_grad_norm=values[2] / (WORLD * STEPS),
                    regressor_nonzero_grad_steps=int(values[3] / WORLD),
                    p3_regressor_nonzero_steps=int(values[4] / WORLD),
                    order_sha256=order_hash(dataset.rows, order),
                    augmentation_sha256=augmentation_hash(dataset.rows, order, epoch),
                    elapsed=time.monotonic() - began,
                    ranks=rank_identity,
                    **counters,
                ),
            )
            save_atomic(
                last,
                dict(
                    model=model.module.state_dict(),
                    optimizer=opt.state_dict(),
                    identity=ident,
                    epoch=epoch,
                    updates=update,
                    rng_by_rank=saved_rng,
                ),
            )
        if epoch in MILESTONES:
            rank_zero_validation(args, ident, model.module, dev, epoch, rank)
        else:
            dist.barrier()


@record
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("probe", "train"))
    p.add_argument("--arm", choices=VARIANTS, required=True)
    for key in ("data", "weights", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--plan", type=Path, default=ROOT / "v5/PLAN_V5.md")
    p.add_argument("--contract", type=Path)
    p.add_argument("--contract-sha256")
    p.add_argument("--probe-seconds", type=float, default=30)
    p.add_argument(
        "--workers",
        type=int,
        choices=(0, 1, 2, 3, 4),
        default=2,
        help="JPEG prefetch workers per rank",
    )
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.mode == "probe" and (args.resume or args.contract):
        p.error("Probe runs in its own disposable directory")
    if int(os.environ.get("WORLD_SIZE", 0)) != WORLD:
        p.error("Launch with torchrun --standalone --nproc_per_node=4")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    fractions = json.loads(os.environ.get("V5_MEMORY_FRACTIONS", "null"))
    if (
        not isinstance(fractions, list)
        or len(fractions) != WORLD
        or any(type(v) not in (float, int) or not 0 < v <= 1 for v in fractions)
    ):
        p.error("V5_MEMORY_FRACTIONS must contain the four admitted allocator caps")
    args.memory_fractions = fractions
    torch.set_num_threads(1)
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(fractions[local_rank], device)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 is required on each card")
    seed_everything()
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    training_backend(device, fractions[local_rank])
    dist.init_process_group(backend="nccl")
    try:
        ident = identity(args)
        if args.mode == "train":
            check_contract(args, ident)
        if rank == 0:
            args.out.mkdir(parents=True, exist_ok=True)
            if args.mode == "probe" and (args.out / "probe.json").exists():
                raise FileExistsError(args.out / "probe.json")
        dist.barrier()
        data = NativeData(args.data, "train")
        if len(data) != TRAIN:
            raise ValueError("V5 requires the full fixed training split")
        local = Detector(args.arm, 128, 512, args.weights, seed=SEED).to(device)
        model = DDP(
            local,
            device_ids=[local_rank],
            broadcast_buffers=False,
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
        )
        opt = configure_optimizer(local)
        uuid = selected_gpu_uuid(device)
        if args.mode == "probe":
            probe(args, ident, model, opt, data, rank, device, uuid)
        else:
            train(args, ident, model, opt, data, rank, device, uuid)
    except Exception as exc:
        if args.out.is_dir():
            atomic_json(
                args.out / f"rank_{rank}_error.json",
                {
                    "rank": rank,
                    "local_rank": local_rank,
                    "memory_fraction": fractions[local_rank],
                    "status": (
                        "oom"
                        if isinstance(exc, torch.cuda.OutOfMemoryError)
                        else "error"
                    ),
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
        raise
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
