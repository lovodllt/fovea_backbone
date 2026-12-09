"""Four-rank single-arm V6 detector fine-tuning from the frozen pretraining EMA."""

import argparse
import copy
import json
import math
import os
from pathlib import Path
import time
from threading import Event, Thread
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from stage1b.data import file_sha256
from stage1b.fast.data import collate
from stage1b.fast.runner import (
    append_json,
    atomic_json,
    selected_gpu_uuid,
    save_atomic,
    state_sha,
    truncate_epochs,
)
from v3.data import NativeData, make_batch
from v3.runner import validate
from v5.ddp_train import (
    agreed_state,
    backend_flags,
    monitor_cards,
    augmentation_hash,
    batches,
    epoch_order,
    gather,
    order_hash,
    rank_mean_scale,
    restore_rng,
    rng_state,
    seed_everything,
    split_groups,
    TRAIN,
    VAL,
    WORLD,
    STEPS,
)
from v5.model import DetectionHead as DeviceLoss, STAT_KEYS
from .modern_checkpoint import (
    architecture_args, backbone_keys, model_for_v61, v61_sources,
)

from project_config import (
    DET_BACKBONE_LR, DET_HEAD_LR, DET_HW as HW, DET_EFFECTIVE_BATCH as EFFECTIVE,
    DET_MICROBATCH, DET_TAIL_IMAGES, EMA_DECAY, EPOCHS, GRAD_CLIP_NORM, PROBE_SECONDS,
    SEED, WEIGHT_DECAY,
)


def load_pretrained(model, path, expected):
    if file_sha256(path) != expected:
        raise ValueError("Pretraining EMA checkpoint file SHA mismatch")
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    identity = checkpoint["identity"]
    if (
        set(checkpoint) != {"format", "epoch", "score", "identity", "full_ema_sha256", "state_sha256", "backbone"}
        or checkpoint["format"] != "v61_backbone_ema"
        or identity["architecture"] != "v61"
        or identity["v61_sources"] != v61_sources()
    ):
        raise ValueError("Expected matching clean V6.1 backbone EMA")
    source = checkpoint["backbone"]
    if state_sha(source) != checkpoint["state_sha256"]:
        raise ValueError("Clean backbone SHA mismatch")
    state = model.state_dict()
    required = {k for k in state if k.startswith(backbone_keys())}
    if not required or set(source) != required:
        raise ValueError(
            f"Native backbone keys differ: missing={sorted(required-set(source))}, "
            f"unexpected={sorted(set(source)-required)}"
        )
    for key in required:
        value = source[key]
        if value.shape != state[key].shape or value.dtype != state[key].dtype:
            raise ValueError(f"Wrong pretraining dtype/shape for {key}")
    model.load_state_dict({**state, **source}, strict=True)
    return {
        "file_sha256": expected,
        "backbone_state_sha256": state_sha(source),
        "matched_keys": sorted(required),
        "matched_elements": sum(v.numel() for v in source.values()),
        "pretrain_epoch": checkpoint["epoch"],
        "fresh_fpn_and_head": True,
    }


def lr_scale(step):
    if not 1 <= step <= EPOCHS * STEPS:
        raise ValueError("Update outside pinned training horizon")
    if step <= STEPS:
        return step / STEPS
    fraction = (step - STEPS) / ((EPOCHS - 1) * STEPS)
    return 0.5 * (1 + math.cos(math.pi * fraction))


def optimizer_for(model):
    head = list(model.head.parameters())
    ids = {id(p) for p in head}
    backbone_and_fpn = [p for p in model.parameters() if id(p) not in ids]
    return torch.optim.AdamW(
        [
            {"params": backbone_and_fpn, "peak_lr": DET_BACKBONE_LR},
            {"params": head, "peak_lr": DET_HEAD_LR},
        ],
        lr=0.0,
        weight_decay=WEIGHT_DECAY,
    )


def step(ddp, opt, batch, device, epoch, update, global_count, hw=HW):
    x, rect, targets, _ = make_batch(batch, hw, device, epoch=epoch, augment=True)
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        raw, _ = ddp(x, rect)
    if device.type == "cuda" and raw[0]["cls"].dtype != torch.bfloat16:
        raise RuntimeError("BF16 class output required")
    loss, stats = DeviceLoss.loss_batch_device(ddp.module.head, raw, targets, rect)
    (loss * rank_mean_scale(len(batch), global_count)).backward()
    grad = ddp.module.head.regressor.weight.grad
    if grad is None:
        raise RuntimeError("Disconnected box regression")
    norm = torch.nn.utils.clip_grad_norm_(
        ddp.parameters(), GRAD_CLIP_NORM, error_if_nonfinite=True
    )
    for group in opt.param_groups:
        group["lr"] = group["peak_lr"] * lr_scale(update)
    opt.step()
    return torch.cat(
        (
            torch.stack(
                (
                    loss.detach() * len(batch),
                    norm.detach(),
                    (grad.detach().abs().max() > 0).float(),
                )
            ),
            stats.detach().sum(0),
        )
    )


def validate_ema(ema, val, args, epoch, identity, device):
    weight = args.out / f"weights_e{epoch:03}.pt"
    metric = args.out / f"metrics_e{epoch:03}.json"
    digest = state_sha(ema.state_dict())
    if weight.exists():
        ck = torch.load(weight, map_location="cpu", weights_only=True)
        if (
            ck["epoch"] != epoch
            or ck["identity"] != identity
            or state_sha(ck["model"]) != digest
        ):
            raise ValueError("Existing EMA weight differs from committed epoch")
    else:
        save_atomic(
            weight, dict(model=ema.state_dict(), epoch=epoch, identity=identity)
        )
    if not metric.exists():
        flags = (
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.allow_tf32,
            torch.backends.cuda.matmul.allow_tf32,
        )
        try:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
            validate(
                ema,
                val,
                SimpleNamespace(arm="full_high", hw=HW, device=device, out=args.out),
                epoch,
                identity,
            )
        finally:
            (
                torch.backends.cudnn.benchmark,
                torch.backends.cudnn.allow_tf32,
                torch.backends.cuda.matmul.allow_tf32,
            ) = flags
    row = json.loads(metric.read_bytes())
    # v3.validate uses the same 405 steps, but its epoch budget is to be interpreted here.
    if (row["updates"], row["images"], row["state_sha256"], row["identity"]) != (
        epoch * STEPS,
        VAL,
        digest,
        identity,
    ):
        raise ValueError("Validation identity mismatch")
    if row["prediction_sha256"] != file_sha256(args.out / f"pred_e{epoch:03}.json"):
        raise ValueError("Validation prediction changed")
    validated = []
    for evaluated in range(3, epoch + 1, 3):
        current = json.loads((args.out / f"metrics_e{evaluated:03}.json").read_bytes())
        if current["epoch"] != evaluated or current["identity"] != identity:
            raise ValueError("Validation history identity mismatch")
        validated.append(current)
    best = max(validated, key=lambda entry: entry["AP"])
    source = args.out / f"weights_e{best['epoch']:03}.pt"
    checkpoint = args.out / "best_ema.pt"
    if not checkpoint.exists() or not source.samefile(checkpoint):
        frozen = torch.load(source, map_location="cpu", weights_only=True)
        if (
            frozen["identity"] != identity
            or frozen["epoch"] != best["epoch"]
            or state_sha(frozen["model"]) != best["state_sha256"]
        ):
            raise ValueError("Best EMA weight does not match validation")
        tmp = args.out / "best_ema.link.tmp"
        tmp.unlink(missing_ok=True)
        os.link(source, tmp)
        os.replace(tmp, checkpoint)
    record = {
        **{k: best[k] for k in ("AP", "AP50", "AP_small", "epoch", "updates", "state_sha256")},
        "checkpoint_sha256": file_sha256(checkpoint),
        "comparison": "strict maximum AP, first epoch wins ties",
    }
    atomic_json(args.out / "best_ema.json", record)
    if epoch == EPOCHS:
        atomic_json(args.out / "COMPLETE.json", {
            "epoch": epoch,
            "updates": epoch * STEPS,
            "best": record,
            "final_metrics_sha256": file_sha256(metric),
        })



def shared_validation(ema, val, args, epoch, identity, device, rank):
    payload = [None]
    if rank == 0:
        try:
            validate_ema(ema, val, args, epoch, identity, device)
        except Exception as exc:
            payload[0] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(payload, 0)
    if payload[0]:
        raise RuntimeError(payload[0])


def ema_tick(ema_params, model_params):
    if ema_params is not None:
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, model_params, 1 - EMA_DECAY)


def probe(
    args, rank, device, dataset, model, ddp, opt, ema_params, model_params, identity
):
    if args.resume or args.probe_seconds < PROBE_SECONDS or not math.isfinite(args.probe_seconds):
        raise ValueError(
            "Probe requires an isolated run with at least 120 steady seconds"
        )
    outfile = args.out / "probe.json"
    if outfile.exists():
        raise FileExistsError(outfile)
    uuid = selected_gpu_uuid(device)
    checkpoint_before = agreed_state(model)
    uuids = gather(uuid)
    torch.cuda.reset_peak_memory_stats(device)
    epoch1 = epoch_order(TRAIN, 1)
    groups = list(split_groups(epoch1, rank))
    source = groups[-1]
    dataset.verify_each_read = True
    try:
        tail = list(collate([dataset[i] for i in source]).pin_memory())
    finally:
        dataset.verify_each_read = False
    torch.cuda.synchronize(device)
    dist.barrier()
    start_tail = time.monotonic()
    tail_metrics = step(ddp, opt, tail, device, 1, 1, DET_TAIL_IMAGES)
    ema_tick(ema_params, model_params)
    torch.cuda.synchronize(device)
    tail_time = time.monotonic() - start_tail
    tail_count = len(tail)
    del tail
    checkpoint_after_tail = agreed_state(model)
    full_groups = groups[:-1]
    loader = batches(dataset, full_groups, args.workers)
    it = iter(loader)
    for i in range(3):
        group = list(next(it))
        step(ddp, opt, group, device, 1, i + 2, EFFECTIVE)
        ema_tick(ema_params, model_params)
    before = agreed_state(model)
    sampled = []
    stop = Event()
    watcher = (
        Thread(target=monitor_cards, args=(stop, sampled, uuids), daemon=True)
        if rank == 0
        else None
    )
    if watcher:
        watcher.start()
    torch.cuda.synchronize(device)
    dist.barrier()
    start = time.monotonic()
    updates = local_images = 0
    data_wait = 0.0
    signal = torch.zeros((), dtype=torch.int32, device=device)
    epoch = 1
    totals = torch.zeros(3 + len(STAT_KEYS), device=device)
    try:
        while True:
            requested = time.monotonic()
            batch = next(it, None)
            if batch is None:
                epoch += 1
                full_groups[:] = list(split_groups(epoch_order(TRAIN, epoch), rank))[
                    :-1
                ]
                it = iter(loader)
                batch = next(it)
            group = list(batch)
            data_wait += time.monotonic() - requested
            if len(group) != DET_MICROBATCH:
                raise ValueError("Steady probe requires exactly B4 on each rank")
            totals += step(ddp, opt, group, device, epoch, updates + 5, EFFECTIVE)
            ema_tick(ema_params, model_params)
            updates += 1
            local_images += len(group)
            torch.cuda.synchronize(device)
            end = time.monotonic()
            if rank == 0 and end - start >= args.probe_seconds:
                signal.fill_(1)
            dist.broadcast(signal, 0)
            if bool(signal):
                break
    finally:
        stop.set()
        if watcher:
            watcher.join()
    seconds = end - start
    peak_reserved = torch.cuda.max_memory_reserved(device)
    peak_allocated = torch.cuda.max_memory_allocated(device)
    after = agreed_state(model)
    rank_reports = gather(
        {
            "rank": rank,
            "gpu_uuid": uuid,
            "seconds": seconds,
            "local_images": local_images,
            "updates": updates,
            "data_wait_seconds": data_wait,
            "peak_reserved_bytes": peak_reserved,
            "peak_allocated_bytes": peak_allocated,
            "memory_fraction": torch.cuda.memory.get_per_process_memory_fraction(
                device
            ),
            "backend_flags": backend_flags(),
            "tail_images": tail_count,
            "tail_seconds": tail_time,
            "tail_positive_points": int(
                tail_metrics[3 + STAT_KEYS.index("positive_points")]
            ),
            "tail_ground_truth_sha256": [
                dataset.rows[i]["annotation_sha256"] for i, _ in source
            ],
            "tail_ids": [dataset.rows[i]["id"] for i, _ in source],
        }
    )
    result = [False]
    if rank == 0:
        for row in rank_reports:
            panel = [
                g[row["gpu_uuid"]]
                for t, g in sampled
                if start <= t <= end and row["gpu_uuid"] in g
            ]
            row["gpu_util_samples"] = panel
        images = sum(r["local_images"] for r in rank_reports)
        result[0] = (
            checkpoint_before != checkpoint_after_tail
            and before != after
            and seconds >= args.probe_seconds
            and images == EFFECTIVE * updates
            and [r["tail_images"] for r in rank_reports] == [2, 2, 2, 1]
            and len({i for row in rank_reports for i in row["tail_ids"]}) == 7
            and sum(r["tail_positive_points"] for r in rank_reports) > 0
            and len(set(uuids)) == WORLD
            and all(
                r["gpu_util_samples"] and r["updates"] == updates for r in rank_reports
            )
        )
        atomic_json(
            outfile,
            {
                "status": "pass" if result[0] else "partial",
                "seconds": seconds,
                "images": images,
                "updates": updates,
                "images_per_second": images / seconds,
                "physical_batch": DET_MICROBATCH,
                "effective_batch": EFFECTIVE,
                "rank_state_equal": True,
                "warmup_updates": 3,
                "tail_global_size": 7,
                "tail_in_steady": False,
                "state_sha256": {
                    "initial": checkpoint_before,
                    "after_tail": checkpoint_after_tail,
                    "before_steady": before,
                    "after_steady": after,
                },
                "gpus": uuids,
                "ranks": rank_reports,
                "peak_reserved_bytes": max(
                    r["peak_reserved_bytes"] for r in rank_reports
                ),
                "identity": identity,
                "steady_detector_loss": float(totals[0]) / local_images,
            },
        )
    dist.broadcast_object_list(result, 0)
    if not result[0]:
        raise RuntimeError("Incomplete fine-tune preflight proof")


def train(args, rank, device):
    train_data = NativeData(args.data_root, "train")
    val = (
        NativeData(args.data_root, "val")
        if rank == 0 and args.mode == "train"
        else None
    )
    if len(train_data) != TRAIN or (val is not None and len(val) != VAL):
        raise ValueError("Expected locked 6471/548 DET images")
    model = model_for_v61()
    pretrain = load_pretrained(model, args.pretrain_ema, args.pretrain_sha256)
    identity = {
        "arm": "v6_production",
        "architecture": args.architecture,
        "seed": SEED,
        "epochs": EPOCHS,
        "effective_batch": EFFECTIVE,
        "physical_batch": DET_MICROBATCH,
        "world_size": WORLD,
        "hw": list(HW),
        "pretrained": pretrain,
        "recipe": {
            "backbone_lr": DET_BACKBONE_LR, "head_lr": DET_HEAD_LR,
            "ema_decay": EMA_DECAY, "weight_decay": WEIGHT_DECAY,
            "grad_clip_norm": GRAD_CLIP_NORM,
        },
        "manifests": {
            s: file_sha256(args.data_root / f"{s}_manifest.json")
            for s in ("train", "val")
        },
        "sources_sha256": {str(Path(__file__)): file_sha256(Path(__file__))},
        "v61_sources": v61_sources(),
    }
    model.to(device)
    ddp = DistributedDataParallel(
        model,
        device_ids=[device.index],
        find_unused_parameters=False,
        gradient_as_bucket_view=True,
        broadcast_buffers=False,
    )
    opt = optimizer_for(model)
    ema = copy.deepcopy(model).eval().requires_grad_(False) if rank == 0 else None
    ema_params = list(ema.parameters()) if ema is not None else None
    model_params = list(model.parameters())
    if args.mode == "preflight_probe":
        probe(
            args,
            rank,
            device,
            train_data,
            model,
            ddp,
            opt,
            ema_params,
            model_params,
            identity,
        )
        return
    start = 0
    last = args.out / "last.pt"
    history = args.out / "epochs.jsonl"
    if args.resume:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        start = ck["epoch"]
        if ck["identity"] != identity or ck["updates"] != start * STEPS:
            raise ValueError("Resume identity/step mismatch")
        model.load_state_dict(ck["model"], strict=True)
        opt.load_state_dict(ck["optimizer"])
        restore_rng(ck["rng"][rank], device)
        if rank == 0:
            ema.load_state_dict(ck["ema"], strict=True)
            truncate_epochs(history, start)
        del ck
        if start and start % 3 == 0:
            shared_validation(ema, val, args, start, identity, device, rank)
    elif last.exists() or history.exists():
        raise FileExistsError("Use --resume for existing training")
    group_index = []
    loader = batches(train_data, group_index, args.workers)
    for epoch in range(start + 1, EPOCHS + 1):
        model.train()
        began = time.monotonic()
        order = epoch_order(TRAIN, epoch)
        group_index[:] = split_groups(order, rank)
        totals = torch.zeros(3 + len(STAT_KEYS), device=device, dtype=torch.float64)
        seen = 0
        for i, items in enumerate(loader, 1):
            rows = list(items)
            wanted = group_index[i - 1]
            actual = [(t["row_index"], t["requested_flip"]) for _, t in rows]
            expected_hw = [
                (train_data.rows[j]["height"], train_data.rows[j]["width"])
                for j, _ in wanted
            ]
            if actual != wanted or [t["original_hw"] for _, t in rows] != expected_hw:
                raise ValueError("Rank loader order differs from frozen sequence")
            update = (epoch - 1) * STEPS + i
            global_count = DET_TAIL_IMAGES if i == STEPS else EFFECTIVE
            totals += step(ddp, opt, rows, device, epoch, update, global_count)
            seen += len(rows)
            if rank == 0:
                ema_tick(ema_params, model_params)
                if i == 1 or i % 32 == 0:
                    atomic_json(
                        args.out / "progress.json",
                        dict(epoch=epoch, step=i, updates=update, images=EFFECTIVE * i),
                    )
        if (i, len(rows), seen) != (
            STEPS,
            DET_TAIL_IMAGES // WORLD + int(rank < DET_TAIL_IMAGES % WORLD),
            sum(map(len, group_index)),
        ):
            raise ValueError("Incorrect epoch or true tail size")
        dist.reduce(totals, 0)
        rng = gather(rng_state(device))
        if rank == 0:
            metrics = totals.cpu().tolist()
            by_point = dict(zip(STAT_KEYS, metrics[3:], strict=True))
            if not by_point["positive_points"] or metrics[2] <= 0:
                raise RuntimeError(
                    "No valid positives or regressor gradient for this epoch"
                )
            append_json(
                history,
                dict(
                    epoch=epoch,
                    updates=STEPS,
                    total_updates=update,
                    images=TRAIN,
                    tail=DET_TAIL_IMAGES,
                    det_loss=metrics[0] / TRAIN,
                    mean_grad_norm=metrics[1] / (WORLD * STEPS),
                    regressor_nonzero_grad_steps=int(metrics[2] / WORLD),
                    elapsed=time.monotonic() - began,
                    order_sha256=order_hash(train_data.rows, order),
                    augmentation_sha256=augmentation_hash(
                        train_data.rows, order, epoch
                    ),
                    **by_point,
                ),
            )
            save_atomic(
                last,
                dict(
                    model=model.state_dict(),
                    ema=ema.state_dict(),
                    optimizer=opt.state_dict(),
                    identity=identity,
                    epoch=epoch,
                    updates=update,
                    rng=rng,
                ),
            )
            atomic_json(
                args.out / "curves.json",
                [json.loads(line) for line in history.read_text().splitlines() if line],
            )
        if epoch % 3 == 0:
            shared_validation(ema, val, args, epoch, identity, device, rank)
        else:
            dist.barrier()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("data-root", "pretrain-ema", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--pretrain-sha256", required=True)
    architecture_args(p)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--mode", choices=("preflight_probe", "train"), default="train")
    p.add_argument("--probe-seconds", type=float, default=PROBE_SECONDS)
    p.add_argument("--memory-fraction", type=float)
    p.add_argument("--workers", type=int, choices=(0, 1, 2, 3, 4), default=2)
    args = p.parse_args()
    if int(os.environ.get("WORLD_SIZE", "0")) != WORLD:
        p.error("Use torchrun --standalone --nproc_per_node=4")
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    fractions = os.environ.get(
        "PROD_MEMORY_FRACTIONS", os.environ.get("V5_MEMORY_FRACTIONS", "")
    )
    if not fractions and args.memory_fraction is None:
        p.error("Set PROD_MEMORY_FRACTIONS to four measured allocator caps")
    caps = (
        [args.memory_fraction] * WORLD
        if args.memory_fraction is not None
        else (
            json.loads(fractions)
            if fractions.lstrip().startswith("[")
            else list(map(float, fractions.split(",")))
        )
    )
    if len(caps) != WORLD or not all(0 < c <= 1 for c in caps):
        p.error("Invalid allocator caps")
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(caps[local], device)
    seed_everything()
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(1)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 required")
    dist.init_process_group("nccl")
    try:
        if rank == 0:
            args.out.mkdir(parents=True, exist_ok=True)
        dist.barrier()
        train(args, rank, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
