"""Fine-tune the E48 detector on balanced real VID clips and DET replay."""
import argparse
from contextlib import nullcontext
import copy
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
import time
from types import SimpleNamespace
from zipfile import ZipFile

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

import project_config as cfg
from stage1b.data import file_sha256
from v3.data import NativeData
from .v62_loss import detection_loss
from .v7_data import Clips, Replay, epoch_groups, loader, localized, mixed_plan, prepare


PARENT_REVISION = '4750c5baa40f8a60dd43d65085a42cf777726ef7'
PARENT_CHAIN_SHA = 'c1e45b56c9395a0e75f3f1cb97d7547dd36b175d79c4c209286f2a63cc9c8129'
PARENT_RESUME_SHA = '957216cd02371548e4f92ea0c82e1da74d537e1b9af20212dda6c0fc7a280051'
PARENT_EMA_SHA = '237e02db0f54a947cbd94e565969923e087c437ec4f857ac27e42e71600fc4b9'
PARENT_METRICS_SHA = '54c43ef17889e29447af650646eba577570a89c53009b77f0b957b3b73cc4457'
PARENT_PREDICTIONS_SHA = '28dcf5aae04f22e46b5200fe1b2fd73aa631ae5a9ba86e45106eb90d2810d2ae'
PARENT_EPOCH = 1
PARENT_UPDATES = 200
PARENT_PROBE_MIN_UPDATE = 300
HANDOFF_SOURCES = {'v6_snn_backbone/v7_train.py', 'vid_firstday/v7_chain.py',
                   'vid_firstday/prod_chain.py'}


def read_json(path):
    return json.loads(path.read_bytes())


def lineage_contract():
    return {'parent_code_revision': PARENT_REVISION, 'parent_chain_sha256': PARENT_CHAIN_SHA,
            'parent_resume_sha256': PARENT_RESUME_SHA, 'parent_epoch': PARENT_EPOCH,
            'parent_updates': PARENT_UPDATES, 'parent_ema_state_sha256': PARENT_EMA_SHA,
            'parent_metrics_sha256': PARENT_METRICS_SHA, 'parent_predictions_sha256': PARENT_PREDICTIONS_SHA,
            'parent_rank_microbatch': 4, 'rank_microbatch': 2, 'accumulation_steps': 2,
            'effective_batch': 16}


def check_lineage(lineage, identity):
    contract = lineage_contract()
    if (identity['effective_batch'], identity['rank_microbatch']) != (16, 2):
        raise ValueError('The E1 handoff requires rank microbatch 2 and effective batch 16')
    hashes = {'parent_best_checkpoint_sha256'}
    if (set(lineage) != set(contract) | hashes
            or any(lineage[key] != value for key, value in contract.items())
            or any(len(lineage[key]) != 64 or set(lineage[key]) - set('0123456789abcdef')
                   for key in hashes)):
        raise ValueError('Invalid E1 checkpoint lineage')


def load_parent(parent, identity, optimizer):
    from stage1b.fast.runner import state_sha

    root = parent / 'finetune'
    chain_path, resume, weight = parent / 'chain_identity.json', root / 'resume.pt', root / 'best_ema.pt'
    if file_sha256(chain_path) != PARENT_CHAIN_SHA or file_sha256(resume) != PARENT_RESUME_SHA:
        raise ValueError('The parent chain or committed E1 checkpoint SHA differs')
    chain = read_json(chain_path)
    saved = torch.load(resume, map_location='cpu', weights_only=True)
    old = saved['identity']
    changed = {'code_revision', 'v7_sources', 'rank_microbatch'}
    if ({key: value for key, value in old.items() if key not in changed}
            != {key: value for key, value in identity.items() if key not in changed}
            or (old['code_revision'], chain['code_revision']) != (PARENT_REVISION, PARENT_REVISION)
            or identity['code_revision'] == PARENT_REVISION
            or chain['arguments']['architecture'] != 'v7'
            or chain['init_sha256'] != identity['initial_sha256']
            or old['rank_microbatch'] != 4
            or old['v7_sources'] != chain['v7_sources']
            or set(old['v7_sources']) != set(identity['v7_sources'])
            or any(old['v7_sources'][name] != digest for name, digest in identity['v7_sources'].items()
                   if name not in HANDOFF_SOURCES)
            or (saved['epoch'], saved['updates']) != (PARENT_EPOCH, PARENT_UPDATES)):
        raise ValueError('Parent training recipe differs outside the reviewed E1 handoff')

    metrics_path = root / 'metrics_e001.json'
    if (file_sha256(metrics_path) != PARENT_METRICS_SHA
            or file_sha256(root / 'pred_e001.json') != PARENT_PREDICTIONS_SHA):
        raise ValueError('The parent DET E1 validation artifacts differ')
    metrics, best = read_json(metrics_path), read_json(root / 'best_ema.json')
    score_keys = ('epoch', 'updates', 'AP', 'AP50', 'AP_small', 'state_sha256')
    weight_sha = file_sha256(weight)
    if (metrics['identity'] != old or metrics['images'] != cfg.DET_VAL_IMAGES
            or (metrics['epoch'], metrics['updates']) != (PARENT_EPOCH, PARENT_UPDATES)
            or any(best[key] != metrics[key] for key in score_keys)
            or best['checkpoint_sha256'] != weight_sha
            or metrics['prediction_sha256'] != PARENT_PREDICTIONS_SHA
            or metrics['state_sha256'] != PARENT_EMA_SHA
            or state_sha(saved['ema']) != PARENT_EMA_SHA):
        raise ValueError('Parent E1 best EMA or DET validation differs from the committed checkpoint')
    snapshot = torch.load(weight, map_location='cpu', weights_only=True)
    if ((snapshot['epoch'], snapshot['identity']) != (PARENT_EPOCH, old)
            or state_sha(snapshot['model']) != PARENT_EMA_SHA):
        raise ValueError('Parent best weights do not match the validated E1 EMA')

    opt_state = saved['optimizer']
    local_groups = optimizer.state_dict()['param_groups']
    for old_group, local_group in zip(opt_state['param_groups'], local_groups, strict=True):
        if (old_group['lr'] != local_group['peak_lr']
                or {key: value for key, value in old_group.items() if key != 'lr'}
                != {key: value for key, value in local_group.items() if key != 'lr'}):
            raise ValueError('Parent AdamW parameter groups, step schedule or hyperparameters differ')
    steps = [int(item['step']) for item in opt_state['state'].values()]
    if not steps or min(steps) < 1 or max(steps) != PARENT_UPDATES:
        raise ValueError('Parent AdamW has no state at the E1 update')
    lineage = lineage_contract() | {'parent_best_checkpoint_sha256': weight_sha}
    check_lineage(lineage, identity)
    return saved, best, lineage


def load_child_resume(checkpoint, identity, optimizer, parent=None):
    """Bind a resume to its actual parent archive and the committed epoch boundary."""
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    stored_lineage = saved['identity'].get('lineage')
    lineage = {}
    if parent is not None:
        parent_saved, _, verified = load_parent(parent, identity, optimizer)
        if stored_lineage != verified or saved.get('lineage') != verified:
            raise ValueError('Child resume does not belong to the verified E1 parent')
        lineage = {'lineage': verified}
    elif 'lineage' in saved['identity'] or 'lineage' in saved:
        raise ValueError('A migrated child resume requires the original --parent-run archive')
    if saved['identity'] != identity | lineage:
        raise ValueError('Resume identity differs')

    epoch, updates = saved['epoch'], saved['updates']
    per_epoch = 2 * math.ceil((identity['samples'] // 2) / identity['effective_batch'])
    if (type(epoch) is not int or not PARENT_EPOCH <= epoch <= identity['epochs']
            or type(updates) is not int or updates != epoch * per_epoch):
        raise ValueError('Resume does not point to a committed epoch/update boundary')
    steps = [int(item['step']) for item in saved['optimizer']['state'].values()]
    if not steps or min(steps) < 1 or max(steps) != updates:
        raise ValueError('Resume AdamW steps differ from the recorded update')

    if parent is not None and epoch == PARENT_EPOCH:
        from stage1b.fast.runner import state_sha

        for key in ('model', 'ema'):
            if state_sha(saved[key]) != state_sha(parent_saved[key]):
                raise ValueError(f'Migrated E1 {key} differs from its parent')
        actual, expected = saved['optimizer'], parent_saved['optimizer']
        if (actual['param_groups'] != expected['param_groups']
                or actual['state'].keys() != expected['state'].keys()
                or any(row.keys() != actual['state'][key].keys()
                       or any(not torch.equal(value, actual['state'][key][name])
                              for name, value in row.items())
                       for key, row in expected['state'].items())):
            raise ValueError('Migrated E1 AdamW state differs from its parent')
    return saved, lineage


def load_initial(model, initial):
    if file_sha256(initial) != cfg.V7_INIT_SHA:
        raise ValueError('V7 requires the locked E48 EMA file')
    checkpoint = torch.load(initial, map_location='cpu', weights_only=True)
    if checkpoint['epoch'] != 48:
        raise ValueError('V7 requires E48')
    model.load_state_dict(checkpoint['model'], strict=True)


class Objective(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, cold, warm=None, warm_only=False):
        x, rect, targets = cold
        if warm is None:
            raw, _ = self.model(x, rect)
            return detection_loss(raw, targets, rect)[0]
        raw, state, _ = self.model(x, rect, return_state=True)
        wx, wr, wt = warm
        warm_raw, _, info = self.model(wx, wr, state=state, bucket=None, return_state=True)
        warm_loss, _ = detection_loss(warm_raw, wt, wr)
        if warm_only:
            return warm_loss, info
        cold_loss, _ = detection_loss(raw, targets, rect)
        return (cold_loss + warm_loss) * .5


def gradient_check(initial, vid, output, hw, device="cpu"):
    vid, output = Path(vid), Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if vid.is_file():
        # Pick the documented real train clips at deltas one and three.
        root = 'VisDrone2019-VID-train'
        name = 'uav0000013_00000_v'
        members = [f'{root}/annotations/{name}.txt']
        members.extend(f'{root}/sequences/{name}/{frame:07d}.jpg' for frame in range(1, 5))
        with tempfile.TemporaryDirectory(dir=output.parent, prefix='v7_cpu_vid_') as tmp:
            with ZipFile(vid) as archive:
                for member in members:
                    archive.extract(member, tmp)
            return gradient_check(initial, Path(tmp) / root, output, hw, device)

    from stage1b.fast.runner import atomic_json
    from .v7_model import Model

    torch.manual_seed(cfg.SEED)
    model = Model()
    load_initial(model, initial)
    objective = Objective(model.to(device).train())
    clips = Clips(vid)
    chosen = [next(i for i, pair in enumerate(clips.pairs) if pair[2] - pair[1] == delta)
              for delta in (1, 3)]
    rows = [clips[index] for index in chosen]
    cold, warm = prepare(rows, hw, torch.device(device), 1, True)
    cold[0].requires_grad_()
    loss, _ = objective(cold, warm, warm_only=True)
    loss.backward()
    absent = []
    nonfinite = []
    zero = []
    count = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        count += 1
        gradient = parameter.grad
        if gradient is None:
            absent.append(name)
        elif not torch.isfinite(gradient).all():
            nonfinite.append(name)
        elif not torch.count_nonzero(gradient):
            zero.append(name)
    result = {
        'frames': [[side[1]['frames'] for side in row] for row in rows],
        'hardware_shape': list(hw), 'device': str(device),
        'state_connected': cold[0].grad is not None and bool(torch.count_nonzero(cold[0].grad)),
        'batch': 2,
        'loss': float(loss.detach()),
        'trainable_parameter_tensors': count,
        'missing_gradients': absent,
        'nonfinite_gradients': nonfinite,
        'zero_gradients': zero,
        'initial_sha256': cfg.V7_INIT_SHA,
    }
    result['passed'] = math.isfinite(result['loss']) and result['state_connected'] and not absent and not nonfinite and not zero
    atomic_json(output, result)
    if not result['passed']:
        raise RuntimeError(f'Warm-only B2 gradient failure recorded in {output}')
    return result


def groups_for(module):
    head_ids = {id(p) for p in module.head.parameters()}
    return [
        dict(params=[p for p in module.parameters() if id(p) not in head_ids], peak_lr=cfg.V7_BACKBONE_LR),
        dict(params=list(module.head.parameters()), peak_lr=cfg.V7_HEAD_LR),
    ]


def update_lr(optimizer, update, per_epoch):
    total = per_epoch * cfg.V7_EPOCHS
    scale = update / per_epoch if update <= per_epoch else (
        .5 * (1 + math.cos(math.pi * (update - per_epoch) / (total - per_epoch)))
    )
    for group in optimizer.param_groups:
        group['lr'] = group['peak_lr'] * scale


def schedule(vid, det, effective, epoch):
    sources = ((vid, 'vid'), (det, 'det'))
    count = cfg.V7_SAMPLES // 2
    return [epoch_groups(len(dataset), count, effective, epoch, key) for dataset, key in sources]


def probe_finished(args, started, update):
    return (time.monotonic() - started >= args.probe_seconds
            and (args.parent_run is None or update >= PARENT_PROBE_MIN_UPDATE))


def train_epoch(ddp, optimizer, ema, vid, det, args, rank, device, epoch, update, started):
    from stage1b.fast.runner import atomic_json

    world = dist.get_world_size()
    groups = schedule(vid, det, args.effective, epoch)
    plans = [list(localized(source, rank, world, args.microbatch)) for source in groups]
    interleaved = list(mixed_plan(plans))
    indices = [[(source, index) for index in batch[0]] for source, batch in interleaved]
    reader = iter(loader(Replay(vid, det), indices, args.workers, True))
    plan_iter = iter(interleaved)
    sums = torch.zeros(2, device=device)
    counts = [0, 0]
    params = list(ddp.module.model.parameters())
    ema_params = list(ema.parameters())
    per_epoch = sum(map(len, groups))
    measured = time.monotonic()
    epoch_seen = 0
    for source_groups in zip(*groups, strict=True):
        for source, global_ids in enumerate(source_groups):
            optimizer.zero_grad(set_to_none=True)
            while True:
                rows = next(reader)
                planned_source, (_, count, sync) = next(plan_iter)
                if source != planned_source:
                    raise RuntimeError('Ordered worker batches do not match the mixed step plan')
                cold, warm = prepare(rows, cfg.DET_HW, device, epoch, source == 0)
                with nullcontext() if sync else ddp.no_sync():
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        loss = ddp(cold, warm)
                    (loss * (world * count / len(global_ids))).backward()
                sums[source] += loss.detach() * count
                counts[source] += count
                if sync:
                    break
            torch.nn.utils.clip_grad_norm_(params, cfg.GRAD_CLIP_NORM, error_if_nonfinite=True)
            update += 1
            epoch_seen += len(global_ids)
            update_lr(optimizer, update, per_epoch)
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, params, 1 - cfg.EMA_DECAY)
            if args.mode == 'train' and rank == 0 and update % 25 == 0:
                atomic_json(args.out / 'progress.json', {'epoch': epoch, 'updates': update,
                            'phase': 'training',
                            'seen_samples': (epoch - 1) * cfg.V7_SAMPLES + epoch_seen,
                            'updated_unix': time.time()})
        if args.mode == 'probe':
            stop = torch.tensor(int(rank == 0 and probe_finished(args, started, update)),
                                device=device)
            dist.broadcast(stop, src=0)
            if int(stop):
                break
    torch.cuda.synchronize(device)
    duration = time.monotonic() - measured
    stats = torch.stack((sums, sums.new_tensor(counts)))
    dist.all_reduce(stats)
    return update, stats.tolist(), duration


def score_and_choose(ema, val, args, epoch, update, identity):
    from stage1b.fast.runner import atomic_json, save_atomic
    from v3.runner import validate

    validate(ema, val, SimpleNamespace(arm='full_high', hw=cfg.DET_HW,
             device=next(ema.parameters()).device, out=args.out), epoch, identity)
    metric_file = args.out / f'metrics_e{epoch:03}.json'
    metrics = json.loads(metric_file.read_bytes())
    metrics['updates'] = update
    atomic_json(metric_file, metrics)
    best_file = args.out / 'best_ema.json'
    old = json.loads(best_file.read_bytes()) if best_file.exists() else None
    if old is None or metrics['AP'] > old['AP'] or old['epoch'] == epoch:
        weight = args.out / 'best_ema.pt'
        save_atomic(weight, {'model': ema.state_dict(), 'epoch': epoch, 'identity': identity})
        provenance = {'lineage': identity['lineage'], 'trained_source': 'child'} if 'lineage' in identity else {}
        atomic_json(best_file, {k: metrics[k] for k in ('AP', 'AP50', 'AP_small', 'epoch',
                    'updates', 'state_sha256')} | {'checkpoint_sha256': file_sha256(weight)} | provenance)


def train(args, rank, device):
    from stage1b.fast.runner import atomic_json, save_atomic, state_sha
    from .modern_checkpoint import v7_sources
    from .v7_model import Model

    vid = Clips(args.vid)
    det = NativeData(args.det, 'train')
    val = NativeData(args.det, 'val') if rank == 0 and args.mode == 'train' else None
    model = Model()
    load_initial(model, args.initial)
    model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    ddp = DistributedDataParallel(Objective(model), device_ids=[device.index], find_unused_parameters=True)
    optimizer = torch.optim.AdamW(groups_for(model), lr=cfg.V7_BACKBONE_LR, weight_decay=cfg.WEIGHT_DECAY)
    identity = {'initial_sha256': cfg.V7_INIT_SHA, 'architecture': 'v7', 'epochs': cfg.V7_EPOCHS,
                'vid': str(args.vid), 'det': str(args.det), 'samples': cfg.V7_SAMPLES,
                'effective_batch': args.effective, 'rank_microbatch': args.microbatch,
                'v7_sources': v7_sources(), 'init_sha256': cfg.V7_INIT_SHA,
                'code_revision': args.code_revision}
    checkpoint = args.out / 'resume.pt'
    start_epoch, update = 1, 0
    saved = None
    parent_best = None
    if args.resume:
        saved, verified = load_child_resume(checkpoint, identity, optimizer, args.parent_run)
        identity.update(verified)
    elif checkpoint.exists():
        raise ValueError('Use --resume for an existing run')
    elif args.parent_run:
        saved, parent_best, identity['lineage'] = load_parent(args.parent_run, identity, optimizer)
    lineage = {'lineage': identity['lineage']} if 'lineage' in identity else {}
    if saved is not None:
        model.load_state_dict(saved['model'], strict=True)
        ema.load_state_dict(saved['ema'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        start_epoch, update = saved['epoch'] + 1, saved['updates']
        if parent_best is not None and args.mode == 'train':
            if rank == 0:
                weight = args.out / 'best_ema.pt'
                save_atomic(weight, {'model': saved['ema'], 'epoch': saved['epoch'], 'identity': identity})
                atomic_json(args.out / 'best_ema.json', parent_best | lineage | {
                    'checkpoint_sha256': file_sha256(weight), 'trained_source': 'parent_e1_b4'})
                save_atomic(checkpoint, saved | {'identity': identity} | lineage)
            dist.barrier()
        del saved
        if start_epoch > cfg.V7_EPOCHS:
            if rank == 0 and not (args.out / 'COMPLETE.json').exists():
                best = read_json(args.out / 'best_ema.json')
                atomic_json(args.out / 'COMPLETE.json', {'epoch': start_epoch - 1, 'updates': update,
                            'identity': identity, 'best': best} | lineage)
            return

    started = time.monotonic()
    probe_images = 0
    measured_seconds = 0.0
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(start_epoch, cfg.V7_EPOCHS + 1):
        torch.manual_seed(cfg.SEED + epoch)
        update, stats, seconds = train_epoch(ddp, optimizer, ema, vid, det, args, rank, device,
                                              epoch, update, started)
        receipt = {'epoch': epoch, 'updates': update, 'seconds': seconds,
                   'samples_per_second': sum(stats[1]) / seconds,
                   'sample_counts_vid_det': stats[1], 'loss_sums_vid_det': stats[0],
                   'seen_samples': (epoch - 1) * cfg.V7_SAMPLES + int(sum(stats[1]))}
        peak = torch.tensor(torch.cuda.max_memory_allocated(device), device=device)
        peaks = [torch.zeros_like(peak) for _ in range(dist.get_world_size())]
        dist.all_gather(peaks, peak)
        receipt['rank_peak_allocated_bytes'] = [int(p) for p in peaks]
        reserved = torch.tensor(torch.cuda.max_memory_reserved(device), device=device)
        dist.all_gather(peaks, reserved)
        receipt['rank_peak_reserved_bytes'] = [int(p) for p in peaks]
        if args.mode == 'probe':
            probe_images += int(sum(stats[1]))
            measured_seconds += seconds
            done = int(probe_finished(args, started, update)) if rank == 0 else 0
            flag = torch.tensor(done, device=device)
            dist.broadcast(flag, src=0)
            if int(flag):
                if rank == 0:
                    atomic_json(args.out / 'probe.json', receipt | {
                        'status': 'pass', 'seconds': time.monotonic() - started, 'images': probe_images,
                        'measured_epoch_seconds': measured_seconds,
                        'samples_per_second': probe_images / measured_seconds,
                        'physical_batch': args.microbatch,
                        'effective_batch': args.effective, 'identity': identity,
                        'ema_state_sha256': state_sha(ema.state_dict()),
                        'start_update': PARENT_UPDATES if args.parent_run else 0,
                        'minimum_end_update': PARENT_PROBE_MIN_UPDATE if args.parent_run else 0,
                    } | lineage)
                return
        elif rank == 0:
            atomic_json(args.out / 'progress.json', receipt | {'phase': 'validating'})
            with torch.backends.cudnn.flags(benchmark=False, allow_tf32=False):
                original_tf32 = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                try:
                    score_and_choose(ema, val, args, epoch, update, identity)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = original_tf32
            save_atomic(checkpoint, {'identity': identity, 'epoch': epoch, 'updates': update,
                        'model': model.state_dict(), 'ema': ema.state_dict(),
                        'optimizer': optimizer.state_dict()} | lineage)
            atomic_json(args.out / 'progress.json', receipt | {'phase': 'committed'})
            if epoch == cfg.V7_EPOCHS:
                atomic_json(args.out / 'COMPLETE.json', receipt | {'identity': identity,
                            'best': read_json(args.out / 'best_ema.json')} | lineage)
        dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('cpu-check', 'probe', 'train'), required=True)
    parser.add_argument('--vid', type=Path, default=cfg.VID_TRAIN)
    parser.add_argument('--det', type=Path, default=cfg.DET)
    parser.add_argument('--initial', type=Path, default=cfg.V7_INIT)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--effective', type=int, choices=(8, 16), default=16)
    parser.add_argument('--microbatch', type=int, choices=(1, 2, 4), default=4)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--code-revision')
    parser.add_argument('--probe-seconds', type=float, default=cfg.PROBE_SECONDS)
    parser.add_argument('--cpu-hw', type=int, nargs=2, default=cfg.DET_HW)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--parent-run', type=Path, help='Verify and import the locked E1 B4 chain')
    args = parser.parse_args()
    if args.resume and args.mode != 'train':
        parser.error('--resume requires --mode train')
    if args.parent_run is not None and args.mode == 'cpu-check':
        parser.error('--parent-run requires --mode train or probe')
    if args.parent_run is not None and (
            args.out.resolve().is_relative_to(args.parent_run.resolve())
            or (args.effective, args.microbatch) != (16, 2)):
        parser.error('The E1 child must use a separate output path, effective 16, and microbatch 2')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == 'cpu-check':
        print(json.dumps(gradient_check(args.initial, args.vid, args.out / 'cpu_gradients.json',
                                            tuple(args.cpu_hw))))
        return
    if int(os.environ.get('WORLD_SIZE', '0')) != cfg.GPU_COUNT or args.microbatch * cfg.GPU_COUNT > args.effective:
        parser.error('Run four torchrun ranks with compatible microbatch and effective batch')
    deployed_revision = cfg.REPO / '.deployed_revision'
    if deployed_revision.is_file():
        revision = deployed_revision.read_text().strip()
        if args.code_revision is not None and args.code_revision != revision:
            parser.error('--code-revision differs from .deployed_revision')
        args.code_revision = revision
    elif args.code_revision is None:
        args.code_revision = subprocess.check_output(
            ['git', '-C', str(cfg.REPO), 'rev-parse', 'HEAD'], text=True).strip()
    rank, local = int(os.environ['RANK']), int(os.environ['LOCAL_RANK'])
    device = torch.device('cuda', local)
    torch.cuda.set_device(device)
    caps = os.environ.get('PROD_MEMORY_FRACTIONS')
    if caps:
        fractions = json.loads(caps) if caps.startswith('[') else list(map(float, caps.split(',')))
        if len(fractions) != cfg.GPU_COUNT or not all(0 < c <= 1 for c in fractions):
            parser.error('Expected one valid allocator cap per GPU')
        torch.cuda.set_per_process_memory_fraction(fractions[local], device)
    torch.manual_seed(cfg.SEED)
    # The exact warm active count varies per frame; avoid retuning cuDNN for every new shape.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(1)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('Native BF16 required')
    dist.init_process_group('nccl')
    try:
        train(args, rank, device)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
