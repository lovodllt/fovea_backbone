"""Stage 1B epoch runner. One independent arm per process, no test-dev."""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'stage1'))
from stage1b.data import DetectionData as ValidationData, preprocess, file_sha256
from stage1b.fast.data import DetectionData, loader
from stage1b.fast.model import loss_per_batch
from train import state_sha, save_atomic, seed_everything, gradient_report, finite_parameters, selected_gpu_uuid
try:
    from fast_eval import prepare_image, compile_arm, evaluate
    EVALUATOR_BACKEND = 'numba_fast_eval'
except ModuleNotFoundError as exc:
    if exc.name not in ('numba', 'llvmlite'):
        raise
    from eval import cache_image as prepare_image, compile_cache as compile_arm
    from eval import evaluate as _reference_evaluate
    EVALUATOR_BACKEND = 'python_reference_eval_slow'

    def evaluate(compiled, counts, include_classes=False):
        result = _reference_evaluate(compiled, counts)
        scores = np.asarray([result[k] for k in ('AP', 'AP50', 'AP_small', 'AP50_small')])
        return scores, result['per_class'] if include_classes else {}
from train import diagnostics

from project_config import SEED
N_TRAIN = 6471
N_VAL = 548
BATCH = 4
STEPS_PER_EPOCH = math.ceil(N_TRAIN / BATCH)
ARMS = ('cnn_only', 'dense', 'static', 'continuous', 'event')
ANCHOR_FILE_SHA = '1f914cdbad5a61cfac66cc20d818535de43f46566b3eea5e8a2142c6e4c8f8c9'
ANCHOR_STATE_SHA = 'a54b45673c573fd825d0f797bede4b68b51375a0a655670f0dc843a35115b6b1'


def epoch_order(length, epoch):
    generator = torch.Generator().manual_seed(SEED + epoch - 1)
    order = torch.randperm(length, generator=generator).tolist()
    flip = (torch.rand(length, generator=generator) < .5).tolist()
    return list(zip(order, flip))


def order_hash(rows, order):
    payload = [[rows[index]['id'], flip] for index, flip in order]
    return hashlib.sha256(json.dumps(payload, separators=(',', ':')).encode()).hexdigest()


def lr_for_step(step):
    if step < 1:
        raise ValueError('step must be positive')
    peak = .0003
    if step <= 500:
        return peak * step / 500
    start = 18 * STEPS_PER_EPOCH
    end = 36 * STEPS_PER_EPOCH
    if step <= start:
        return peak
    if step >= end:
        return peak * .1
    return peak * (.1 + .9 * .5 * (1 + math.cos(math.pi * (step-start)/(end-start))))


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf8') as out:
        json.dump(value, out, allow_nan=False)
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)


def append_json(path, row):
    with path.open('a', encoding='utf8') as out:
        out.write(json.dumps(row, allow_nan=False) + '\n')
        out.flush()
        os.fsync(out.fileno())


def truncate_epochs(path, committed):
    if not path.exists():
        if committed:
            raise RuntimeError('committed checkpoint has no log')
        return
    payload = path.read_bytes()
    lines = payload.splitlines(keepends=True)
    if lines and not lines[-1].endswith(b'\n'):
        lines.pop()
    rows = [json.loads(line) for line in lines if line.strip()]
    rows = [row for row in rows if row['epoch'] <= committed]
    if [r['epoch'] for r in rows] != list(range(1, committed + 1)):
        raise RuntimeError('missing or duplicate committed epoch log')
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as out:
        for row in rows:
            out.write(json.dumps(row, allow_nan=False) + '\n')
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)


def initialize_model(arm):
    from stage1b.fast.model import Detector
    return Detector(arm)


def read_gt(payload):
    rows = []
    for line in payload.decode('ascii').splitlines():
        if not line.strip():
            continue
        values = [float(v) for v in line.strip().rstrip(',').split(',')]
        if len(values) != 8 or not np.isfinite(values).all():
            raise ValueError('invalid annotation')
        if values[2] > 0 and values[3] > 0:
            rows.append(values)
    return np.asarray(rows, dtype=np.float64).reshape(-1, 8)


def eval_epoch(model, data, arm, epoch, out, device, identity):
    from stage1b.model import Detector as OriginalDetector
    original = OriginalDetector(arm).to(device)
    original.load_state_dict(model.state_dict(), strict=True)
    model = original
    model.eval()
    predictions, coverage, telemetry, images = {}, {}, {}, []
    with torch.inference_mode():
        for i in range(len(data)):
            rgb, target = data[i]
            image = preprocess(rgb, device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                raw, info = model(image)
            pred = model.head.predict(raw, target['original_hw'])
            boxes = pred['boxes'].clone()
            boxes[:, 2:] -= boxes[:, :2]
            values = [[*box, score, label] for box, score, label in
                      zip(boxes.tolist(), pred['scores'].tolist(), pred['labels'].tolist())]
            predictions[target['id']] = values
            if arm != 'cnn_only':
                d = diagnostics(info, target, arm)
                coverage[target['id']] = {'hit': d['hit'], 'total': d['total']}
                telemetry[target['id']] = d
            gt = read_gt(data.raw_annotation(i))
            det = np.asarray(values, dtype=np.float64).reshape(-1, 6)
            h, w = target['original_hw']
            images.append(prepare_image(gt, det, h, w))
    compiled = compile_arm(images)
    scores, classes = evaluate(compiled, np.ones(len(data), dtype=np.int64), include_classes=True)
    pred_path = out / f'pred_e{epoch:03}.json'
    atomic_json(pred_path, predictions)
    if arm != 'cnn_only':
        atomic_json(out / f'cov_e{epoch:03}.json', coverage)
        atomic_json(out / f'telemetry_e{epoch:03}.json', telemetry)
    result = {'arm': arm, 'epoch': epoch, 'updates': epoch * STEPS_PER_EPOCH,
              'images': len(data), 'AP': float(scores[0])*100, 'AP50': float(scores[1])*100,
              'AP_small': float(scores[2])*100, 'AP50_small': float(scores[3])*100,
              'per_class_fraction': classes, 'prediction_sha256': file_sha256(pred_path),
              'weight_state_sha256': state_sha(model.state_dict()), 'identity': identity,
              'coverage': None if arm == 'cnn_only' else {
                  'hit': sum(v['hit'] for v in coverage.values()),
                  'total': sum(v['total'] for v in coverage.values())},
              'evaluation': 'Stage1 exact point estimate; no bootstrap', 'evaluator_backend': EVALUATOR_BACKEND}
    atomic_json(out / f'metrics_e{epoch:03}.json', result)
    return result


def run(args):
    seed_everything()
    train = DetectionData(args.data, 'train', training=True, verify_each_read=True)
    val = ValidationData(args.data, 'val')
    if len(train) != N_TRAIN or len(val) != N_VAL:
        raise ValueError('unexpected dataset size')
    if set(row['id'] for row in train.rows) & set(row['id'] for row in val.rows):
        raise ValueError('train/validation IDs overlap')
    model = initialize_model(args.arm).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.05)
    last = args.out / 'last.pt'
    resume_path = args.resume_from if args.resume_from else last
    log = args.out / 'epochs.jsonl'
    anchor_sha = file_sha256(args.init)
    if anchor_sha != ANCHOR_FILE_SHA:
        raise ValueError('warm anchor file SHA mismatch')
    identity = {'anchor_file_sha256': anchor_sha,
                'train_manifest_sha256': file_sha256(args.data / 'train_manifest.json'),
                'val_manifest_sha256': file_sha256(args.data / 'val_manifest.json'),
                'source_sha256': {str(path.relative_to(ROOT)): file_sha256(path) for path in (Path(__file__), HERE / 'fast' / 'model.py', HERE / 'fast' / 'data.py', HERE / 'model.py', HERE / 'data.py', ROOT / 'backbone.py', ROOT / 'deterministic_pool.py', ROOT / 'stage1' / 'model.py', ROOT / 'stage1' / 'detector.py', ROOT / 'stage1' / 'data.py', ROOT / 'stage1' / 'train.py', ROOT / 'stage1' / 'eval.py', ROOT / 'stage1' / 'fast_eval.py')},
                'gpu_uuid': selected_gpu_uuid(args.device), 'evaluator_backend': EVALUATOR_BACKEND}
    if args.resume:
        checkpoint = torch.load(resume_path, map_location='cpu', weights_only=False)
        if checkpoint['arm'] != args.arm:
            raise ValueError('resume arm mismatch')
        for k in ('anchor_file_sha256', 'train_manifest_sha256', 'val_manifest_sha256'):
            if checkpoint['identity'][k] != identity[k]:
                raise ValueError(f'resume identity mismatch: {k}')
        if checkpoint['updates'] != checkpoint['epoch'] * STEPS_PER_EPOCH:
            raise ValueError('resume is not a committed epoch')
        if args.resume_from:
            identity['transition'] = {'source_checkpoint_sha256': file_sha256(resume_path), 'source_identity': checkpoint['identity'], 'source_epoch': checkpoint['epoch'], 'source_state_sha256': state_sha(checkpoint['model'])}
        else:
            if checkpoint['identity']['source_sha256'] != identity['source_sha256']:
                raise ValueError('fast source identity mismatch')
            identity['transition'] = checkpoint['identity']['transition']
        model.load_state_dict(checkpoint['model'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        torch.set_rng_state(checkpoint['torch_rng'])
        torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        random.setstate(checkpoint['python_rng'])
        np.random.set_state(checkpoint['numpy_rng'])
        start = checkpoint['epoch']
        if args.resume_from and resume_path.resolve() != last.resolve():
            if last.exists() or log.exists():
                raise FileExistsError('transition output must be empty')
            if not args.source_log:
                raise ValueError('--source-log required for transition')
            import shutil
            shutil.copyfile(args.source_log, log)
            for pattern in ('weights_e*.pt', 'metrics_e*.json', 'pred_e*.json', 'cov_e*.json', 'telemetry_e*.json'):
                for source in resume_path.parent.glob(pattern):
                    shutil.copyfile(source, args.out / source.name)
        truncate_epochs(log, start)
        anchor_state_sha = checkpoint['anchor_state_sha256']
    else:
        if last.exists() or log.exists():
            raise FileExistsError('existing run; use --resume')
        checkpoint = torch.load(args.init, map_location='cpu', weights_only=False)
        if checkpoint['arm'] != 'warm' or checkpoint['updates'] != 128:
            raise ValueError('anchor must be completed Stage1 warm checkpoint')
        model.load_state_dict(checkpoint['model'], strict=True)
        anchor_state_sha = state_sha(model.state_dict())
        if anchor_state_sha != ANCHOR_STATE_SHA:
            raise ValueError('warm anchor model state SHA mismatch')
        start = 0
    if args.until < start:
        raise ValueError('--until precedes checkpoint')
    def save(epoch):
        save_atomic(last, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'arm': args.arm, 'epoch': epoch, 'updates': epoch * STEPS_PER_EPOCH,
                    'identity': identity, 'anchor_state_sha256': anchor_state_sha,
                    'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                    'python_rng': random.getstate(), 'numpy_rng': np.random.get_state()})
    if start == 0 and not args.resume:
        save(0)
    # Crash after epoch commit but before validation is recoverable.
    if start and start % 3 == 0 and not (args.out / f'metrics_e{start:03}.json').exists():
        save_atomic(args.out / f'weights_e{start:03}.pt', {'model':model.state_dict(),'arm':args.arm,'epoch':start,'identity':identity})
        eval_epoch(model, val, args.arm, start, args.out, args.device, identity)
    if start and start % 3 == 0 and (args.out / f'metrics_e{start:03}.json').exists():
        prior = json.loads((args.out / f'metrics_e{start:03}.json').read_text())
        weight_path = args.out / f'weights_e{start:03}.pt'
        if not weight_path.exists():
            raise ValueError('committed evaluation weight missing')
        frozen = torch.load(weight_path, map_location='cpu', weights_only=False)
        expected_state = state_sha(model.state_dict())
        if (prior['weight_state_sha256'] != expected_state or state_sha(frozen['model']) != expected_state
                or frozen['epoch'] != start or frozen['arm'] != args.arm
                or prior['prediction_sha256'] != file_sha256(args.out / f'pred_e{start:03}.json')):
            raise ValueError('committed evaluation artifact identity mismatch')
    for epoch in range(start + 1, args.until + 1):
        started = time.perf_counter()
        model.train()
        order = epoch_order(len(train), epoch)
        order_sha = order_hash(train.rows, order)
        sums = {'loss': 0., 'positive_points': 0, 'matched_GT_count': 0, 'matched_small_GT_count': 0}
        updates = 0
        grad_total = 0.
        regressor_nonzero_gradient_steps = 0
        torch.cuda.reset_peak_memory_stats(args.device)
        mean = torch.tensor([0.485, 0.456, 0.406], device=args.device)[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=args.device)[None, :, None, None]
        accumulated_loss = torch.zeros((), device=args.device)
        accumulated_norm = torch.zeros((), device=args.device)
        reg_count = torch.zeros((), dtype=torch.int64, device=args.device)
        reg_params = list(model.head.regressor.parameters())
        if not reg_params:
            raise RuntimeError('regressor parameters missing')
        for group in loader(train, order, BATCH):
            optimizer.zero_grad(set_to_none=True)
            images = []
            targets = []
            for rgb, target in group:
                x = rgb.to(args.device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float().div_(255)
                x = torch.nn.functional.interpolate(x, (1080, 1920), mode='bilinear', align_corners=False, antialias=True)
                images.append((x - mean) / std)
                targets.append(target)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                raw, _ = model(torch.cat(images))
            loss, metrics_list = loss_per_batch(model, raw, targets)
            loss.backward()
            norms = [p.grad.detach().abs().sum() for p in reg_params if p.grad is not None]
            if not norms:
                raise RuntimeError('regressor gradients missing')
            reg_count += (torch.stack(norms).sum() > 0).to(torch.int64)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            accumulated_norm += norm.detach()
            accumulated_loss += loss.detach() * len(group)
            for metrics in metrics_list:
                for key in ('positive_points', 'matched_GT_count', 'matched_small_GT_count'):
                    sums[key] += metrics[key]
            step = (epoch - 1) * STEPS_PER_EPOCH + updates + 1
            lr = lr_for_step(step)
            for pg in optimizer.param_groups: pg['lr'] = lr
            optimizer.step()
            updates += 1
            if args.probe_steps and updates >= args.probe_steps:
                if not finite_parameters(model): raise RuntimeError('nonfinite parameter')
                atomic_json(args.out / 'probe.json', {'arm':args.arm, 'source_epoch':start, 'epoch':epoch, 'steps':updates, 'images':sum(len(order[i:i+BATCH]) for i in range(0, updates*BATCH, BATCH)), 'elapsed_seconds':time.perf_counter()-started, 'mean_loss':float(accumulated_loss) / (updates * BATCH), 'regressor_nonzero_gradient_steps':int(reg_count), 'source_checkpoint_sha256':file_sha256(resume_path), 'identity':identity})
                return
            if updates % 32 == 0 or updates == STEPS_PER_EPOCH:
                if not finite_parameters(model): raise RuntimeError('nonfinite parameter')
                atomic_json(args.out / 'status.json', {'arm': args.arm, 'epoch': epoch, 'step': updates,
                    'steps_per_epoch': STEPS_PER_EPOCH, 'committed_epoch': epoch-1,
                    'elapsed_seconds': time.perf_counter()-started, 'gpu_uuid': identity['gpu_uuid']})
        sums['loss'] = float(accumulated_loss)
        grad_total = float(accumulated_norm)
        regressor_nonzero_gradient_steps = int(reg_count)
        if updates != STEPS_PER_EPOCH or len(order[-3:]) != 3:
            raise RuntimeError('epoch step count mismatch')
        row = {'epoch':epoch, 'updates':updates, 'total_updates':epoch*STEPS_PER_EPOCH,
               'images':len(order), 'tail_batch':len(order) % BATCH, 'order_flip_sha256':order_sha,
               'mean_loss':sums['loss']/len(order), 'positive_points':sums['positive_points'],
               'matched_GT_count':sums['matched_GT_count'], 'matched_small_GT_count':sums['matched_small_GT_count'],
               'mean_gradient_norm':grad_total/updates, 'regressor_nonzero_gradient_steps':regressor_nonzero_gradient_steps, 'lr_final':lr,
               'peak_allocated_bytes':torch.cuda.max_memory_allocated(args.device),
               'peak_reserved_bytes':torch.cuda.max_memory_reserved(args.device),
               'elapsed_seconds':time.perf_counter()-started, 'gpu_uuid':identity['gpu_uuid']}
        append_json(log, row)
        save(epoch)
        if epoch % 3 == 0:
            save_atomic(args.out / f'weights_e{epoch:03}.pt', {'model':model.state_dict(),'arm':args.arm,'epoch':epoch,'identity':identity})
            eval_epoch(model, val, args.arm, epoch, args.out, args.device, identity)
        atomic_json(args.out / 'status.json', {'arm':args.arm, 'epoch':epoch, 'committed_epoch':epoch,
                    'status':'completed_epoch', 'updates':epoch*STEPS_PER_EPOCH})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm', choices=ARMS, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--init', type=Path, required=True)
    p.add_argument('--until', type=int, required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--resume-from', type=Path)
    p.add_argument('--source-log', type=Path)
    p.add_argument('--probe-steps', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    if args.resume_from and not args.resume: p.error('--resume-from requires --resume')
    if args.probe_steps < 0 or args.probe_steps >= STEPS_PER_EPOCH: p.error('invalid --probe-steps')
    if args.until < 1:
        p.error('--until must be positive')
    if torch.device(args.device).type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8', ':16:8'):
        raise RuntimeError('set CUBLAS_WORKSPACE_CONFIG=:4096:8')
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == '__main__':
    main()
