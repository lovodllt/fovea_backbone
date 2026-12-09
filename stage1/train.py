"""Stage 1 Gate0, common warm-up, branch training and prediction export."""
import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from data import DetectionData, preprocess
from model import Detector as Model

from project_config import SEED
ARMS = ('dense', 'static', 'continuous', 'event')


def file_sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def state_sha(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def schedule(dataset, epochs):
    generator = torch.Generator().manual_seed(SEED)
    sequence = []
    for _ in range(epochs):
        indices = torch.randperm(len(dataset), generator=generator).tolist()
        flips = (torch.rand(len(dataset), generator=generator) < .5).tolist()
        sequence.extend((index, flip) for index, flip in zip(indices, flips))
    return sequence


def schedule_sha(dataset, sequence):
    encoded = [[dataset.rows[i]['id'], flip] for i, flip in sequence]
    return hashlib.sha256(json.dumps(encoded, separators=(',', ':')).encode()).hexdigest()


def rate(step, total):
    if step <= 16:
        return .0003 * step / 16
    return .0003 * (.1 + .9 * .5 * (1 + math.cos(math.pi * (step - 16) / (total - 16))))


def save_atomic(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)


def append(path, row):
    with path.open('a', encoding='utf8') as handle:
        handle.write(json.dumps(row, allow_nan=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def gradient_report(model):
    pairs = [(name, parameter) for name, parameter in model.named_parameters() if parameter.grad is not None]
    if not pairs:
        raise RuntimeError('missing gradients')
    values = torch.stack([p.grad.detach().float().norm() for _, p in pairs]).cpu().tolist()
    norms = dict(zip((name for name, _ in pairs), values))
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError('nonfinite gradients')
    return norms


def finite_parameters(model):
    checks = [torch.isfinite(p).all() for p in model.parameters()]
    return bool(torch.stack(checks).all().item())


def truncate_log(path, committed):
    if not path.exists():
        if committed:
            raise ValueError('missing training log for checkpoint')
        return
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    retained = [row for row in rows if row['update'] <= committed]
    if [row['update'] for row in retained] != list(range(1, committed + 1)):
        raise ValueError('training log missing committed steps')
    tmp = path.with_suffix('.jsonl.tmp')
    with tmp.open('w', encoding='utf8') as handle:
        for row in retained:
            handle.write(json.dumps(row, allow_nan=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def selected_gpu_uuid(device):
    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    token = visible.split(',')[index].strip() if visible else str(index)
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader,nounits'], text=True).splitlines()
    mapping = [tuple(part.strip() for part in row.split(',', 1)) for row in rows]
    matches = [uuid for physical, uuid in mapping if token == physical or uuid.startswith(token)]
    if len(matches) != 1:
        raise RuntimeError('cannot uniquely resolve selected GPU UUID')
    return matches[0]


def run_train(args):
    seed_everything()
    dataset = DetectionData(args.data, 'train', training=True)
    total = 128 if args.command == 'warm' else 384
    arm = 'warm' if args.command == 'warm' else args.arm
    sequence = schedule(dataset, total // 128)
    order_sha = schedule_sha(dataset, sequence)
    model = Model(arm).to(args.device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.05)
    checkpoint_path = args.out / f'{arm}_last.pt'
    log_path = args.out / f'{arm}_train.jsonl'
    start = 0
    gpu_uuid = selected_gpu_uuid(args.device)
    if args.resume:
        saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        if saved['arm'] != arm or saved['schedule_sha256'] != order_sha:
            raise ValueError('resume arm or sample order mismatch')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        random.setstate(saved['python_rng'])
        np.random.set_state(saved['numpy_rng'])
        start = saved['updates']
        truncate_log(log_path, start)
        initial_sha = saved['initial_sha256']
        initial_file_sha = saved['initial_file_sha256']
    else:
        if checkpoint_path.exists() or log_path.exists():
            raise FileExistsError('existing run; use --resume')
        if args.command == 'fit':
            if not args.init:
                raise ValueError('fit requires --init warm checkpoint')
            source = torch.load(args.init, map_location='cpu', weights_only=False)
            if source['arm'] != 'warm' or source['updates'] != 128:
                raise ValueError('initial checkpoint must be completed 128-step warm run')
            model.load_state_dict(source['model'], strict=True)
            initial_file_sha = file_sha(args.init)
        else:
            initial_file_sha = None
        initial_sha = state_sha(model.state_dict())
        save_atomic(checkpoint_path, {'model': model.state_dict(), 'arm': arm, 'updates': 0,
                    'optimizer': optimizer.state_dict(), 'torch_rng': torch.get_rng_state(),
                    'cuda_rng': torch.cuda.get_rng_state_all(), 'python_rng': random.getstate(),
                    'numpy_rng': np.random.get_state(), 'schedule_sha256': order_sha,
                    'initial_sha256': initial_sha, 'initial_file_sha256': initial_file_sha})
    for step in range(start, total):
        step_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats(args.device)
        records = []
        for index, flip in sequence[step * 4:(step + 1) * 4]:
            rgb, target = dataset[(index, flip)]
            image = preprocess(rgb, args.device)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                raw, _ = model(image)
            loss, metrics = model.head.loss(raw, target)
            if not torch.isfinite(loss):
                raise RuntimeError('nonfinite loss; step not applied')
            (loss / 4).backward()
            records.append({'id': target['id'], 'flip': flip, 'loss': float(loss.detach()), **metrics})
        norms = gradient_report(model)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        lr = rate(step + 1, total)
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.step()
        if not finite_parameters(model):
            raise RuntimeError('nonfinite weights after optimizer update')
        saved = {'model': model.state_dict(), 'arm': arm, 'updates': step + 1,
                 'optimizer': optimizer.state_dict(), 'torch_rng': torch.get_rng_state(),
                 'cuda_rng': torch.cuda.get_rng_state_all(), 'python_rng': random.getstate(),
                 'numpy_rng': np.random.get_state(), 'schedule_sha256': order_sha,
                 'initial_sha256': initial_sha, 'initial_file_sha256': initial_file_sha}
        append(log_path, {'update': step + 1, 'lr': lr, 'samples': records,
                          'gradient_norm': float(norm), 'gradient_parameter_count': len(norms),
                          'allocated_peak_bytes': torch.cuda.max_memory_allocated(args.device),
                          'reserved_peak_bytes': torch.cuda.max_memory_reserved(args.device),
                          'elapsed_seconds': time.perf_counter() - step_start,
                          'gpu_uuid': gpu_uuid,
                          'schedule_sha256': order_sha, 'initial_sha256': initial_sha})
        if (step + 1) % 32 == 0 or step + 1 == total:
            save_atomic(checkpoint_path, saved)
    print(json.dumps({'arm': arm, 'updates': total, 'checkpoint': str(checkpoint_path),
                      'checkpoint_sha256': file_sha(checkpoint_path), 'initial_sha256': initial_sha,
                      'schedule_sha256': order_sha}), flush=True)


def diagnostics(info, target, arm):
    indices = info['indices'][0]
    valid = info['valid'][0].bool()
    gh, gw = info['grid_hw']
    boxes = target['boxes'][target['small']].to(indices.device)
    center = (boxes[:, :2] + boxes[:, 2:]) / 2
    gx = (center[:, 0] / 16).floor().long().clamp(0, gw - 1)
    gy = (center[:, 1] / 16).floor().long().clamp(0, gh - 1)
    hit = torch.isin(gy * gw + gx, indices[valid]).sum()
    result = {'hit': int(hit), 'total': int(len(boxes)), 'valid_slots': int(valid.sum()),
              'grid_hw': [gh, gw], 'message_kind': 'thresholded_spike' if arm == 'event' else ('smooth_continuous' if arm == 'continuous' else 'unthresholded_control'), 'events': {}}
    for name in ('events_step1', 'events_step2', 'events_step3'):
        value = info[name][0]
        if name != 'events_step3' and value.shape[0] == gh * gw:
            value = value[indices]
        if value.shape[0] != len(valid):
            raise ValueError(f'{name} does not match full grid or selected slots')
        value = value[valid]
        result['events'][name] = {'nonzero': int(torch.count_nonzero(value)), 'elements': value.numel(),
                                  'silent_tiles': int((value.reshape(len(value), -1) == 0).all(1).sum()) if len(value) else 0}
    return result


def run_gate(args):
    seed_everything()
    dataset = DetectionData(args.data, 'train', training=True)
    selected = schedule(dataset, 1)[:4]
    for arm in ARMS:
        seed_everything()
        model = Model(arm).to(args.device).train()
        records = []
        for index, flip in selected:
            rgb, target = dataset[(index, flip)]
            image = preprocess(rgb, args.device)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                raw, info = model(image)
            loss, metrics = model.head.loss(raw, target)
            if not torch.isfinite(loss):
                raise RuntimeError('nonfinite gate loss')
            (loss / 4).backward()
            diag = diagnostics(info, target, arm)
            records.append({'id': target['id'], 'flip': flip, 'loss': float(loss.detach()),
                            **metrics, 'diagnostics': diag,
                            'output_shapes': [{key: list(value.shape) for key, value in level.items()} for level in raw]})
        norms = gradient_report(model)
        feedback = {key: value for key, value in norms.items() if 'feedback_head' in key}
        row = {'arm': arm, 'samples': records, 'feedback_grad_norms': feedback,
               'feedback_grad_fraction_of_total_l2': (math.sqrt(sum(v * v for v in feedback.values())) / max(math.sqrt(sum(v * v for v in norms.values())), 1e-30)),
               'active_parameter_count': len(norms),
               'active_parameter_elements': sum(p.numel() for p in model.parameters() if p.grad is not None),
               'parameter_elements': sum(p.numel() for p in model.parameters())}
        append(args.out / 'gate.jsonl', row)
        if sum(item['positive_points'] for item in records) == 0:
            raise RuntimeError('gate batch has no positive points')
        if arm == 'event' and (any(item['diagnostics']['valid_slots'] != 256 for item in records)
                               or not any(item['diagnostics']['events']['events_step3']['nonzero'] for item in records)
                               or not any(v > 0 for v in feedback.values())):
            raise RuntimeError('event gate: valid slots, third event or feedback gradient failed')
        del model, raw, info, loss
        torch.cuda.empty_cache()


def run_eval(args):
    seed_everything()
    dataset = DetectionData(args.data, 'val')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if checkpoint['arm'] != args.arm or checkpoint['updates'] != 384:
        raise ValueError('eval requires final matching 384-step checkpoint')
    model = Model(args.arm).to(args.device).eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    predictions, coverage, telemetry = {}, {}, {}
    with torch.inference_mode():
        for i in range(len(dataset)):
            rgb, target = dataset[i]
            image = preprocess(rgb, args.device)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                raw, info = model(image)
            result = model.head.predict(raw, target['original_hw'])
            boxes = result['boxes'].clone()
            boxes[:, 2:] -= boxes[:, :2]
            predictions[target['id']] = [[*box, score, label] for box, score, label in
                                          zip(boxes.tolist(), result['scores'].tolist(), result['labels'].tolist())]
            d = diagnostics(info, target, args.arm)
            coverage[target['id']] = {'hit': d['hit'], 'total': d['total']}
            telemetry[target['id']] = d
    for name, value in (('pred', predictions), ('cov', coverage), ('telemetry', telemetry)):
        path = args.out / f'{name}_{args.arm}.json'
        if path.exists():
            raise FileExistsError(path)
        path.write_text(json.dumps(value, allow_nan=False), encoding='utf8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('gate', 'warm', 'fit', 'eval'))
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--arm', choices=ARMS)
    p.add_argument('--init', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.command in ('fit', 'eval') and not args.arm:
        p.error('--arm required')
    if args.command == 'eval' and not args.checkpoint:
        p.error('--checkpoint required')
    if torch.device(args.device).type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8', ':16:8'):
        raise RuntimeError('set CUBLAS_WORKSPACE_CONFIG=:4096:8 before launch')
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    {'gate': run_gate, 'warm': run_train, 'fit': run_train, 'eval': run_eval}[args.command](args)


if __name__ == '__main__':
    main()
