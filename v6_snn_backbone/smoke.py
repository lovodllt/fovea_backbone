"""V6 single-GPU video smoke, no training; no speed verdict on failed checks.

Example: PYTHONPATH=work/fovea_backbone python -m v6_snn_backbone.smoke
 --pairs work/fovea_backbone/video_readiness/assets/visdrone_vid_val/sample_pairs.json
 --checkpoint PATH --official-weights PATH --output /tmp/v6_smoke.json
The 21 entries must each contain two distinct, consecutive source frames.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .model import Model


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def pairs_from_manifest(path):
    data = json.loads(path.read_text())
    rows = []
    for pair in data['pairs']:
        frames = pair['frames']
        if len(frames) != 2 or frames[1]['frame_index'] != frames[0]['frame_index'] + 1:
            raise ValueError('each pair must contain two consecutive source frames')
        paths = [path.parent / item['path'] for item in frames]
        for p, item in zip(paths, frames):
            if not p.is_file() or digest(p) != item['sha256']:
                raise ValueError('missing or changed source image: ' + str(p))
        if paths[0] == paths[1] or frames[0]['sha256'] == frames[1]['sha256']:
            raise ValueError('repeated image cannot represent a video pair')
        rows.append((pair['sequence'], frames[0]['frame_index'], paths))
    return rows


def clone_tree(value, memo=None):
    if memo is None:
        memo = {}
    if isinstance(value, dict):
        return {k: clone_tree(v, memo) for k, v in value.items()}
    if torch.is_tensor(value):
        key = id(value)
        if key not in memo:
            memo[key] = value.clone()
        return memo[key]
    return value


def copy_tree(destination, source, seen=None):
    if seen is None:
        seen = set()
    for key, value in destination.items():
        other = source[key]
        if isinstance(value, dict):
            copy_tree(value, other, seen)
        elif torch.is_tensor(value) and value is not other:
            pair = (id(value), id(other))
            if pair not in seen:
                value.copy_(other)
                seen.add(pair)



def tree_maxdiff(a, b):
    differences = []
    for key, value in a.items():
        if isinstance(value, dict):
            differences.append(tree_maxdiff(value, b[key]))
        elif torch.is_tensor(value):
            if value.shape != b[key].shape:
                return float('inf')
            if not value.numel():
                continue
            if value.dtype == torch.bool:
                differences.append(float(not torch.equal(value, b[key])))
            else:
                differences.append((value.float() - b[key].float()).abs().max().item())
    return max(differences, default=0.0)

def percentile(rows):
    if not rows:
        return None
    a = np.asarray(rows, dtype=np.float64)
    return {'n': len(rows), 'p50_ms': float(np.percentile(a, 50)),
            'p95_ms': float(np.percentile(a, 95)), 'samples_ms': a.tolist()}


def synchronized_time(device, fn):
    torch.cuda.synchronize(device)
    t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize(device)
    return (time.perf_counter() - t) * 1000, out


@contextmanager
def stream_state_writes(model, enabled=True):
    """Allow graph-owned shallow and prediction buffers to receive active writes."""
    if not enabled:
        yield
        return
    old_shallow = getattr(model.shallow, '_direct_graph_write', False)
    old_predictions = model._zero_mutable_cache
    model.shallow._direct_graph_write = True
    model._zero_mutable_cache = True
    try:
        yield
    finally:
        model.shallow._direct_graph_write = old_shallow
        model._zero_mutable_cache = old_predictions


def capture(model, image, state, preview_buffer, rect, decode, bucket, *,
            pass_rect=False, host_capacity=None, direct_shallow=False):
    """Each graph shares the same preallocated state/input addresses.

    Replay updates state buffers in graph. The caller may reset them before a
    comparison, and must synchronize when changing frames or dispatching.
    """
    stream = torch.cuda.Stream(device=image.device)
    kwargs = {'valid_rects': rect} if pass_rect else {}
    if host_capacity is not None:
        kwargs['host_capacity'] = host_capacity
    stream.wait_stream(torch.cuda.current_stream(image.device))
    with torch.cuda.stream(stream):
        for _ in range(2):
            raw, new_state, _ = model.step(image, state, bucket, preview=preview_buffer, **kwargs)
            _ = decode(raw, rect)
            del new_state
    torch.cuda.current_stream(image.device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with stream_state_writes(model,direct_shallow):
        with torch.cuda.graph(graph):
            raw, new_state, info = model.step(image, state, bucket, preview=preview_buffer, **kwargs)
            candidates = decode(raw, rect)
            copy_tree(state, new_state)
    return graph, candidates, info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs', required=True, type=Path)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--checkpoint-sha256', required=True)
    p.add_argument('--official-weights', type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--theta', type=float, default=.05)
    p.add_argument('--repeats', type=int, default=2)
    args = p.parse_args()
    report = {'status': 'incomplete', 'phase': 'input', 'pairs_manifest': str(args.pairs),
              'checkpoint': str(args.checkpoint), 'theta': args.theta,
              'caveat': 'Untrained V6 head: throughput is not detection quality; NMS loads may differ.',
              'math_independent_deep_reference': 'pending',
              'graph_cross_bucket_state_parity': 'not yet verified', 'cases': [], 'errors': []}
    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_suffix(args.output.suffix + '.tmp')
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        tmp.replace(args.output)
    save()
    try:
        if not torch.cuda.is_available() or not args.device.startswith('cuda'):
            raise RuntimeError('This measurement requires one CUDA device')
        if digest(args.checkpoint) != args.checkpoint_sha256:
            raise ValueError('Full-high file SHA mismatch')
        pairs = pairs_from_manifest(args.pairs)
        spec = json.loads(args.pairs.read_text())['pairs']
        if len(pairs) != 21 or len(spec) != 21:
            raise ValueError('requires exactly 21 fixed pairs')
        calibration_pairs = [pair for pair, item in zip(pairs, spec) if abs(item['fraction'] - .1) < 1e-9]
        holdout_pairs = [pair for pair, item in zip(pairs, spec) if abs(item['fraction'] - .1) >= 1e-9]
        if len(calibration_pairs) != 7 or len({p[0] for p in calibration_pairs}) != 7 or len(holdout_pairs) != 14:
            raise ValueError('expected 7 one-per-source calibration pairs and 14 held-out pairs')
        from v3.data import eval_geometry, prepare_rgb
        from v4.detector import Detector
        from v4.decode import topk_static, materialize_static, postprocess_candidates
        device = torch.device(args.device)
        torch.set_num_threads(1)
        ck = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        ident = ck['identity']
        if ck['epoch'] != 12 or ident['arm'] != 'full_high':
            raise ValueError('expected Full-high E12 checkpoint')
        full = Detector('full_high', ident['width'], ident['k'], args.official_weights)
        full.load_state_dict(ck['model'], strict=True)
        full.to(device).eval()
        torch.manual_seed(215)
        model = Model(theta=args.theta).to(device).eval()
        report.update({'phase': 'video', 'device': str(device), 'gpu': torch.cuda.get_device_name(device),
                       'full_high_checkpoint_sha256': digest(args.checkpoint), 'pairs': len(pairs),
                       'threshold_interpretation': 'fixed base theta with prior-frame heat adjustment',
                       'model_sha256': digest(Path(__file__).with_name('model.py')),
                       'shallow_sha256': digest(Path(__file__).with_name('shallow.py')),
                       'smoke_sha256': digest(Path(__file__)),
                       'batch': 1, 'dtype': 'BF16 autocast', 'scope': 'decoded host RGB through CPU boxes',
                       'denominator': 'all physical 32px tiles in padded input; expected 2040 at 1088x1920'})
        save()
        # Reuse the previously locked threshold; do not recalibrate for this
        # candidate. Calibration pairs remain excluded from held-out timing.
        theta = 0.07198678702116013
        model.theta = theta
        model.shallow.theta = theta
        report['theta'] = theta
        report['calibration'] = {'selection':'previously locked seven-pair calibration',
            'theta':theta, 'held_out_pairs':len(holdout_pairs),
            'note':'fixed value from V2; not recalibrated on this candidate'}
        report['phase'] = 'locked_threshold'
        save()
        # Fixed center crop from the first real adjacent pair. This check has
        # no training and does not select crops according to model scores.
        from .deep_reference import check as check_deep
        sample0 = np.asarray(Image.open(pairs[0][2][0]).convert('RGB')).copy()
        sample1 = np.asarray(Image.open(pairs[0][2][1]).convert('RGB')).copy()
        sample_geometry = eval_geometry(sample0.shape[:2], (1080, 1920))
        with torch.no_grad():
            sample_a = prepare_rgb(torch.from_numpy(sample0).to(device), sample_geometry)
            sample_b = prepare_rgb(torch.from_numpy(sample1).to(device), sample_geometry)
        h, w = sample_a.shape[-2:]
        y, x = ((h - 128) // 2 // 32) * 32, ((w - 128) // 2 // 32) * 32
        sample_a = sample_a[..., y:y+128, x:x+128]
        sample_b = sample_b[..., y:y+128, x:x+128]
        report['phase'] = 'independent_deep_math'
        report['math_reference_sha256'] = digest(Path(__file__).with_name('deep_reference.py'))
        report['math_reference_base_sha256'] = digest(Path(__file__).with_name('deep_reference.py'))
        save()
        checks = {}
        for dtype in (torch.float64, torch.float32):
            checks[str(dtype)] = check_deep(model, sample_a, sample_b, bucket=64, dtype=dtype)
        report['independent_deep_math'] = {'source_sequence': calibration_pairs[0][0], 'first_index': calibration_pairs[0][1],
                                           'fixed_crop_yxhw': [y, x, 128, 128], 'checks': checks}
        if not all(item.get('passed', False) for item in checks.values()):
            raise RuntimeError('independent deep output/gradient reference failed or has no active tile')
        report['math_independent_deep_reference'] = 'passed'
        save()
        measurements = {'v6_all_complete_with_fallback': [], 'v6_complete': [], 'v6_overflow_fallback': [], 'full_high': [], 'preview': [], 'route_plus_host_sync': [], 'fast_1_16': []}
        fixed = {str(x): [] for x in (0, 64, 128, 256, 512)}
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            # All samples use the same padded network geometry; mutable buffers
            # are updated in place before replay, including valid image rectangle.
            first_rgb = np.asarray(Image.open(pairs[0][2][0]).convert('RGB')).copy()
            first_geom = eval_geometry(first_rgb.shape[:2], (1080, 1920))
            static_image = prepare_rgb(torch.from_numpy(first_rgb).to(device), first_geom)
            rect = torch.tensor([first_geom.valid_rect], device=device, dtype=torch.float32)
            _, initial, _ = model.step(static_image, None, 512)
            graph_state = clone_tree(initial)
            preview_buffer = clone_tree(model.route_preview(static_image, graph_state))
            graphs = {}
            for bucket in (0, 64, 128, 256, 512):
                copy_tree(graph_state, initial)
                graphs[bucket] = capture(model, static_image, graph_state, preview_buffer, rect, topk_static, bucket)
            # Full-high shares exactly the candidate and CPU postprocessing boundary.
            side = torch.cuda.Stream(device=device)
            side.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side):
                for _ in range(2):
                    full_raw, _ = full(static_image, rect)
                    _ = topk_static(full_raw, rect)
            torch.cuda.current_stream(device).wait_stream(side)
            full_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(full_graph):
                full_raw, _ = full(static_image, rect)
                full_candidates = topk_static(full_raw, rect)
            report['graph_capture_count'] = {'v6': 5, 'full_high': 1}
            report['network_hw'] = list(static_image.shape[-2:])
            report['phase'] = 'contract_checks'
            copy_tree(graph_state, initial)
            hooks = {name: 0 for name in ('shallow1', 'shallow2', 'self16', 'cross16', 'self32', 'cross32')}
            modules = {'shallow1': model.shallow.conv1, 'shallow2': model.shallow.conv2,
                       'self16': model.self16, 'cross16': model.cross16,
                       'self32': model.self32, 'cross32': model.cross32}
            handles = []
            for name, module in modules.items():
                def record(_module, _inputs, _output, name=name):
                    hooks[name] += 1
                handles.append(module.register_forward_hook(record))
            stationary = clone_tree(initial)
            max_drift = 0.0
            event_count = 0
            for _ in range(32):
                _, new, info0 = model.step(static_image, stationary, 0)
                event_count += int(info0['active_count'].item())
                max_drift = max(max_drift, (new['memory16'] - stationary['memory16']).abs().max().item(),
                                (new['memory32'] - stationary['memory32']).abs().max().item())
                stationary = new
            for handle in handles:
                handle.remove()
            if any(hooks.values()) or event_count or max_drift:
                raise RuntimeError('static 32-frame K0 silence or deep skip failed')
            report['static_32'] = {'active_events': event_count, 'max_memory_drift': max_drift,
                                   'module_calls': hooks}
            # Use the actual next frame: static-frame parity alone tests only padding.
            second_rgb = np.asarray(Image.open(pairs[0][2][1]).convert('RGB')).copy()
            static_image.copy_(prepare_rgb(torch.from_numpy(second_rgb).to(device), first_geom))
            copy_tree(preview_buffer, model.route_preview(static_image, initial))
            parity = {}
            for bkt, (graph, graph_candidates, _) in graphs.items():
                copy_tree(graph_state, initial)
                expected_raw, expected_state, _ = model.step(static_image, initial, bkt)
                expected_candidates = topk_static(expected_raw, rect)
                graph.replay()
                torch.cuda.synchronize(device)
                maxdiff = tree_maxdiff(graph_state, expected_state)
                valid_equal = all(torch.equal(a['valid'], b['valid']) and torch.equal(a['labels'], b['labels']) and torch.equal(a['canonical_ids'], b['canonical_ids']) for a, b in zip(graph_candidates, expected_candidates))
                candidate_diff = max((a['boxes'] - b['boxes']).abs().max().item() for a, b in zip(graph_candidates, expected_candidates))
                if maxdiff > 1e-4 or candidate_diff > 1e-3 or not valid_equal:
                    raise RuntimeError(f'graph/eager parity failed bucket {bkt}: {maxdiff}, valid={valid_equal}')
                parity[str(bkt)] = {'max_abs_state': maxdiff, 'max_abs_candidate_box': candidate_diff, 'candidate_identity_equal': valid_equal}
            report['graph_cross_bucket_state_parity'] = parity
            copy_tree(graph_state, initial)
            eager_state = clone_tree(initial)
            cross_replay = []
            for bkt in (64, 128, 256):
                current_preview = model.route_preview(static_image, eager_state)
                _, eager_state, _ = model.step(static_image, eager_state, bkt, preview=current_preview)
                copy_tree(preview_buffer, current_preview)
                graphs[bkt][0].replay()
                torch.cuda.synchronize(device)
                err = tree_maxdiff(graph_state, eager_state)
                cross_replay.append({'bucket': bkt, 'max_state_abs': err})
                if err > 1e-4:
                    raise RuntimeError(f'cross-bucket persistent state mismatch: {err}')
            report['cross_bucket_persistent_replay'] = cross_replay
            eager_full, _ = full(static_image, rect)
            eager_candidates = topk_static(eager_full, rect)
            full_graph.replay()
            torch.cuda.synchronize(device)
            full_err = max((a['scores'] - b['scores']).abs().max().item() for a, b in zip(full_candidates, eager_candidates))
            full_valid = all(torch.equal(a['valid'], b['valid']) and torch.equal(a['labels'], b['labels'])
                             for a, b in zip(full_candidates, eager_candidates))
            if full_err > 1e-4 or not full_valid:
                raise RuntimeError(f'Full-high graph/eager candidates failed: {full_err}')
            report['full_graph_eager'] = {'max_score_abs': full_err, 'valid_and_labels_equal': full_valid}
            report['phase'] = 'video'
            save()
            for repeat in range(args.repeats):
                # Reverse pair traversal in alternating passes to expose order bias.
                ordered = holdout_pairs if repeat % 2 == 0 else reversed(holdout_pairs)
                for sequence, index, paths in ordered:
                    rgbs = [np.asarray(Image.open(path).convert('RGB')).copy() for path in paths]
                    geom = eval_geometry(rgbs[0].shape[:2], (1080, 1920))
                    if rgbs[0].shape != rgbs[1].shape:
                        raise ValueError('resolution changes within source pair')
                    frame0 = prepare_rgb(torch.from_numpy(rgbs[0]).to(device), geom)
                    if frame0.shape != static_image.shape:
                        raise ValueError('unexpected padded geometry; needs separate graph')
                    rect.copy_(torch.tensor([geom.valid_rect], device=device, dtype=torch.float32))
                    _, cold_state, _ = model.step(frame0, None, 512)
                    copy_tree(graph_state, cold_state)
                    frame1 = prepare_rgb(torch.from_numpy(rgbs[1]).to(device), geom)
                    static_image.copy_(frame1)
                    fast_ms, fast = synchronized_time(device, lambda: model.fast_step(static_image, graph_state))
                    preview_ms, preview = synchronized_time(device, lambda: model.route_preview(static_image, graph_state))
                    measurements['fast_1_16'].append(fast_ms)
                    measurements['preview'].append(preview_ms)
                    route_host_ms, _ = synchronized_time(device, lambda: int(model.route_preview(static_image, graph_state)['active_count'].item()))
                    measurements['route_plus_host_sync'].append(route_host_ms)
                    copy_tree(preview_buffer, preview)
                    count = int(preview['active_count'].item())
                    # All five graphs are measured against the same cold state. A
                    # truncated fixed bucket is diagnostic only, excluded from
                    # automatic end-to-end aggregate.
                    bucket_samples = {}
                    for fixed_bucket, (graph, candidates, info) in graphs.items():
                        copy_tree(graph_state, cold_state)
                        elapsed, _ = synchronized_time(device, graph.replay)
                        dropped = int(info['dropped'].item())
                        bucket_samples[str(fixed_bucket)] = {'graph_ms': elapsed, 'dropped': dropped,
                                                             'executed_slots': min(fixed_bucket, int(preview['active'].numel()))}
                        fixed[str(fixed_bucket)].append(elapsed)
                    copy_tree(graph_state, cold_state)
                    def v6_online():
                        xx = prepare_rgb(torch.from_numpy(rgbs[1]).to(device), geom)
                        static_image.copy_(xx)
                        route = model.route_preview(static_image, graph_state)
                        copy_tree(preview_buffer, route)
                        active_count = int(route['active_count'].item())
                        chosen = next((v for v in (0,64,128,256,512) if active_count <= v), None)
                        if chosen is None:
                            raw, new, info = model.step(static_image, graph_state, None, preview=route, host_capacity=active_count)
                            candidates = topk_static(raw, rect)
                            copy_tree(graph_state, new)
                        else:
                            graph, candidates, info = graphs[chosen]
                            graph.replay()
                        pred = postprocess_candidates(materialize_static(candidates), [geom])[0]
                        return chosen, active_count, info, candidates, pred
                    def full_online():
                        xx = prepare_rgb(torch.from_numpy(rgbs[1]).to(device), geom)
                        static_image.copy_(xx)
                        full_graph.replay()
                        pred = postprocess_candidates(materialize_static(full_candidates), [geom])[0]
                        return full_candidates, pred
                    if repeat % 2 == 0:
                        v6_ms, (chosen, active, info, cand, pred) = synchronized_time(device, v6_online)
                        full_ms, (fcand, fpred) = synchronized_time(device, full_online)
                    else:
                        full_ms, (fcand, fpred) = synchronized_time(device, full_online)
                        v6_ms, (chosen, active, info, cand, pred) = synchronized_time(device, v6_online)
                    overflow = int(info['dropped'].item())
                    if overflow:
                        raise RuntimeError('selected path dropped active tiles')
                    target = 'v6_overflow_fallback' if chosen is None else 'v6_complete'
                    measurements[target].append(v6_ms)
                    measurements['v6_all_complete_with_fallback'].append(v6_ms)
                    measurements['full_high'].append(full_ms)
                    # Measure the identical Full-high candidate workload twice;
                    # this isolates the common postprocessing boundary and does
                    # not replace either actual end-to-end result.
                    ref_decode_a, _ = synchronized_time(device, lambda: postprocess_candidates(materialize_static(fcand), [geom])[0])
                    ref_decode_b, _ = synchronized_time(device, lambda: postprocess_candidates(materialize_static(fcand), [geom])[0])
                    report['cases'].append({'sequence': sequence, 'frame0': index, 'frame1': index+1,
                        'repeat': repeat, 'active': active, 'tiles': int(preview['active'].numel()),
                        'bucket': chosen, 'overflow_exact_active_pack': chosen is None, 'fallback_kind':'eager_exact_active_pack' if chosen is None else None, 'executed_slots':info['executed_slots'], 'dropped': overflow,
                        'estimated_shift_index': int(preview['shift_index'].item()),
                        'v6_ms': v6_ms, 'full_high_ms': full_ms, 'fixed_buckets': bucket_samples,
                        'same_full_candidates_decode_ms': [ref_decode_a, ref_decode_b],
                        'v6_candidates': sum(int(c['valid'].sum().item()) for c in cand),
                        'full_candidates': sum(int(c['valid'].sum().item()) for c in fcand),
                        'v6_output_boxes': len(pred['boxes']), 'full_output_boxes': len(fpred['boxes'])})
                    save()
        report['measurements'] = {k: percentile(v) for k, v in measurements.items()}
        v6_summary = report['measurements']['v6_all_complete_with_fallback']
        full_summary = report['measurements']['full_high']
        report['full_high_over_v6_ratio'] = {k: full_summary[k] / v6_summary[k] for k in ('p50_ms', 'p95_ms')}
        report['activity_summary'] = {'real_frame_pairs': len(report['cases']),
            'nonzero_pair_count': sum(c['active'] > 0 for c in report['cases']),
            'active_tiles_total': sum(c['active'] for c in report['cases']),
            'physical_tiles_total': sum(c['tiles'] for c in report['cases']),
            'fallback_count': sum(c['overflow_exact_active_pack'] for c in report['cases'])}
        activity = report['activity_summary']
        activity['active_fraction'] = activity['active_tiles_total'] / max(1, activity['physical_tiles_total'])
        report['fixed_bucket_graph_only'] = {k: percentile(v) for k, v in fixed.items()}
        subset = [row for row in report['cases'] if .08 <= row['active']/row['tiles'] <= .20]
        by_sequence = {}
        for row in report['cases']:
            name = row['sequence']
            entry = by_sequence.setdefault(name, {'heldout_measurements':0, 'in_band':0})
            entry['heldout_measurements'] += 1
            entry['in_band'] += int(.08 <= row['active']/row['tiles'] <= .20)
        report['heldout_activity_band'] = {'range':[.08,.20], 'selected_measurements':len(subset),
            'selected_unique_pairs':len({(r['sequence'],r['frame0']) for r in subset}),
            'per_sequence':by_sequence,
            'v6_e2e':percentile([r['v6_ms'] for r in subset]),
            'full_high_e2e':percentile([r['full_high_ms'] for r in subset])}
        band = report['heldout_activity_band']
        if subset:
            band['full_high_over_v6'] = {key:band['full_high_e2e'][key]/band['v6_e2e'][key]
                                         for key in ('p50_ms','p95_ms')}
        else:
            band['full_high_over_v6'] = None
        report['scope_limits'] = 'Only 14 held-out genuine pairs enter timing; calibration pairs are excluded. Each genuine pair starts from its own dense first-frame state; no fake concatenated videos. Fixed bucket times are graph only and padded slots execute attention. Equal-load decode values use identical Full-high candidates, separate from end-to-end.'
        report['phase'] = 'complete'
        report['status'] = 'complete'
        report['limitations'] = ['fixed candidate graph includes padded slot work',
            'untrained detector head: equal candidate-load control must accompany total latency',
            'timing reflects only sampled image pairs and selected theta']
    except Exception as exc:
        report['errors'].append({'type': type(exc).__name__, 'message': str(exc), 'phase': report['phase']})
        report['status'] = 'error'
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
