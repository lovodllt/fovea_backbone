"""V6 continuous-video deployment smoke; one fixed CUDA graph per stage/bucket.

PYTHONPATH=work/fovea_backbone python -m v6_snn_backbone.stream_smoke
  --vid-root DATASET_ROOT --checkpoint WEIGHTS --checkpoint-sha256 SHA
  --official-weights PTH --output result.json

Sequence midpoint is selected by sorted source frame index; each of seven clips
contains 64 genuinely consecutive source frames. Output is an atomic progress
receipt, with no accuracy claim for the untrained V6 detector.
"""
import argparse
import inspect
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from project_config import DET_HW, ROUTE_THETA as THETA, SEED, SPEED_TARGET, V61_BUCKETS
from .model import Model
from .smoke import capture, clone_tree, copy_tree, digest, percentile, synchronized_time

BUCKETS = (0, 64, 128, 256, 512)


def choose_sequences(root):
    parent = root / 'sequences' if (root / 'sequences').is_dir() else root
    dirs = sorted(p for p in parent.iterdir() if p.is_dir())
    if len(dirs) != 7:
        raise ValueError(f'expected seven sequence directories, found {len(dirs)}')
    selected = []
    for path in dirs:
        items = sorted((int(p.stem), p) for p in path.iterdir()
                       if p.suffix.lower() in ('.jpg', '.jpeg') and p.stem.isdigit())
        if len(items) < 64 or len({n for n, _ in items}) != len(items):
            raise ValueError(f'{path}: insufficient or duplicate source indices')
        begin = len(items) // 2
        clip = items[begin:begin + 64]
        if len(clip) != 64:
            raise ValueError(f'{path}: fewer than 64 frames from midpoint')
        if any(b[0] != a[0] + 1 for a, b in zip(clip, clip[1:])):
            raise ValueError(f'{path}: selected 64 frames are not consecutive')
        selected.append((path.name, clip))
    return selected


def load_rgb(path):
    with Image.open(path) as img:
        return np.array(img.convert('RGB'), dtype=np.uint8, copy=True)


def counts(candidates):
    return sum(int(c['valid'].sum().item()) for c in candidates)


def add_summary(report):
    rows = report['frames']
    warm = [r for r in rows if not r['cold']]
    eligible = [r for r in warm if .08 <= r['active'] / r['tiles'] <= .20]
    report['summary'] = {'cold_frames': len(rows) - len(warm), 'continuous_frames': len(warm),
        'v6_ms': percentile([r['v6_ms'] for r in warm]),
        'full_ms': percentile([r['full_ms'] for r in warm]),
        'fast_graph_ms': percentile([r['fast_ms'] for r in warm if 'fast_ms' in r]),
        'route_graph_and_host_sync_ms': percentile([r['route_host_ms'] for r in warm if 'route_host_ms' in r]),
        'active_tiles': sum(r['active'] for r in warm), 'total_tiles': sum(r['tiles'] for r in warm),
        'fallback_frames': sum(r['fallback'] for r in warm),
        'in_band': {'frames':len(eligible), 'v6_ms':percentile([r['v6_ms'] for r in eligible]),
                    'full_ms':percentile([r['full_ms'] for r in eligible])},
        'controlled_full_candidates': {'frames':sum('v6_control_ms' in r for r in warm),
            'v6_ms':percentile([r['v6_control_ms'] for r in warm if 'v6_control_ms' in r]),
            'full_ms':percentile([r['full_control_ms'] for r in warm if 'full_control_ms' in r])},
        'per_sequence': {name: {'frames':sum(r['sequence'] == name for r in warm),
            'in_band':sum(r['sequence'] == name for r in eligible),
            'fallback':sum(r['sequence'] == name and r['fallback'] for r in warm)}
            for name in sorted({r['sequence'] for r in rows})}}
    for k in ('all', 'in_band'):
        val = report['summary'] if k == 'all' else report['summary']['in_band']
        if val['v6_ms'] and val['full_ms']:
            val['full_over_v6'] = {p:val['full_ms'][p] / val['v6_ms'][p] for p in ('p50_ms','p95_ms')}
    if report.get('overflow_graphs'):
        over = [r for r in warm if r['fallback']]
        report['summary']['overflow'] = {
            'frames':len(over), 'v6_ms':percentile([r['v6_ms'] for r in over]),
            'full_ms':percentile([r['full_ms'] for r in over]),
            'graph_dispatches':sum(r['fallback_kind']=='cuda_graph' for r in over),
            'max_v6_ms':max((r['v6_ms'] for r in over), default=None),
            'max_full_ms':max((r['full_ms'] for r in over), default=None),
            'v6_slower_same_frame':sum(r['v6_ms']>r['full_ms'] for r in over)}


def main(model_class=Model, *, fixed_bucket_profile=False, configure=None, channels_last=False,
         overflow_graphs=False, architecture=None, audit_video=None, model_options=None, single_graph=False, inspect_buckets=None, failure_profile=None, capture_frame=None, inspect_frame=None, initialize=None, stability_check=None, theta=THETA):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vid-root', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--checkpoint-sha256', required=True)
    p.add_argument('--official-weights', type=Path)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    report = {'status':'incomplete', 'phase':'setup', 'frames':[], 'errors':[],
        'theta':theta, 'theta_source':'locked 7-pair calibration', 'precision':'BF16 autocast',
        'overflow_graphs':overflow_graphs,
        'scope':'decoded host RGB through preprocessing, model, topk, NMS and CPU boxes',
        'disclaimer':'V6 head is untrained; measure equal Full candidate NMS control separately.'}
    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp = args.output.with_suffix(args.output.suffix + '.tmp')
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        temp.replace(args.output)
    save()
    whole = None
    try:
        if not torch.cuda.is_available() or not args.device.startswith('cuda'):
            raise RuntimeError('requires CUDA')
        if digest(args.checkpoint) != args.checkpoint_sha256:
            raise ValueError('checkpoint SHA mismatch')
        seqs = choose_sequences(args.vid_root)
        from v3.data import eval_geometry, prepare_rgb
        from v4.detector import Detector
        from v4.decode import topk_static, materialize_static, postprocess_candidates
        model_topk = topk_static
        if architecture in ("v62", "v7"):
            from .v62_model import topk_static as model_topk
        dev = torch.device(args.device)
        torch.set_num_threads(1)
        ck = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        identity = ck['identity']
        if ck['epoch'] != 12 or identity['arm'] != 'full_high':
            raise ValueError('requires locked Full-high E12')
        full = Detector('full_high', identity['width'], identity['k'], args.official_weights)
        full.load_state_dict(ck['model'], strict=True)
        full.to(dev).eval()
        torch.manual_seed(SEED)
        model = model_class(theta=theta, **(model_options or {})).to(dev).eval()
        if architecture not in ('v61', 'v62', 'v7'):
            raise ValueError('Use the versioned V6 gate entry')
        if initialize is not None:
            initialize(model)
        exact_service = True
        production = model_class is not Model
        if configure is not None:
            configure(model)
            report['deployment_sha256'] = digest(Path(inspect.getfile(configure)))
        if channels_last:
            for network in (full, model):
                network.to(memory_format=torch.channels_last)
        report['channels_last_both'] = channels_last
        report.update({'gpu':torch.cuda.get_device_name(dev), 'checkpoint_sha256':digest(args.checkpoint),
            'model_sha256':digest(Path(inspect.getfile(model_class))),
            'shallow_sha256':digest(Path(inspect.getfile(type(model.shallow)))),
            'script_sha256':digest(Path(__file__)),
            'sequences':[{'name':name,'start':items[0][0],'end':items[-1][0]} for name,items in seqs]})
        from .wide_route import overflow_capacity
        from .zero_runtime import replay_bucket
        from .v61_runtime import capture_buckets
        from .modern_checkpoint import v61_sources

        if architecture in ('v62', 'v7'):
            from .modern_checkpoint import v62_sources

            report['v62_sources'] = v62_sources()
        else:
            report['v61_sources'] = v61_sources()
        report['single_bucket_graph'] = single_graph
        report['component_sample_policy'] = 'first two warm frames per clip, after paired service timing, using their pre-state'
        report['parameters'] = sum(p.numel() for p in model.parameters())
        report['phase'] = 'capture'
        save()
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            sample = load_rgb(seqs[0][1][0][1])
            geom = eval_geometry(sample.shape[:2], DET_HW)
            image = prepare_rgb(torch.from_numpy(sample).to(dev), geom)
            if channels_last:
                image = image.contiguous(memory_format=torch.channels_last)
            rect = torch.tensor([geom.valid_rect], device=dev, dtype=torch.float32)
            kwargs = {'valid_rects': rect} if production else {}
            _, cold, _ = model.step(image, None, 512, **kwargs)
            state = clone_tree(cold)
            side = torch.cuda.Stream(device=dev)
            side.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(side):
                for _ in range(2):
                    _ = model.route_preview(image, state)
                    _ = model.fast_step(image, state)
                    raw, _ = full(image, rect)
                    _ = topk_static(raw, rect)
            torch.cuda.current_stream(dev).wait_stream(side)
            route_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(route_graph):
                route = model.route_preview(image, state)
            fast_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(fast_graph):
                fast = model.fast_step(image, state)
            nt = image.shape[-2]//32*(image.shape[-1]//32)
            limits = getattr(model, "overflow_limits", (768, 1024, 1536))
            overflow_caps = sorted({k for k in (*limits, nt) if 512 < k <= nt}) if overflow_graphs else []
            buckets = {}
            if capture_frame is not None:
                from .v61_runtime import postprocess_graph_candidates
                capacities = (*V61_BUCKETS,*overflow_caps)
                whole = capture_frame(model, image, state, rect, capacities)
                if inspect_frame is not None:
                    report['frame_inspection'] = inspect_frame(
                        model=model, image=image, state=state, cold=cold, rect=rect,
                        whole=whole, next_path=seqs[0][1][1][1], device=dev)
                    report['full_frame_launch_pass'] = report['frame_inspection']['passed']
                copy_tree(state, cold)
            else:
                route_graph.replay()
                buckets = capture_buckets(model,image,state,route,rect,(*BUCKETS,*overflow_caps))
            report['overflow_capacities'] = overflow_caps
            if inspect_buckets is not None:
                report['bucket_inspection'] = inspect_buckets(
                    model=model, image=image, state=state, cold=cold, route=route,
                    route_graph=route_graph, buckets=buckets, device=dev)
                copy_tree(state, cold)
                save()
            full_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(full_graph):
                full_raw, _ = full(image, rect)
                fcandidates = topk_static(full_raw, rect)
            if fixed_bucket_profile:
                next_rgb = load_rgb(seqs[0][1][1][1])
                image.copy_(prepare_rgb(torch.from_numpy(next_rgb).to(dev), geom))
                report['bucket_graph_ms'] = {}
                for k, (graph, _, _) in buckets.items():
                    times = []
                    for repetition in range(12):
                        copy_tree(state, cold)
                        route_graph.replay()
                        if exact_service:
                            count = int(route['active_count'].item())
                            elapsed, _ = synchronized_time(dev, lambda: replay_bucket(graph,count))
                        else:
                            elapsed, _ = synchronized_time(dev, graph.replay)
                        if repetition >= 2:
                            times.append(elapsed)
                    report['bucket_graph_ms'][k] = percentile(times)
                # Fixed capacities are component timings, never online speed evidence.
                copy_tree(state, cold)
            report['capture_counts'] = {'fast':1,'router':1,'v6_bucket':len(buckets),'full_high':1}
            if exact_service and not single_graph:
                wrapper = buckets[0][0]
                report['capture_counts'].update(native_head_main=len(wrapper.main),native_head_tail=len(wrapper.tails),shared_decode=1)
            elif whole is not None:
                report['capture_counts']['complete_frame_graphs'] = 1
            elif single_graph:
                report['capture_counts']['host_bucket_graphs'] = len(buckets)
            report['phase'] = 'stream'
            save()
            diagnostic_sample = None
            for sequence, frames in seqs:
                for ordinal, (frame_no, path) in enumerate(frames):
                    rgb = load_rgb(path)
                    g = eval_geometry(rgb.shape[:2], DET_HW)
                    rect.copy_(torch.tensor([g.valid_rect], device=dev, dtype=torch.float32))
                    if ordinal == 0:
                        def cold_v6():
                            xx = prepare_rgb(torch.from_numpy(rgb).to(dev), g)
                            if channels_last:
                                xx = xx.contiguous(memory_format=torch.channels_last)
                            raw, first_state, info = model.step(xx, None, 512, **kwargs)
                            pred = postprocess_candidates(materialize_static(model_topk(raw, rect)), [g])[0]
                            return first_state, info, pred
                        v6_ms, (first_state, info, pred) = synchronized_time(dev, cold_v6)
                        copy_tree(state, first_state)
                        def full_first():
                            image.copy_(prepare_rgb(torch.from_numpy(rgb).to(dev), g))
                            full_graph.replay()
                            return postprocess_candidates(materialize_static(fcandidates), [g])[0]
                        full_ms, fpred = synchronized_time(dev, full_first)
                        report['frames'].append({'sequence':sequence, 'frame':frame_no, 'cold':True,
                            'v6_ms':v6_ms, 'full_ms':full_ms, 'v6_boxes':len(pred['boxes']),
                            'full_boxes':len(fpred['boxes'])})
                        save()
                        continue
                    # Keep a pre-state only for the fixed common-NMS controls;
                    # normal online timing contains no state clone/copy setup.
                    control_frame = ordinal in (1, 2)
                    pre_state = clone_tree(state) if control_frame else None
                    def v6_online(control=False):
                        image.copy_(prepare_rgb(torch.from_numpy(rgb).to(dev), g))
                        if whole is not None:
                            whole_graph, own, inf = whole
                            launches_before = whole_graph.launches
                            whole_graph.replay()
                            if whole_graph.launches - launches_before != 1:
                                raise RuntimeError('Complete-frame path must issue one host graph launch')
                            cand = fcandidates if control else own
                            pred = (postprocess_candidates(materialize_static(cand), [g])[0]
                                    if control else postprocess_graph_candidates(cand, g))
                            return None, None, inf, own, pred
                        route_graph.replay()
                        active = int(route['active_count'].item())
                        chosen = next((b for b in BUCKETS if active <= b), None)
                        if chosen is None and overflow_graphs:
                            chosen = overflow_capacity(active,nt)
                        if chosen is None:
                            raw, new, inf = model.step(image, state, None, preview=route, host_capacity=active, **kwargs)
                            own = model_topk(raw, rect)
                            copy_tree(state, new)
                        else:
                            graph, own, inf = buckets[chosen]
                            if exact_service:
                                replay_bucket(graph,active)
                            else:
                                graph.replay()
                        cand = fcandidates if control else own
                        pred = postprocess_candidates(materialize_static(cand), [g])[0]
                        return active, chosen, inf, own, pred
                    def full_online():
                        image.copy_(prepare_rgb(torch.from_numpy(rgb).to(dev), g))
                        full_graph.replay()
                        pred = postprocess_candidates(materialize_static(fcandidates), [g])[0]
                        return pred
                    # Alternate architecture order, avoiding systematic first-run bias.
                    if not control_frame and not exact_service:
                        image.copy_(prepare_rgb(torch.from_numpy(rgb).to(dev), g))
                        fast_ms, _ = synchronized_time(dev, fast_graph.replay)
                        def measure_route():
                            route_graph.replay()
                            return int(route['active_count'].item())
                        route_ms, _ = synchronized_time(dev, measure_route)
                    if ordinal % 2:
                        full_ms, fpred = synchronized_time(dev, full_online)
                        v6_ms, (active, chosen, info, own, pred) = synchronized_time(dev, v6_online)
                    else:
                        v6_ms, (active, chosen, info, own, pred) = synchronized_time(dev, v6_online)
                        full_ms, fpred = synchronized_time(dev, full_online)
                    if whole is not None:
                        active = int(info['active_count'].item())
                        chosen = int(info['executed_slots'].item())
                    dropped = int(info['dropped'].item())
                    if dropped:
                        raise RuntimeError('online dispatch lost active tiles')
                    # Measure the individual fast graph and route graph on the
                    # actual current frame using the pre-step state when needed.
                    if control_frame:
                        post_state = clone_tree(state)
                        copy_tree(state, pre_state)
                        fast_ms, _ = synchronized_time(dev, fast_graph.replay)
                        def route_and_sync():
                            route_graph.replay()
                            return int(route['active_count'].item())
                        route_ms, _ = synchronized_time(dev, route_and_sync)
                    row = {'sequence':sequence, 'frame':frame_no, 'cold':False,
                        'active':active, 'tiles':int(route['active'].numel()), 'bucket':chosen,
                        'fallback':active > 512, 'fallback_kind':('cuda_graph' if chosen is not None else 'eager_exact_active_pack') if active>512 else None, 'executed_slots':int(info['executed_slots']), 'dropped':dropped, 'v6_ms':v6_ms,
                        'full_ms':full_ms,
                        'v6_candidates':counts(own), 'full_candidates':counts(fcandidates),
                        'v6_boxes':len(pred['boxes']), 'full_boxes':len(fpred['boxes'])}
                    if (failure_profile is not None and diagnostic_sample is None and control_frame
                            and .08 <= active / row['tiles'] <= .20):
                        diagnostic_sample = (sequence, frame_no, image.clone(), rect.clone(),
                                             pre_state, clone_tree(route), chosen)
                    if control_frame or not exact_service:
                        row.update(fast_ms=fast_ms, route_host_ms=route_ms)
                    if single_graph:
                        row.update(real_live=active,gpu_slots=int(info['executed_slots']),
                                   padding_slots=int(info['executed_slots'])-active,
                                   graph_launches_per_warm_frame=1 if whole is not None else 2)
                    if whole is not None:
                        minimum = next(capacity for capacity in capacities if capacity >= active)
                        row['smallest_bucket'] = chosen == minimum
                    if control_frame:
                        # Both networks/topk execute; both final NMS runs consume
                        # the same Full-high candidate tensors.
                        copy_tree(state, pre_state)
                        control_ms, _ = synchronized_time(dev, lambda: v6_online(control=True))
                        full_control_ms, _ = synchronized_time(dev, full_online)
                        row.update(v6_control_ms=control_ms, full_control_ms=full_control_ms)
                        copy_tree(state, post_state)
                    report['frames'].append(row)
                    if ordinal == len(frames) - 1:
                        add_summary(report)
                        save()
            if audit_video is not None:
                report['phase'] = 'untimed_dense_reference'
                save()
                audit_options = {'whole_frame': whole} if whole is not None else {}
                report['video_math'] = audit_video(model=model,seqs=seqs,image=image,rect=rect,
                    state=state,route_graph=route_graph,route=route,buckets=buckets,device=dev,**audit_options)
            if stability_check is not None:
                report['phase'] = 'deployment_stability'
                save()
                report['stability'] = stability_check(
                    model=model, source=args.vid_root, target_hw=DET_HW, device=dev,
                    whole=whole, image=image, rect=rect, state=state)
                save()
            if failure_profile is not None and min(
                    report['summary']['in_band'].get('full_over_v6', {}).values(), default=0.) < SPEED_TARGET:
                try:
                    report['speed_failure_profile'] = (
                        failure_profile(model, diagnostic_sample) if diagnostic_sample is not None
                        else {'status':'unavailable','reason':'No in-band frame among the fixed control frames'}
                    )
                except Exception as exc:
                    report['speed_failure_profile'] = {
                        'status':'error','reason':f'{type(exc).__name__}: {exc}'
                    }
                save()
            report['phase'] = 'complete'
            report['status'] = 'complete'
    except Exception as exc:
        report['status'] = 'error'
        report['errors'].append({'phase':report['phase'],'type':type(exc).__name__,'message':str(exc)})
        raise
    finally:
        if whole is not None:
            whole[0].close()
        save()


if __name__ == '__main__':
    main()
