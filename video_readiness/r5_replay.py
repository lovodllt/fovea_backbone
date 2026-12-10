"""R5-A exact selected-frame E10 replay with frozen CUDA rank and NMS."""
import argparse
from collections import Counter
from io import StringIO
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torchvision.ops import batched_nms

from project_config import DET_HW
from stage1b.fast.runner import state_sha
from v3.data import eval_geometry, invert_boxes, prepare_rgb
from v6_snn_backbone import v62_topk
from v6_snn_backbone.modern_checkpoint import v7_sources
from v6_snn_backbone.prod_video import read_rgb, write_predictions
from v6_snn_backbone.smoke import digest
from v6_snn_backbone.v61_model import enable_deployment
from v6_snn_backbone.v7_model import Model
from video_readiness.r0_candidate_export import author_region_kept, gt_for_frame
from video_readiness.r5_postprocess import CELLS, legal_gt, metrics

E10_EXPORT_SHA = 'a1a85b7fbbf39dafb3d05b47d59be143b7224a3d507b93013b6ab01a0a03634e'
E10_STATE_SHA = '4cde19bf943843276b1b8e60e0d9cb9cb91da9edea290527ca7cb1a8aa537cf1'


def rank(raw, rect, k):
    with patch.object(v62_topk, 'MAX_PER_LEVEL', k):
        return v62_topk.topk_static(raw, rect)


def filter_ranked(top, geometry, threshold):
    valid = torch.cat([x['valid'][0] for x in top])
    boxes = torch.cat([x['boxes'][0] for x in top]).masked_fill(~valid[:, None], 0)
    scores = torch.cat([x['scores'][0] for x in top]).masked_fill(~valid, -torch.inf)
    labels = torch.cat([x['labels'][0] for x in top])
    ids = torch.cat([x['canonical_ids'][0] for x in top])
    layers = torch.cat([torch.full_like(x['labels'][0], i) for i, x in enumerate(top)])
    kept = batched_nms(boxes, scores, labels, threshold)
    kept = kept[valid[kept]]
    final = kept[:500]
    return (invert_boxes(boxes[final], geometry), scores[final], labels[final], ids[final],
            layers[final], valid.sum(), kept.numel())


def timed(op):
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    result = op()
    b.record()
    b.synchronize()
    return result, a.elapsed_time(b)


def run(args):
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    if digest(args.checkpoint) != E10_EXPORT_SHA:
        raise ValueError('E10 checkpoint file hash changed')
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if (ck['epoch'] != 10 or state_sha(ck['model']) != E10_STATE_SHA
            or ck['identity']['v7_sources'] != v7_sources()):
        raise ValueError('Frozen E10 model or original V7 sources changed')
    model = Model()
    model.load_state_dict(ck['model'], strict=True)
    del ck
    model.to(device, memory_format=torch.channels_last).eval()
    enable_deployment(model)

    frame_rows = json.loads(args.frames.read_text())['frames']
    files = {}
    rows = {f'k{k}_nms{nms:g}': [] for k, nms in CELLS}
    if len({(x['sequence'], x['frame']) for x in frame_rows}) != 28 or len(frame_rows) != 28:
        raise ValueError('Expected the fixed 28-frame manifest')

    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for pos, row in enumerate(frame_rows):
            sequence, frame = row['sequence'], row['frame']
            path = args.vid_root / row['path']
            if digest(path) != row['jpeg_sha256']:
                raise ValueError(f'JPEG hash mismatch: {path}')
            rgb = read_rgb(path)
            geo = eval_geometry(rgb.shape[:2], DET_HW)
            current = prepare_rgb(torch.from_numpy(rgb).to(device), geo).contiguous(memory_format=torch.channels_last)
            current_rect = torch.tensor([geo.valid_rect], device=device, dtype=torch.float32)
            if pos == 0:
                image, rect = current.clone(), current_rect.clone()
                side = torch.cuda.Stream(device=device)
                side.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(side):
                    for _ in range(2):
                        raw, _, _ = model.step(image, None, 512, valid_rects=rect)
                        for k in (1000, 2000):
                            rank(raw, rect, k)
                torch.cuda.current_stream(device).wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    raw, _, _ = model.step(image, None, 512, valid_rects=rect)
                for k, threshold in CELLS:
                    filter_ranked(rank(raw, rect, k), geo, threshold)
            image.copy_(current)
            rect.copy_(current_rect)
            graph.replay()
            gt, integral = gt_for_frame(args.vid_root / 'annotations' / f'{sequence}.txt', frame, geo)
            gt = legal_gt(gt)
            if sequence not in files:
                files[sequence] = (args.baseline_dense / f'{sequence}.txt').read_text().splitlines(keepends=True)
            expected = ''.join(line for line in files[sequence] if line.startswith(f'{frame},'))
            rank_data = {k: timed(lambda: rank(raw, rect, k)) for k in (1000, 2000)}
            for k, threshold in CELLS:
                top, rank_time = rank_data[k]
                (b, s, y, idx, levels, top_count, nms_count), nms_time = timed(
                    lambda: filter_ranked(top, geo, threshold))
                pred = dict(boxes=b.cpu(), scores=s.cpu(), labels=y.cpu())
                kept = author_region_kept(pred['boxes'].numpy(), integral)
                proposals = [{'id': f'{layer}:{point}:{cls}', 'class_id': cls, 'box': box, 'score': score}
                             for passed, layer, point, cls, box, score in zip(
                                 kept, levels.tolist(), idx.tolist(), y.tolist(), b.tolist(), s.tolist(), strict=True)
                             if passed]
                output = dict(sequence_id=sequence, frame_id=frame, topk=int(top_count),
                              nms_all=nms_count, final_all=len(b), final_eligible=len(proposals),
                              rank_cuda_ms=rank_time, nms_cuda_ms=nms_time,
                              decoder_cuda_ms=rank_time+nms_time, **metrics(gt, proposals))
                if (k, threshold) == (1000, .6):
                    buffer = StringIO()
                    write_predictions(buffer, frame, pred)
                    output['baseline_txt_equal'] = buffer.getvalue() == expected
                rows[f'k{k}_nms{threshold:g}'].append(output)
            print(f'{pos+1}/28 {sequence}/{frame}', flush=True)
    totals = {}
    for cell, cell_rows in rows.items():
        counts = Counter()
        for row in cell_rows:
            counts.update({key: val for key, val in row.items() if type(val) is int and key != 'frame_id'})
        times = [row['decoder_cuda_ms'] for row in cell_rows]
        totals[cell] = {**counts, 'decoder_cuda_ms_p50': float(np.percentile(times, 50)),
                        'decoder_cuda_ms_p95': float(np.percentile(times, 95))}
    totals['k1000_nms0.6']['baseline_exact_txt_frames'] = sum(
        row['baseline_txt_equal'] for row in rows['k1000_nms0.6'])
    return dict(checkpoint_sha256=E10_EXPORT_SHA, device=torch.cuda.get_device_name(device),
                torch=torch.__version__, frame_manifest_sha256=digest(args.frames),
                cells=totals, per_frame=rows,
                candidate_scope='Rank on all dense-clipped proposals before author ignores; NMS in model '
                                'coordinates, cap500, author region filtering only after cap.',
                timing_scope='Shared GPU CUDA event decoder time, excludes model forward, transfer and matching. '
                             'Two rank measurements per frame are reused across thresholds.',
                metrics_scope='Global all and independently rematched small class-consistent IoU75; '
                              'FP=unmatched author-region-eligible final box; duplicate FP has same-class IoU75 edge.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'vid-root', 'frames', 'baseline-dense', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    result = run(args)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    if result['cells']['k1000_nms0.6']['baseline_exact_txt_frames'] != 28:
        raise RuntimeError('Baseline TXT parity failed; consult output receipt')


if __name__ == '__main__':
    main()
