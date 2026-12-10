"""R5-A: frozen E10, fixed four-way decoder sensitivity on locked frames."""
import argparse
from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import torch
from torchvision.ops import batched_nms

from video_readiness.t2_level_audit import boxes, legal_gt, matching, pair_iou


CELLS = tuple(product((1000, 2000), (.6, .7)))
SCORE = float(np.float32(.01))


def decode(candidates, k, nms):
    started = perf_counter_ns()
    levels = [[], [], []]
    for row in candidates:
        if row['score'] > SCORE:
            level, point, cls = map(int, row['id'].split(':'))
            levels[level].append((-row['score'], point, cls, row))
    top = [x[3] for level in levels for x in sorted(level)[:k]]
    b = torch.from_numpy(boxes(top).astype(np.float32))
    scores = torch.tensor([row['score'] for row in top], dtype=torch.float32)
    labels = torch.tensor([row['class_id'] for row in top], dtype=torch.int64)
    keep = batched_nms(b, scores, labels, nms).tolist()
    final_ids = keep[:500]
    elapsed = (perf_counter_ns() - started) / 1e6
    post_nms = [top[i] for i in keep if not top[i].get('ignore_region', False)]
    final = [top[i] for i in final_ids if not top[i].get('ignore_region', False)]
    return top, post_nms, final, len(keep), len(final_ids), elapsed


def metrics(gt, final):
    counts, pairs, _, _ = matching(gt, final)
    unmatched = np.ones(len(final), dtype=bool)
    unmatched[list(pairs['all'].values())] = False
    same_label = (np.asarray([x['class_id'] for x in gt], dtype=int)[:, None] ==
                  np.asarray([x['class_id'] for x in final], dtype=int)[None, :])
    resembles = (same_label & (pair_iou(boxes(gt), boxes(final)) >= .75)).any(axis=0)
    return dict(ground_truth=len(gt), small_ground_truth=sum(g['small'] for g in gt),
                matched=sum(counts['all'].values()), small_matched=sum(counts['small'].values()),
                fp=int(unmatched.sum()), duplicate_fp=int((unmatched & resembles).sum()))


def run(candidates_path, frames_path, checkpoint, mode):
    frames = json.loads(frames_path.read_text())['frames']
    selected = {(row['sequence'], row['frame']) for row in frames}
    assert len(selected) == len(frames) == 28
    rows = {f'k{k}_nms{nms:g}': [] for k, nms in CELLS}
    seen = set()
    torch.set_num_threads(1)
    decode([], 1000, .6)
    with gzip.open(candidates_path, 'rt') as source:
        for line in source:
            if f'"mode":"{mode}"' not in line:
                continue
            record = json.loads(line)
            if record['mode'] != mode:
                continue
            key = record['sequence_id'], record['frame_id']
            assert key in selected and key not in seen and checkpoint == record['checkpoint'], key
            seen.add(key)
            gt = legal_gt(record['gt'])
            ref = [row['id'] for row in record['stages']['final']]
            for k, nms in CELLS:
                top, nms_rows, final, nms_all, final_all, elapsed = decode(record['stages']['score'], k, nms)
                row = dict(sequence_id=key[0], frame_id=key[1], topk=len(top), nms_all=nms_all,
                           final_all=final_all, nms_eligible=len(nms_rows), final_eligible=len(final),
                           decoder_cpu_ms=elapsed, **metrics(gt, final))
                if (k, nms) == (1000, .6):
                    ids = [proposal['id'] for proposal in final]
                    row.update(baseline_exact_order=ids == ref, baseline_missing=len(set(ref)-set(ids)),
                               baseline_extra=len(set(ids)-set(ref)))
                rows[f'k{k}_nms{nms:g}'].append(row)
            del line, record
    if seen != selected:
        raise ValueError(f'Incomplete locked cohort: {sorted(selected-seen)}')
    totals = {}
    for cell, cell_rows in rows.items():
        counts = Counter()
        for row in cell_rows:
            counts.update({key: value for key, value in row.items() if type(value) is int and key != 'frame_id'})
        times = [row['decoder_cpu_ms'] for row in cell_rows]
        totals[cell] = {**counts, 'decoder_cpu_ms_p50': float(np.percentile(times, 50)),
                        'decoder_cpu_ms_p95': float(np.percentile(times, 95))}
        if cell == 'k1000_nms0.6':
            totals[cell]['baseline_order_exact_frames'] = sum(row['baseline_exact_order'] for row in cell_rows)
    return dict(mode=mode, checkpoint_sha256=checkpoint, frames=len(seen), cells=totals, per_frame=rows,
                candidate_scope='Legacy archive may exclude ignore-region and invalid boxes before replay. '
                                'Baseline compared to original production kept IDs; alternatives are '
                                'conditional on archived candidate availability.',
                metrics_scope='Class-consistent IoU>=0.75 max-cardinality matching; small GT rematched '
                              'independently. FP=all unassigned retained proposals after author-region '
                              'filter; duplicate FP=unassigned proposal with a same-class IoU>=0.75 edge.',
                cpu_scope='Single-thread CPU from materialized score-stage rows; rank/pack/NMS/cap '
                          'only, excludes decompression, parsing, inference, and matching.',
                host=platform.uname()._asdict(), torch=torch.__version__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--frames', type=Path, required=True)
    parser.add_argument('--sha', required=True)
    parser.add_argument('--mode', default='v7_dense')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.candidates, args.frames, args.sha, args.mode)
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
