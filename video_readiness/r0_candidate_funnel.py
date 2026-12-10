"""R0 diagnostic: independent class-aware maximum matching at each filter stage."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


STAGES = ('raw', 'score', 'topk', 'nms', 'final')
IOU = .75


def boxes(rows):
    result = np.asarray([row['box'] for row in rows], dtype=np.float64).reshape(-1, 4)
    if not np.isfinite(result).all() or (result[:, 2:] < result[:, :2]).any():
        raise ValueError('Expected finite continuous original-image xyxy boxes')
    return result


def max_cardinality(gt, candidates):
    """Maximum number of unique class-matched GT/candidate pairs at IoU >= .75."""
    count = 0
    for label in {x['class_id'] for x in gt}:
        target = boxes([x for x in gt if x['class_id'] == label])
        proposal = boxes([x for x in candidates if x['class_id'] == label])
        if not len(target) or not len(proposal):
            continue
        edges = []
        ta = np.prod(target[:, 2:] - target[:, :2], axis=1)[:, None]
        for begin in range(0, len(proposal), 4096):
            chunk = proposal[begin:begin + 4096, :]
            lo = np.maximum(target[:, None, :2], chunk[None, :, :2])
            hi = np.minimum(target[:, None, 2:], chunk[None, :, 2:])
            intersection = np.prod(np.maximum(hi - lo, 0), axis=-1)
            union = ta + np.prod(chunk[:, 2:] - chunk[:, :2], axis=1) - intersection
            row, col = np.nonzero((union > 0) & (intersection >= IOU * union))
            if len(row):
                edges.append((row, col + begin))
        if edges:
            row = np.concatenate([r for r, _ in edges])
            col = np.concatenate([c for _, c in edges])
            graph = csr_matrix((np.ones(len(row), dtype=np.int8), (row, col)),
                               shape=(len(target), len(proposal)))
            count += int((maximum_bipartite_matching(graph, perm_type='column') >= 0).sum())
    return count


def frame_counts(record):
    stages = record['stages']
    if set(stages) != set(STAGES):
        raise ValueError('Expected raw, score, topk, nms, final')
    previous = None
    rows_by_stage = {}
    for stage in STAGES:
        rows = stages[stage]
        ids = {r['id']: (r['class_id'], tuple(r['box']), r['score']) for r in rows}
        if len(ids) != len(rows):
            raise ValueError(f'Duplicate candidate ID in {stage}')
        if previous is not None and any(previous.get(i) != r for i, r in ids.items()):
            raise ValueError(f'{stage} changes identities or is not a subset of its predecessor')
        boxes(rows)
        if any(not np.isfinite(r['score']) for r in rows):
            raise ValueError(f'Nonfinite score in {stage}')
        previous = ids
        rows_by_stage[stage] = rows
    gt = record['gt']
    if len({x['id'] for x in gt}) != len(gt):
        raise ValueError('Duplicate GT ID')
    boxes(gt)
    cohort = {'all': [g for g in gt if not g['ignore']],
              'small': [g for g in gt if g['small'] and not g['ignore']]}
    return {group: {'gt': len(target),
                    'matches': {stage: max_cardinality(target, rows)
                                for stage, rows in rows_by_stage.items()}}
            for group, target in cohort.items()}


def summarize(records, include_frames=False):
    runs = {}
    for frame in records:
        key = tuple(frame.get(k) for k in ('run_id', 'checkpoint', 'mode'))
        run = runs.setdefault(key, {'seen': set(), 'frames': [],
            'totals': {g: {'gt': 0, 'matches': dict.fromkeys(STAGES, 0)} for g in ('all','small')}})
        fid = frame['sequence_id'], frame['frame_id']
        if fid in run['seen']:
            raise ValueError(f'Duplicate frame {fid} for {key}')
        run['seen'].add(fid)
        results = frame_counts(frame)
        for group, result in results.items():
            total = run['totals'][group]
            total['gt'] += result['gt']
            for stage, count in result['matches'].items():
                total['matches'][stage] += count
        if include_frames:
            run['frames'].append({'sequence_id': fid[0], 'frame_id': fid[1], 'counts': results})
    if not runs:
        raise ValueError('No candidate frames')
    output = []
    for key, run in runs.items():
        for total in run['totals'].values():
            denominator = total['gt']
            total['coverage_percent'] = {stage: (100 * n / denominator if denominator else None)
                                         for stage, n in total['matches'].items()}
            total['drops_percentage_points'] = {
                f'{a}_to_{b}': (100 * (total['matches'][a] - total['matches'][b]) / denominator
                                 if denominator else None) for a,b in zip(STAGES, STAGES[1:])}
        row = dict(zip(('run_id','checkpoint','mode'), key, strict=True))
        row.update(frame_count=len(run['seen']), totals=run['totals'])
        if include_frames:
            row['frames'] = run['frames']
        output.append(row)
    return {'metric': 'class-consistent maximum-cardinality one-to-one match', 'iou_threshold':IOU,
            'small_cohort': 'matched independently with all candidate boxes, using marked small GT only',
            'runs': output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--include-frames', action='store_true')
    args = parser.parse_args()
    opener = gzip.open if args.input.suffix == '.gz' else open
    with opener(args.input, 'rt') as source:
        result = summarize((json.loads(row) for row in source if row.strip()), args.include_frames)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
