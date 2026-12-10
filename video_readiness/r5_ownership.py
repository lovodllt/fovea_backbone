"""Independent R5-B ownership replay on frozen E10 Dense detection observations."""
import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from torchvision.ops import batched_nms
import torch

from project_config import DET_HW
from v3.data import eval_geometry
from video_readiness.r0_candidate_export import author_region_kept, ignore_integral
from video_readiness.r5_postprocess import boxes, matching, metrics

ARMS = ('single_recurrence', 'multislot_independent', 'overlap_competition',
        'overlap_explicit_handoff')
BUDGETS = (64, 128)
HORIZON = 4


def center(box):
    return (box[:2]+box[2:4]) * .5


def owner(box, stride, phase, scale, offset):
    point = center(box) * scale + offset
    return tuple(np.floor((point - phase) / stride).astype(int))


def local_iou(a, b):
    intersection = np.maximum(np.minimum(a[2:4], b[2:4])-np.maximum(a[:2], b[:2]), 0).prod()
    union = (a[2:4]-a[:2]).prod()+(b[2:4]-b[:2]).prod()-intersection
    return intersection / union if union > 0 else 0.


def neighborhood(dst):
    x, y, lane = dst
    return [(a, b, slot) for a, b in ((x,y), (x-1,y), (x+1,y), (x,y-1), (x,y+1))
            for slot in (0,1) if (a,b,slot) != dst]


def route(observations, old, arm, scale, offset, phase=0):
    stride = 32
    multi = arm != 'single_recurrence'
    overlap = arm in ARMS[2:]
    handoff = arm == ARMS[-1]
    winners = {}
    requests = 0
    for obs in observations:
        x, y = owner(obs, stride, phase, scale, offset)
        q = (center(obs)*scale + offset - phase) % stride
        lane = int(multi and q[0] >= stride/2)
        destinations = [(x,y,lane)]
        if overlap:
            dist = np.minimum(q, stride-q)
            axis = int(dist.argmin())
            if dist[axis] <= stride/4:
                sign = -1 if q[axis] < stride/2 else 1
                dst = (x+sign,y,1-lane) if axis == 0 else (x,y+sign,lane)
                destinations.append(dst)
        requests += len(destinations)
        for dst in destinations:
            winners.setdefault(dst, obs)

    state, emitted, claimed = {}, {}, set()
    spatial_reads = 0
    for dst, obs in winners.items():
        eligible = [dst] + (neighborhood(dst) if handoff else [])
        best, donor, memo = .5, None, None
        for src in eligible:
            spatial_reads += 1
            previous = old.get(src)
            if (previous is not None and src not in claimed and previous[5] == obs[5]
                    and (len(obs) == 6 or abs(previous[7]-obs[6]) <= .075)):
                iou = local_iou(previous, obs)
                if iou >= .5 and (donor is None or iou > best):
                    best, donor, memo = iou, src, previous
        hits = 1 if memo is None else min(memo[6]+1, 2)
        row = np.r_[obs[:6], hits, obs[6] if len(obs) == 7 else 1.]
        if memo is not None:
            claimed.add(donor)
            row[:4] = .75 * obs[:4] + .25 * memo[:4]
        state[dst] = row
        if hits < 2:
            continue
        conflict = False
        if overlap:
            for neighbor in neighborhood(dst):
                spatial_reads += 1
                other = emitted.get(neighbor)
                if other is not None and other[5] == row[5] and local_iou(row, other) >= .75:
                    conflict = True
                    break
        if not conflict:
            emitted[dst] = row
    outputs = [dict(id=f'0:{i}:{int(row[5])}', class_id=int(row[5]), box=row[:4].tolist(),
                    score=float(row[4])) for i, row in enumerate(emitted.values())]
    return state, outputs, spatial_reads, sum(key not in state for key in old), requests


def degrade_detail(observations, detail):
    if detail == 1:
        return observations
    result = []
    for obs in observations:
        row = obs.copy()
        row[:4] = np.round(row[:4]/detail)*detail
        row[2:4] = np.maximum(row[2:4],row[:2]+detail)
        result.append(row)
    return result


def synthetic():
    result = {}
    unit, origin = np.ones(2), np.zeros(2)
    for distance in (8,16,32):
        for phase in (0,8,16,24):
            for arm in ARMS:
                counts, state, recovery = Counter(), {}, Recoveries()
                for frame in range(24):
                    gt, obs = [], []
                    for i in (0,1):
                        x, y = 13.+3*frame+i*distance, 27.+.6*frame
                        box = np.array([x-9,y-7,x+9,y+7])
                        noisy = box+np.tile([1.4*np.sin(1.7*frame+i),1.1*np.cos(frame+i)],2)
                        gt.append(dict(id=i, class_id=1, box=box.tolist(), small=True,
                                       owner=owner(box,32,phase,unit,origin)))
                        obs.append(np.r_[noisy,.9-i*.12,1.])
                    state, output, reads, _, requests = route(obs,state,arm,unit,origin,phase)
                    increment(counts, 'pre', metrics(gt,output))
                    _, matches, _, _ = matching(gt,output)
                    recovery.update(gt,matches['all'],frame)
                    counts.update(metadata_reads=reads, owner_requests=requests)
                recovery.histogram['censored'] += len(recovery.pending)
                result[f'd{distance}_phase{phase}_{arm}'] = {
                    **counts, **{f'recovery_{k}': v for k,v in recovery.histogram.items()}}
    return result


def filter_detections(proposals, integral):
    raw = boxes(proposals)
    keep = batched_nms(torch.as_tensor(raw, dtype=torch.float32),
                       torch.tensor([x['score'] for x in proposals]),
                       torch.tensor([x['class_id'] for x in proposals], dtype=torch.int64), .6)
    region = author_region_kept(raw, integral)
    return ([x for i,x in enumerate(proposals) if region[i]], [proposals[i] for i in keep if region[i]])


def load_observations(path):
    by_frame = {}
    for line in path.read_text().splitlines():
        f, _, x, y, w, h, score, cls, *_ = map(float, line.split(','))
        if w > 0 and h > 0:
            by_frame.setdefault(int(f), []).append(np.array([x, y, x+w, y+h, score, cls]))
    for detections in by_frame.values():
        detections.sort(key=lambda row: -row[4])
    return by_frame


def increment(totals, prefix, data):
    totals.update({f'{prefix}_{key}': value for key, value in data.items()})


def frame_gt(data, hw, scale, offset):
    integral = ignore_integral(data, hw)
    data = data[(data[:, 6] != 0) & (data[:, 7] >= 1) & (data[:, 7] <= 10)]
    raw = data[:, 2:6].copy()
    raw[:, 2:] += raw[:, :2]
    gt = []
    for row, box, keep in zip(data, raw, author_region_kept(raw, integral), strict=True):
        if not keep:
            continue
        c = center(box) * scale + offset
        q = c % 32
        gt.append(dict(id=int(row[1]), box=box.tolist(), class_id=int(row[7]),
                       small=bool(row[4]*row[5]*scale.prod()<32**2),
                       boundary=bool(np.minimum(q, 32-q).min() <= 4),
                       owner=tuple(np.floor(c/32).astype(int))))
    if len({x['id'] for x in gt}) != len(gt):
        raise ValueError('Expected unique identity within a VisDrone frame')
    return gt, integral


class Recoveries:
    """Common 32px crossings scored on a full causal five-frame window."""
    def __init__(self):
        self.pending = {}
        self.last = {}
        self.histogram = Counter()

    def update(self, gt, matched, frame):
        visible = {row['id']: row for row in gt}
        # Re-crossings and visibility gaps censor the earlier episode across all arms.
        for target in list(self.pending.keys() - visible.keys()):
            self.histogram['censored'] += 1
            del self.pending[target]
        for i, row in enumerate(gt):
            target, cell = row['id'], row['owner']
            if target in self.last and self.last[target] != cell:
                if self.pending.pop(target, None) is not None:
                    self.histogram['censored'] += 1
                self.pending[target] = [frame, None]
            if target in self.pending:
                episode = self.pending[target]
                if episode[1] is None and i in matched:
                    episode[1] = frame - episode[0]
                if frame - episode[0] == HORIZON:
                    key = 'not_recovered' if episode[1] is None else str(episode[1])
                    self.histogram[key] += 1
                    del self.pending[target]
        self.last = {row['id']: row['owner'] for row in gt}


def run(dataset, predictions):
    torch.set_num_threads(1)
    conditions = [(arm, budget, detail) for budget in BUDGETS for arm in ARMS
                  for detail in ((1,4) if budget == 128 else (1,))]
    all_sequences = {}
    with ZipFile(dataset) as dataset:
        names = dataset.namelist()
        ann_paths = sorted(x for x in names if '/annotations/' in x and x.endswith('.txt'))
        for p in ann_paths:
            seq = Path(p).stem
            jpgs = sorted(x for x in names if f'/sequences/{seq}/' in x and x.endswith('.jpg'))
            with dataset.open(jpgs[0]) as file, Image.open(file) as image:
                native_hw = (image.height, image.width)
            geometry = eval_geometry(native_hw, DET_HW)
            scale = np.asarray(geometry.scale_xy)
            offset = np.asarray(geometry.offset_xy)
            labels = np.loadtxt(dataset.open(p), delimiter=',', ndmin=2)
            frame_labels = {int(frame): labels[labels[:,0] == frame] for frame in np.unique(labels[:,0])}
            observations = load_observations(predictions/f'{seq}.txt')
            histories = {key: {} for key in conditions}
            recovery = {key: Recoveries() for key in conditions}
            counters = {key: Counter() for key in conditions}
            for path in jpgs:
                frame = int(Path(path).stem)
                gt, ignored = frame_gt(frame_labels.get(frame, np.empty((0,10))), native_hw, scale, offset)
                boundary = [row for row in gt if row['boundary']]
                frame_obs = observations.get(frame, [])
                for name, budget, detail in conditions:
                    key = (name, budget, detail)
                    inputs = degrade_detail(frame_obs[:budget],detail)
                    state, proposals, lookups, vacated, requests = route(inputs, histories[key], name, scale, offset)
                    histories[key] = state
                    counters[key].update(frames=1, detail_reads=len(inputs), metadata_reads=lookups,
                                         live_nodes=len(state), vacated_nodes=vacated, owner_requests=requests,
                                         emitted_before_ignore=len(proposals))
                    raw, nms = filter_detections(proposals, ignored)
                    increment(counters[key], 'pre', metrics(gt, raw))
                    increment(counters[key], 'post', metrics(gt, nms))
                    _, pairs, _, _ = matching(gt, raw)
                    _, boundary_pairs, _, _ = matching(boundary, raw)
                    counters[key].update(boundary_gt=len(boundary), boundary_matched=len(boundary_pairs['all']))
                    recovery[key].update(gt, pairs['all'], frame)
            all_sequences[seq] = {}
            for key in conditions:
                name,budget,detail = key
                recovery[key].histogram['censored'] += len(recovery[key].pending)
                all_sequences[seq][f'{name}_B{budget}_Q{detail}'] = {
                    **counters[key], **{f'recovery_{col}': value for col,value in recovery[key].histogram.items()}}
            print(f'{seq}: {len(jpgs)} frames', flush=True)
    totals = {f'{n}_B{b}_Q{d}': Counter() for n,b,d in conditions}
    for rows in all_sequences.values():
        for k, counters in rows.items():
            totals[k].update(counters)
    return {'totals': totals, 'sequences': all_sequences, 'variants': ARMS,
            'input_scope': 'Real locked E10 Dense per-frame archived RGB-derived detections; they already passed '
                           'production NMS. Pre-NMS below means before the ownership replay’s own NMS. Prediction '
                           'boxes/scores/classes are current observations; GT is evaluation only.',
            'held_out_scope': 'Full seven VID-val sequences; no added training, fitting or validation tuning. '
                              'E10 inherited original pipeline. This assay does not implement a learned visual readout.',
            'width': 'Matched logical width of 2 slots × 8 numbers per 32px cell; single has one idle '
                     'slot. Total active writes and metadata reads differ and are counted.',
            'fine_budget': 'Exactly the same score-ordered first up-to-B observations per frame in all four arms. '
                           'B=64 and B=128 evaluated independently; reset each sequence.',
            'boundary': 'GT center within 4 visible pixels of a fixed 32-pixel base-grid line; shared denominator.',
            'recovery': 'At each consecutive-frame GT base-grid cell change, record first class-consistent'
                        ' IoU75 max-matched proposal within frames 0..4; re-crossings, disappearances and end '
                        'before full window censored consistently across arms.',
            'width_detail': 'xyxy, score, class, consecutive hits and validity. Multislot partitions cell '
                            'left/right; overlap sends an extra border request and competes across nearby '
                            'readout slots; handoff additionally allows one-time transfer of viable prior state.',
            'detail_control': 'Q1 uses the archived coordinates. Q4 quantizes their corners to a '
                              '4 native-pixel grid under identical top-128 input; no RGB-resolution claim.',
            'synthetic_scope': 'Fixed pair of moving targets, center separation 8/16/32, grid phase 0/8/16/24, '
                               'same deterministic noise and observations across owners.',
            'synthetic': synthetic()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset','predictions','output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.dataset, args.predictions)
    args.output.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
