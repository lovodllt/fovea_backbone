"""Read-only T2 head, candidate lineage, and 0268 diagnostics."""

import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import torch

from v3.data import clip_boxes, transform_boxes, transform_points
from v6_snn_backbone.v62_loss import assign, inside

STAGES = ('raw', 'score', 'topk', 'nms', 'final')
TIERS = ('P3', 'P4', 'P5')
IOU = .75


def tier(candidate):
    level, _, _ = candidate['id'].split(':', 2)
    return TIERS[int(level)]


def legal_gt(gt):
    return [row for row in gt if not row['ignore']]


def boxes(rows):
    b=np.asarray([row['box'] for row in rows],dtype=np.float64).reshape(-1,4)
    if not np.isfinite(b).all() or (b[:,2:]<b[:,:2]).any():
        raise ValueError('Expected finite original-image xyxy boxes')
    return b


def pair_iou(targets, proposals):
    left = np.maximum(targets[:, None, :2], proposals[None, :, :2])
    right = np.minimum(targets[:, None, 2:], proposals[None, :, 2:])
    intersection = np.maximum(right - left, 0).prod(-1)
    target_area = (targets[:, 2:] - targets[:, :2]).prod(-1)[:, None]
    proposal_area = (proposals[:, 2:] - proposals[:, :2]).prod(-1)[None, :]
    union = target_area + proposal_area - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def matching(gt, candidates, *, evidence=False):
    """Separate global all/small bipartite matchings, then credit one source tier."""
    by_class = defaultdict(list)
    for index, row in enumerate(candidates):
        by_class[row['class_id']].append(index)
    gt_by_class = defaultdict(list)
    for index, row in enumerate(gt):
        gt_by_class[row['class_id']].append(index)

    assigned = {group: {} for group in ('all', 'small')}
    same_best_iou = np.zeros(len(gt))
    same_best_id = [None] * len(gt)
    for label, gt_indices in gt_by_class.items():
        cand_indices = by_class[label]
        if not cand_indices:
            continue
        target = boxes([gt[i] for i in gt_indices])
        proposal = boxes([candidates[i] for i in cand_indices])
        edge_rows, edge_cols = [], []
        best = np.zeros(len(target))
        best_col = np.full(len(target), -1, dtype=int)
        for start in range(0, len(proposal), 2048):
            iou = pair_iou(target, proposal[start:start + 2048])
            rr, cc = np.nonzero(iou >= IOU)
            if len(rr):
                edge_rows.append(rr)
                edge_cols.append(cc + start)
            if evidence:
                col = iou.argmax(axis=1)
                value = iou[np.arange(len(target)), col]
                changed = value > best
                best[changed] = value[changed]
                best_col[changed] = col[changed] + start
        if evidence:
            for row, gi in enumerate(gt_indices):
                same_best_iou[gi] = best[row]
                if best_col[row] >= 0:
                    same_best_id[gi] = candidates[cand_indices[best_col[row]]]['id']
        if not edge_rows:
            continue
        rr, cc = np.concatenate(edge_rows), np.concatenate(edge_cols)
        graph = csr_matrix((np.ones(len(rr), dtype=np.int8), (rr, cc)),
                           shape=(len(target), len(proposal)))
        small_rows = [j for j, i in enumerate(gt_indices) if gt[i]['small']]
        for key, subset in [('all', list(range(len(gt_indices)))), ('small', small_rows)]:
            if subset:
                partners = maximum_bipartite_matching(graph[subset], perm_type='column')
                for row, col in zip(subset, partners, strict=True):
                    if col >= 0:
                        assigned[key][gt_indices[row]] = cand_indices[col]
    tier_counts = {group: dict.fromkeys(TIERS, 0) for group in assigned}
    for group, pairs in assigned.items():
        for candidate in pairs.values():
            tier_counts[group][tier(candidates[candidate])] += 1
    return tier_counts, assigned, same_best_iou, same_best_id


def summarize_stages(gt, stages, *, include_evidence=False):
    valid = legal_gt(gt)
    stage_result = {}
    details = [{'gt':row,'stages':{}} for row in valid] if include_evidence else None
    prior = None
    for stage in STAGES:
        candidates = stages[stage]
        line = {row['id']:(row['class_id'],tuple(row['box']),row['score']) for row in candidates}
        if len(line) != len(candidates) or (prior is not None and any(
                prior.get(key) != value for key,value in line.items())):
            raise ValueError(f'Invalid filtering lineage at {stage}')
        prior = line
        counts = dict.fromkeys(TIERS,0)
        for candidate in candidates:
            counts[tier(candidate)] += 1
        credited, assignment, same, same_id = matching(valid,candidates,evidence=include_evidence)
        stage_result[stage] = {'candidates':counts,'matched_iou75':credited}
        if include_evidence:
            # Decode predicts one geometry per point. Collapse identical boxes
            # before an independent agnostic IoU scan.
            geometries = {}
            for candidate in candidates:
                geometries.setdefault(tuple(candidate['box']),candidate)
            unique = list(geometries.values())
            target = boxes(valid)
            proposal = boxes(unique)
            best = np.zeros(len(target))
            best_idx = np.full(len(target),-1,dtype=int)
            for start in range(0,len(proposal),2048):
                if not len(target):
                    break
                iou = pair_iou(target,proposal[start:start+2048])
                col = iou.argmax(1)
                value = iou[np.arange(len(target)),col]
                changed=value>best
                best[changed]=value[changed]
                best_idx[changed]=col[changed]+start
            for j,row in enumerate(details):
                row['stages'][stage]={
                    'max_same_iou':float(same[j]),'best_same_id':same_id[j],
                    'max_any_iou':float(best[j]),
                    'best_any_class':unique[best_idx[j]]['class_id'] if best_idx[j]>=0 else None,
                    'one_to_one_all':candidates[assignment['all'][j]] if j in assignment['all'] else None,
                    'one_to_one_small':candidates[assignment['small'][j]] if j in assignment['small'] else None,
                }
    return {'gt':{'all':len(valid),'small':sum(row['small'] for row in valid)},
            'stages':stage_result,'per_gt':details}


def decoded_boxes(raw):
    points=raw['points'].float()
    dist=raw['box'].float()
    return torch.cat((points-dist[..., :2], points+dist[..., 2:]),dim=-1)


@torch.no_grad()
def assigner_counts(raw,gt,geometry):
    """Original v62 assigner over all tiers and author-valid diagnostic GT."""
    targets=legal_gt(gt)
    sizes=[level['cls'].shape[1] for level in raw]
    result={tier_name:{'positive':0,'small_positive':0} for tier_name in TIERS}
    if not targets:
        return result
    points=torch.cat([level['points'][0].float() for level in raw],dim=0)
    device=points.device
    original=torch.tensor([r['box'] for r in targets],device=device,dtype=torch.float32)
    labels=torch.tensor([r['class_id']-1 for r in targets],device=device)
    small=torch.tensor([r['small'] for r in targets],device=device,dtype=torch.bool)
    centers=transform_points((original[:,:2]+original[:,2:])*.5,geometry)
    rect=torch.tensor(geometry.valid_rect,device=device,dtype=torch.float32)
    projected=clip_boxes(transform_boxes(original,geometry),geometry.valid_rect)
    visible=inside(centers,rect)&(projected[:,2:]>projected[:,:2]).all(-1)
    if not visible.any():
        return result
    logits=torch.cat([level['cls'][0].float() for level in raw],dim=0)
    decoded=torch.cat([decoded_boxes(level)[0] for level in raw],dim=0)
    matched,positive=assign(logits,points,decoded,projected[visible],labels[visible],inside(points,rect))
    small_positive=positive & small[visible][matched]
    totals=zip(positive.split(sizes),small_positive.split(sizes),strict=True)
    return {name:{'positive':int(positive.sum()),'small_positive':int(small.sum())}
            for name,(positive,small) in zip(TIERS,totals,strict=True)}


def difference(a,b):
    if a.shape!=b.shape:
        raise ValueError('Reference/raw shape mismatch')
    delta=(a.float()-b.float()).abs()
    if not torch.isfinite(delta).all():
        raise ValueError('Nonfinite head delta')
    n=delta.numel()
    return {'n':n, 'nonzero':int(torch.count_nonzero(delta)),
            'max_abs':float(delta.max()) if n else None,
            'mean_abs':float(delta.mean()) if n else None,
            'rmse':math.sqrt(float(delta.square().mean())) if n else None}


@torch.no_grad()
def head_differences(raw,reference_raw):
    """Same frame and canonical grid. Boxes are unclipped decoded canvas xyxy."""
    result={}
    for name,level,ref in zip(TIERS,raw,reference_raw,strict=True):
        ids,ref_ids=level['canonical_ids'],ref['canonical_ids']
        if not torch.equal(ids,ref_ids):
            raise ValueError(f'{name} modified canonical point order or grid; cannot compare pointwise')
        row={'cls_logits':difference(level['cls'],ref['cls']),
             'box_logits':difference(level['box_logits'],ref['box_logits']),
             'decoded_canvas_xyxy':difference(decoded_boxes(level),decoded_boxes(ref)),
             'points_canvas_xy':difference(level['points'],ref['points']),
             'valid_mask_differences':int(torch.count_nonzero(level['valid'] ^ ref['valid']))}
        result[name]=row
    return result


@torch.no_grad()
def audit_frame(*,raw,top,keep,pred,geometry,gt,integral=None,reference_raw,stages=None,
                sequence_id=None,frame_id=None,mode=None):
    """Audit the exact B1 raw/top-k and observed pre-cap NMS keep indices."""
    from video_readiness.r0_candidate_export import decode_stages
    if len(raw)!=3 or len(top)!=3 or raw[0]['cls'].shape[0]!=1:
        raise ValueError('T2 audit requires P3/P4/P5 B1')
    if stages is None:
        stages=decode_stages(raw,top,keep,pred,geometry,integral,full_high=False)
    summary=summarize_stages(gt,stages)
    # Retain production packed positions, including slots ignored only by audit.
    all_ids=[]
    all_valid=[]
    topk=[]
    packed_offset=0
    for tier_name,level in zip(TIERS,top,strict=True):
        canonical=level['canonical_ids'][0].tolist()
        label=level['labels'][0].tolist()
        valid=level['valid'][0].tolist()
        slot=[{'packed_index':packed_offset+i,'tier':tier_name,'canonical_point':point,'class_id':c}
              if ok else None for i,(point,c,ok) in enumerate(zip(canonical,label,valid,strict=True))]
        all_ids.extend(slot)
        all_valid.extend(valid)
        topk.extend(row for row in slot if row is not None)
        packed_offset+=len(slot)
    kept=keep.tolist()
    return {'sequence_id':sequence_id,'frame_id':frame_id,'mode':mode,'gt':summary['gt'],
            'ignore_policy':'R0 author-valid GT and ignored-region filtered candidates; original production packed indices below',
            'matching':'maximum cardinality across all source tiers; tied assignments are not unique',
            'stages':summary['stages'],'assigner':assigner_counts(raw,gt,geometry),
            'head_delta_vs_e10_dense':head_differences(raw,reference_raw),
            'indices':{'topk':topk,
                       'nms_packed':kept,
                       'final_packed':[i for i in kept[:500] if all_valid[i]]}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidates',type=Path,required=True)
    p.add_argument('--sequence',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    opener=gzip.open if args.candidates.suffix=='.gz' else open
    rows=[]
    seen=set()
    with opener(args.candidates,'rt') as f:
        for line in f:
            if not line.strip():
                continue
            # The production exporter writes the sequence before the candidate arrays.
            if json.dumps(args.sequence) not in line:
                continue
            item=json.loads(line)
            if item['sequence_id']!=args.sequence:
                continue
            identity=(item['frame_id'],item.get('mode'),item.get('checkpoint'))
            if identity in seen:
                raise ValueError(f'Duplicate candidate observation {identity}')
            seen.add(identity)
            rows.append({key:item.get(key) for key in ('run_id','sequence_id','frame_id','checkpoint','mode')}
                       | summarize_stages(item['gt'],item['stages'],include_evidence=True))
    if not rows:
        raise ValueError(f'No candidate rows for {args.sequence}')
    args.output.write_text(json.dumps({'sequence':args.sequence,'frames':rows,'iou_threshold':IOU,
         'caveat':'GT-row maxima and one valid global assignment per stage; matching ties and observation-only attribution'},
        indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
