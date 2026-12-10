"""Diagnostic-only taps on the frozen VID production path. Timing is instrumented."""

import argparse
from collections import OrderedDict
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from stage1b.fast.runner import state_sha  # initializes the legacy stage1 import path
from v3.data import invert_boxes
from v4 import decode
from v6_snn_backbone import prod_video, v61_runtime, v62_model


def ignore_integral(raw_gt, hw):
    h,w=hw
    ignored=raw_gt[raw_gt[:,7]==0,2:6].astype(int)
    if not len(ignored):
        return None
    mask=np.zeros(hw,dtype=np.int32)
    for x,y,rw,rh in np.maximum(1,ignored):
        mask[y-1:min(h,y+rh),x-1:min(w,x+rw)] = 1
    return mask.cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)


def author_region_kept(xyxy, integral):
    if integral is None:
        return np.ones(len(xyxy),dtype=bool)
    xywh=xyxy.astype(np.float64,copy=True)
    xywh[:,2:]-=xywh[:,:2]
    # MATLAB round away from zero, followed by max(1, ...).
    pos=np.maximum(1,np.floor(xywh+.5)).astype(np.int64)
    h,w=integral.shape
    x=np.minimum(w,pos[:,0])-1
    y=np.minimum(h,pos[:,1])-1
    r=np.minimum(w,x+1+pos[:,2])-1
    b=np.minimum(h,y+1+pos[:,3])-1
    covered=integral[y,x]+integral[b,r]-integral[y,r]-integral[b,x]
    return covered < .5 * pos[:,2] * pos[:,3]


def gt_for_frame(path, frame, geometry):
    annotated=np.loadtxt(path,delimiter=',',ndmin=2)
    rows=annotated[annotated[:,0]==frame]
    integral=ignore_integral(rows,geometry.original_hw)
    targets=rows[rows[:,7]!=0]
    b=targets[:,2:6].copy()
    b[:,2:]+=b[:,:2]
    retained=author_region_kept(b,integral)
    h,w=geometry.original_hw
    vh,vw=geometry.visible_hw
    scale=min(vh/h,vw/w)
    gt=[{'id':str(i),'class_id':int(r[7]),'box':box,
        'small':bool(r[4]*r[5]*scale**2<32**2),
        'ignore':bool(not keep or r[6]==0 or not 1<=int(r[7])<=10)}
        for i,(r,box,keep) in enumerate(zip(targets,b.tolist(),retained,strict=True))]
    return gt,integral


def cpu(x):
    return x.detach().cpu().numpy()


def decode_stages(raw,top,keep,pred,geometry,integral,full_high):
    """Preserve (level, canonical point, class) IDs through the actual kept indices."""
    passed=set()
    rows={}
    top_rows=[]
    device=raw[0]['points'].device
    rect=torch.tensor(geometry.valid_rect,device=device,dtype=torch.float32)
    for level,(head,tops) in enumerate(zip(raw,top,strict=True)):
        pts=head['points'][0].float()
        d=head['box'][0].float()
        decoded=torch.cat((pts-d[:,:2],pts+d[:,2:]),-1)
        decoded=decoded.maximum(rect[:2].repeat(2)).minimum(rect[2:].repeat(2))
        valid=head['valid'][0] & torch.isfinite(decoded).all(-1) & (decoded[:,2:]>decoded[:,:2]).all(-1)
        if full_high:
            valid &= ((pts>=rect[:2])&(pts<rect[2:])).all(-1)
        probabilities=head['cls'][0].float().sigmoid()
        if full_high:
            probabilities=(probabilities*head['ctr'][0].float().reshape(-1,1).sigmoid()).sqrt()
        selected=cpu(valid)
        original=cpu(invert_boxes(decoded[valid],geometry))
        keep_region=author_region_kept(original,integral)
        raw_ids=cpu(head['canonical_ids'][0])[selected][keep_region]
        raw_scores=cpu(probabilities[valid])[keep_region]
        raw_boxes=original[keep_region]
        for point,scores,box in zip(raw_ids.tolist(),raw_scores.tolist(),raw_boxes.tolist(),strict=True):
            for cls,score in enumerate(scores,1):
                if np.isfinite(score):
                    identifier=f'{level}:{point}:{cls}'
                    if identifier in rows:
                        raise ValueError('Duplicate raw level/point/class identity')
                    rows[identifier]={'id':identifier,'class_id':cls,'box':box,'score':score}
                    if score>float(np.float32(decode.SCORE_THRESHOLD)):
                        passed.add(identifier)
        for point,cls,valid in zip(cpu(tops['canonical_ids'][0]).tolist(),
                                   cpu(tops['labels'][0]).tolist(),cpu(tops['valid'][0]).tolist(),strict=True):
            if full_high and not valid:
                continue  # the original Full-high NMS receives materialized candidates
            ident=f'{level}:{point}:{cls}' if valid else None
            top_rows.append(ident)
    top_boxes=torch.cat([x['boxes'][0][x['valid'][0]] if full_high else x['boxes'][0] for x in top])
    top_scores=torch.cat([x['scores'][0][x['valid'][0]] if full_high else x['scores'][0] for x in top])
    top_labels=torch.cat([x['labels'][0][x['valid'][0]] if full_high else x['labels'][0] for x in top])
    valid=torch.cat([x['valid'][0] for x in top]) if not full_high else torch.ones_like(top_scores,dtype=torch.bool)
    prefix=keep[:500][valid[keep[:500]]]
    # This compares the observed production NMS order against the actual return, without another NMS.
    if not (torch.equal(invert_boxes(top_boxes[prefix],geometry).cpu(),pred['boxes'])
            and torch.equal(top_scores[prefix].cpu(),pred['scores'])
            and torch.equal(top_labels[prefix].cpu(),pred['labels'])):
        raise ValueError('Observed NMS prefix does not reproduce production detections')
    top_projected=cpu(invert_boxes(top_boxes,geometry))
    scores_cpu=cpu(top_scores)
    region_mask=author_region_kept(top_projected,integral)
    top_valid=[i for i,key in enumerate(top_rows) if key is not None and region_mask[i]]
    for i in top_valid:
        identifier=top_rows[i]
        if identifier not in passed:
            raise ValueError('A legal production TopK identity is missing from the score stage')
        item=rows[identifier]
        if item['box']!=top_projected[i].tolist() or item['score']!=float(scores_cpu[i]):
            raise ValueError('Decoded raw geometry/score differs from the production TopK identity')
    accepted=set(top_valid)
    ids={'raw':list(rows),'score':[key for key in rows if key in passed],
         'topk':[top_rows[i] for i in top_valid],
         'nms':[top_rows[i] for i in cpu(keep).tolist() if i in accepted],
         'final':[top_rows[i] for i in cpu(prefix).tolist() if i in accepted]}
    return {stage:[rows[key] for key in names] for stage,names in ids.items()}


class CandidateTap:
    def __init__(self,args,selected,output):
        self.args=args
        self.selected=selected
        self.output=output
        self.raw=OrderedDict()
        self.event_recording=False
        self.full_top=None
        self.nms=None
        self.pending={}
        self.seen=set()
        self.full_high_writes=0

    def observe_topk(self, operation):
        def wrapped(raw,rect):
            top=operation(raw,rect)
            if not self.event_recording:
                self.raw[id(top)]=raw
                if len(self.raw)>16:
                    self.raw.popitem(last=False)
            return top
        return wrapped

    def event_capture(self,operation):
        def wrapped(model,*args,**kwargs):
            original=model.readout
            shared=None
            def readout(*inputs,**params):
                nonlocal shared
                raw=original(*inputs,**params)
                keys=('cls','box','points','valid','canonical_ids')
                if shared is None:
                    shared=tuple({key:row[key].clone() for key in keys} for row in raw)
                else:
                    for target,source in zip(shared,raw,strict=True):
                        for key in keys:
                            target[key].copy_(source[key])
                return raw
            self.event_recording=True
            try:
                with patch.object(model,'readout',readout):
                    graph,top,info=operation(model,*args,**kwargs)
            finally:
                self.event_recording=False
            self.raw[id(top)]=shared
            return graph,top,info
        return wrapped

    def observed_nms(self,operation):
        def wrapped(*args,**kwargs):
            keep=operation(*args,**kwargs)
            self.nms=keep
            return keep
        return wrapped

    def materialize(self,operation):
        def wrapped(top):
            self.full_top=top
            return operation(top)
        return wrapped

    def postprocess(self,operation,full_high):
        def wrapped(candidates,geometry):
            self.nms=None
            pred=operation(candidates,geometry)
            top=self.full_top if full_high else candidates
            raw=self.raw.get(id(top))
            if self.nms is None or raw is None:
                raise RuntimeError('Production candidate or NMS tap was bypassed')
            mode='full_high' if full_high else 'v7'
            self.pending[mode]=raw,top,self.nms,pred[0] if full_high else pred,geometry[0] if full_high else geometry
            return pred
        return wrapped

    def write(self,operation):
        def wrapped(file,frame,pred):
            operation(file,frame,pred)
            path=Path(file.name)
            seq=path.stem
            mode=path.parent.name
            if self.args.full_high_predictions is not None and mode=='event':
                destination=self.args.full_high_predictions_partial
                if self.full_high_writes==0:
                    destination.mkdir(parents=True,exist_ok=False)
                if 'full_high' not in self.pending:
                    raise RuntimeError('Paired Full-high prediction is missing')
                with (destination/f'{seq}.txt').open('a') as full_output:
                    operation(full_output,frame,self.pending['full_high'][3])
                self.full_high_writes+=1
            if (seq,frame) in self.selected:
                for arm, (raw,top,keep,pred,geo) in self.pending.items():
                    label=f'v7_{mode}' if arm=='v7' else 'full_high'
                    gt,igr=gt_for_frame(self.args.vid_root/'annotations'/f'{seq}.txt',frame,geo)
                    checkpoint=self.args.v7_checkpoint_sha256 if arm=='v7' else self.args.full_high_checkpoint_sha256
                    record={'run_id':self.args.run_id,'sequence_id':seq,'frame_id':frame,
                            'checkpoint':checkpoint,'mode':label,'gt':gt,
                            'ignore_policy':'author ignored-region mask and 50% overlap cutoff on native xywh; ignore GT score zero; candidates filtered for audit after observing production keep indices',
                            'stages':decode_stages(raw,top,keep,pred,geo,igr,arm=='full_high')}
                    key=seq,frame,label
                    if key in self.seen:
                        raise RuntimeError(f'Duplicate diagnostic frame: {key}')
                    self.output.write(json.dumps(record,allow_nan=False,separators=(',',':'))+'\n')
                    self.seen.add(key)
            self.pending.clear()
        return wrapped

    def install(self,stack):
        stack.enter_context(patch.object(prod_video,'topk_static',self.observe_topk(prod_video.topk_static)))
        stack.enter_context(patch.object(v62_model,'topk_static',self.observe_topk(v62_model.topk_static)))
        stack.enter_context(patch.object(prod_video,'capture_v61_frame',self.event_capture(prod_video.capture_v61_frame)))
        stack.enter_context(patch.object(v61_runtime,'batched_nms',self.observed_nms(v61_runtime.batched_nms)))
        stack.enter_context(patch.object(decode,'batched_nms',self.observed_nms(decode.batched_nms)))
        stack.enter_context(patch.object(prod_video,'materialize_static',self.materialize(prod_video.materialize_static)))
        stack.enter_context(patch.object(prod_video,'postprocess_graph_candidates',self.postprocess(prod_video.postprocess_graph_candidates,False)))
        stack.enter_context(patch.object(prod_video,'postprocess_candidates',self.postprocess(prod_video.postprocess_candidates,True)))
        stack.enter_context(patch.object(prod_video,'write_predictions',self.write(prod_video.write_predictions)))


def main():
    from project_config import FULL_HIGH_SHA
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frame-manifest',type=Path,required=True,
        help='JSON with frames entries containing sequence and actual frame number')
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--candidates',type=Path,required=True,help='New candidates.jsonl.gz path')
    parser.add_argument('--stage-timing',type=Path,help='New optional stage timing audit JSONL')
    parser.add_argument('--full-high-predictions',type=Path,
        help='New directory for all paired Full-high author-format TXT predictions')
    parser.add_argument('production',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    if args.production[:1]==['--']:
        args.production=args.production[1:]
    query=argparse.ArgumentParser(add_help=False)
    query.add_argument('--vid-root',type=Path,required=True)
    query.add_argument('--architecture',choices=('v7',),required=True)
    query.add_argument('--checkpoint-sha256',required=True)
    query.add_argument('--inference-only',action='store_true',required=True)
    prod,_=query.parse_known_args(args.production)
    args.vid_root=prod.vid_root
    args.v7_checkpoint_sha256=prod.checkpoint_sha256
    args.full_high_checkpoint_sha256=FULL_HIGH_SHA
    frames=json.loads(args.frame_manifest.read_bytes())['frames']
    selected={(x['sequence'],int(x['frame'])) for x in frames}
    if not selected or len(selected)!=len(frames):
        raise ValueError('Expected unique selected frames')
    if args.candidates.suffix!='.gz':
        parser.error('--candidates must be a new .jsonl.gz file')
    if args.candidates.exists():
        raise FileExistsError(args.candidates)
    if args.full_high_predictions is not None:
        path=args.full_high_predictions
        args.full_high_predictions_partial=path.with_name(path.name+'.partial')
        for destination in (path,args.full_high_predictions_partial):
            if destination.exists():
                raise FileExistsError(destination)
    partial=args.candidates.with_name(args.candidates.name+'.partial')
    with gzip.open(partial,'xt',compresslevel=1) as target, ExitStack() as stack:
        tap=CandidateTap(args,selected,target)
        tap.install(stack)
        if args.stage_timing is not None:
            from video_readiness.r0_timing import install_stage_tap
            timing=stack.enter_context(args.stage_timing.open('x'))
            install_stage_tap(stack,prod_video,timing)
        prod_video.main(args.production)
        expected={(s,f,m) for s,f in selected for m in ('v7_dense','v7_event','full_high')}
        if tap.seen!=expected:
            raise RuntimeError(f'Candidate diagnostic coverage differs: missing {sorted(expected-tap.seen)}')
        if args.full_high_predictions is not None and tap.full_high_writes!=2846:
            raise RuntimeError('Full-high TXT export must cover all 2846 paired frames')
    partial.rename(args.candidates)
    if args.full_high_predictions is not None:
        args.full_high_predictions_partial.rename(args.full_high_predictions)


if __name__=='__main__':
    main()
