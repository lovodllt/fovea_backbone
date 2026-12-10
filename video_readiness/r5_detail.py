"""Paired fixed-budget high/coarse real RGB samples with frozen box observations."""
import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from PIL import Image

from project_config import DET_HW
from v3.data import eval_geometry
from v6_snn_backbone.smoke import digest
from video_readiness.r5_ownership import (
    ARMS, Recoveries, filter_detections, frame_gt, increment, load_observations, route)
from video_readiness.r5_postprocess import matching, metrics


def observations(photo, frozen, scale):
    sampled = []
    for box in frozen:
        x1,y1,x2,y2 = np.floor(box[:4]*np.tile(scale,2)).astype(int)
        x1, x2 = np.clip([x1,x2+1],0,photo.shape[1])
        y1, y2 = np.clip([y1,y2+1],0,photo.shape[0])
        window = photo[y1:y2,x1:x2]
        if not window.size:
            raise ValueError('Expected an in-frame production box')
        # Both arms read the same 8x8 descriptor. Low resolution removes detail
        # from the source prior to the common crop read.
        patch = cv2.resize(window,(8,8),interpolation=cv2.INTER_LINEAR).astype(np.float32)/255.
        contrast = (np.abs(np.diff(patch,axis=0)).mean()+np.abs(np.diff(patch,axis=1)).mean())*.5
        sampled.append(np.r_[box,contrast])
    return sampled


def run(args):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    frames = json.loads(args.frames.read_text())['frames']
    if len(frames) != 28:
        raise ValueError('Expected fixed R0 manifest')
    results = []
    with ZipFile(args.dataset) as dataset:
        names = dataset.namelist()
        for seq in sorted({row['sequence'] for row in frames}):
            annotations = next(name for name in names if name.endswith(f'/annotations/{seq}.txt'))
            source_labels = np.loadtxt(dataset.open(annotations), delimiter=',', ndmin=2)
            frame_paths = {int(Path(name).stem): name for name in names if
                           f'/sequences/{seq}/' in name and name.endswith('.jpg')}
            frozen = load_observations(args.predictions / f'{seq}.txt')
            for anchor in [row['frame'] for row in frames if row['sequence']==seq]:
                conditions = [(arm, resolution) for arm in ARMS for resolution in ('native','half')]
                state = {key:{} for key in conditions}
                totals = {key:Counter() for key in conditions}
                delays = {key:Recoveries() for key in conditions}
                detail_delta = []
                for frame in range(anchor-4, anchor+5):
                    with Image.open(BytesIO(dataset.read(frame_paths[frame]))) as image:
                        native = np.array(image.convert('L'))
                    coarse = cv2.resize(native,(native.shape[1]//2,native.shape[0]//2),interpolation=cv2.INTER_AREA)
                    image_by_resolution = dict(native=native, half=coarse)
                    geo = eval_geometry(native.shape, DET_HW)
                    scale, offset = np.asarray(geo.scale_xy), np.asarray(geo.offset_xy)
                    gt, ignored = frame_gt(source_labels[source_labels[:,0]==frame],native.shape,scale,offset)
                    detections = frozen.get(frame, [])[:64]
                    reads = {res:observations(image, detections,
                             np.asarray(image.shape[::-1])/np.asarray(native.shape[::-1]))
                             for res,image in image_by_resolution.items()}
                    detail_delta.extend(abs(float(a[6])-float(b[6]))
                                        for a,b in zip(reads['native'],reads['half'],strict=True))
                    for key in conditions:
                        arm,resolution=key
                        next_state, proposals, meta, _, requests = route(
                            reads[resolution], state[key], arm, scale, offset)
                        state[key] = next_state
                        raw,nms = filter_detections(proposals, ignored)
                        increment(totals[key],'pre',metrics(gt,raw))
                        increment(totals[key],'post',metrics(gt,nms))
                        _, matched, _, _ = matching(gt,raw)
                        delays[key].update(gt,matched['all'],frame)
                        totals[key].update(frames=1, descriptor_pixels=64*len(detections),
                                           metadata_reads=meta, owner_requests=requests)
                results.append(dict(sequence=seq, anchor_frame=anchor,
                    paired_descriptor_difference=dict(
                        n=len(detail_delta), nonzero=sum(x>1e-6 for x in detail_delta),
                        max=max(detail_delta,default=0.)), groups={
                    f'{arm}_{res}':{
                        **totals[arm,res],
                        **{f'recovery_{d}': n for d,n in delays[arm,res].histogram.items()},
                        'recovery_end_pending':len(delays[arm,res].pending)}
                    for arm,res in conditions}))
            print(seq, flush=True)
    totals = {}
    for sample in results:
        for key, row in sample['groups'].items():
            totals.setdefault(key, Counter()).update(row)
    return dict(totals=totals, clips=results, manifest_sha256=digest(args.frames),
                method='Nine consecutive VID RGB frames centered at each of the original fixed 28 frames. '
                       'Router resets per clip; frozen E10 proposal boxes, classes, scores and top64 budget are '
                       'identical. Native vs half-resolution grayscale (area downsample) reads 8x8 equally sized '
                       'descriptors per proposal, with same fixed recurrence rule and bounds. Descriptor is '
                       'mean absolute pixel gradient, with a fixed 0.075 tolerance for donor eligibility. '
                       'This tests association sensitivity to pixel detail; it does not rerun E10 feature '
                       'extraction or implement a learned high-resolution readout, and equality of sample '
                       'count does not make downsample preprocessing cost equal.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset','predictions','frames','output'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps(run(args),indent=2)+'\n')
