"""Evaluate a single locked DET EMA on the full seven-sequence VisDrone VID val.

Two sequential modes: dense reinitializes every frame; event resets only at
sequence start and carries its scene memory. Both emit author's ten-column TXT
and use the same V4 top-k, NMS and CPU box conversion. No training or tuning.
"""
import argparse
import json
from importlib import import_module
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .modern_checkpoint import (architecture_args, model_for_v61, v61_sources, v62_sources, capture_v61_frame, v61_library)
from .smoke import capture, clone_tree, copy_tree, digest, percentile
from .v61_runtime import postprocess_graph_candidates
from stage1.train import state_sha
from v3.data import eval_geometry, prepare_rgb
from v4.decode import topk_static, materialize_static, postprocess_candidates

from project_config import DET_HW, ROUTE_THETA as THETA, FULL_HIGH_SHA, FULL_HIGH_CHECKPOINT as FULL_HIGH_DEFAULT, TEACHER as FULL_HIGH_OFFICIAL_DEFAULT, V61_BUCKETS
FULL_HIGH_STATE_SHA = '6bc36c3f63fe0afa47156040ab7422a7ee4ffe864bd9ebfbae4a90601cc17b7c'
FULL_HIGH_GATE_SOURCES = {
    'v4/detector.py':'27b31de9e23cb664bfb3092b2c6a40a04a0de4e1a638acecd6fc61400e3b11ca',
    'v4/backbone.py':'7738eba1dd113962d96487c4ffb66e84a05b68206a597e012ff53850ad563559',
    'v4/decode.py':'664a1eeea14f04c4a1037f0441f72c717d9010894c30d249823bdfca6dfe410b',
    'v3/detector.py':'ac84c8b6556a596acb4fd90c3c9f37bd237c027453f1a0ce7b0ecc3314614db3',
    'v3/backbone.py':'73b58325e02a1675773194532180965508d899362dd3e51bbe8c7151649745d4',
}


def list_sequences(root, expected=2846):
    parent = root / 'sequences'
    dirs = sorted(p for p in parent.iterdir() if p.is_dir())
    if len(dirs) != 7:
        raise ValueError(f'expected seven sequence directories, found {len(dirs)}')
    result = []
    for directory in dirs:
        items = sorted((int(p.stem), p) for p in directory.iterdir()
                       if p.suffix.lower() in ('.jpg', '.jpeg') and p.stem.isdigit())
        if not items or len({x[0] for x in items}) != len(items):
            raise ValueError(f'{directory}: missing/duplicate frame numbers')
        if any(b[0] != a[0]+1 for a,b in zip(items, items[1:])):
            raise ValueError(f'{directory}: non-contiguous frame numbers')
        result.append((directory.name, items))
    total = sum(len(items) for _,items in result)
    if total != expected:
        raise ValueError(f'expected {expected} actual frames, found {total}')
    return result


def read_rgb(path):
    with Image.open(path) as f:
        return np.array(f.convert('RGB'), dtype=np.uint8, copy=True)


def sync_time(device, fn):
    torch.cuda.synchronize(device)
    begin = time.perf_counter()
    result = fn()
    torch.cuda.synchronize(device)
    return (time.perf_counter() - begin)*1000, result


def capture_bucket(model, image, state, route, rect, bucket, host_capacity=None, direct_shallow=False):
    return capture(model,image,state,route,rect,topk_static,bucket,pass_rect=True,
                   host_capacity=host_capacity,direct_shallow=direct_shallow)


def write_predictions(file, frame, pred):
    order = pred['scores'].argsort(descending=True, stable=True)
    for box, score, label in zip(pred['boxes'][order].tolist(), pred['scores'][order].tolist(),
                                  pred['labels'][order].tolist(), strict=True):
        x1,y1,x2,y2 = box
        file.write(f'{frame},-1,{x1:.8g},{y1:.8g},{x2-x1:.8g},{y2-y1:.8g},'
                   f'{score:.9g},{label},-1,-1\n')


def summarize(rows):
    event = [r for r in rows if r['mode']=='event' and not r['cold']]
    inband = [r for r in event if .08 <= r['active']/r['tiles'] <= .20]
    by_mode = {}
    for mode in ('dense','event'):
        selected = [r for r in rows if r['mode']==mode]
        by_mode[mode] = {'frames':len(selected), 'total_ms':percentile([r['elapsed_ms'] for r in selected]),
                         'cold_ms':percentile([r['elapsed_ms'] for r in selected if r['cold']]),
                         'warm_ms':percentile([r['elapsed_ms'] for r in selected if not r['cold']])}
    result={'modes':by_mode, 'event_in_band_8_20':{'frames':len(inband),
            'elapsed_ms':percentile([r['elapsed_ms'] for r in inband]),
            'per_sequence':{n:sum(r['sequence']==n for r in inband) for n in sorted({r['sequence'] for r in rows})}},
            'event_active_tiles':sum(r['active'] for r in event),
            'event_physical_tiles':sum(r['tiles'] for r in event),
            'event_fallback_frames':sum(r['fallback'] for r in event),
            'event_dropped_tiles':sum(r['dropped'] for r in event)}
    paired=[r for r in rows if r['mode']=='event' and r.get('full_high_ms') is not None]
    def pairing(selected):
        high=percentile([r['full_high_ms'] for r in selected])
        v6=percentile([r['elapsed_ms'] for r in selected])
        return {'frames':len(selected),'full_high_ms':high,'v6_event_ms':v6,
            'full_high_over_event':None if not selected else {
                key:high[key]/v6[key] for key in ('p50_ms','p95_ms')},
            'per_sequence':{n:sum(r['sequence']==n for r in selected)
                for n in sorted({r['sequence'] for r in paired})}}
    if paired:
        result['paired_full_high']={
            'all':pairing(paired),
            'subsequent':pairing([r for r in paired if not r['cold']]),
            'activity_8_20':pairing([r for r in paired if not r['cold'] and .08<=r['active']/r['tiles']<=.20]),
            'overflow':pairing([r for r in paired if not r['cold'] and r['active']>512]),
            'ratio_definition':'ratio of paired-subset Full-high and event latency percentiles, not median of framewise ratios',
        }
    return result



def score_results(args, meta, sequences):
    """CPU-only and restartable: reuse a previously written metric, never rerun it."""
    if shutil.which(args.octave) is None:
        raise RuntimeError('Octave is required for official VID evaluation')
    if not (args.scorer_dir/'score_visdrone_vid.m').is_file() or not (args.scorer_dir/'author_vid_b5712fb').is_dir():
        raise RuntimeError('missing author scoring wrapper or toolkit')
    def oq(path):
        return str(Path(path).resolve()).replace("'", "''")
    metrics = {}
    names = {n for n,_ in sequences}
    for mode in ('dense','event'):
        if {p.stem for p in (args.output/mode).glob('*.txt')} != names:
            raise RuntimeError(f'{mode} prediction files do not cover all sequences')
        timing = args.output / f'{mode}.timing.jsonl'
        if not timing.is_file() or sum(1 for _ in timing.open()) != 2846:
            raise RuntimeError(f'{mode} does not have 2846 frame timing records')
        metric=args.output/f'{mode}.official.json'
        if not metric.exists():
            temp=metric.with_suffix('.json.tmp')
            program=(f"addpath('{oq(args.scorer_dir)}'); "
                     f"r=score_visdrone_vid('{oq(args.vid_root)}','{oq(args.output/mode)}'); "
                     f"f=fopen('{oq(temp)}','w'); if f<0,error('open metric');end; "
                     "fputs(f,jsonencode(r));fclose(f);")
            completed=subprocess.run([args.octave,'--quiet','--eval',program],
                text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=False)
            (args.output/f'{mode}.official.log').write_text(completed.stdout)
            if completed.returncode != 0 or not temp.is_file():
                raise RuntimeError(f'official VID {mode} scoring failed exit={completed.returncode}')
            json.loads(temp.read_text())
            temp.replace(metric)
        metrics[mode]=json.loads(metric.read_text())
    meta['official_vid_scores']=metrics
    meta['score_toolkit']='author_visdrone_vid_b5712fbf787a96dea4343475bcea2c849328215b'
    meta['status']='complete';meta['phase']='complete'
    temp=args.output/'status.json.tmp'
    temp.write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
    temp.replace(args.output/'status.json')


def main(argv=None, *, frozen=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vid-root',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--checkpoint-sha256')
    parser.add_argument('--state-sha256')
    parser.add_argument('--checkpoint-meta',type=Path,help='finetune best_ema.json')
    parser.add_argument('--octave',default='octave')
    parser.add_argument('--scorer-dir',type=Path,default=Path(__file__).resolve().parents[1]/'video_readiness')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--full-high-checkpoint',type=Path,default=FULL_HIGH_DEFAULT)
    parser.add_argument('--full-high-official-weights',type=Path,default=FULL_HIGH_OFFICIAL_DEFAULT)
    phase=parser.add_mutually_exclusive_group()
    architecture_args(parser, choices=("v61", "v62", "v7"))
    phase.add_argument('--inference-only',action='store_true')
    phase.add_argument('--score-only',action='store_true')
    args=parser.parse_args(argv)
    sequences=list_sequences(args.vid_root)
    annotations=args.vid_root/'annotations'
    if {p.stem for p in annotations.glob('*.txt')} != {n for n,_ in sequences}:
        raise ValueError('VID annotations must match the seven sequence names')
    v62=args.architecture in ('v62', 'v7')
    if v62 and not args.inference_only:
        parser.error('V6.2 official scoring runs on the workstation')
    if args.score_only:
        meta=json.loads((args.output/'status.json').read_text())
        if meta.get('status') != 'inference_complete':
            raise ValueError('score-only requires completed inference receipt')
        score_results(args,meta,sequences)
        return
    if not all((args.checkpoint,args.checkpoint_sha256,args.state_sha256,args.checkpoint_meta)):
        parser.error('inference requires checkpoint, both SHA values, and checkpoint-meta')
    if not torch.cuda.is_available() or not args.device.startswith('cuda'):
        raise RuntimeError('inference requires CUDA')
    if v62 and '5090' not in torch.cuda.get_device_name(torch.device(args.device)):
        raise RuntimeError('V6.2 official VID inference requires an RTX 5090')
    if digest(args.checkpoint)!=args.checkpoint_sha256:
        raise ValueError('checkpoint SHA-256 mismatch')
    best=json.loads(args.checkpoint_meta.read_text())
    if best.get('checkpoint_sha256') != args.checkpoint_sha256 or best.get('state_sha256') != args.state_sha256:
        raise ValueError('best_ema.json hashes do not match selected checkpoint')
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if not isinstance(ck,dict) or 'model' not in ck or ck.get('epoch') != best.get('epoch'):
        raise ValueError('expected DET best_ema.pt model and matching best_ema.json epoch')
    if state_sha(ck['model'])!=args.state_sha256:
        raise ValueError('DET EMA model state SHA-256 mismatch')
    if ck.get('identity',{}).get('architecture','prod') != args.architecture:
        raise ValueError('checkpoint architecture differs from inference')
    torch.set_num_threads(1)
    source_key=f'{args.architecture}_sources'
    sources=v62_sources() if v62 else v61_sources()
    if args.architecture == 'v7':
        from .modern_checkpoint import v7_sources
        sources = v7_sources()
    if frozen is None and ck['identity'][source_key] != sources:
        raise ValueError(f'{args.architecture} detector source mismatch')
    from .v61_model import enable_deployment
    theta = THETA
    if v62:
        from .v62_model import Model, topk_static as detector_topk
        if args.architecture == 'v7':
            from .v7_model import Model, THETA_BG
            theta = THETA_BG
        if frozen is not None:
            from .v62_frontend import Model, THETA_BG
            frozen(args, ck)
            theta = THETA_BG
        model=Model(theta=theta)
    else:
        model=model_for_v61(theta=THETA)
        detector_topk=topk_static
    model.load_state_dict(ck['model'],strict=True)
    model.to(args.device).eval()
    if digest(args.full_high_checkpoint)!=FULL_HIGH_SHA:
        raise ValueError('Full-high gate checkpoint SHA mismatch')
    full_ck=torch.load(args.full_high_checkpoint,map_location='cpu',weights_only=True)
    if full_ck.get('epoch')!=12 or full_ck.get('identity',{}).get('arm')!='full_high':
        raise ValueError('expected locked Full-high E12 gate checkpoint')
    if state_sha(full_ck['model'])!=FULL_HIGH_STATE_SHA:
        raise ValueError('Full-high gate state SHA mismatch')
    from v4.detector import Detector
    identity=full_ck['identity']
    full_high_sources = {
        name: digest(import_module(name.removesuffix('.py').replace('/', '.')).__file__)
        for name in FULL_HIGH_GATE_SOURCES
    }
    if full_high_sources!=FULL_HIGH_GATE_SOURCES:
        raise ValueError('Full-high gate source SHA mismatch')
    full_high=Detector('full_high',identity['width'],identity['k'],args.full_high_official_weights)
    full_high.load_state_dict(full_ck['model'],strict=True)
    full_high.to(args.device,memory_format=torch.channels_last).eval()
    del full_ck

    model.to(memory_format=torch.channels_last)
    enable_deployment(model)
    dev=torch.device(args.device)
    torch.cuda.reset_peak_memory_stats(dev)
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    meta={'status':'incomplete','checkpoint_sha256':args.checkpoint_sha256,
          'ema_state_sha256':args.state_sha256,'checkpoint_identity':ck.get('identity'),
          'checkpoint_epoch':ck.get('epoch'),'det_best_metadata':best,'theta':theta,'fixed_threshold_not_tuned_on_vid':True,
          'architecture':args.architecture, f'{args.architecture}_graph_library_sha256':digest(v61_library()),
          'model_source_sha256':digest(Path(__file__).with_name(f'{args.architecture}_model.py' if frozen is None else 'v62_frontend.py')),
          'shallow_source_sha256':digest(Path(__file__).with_name('modern_shallow.py')),
          'gpu':torch.cuda.get_device_name(dev),'batch':1,'precision':'BF16 autocast',
          'full_high_reference':None if full_high is None else {
              'checkpoint':str(args.full_high_checkpoint), 'checkpoint_sha256':FULL_HIGH_SHA,
              'state_sha256':FULL_HIGH_STATE_SHA,'layout':'channels_last',
              'official_weights':str(args.full_high_official_weights),
              'official_weights_sha256':'983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d',
              'source_sha256':full_high_sources,
              'scope':'same decoded host RGB through resize, graph/topk, NMS and CPU boxes',
              'schedule':'one paired timing on every event frame, alternating order'},
          'scope':'decoded host RGB to original CPU boxes; JPEG read and disk writes excluded',
          'sequence_counts':{name:len(frames) for name,frames in sequences},'errors':[]}
    if frozen is not None:
        meta.update(frozen.identity, fixed_threshold_not_tuned_on_vid=False,
                    theta_source="fixed across videos; selected on seven 64-frame VID gate windows")
    if args.architecture == 'v7':
        meta.update(training_data="VisDrone VID-train clips and DET-train replay",
                    fixed_threshold_not_tuned_on_vid=False, theta_source="inherited frozen frontend threshold")
    def save():
        meta['summary']=summarize(rows)
        tmp=args.output/'status.json.tmp'
        tmp.write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
        tmp.replace(args.output/'status.json')
    save()
    whole=None
    try:
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            sample=read_rgb(sequences[0][1][0][1]);g=eval_geometry(sample.shape[:2],DET_HW)
            image=prepare_rgb(torch.from_numpy(sample).to(dev),g)
            image=image.contiguous(memory_format=torch.channels_last)
            rect=torch.tensor([g.valid_rect],device=dev,dtype=torch.float32)
            _,cold,_=model.step(image,None,512,valid_rects=rect)
            state=clone_tree(cold)
            side=torch.cuda.Stream(device=dev)
            side.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(side):
                for _ in range(2):
                    _=model.route_preview(image,state)
                    raw,_,_=model.step(image,None,512,valid_rects=rect)
                    _=detector_topk(raw,rect)
            torch.cuda.current_stream(dev).wait_stream(side)
            total=(image.shape[-2]//32)*(image.shape[-1]//32)
            limits = getattr(model, "overflow_limits", (768, 1024, 1536))
            caps=tuple(sorted({c for c in (*limits,total) if 512<c<=total}))
            whole=capture_v61_frame(model,image,state,rect,(*V61_BUCKETS,*caps))
            dense=torch.cuda.CUDAGraph()
            with torch.cuda.graph(dense):
                raw,_,_=model.step(image,None,512,valid_rects=rect)
                dense_candidates=detector_topk(raw,rect)
            full_graph=None
            if full_high is not None:
                warm_stream=torch.cuda.Stream(device=dev)
                warm_stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(warm_stream):
                    for _ in range(5):
                        full_raw,_=full_high(image,rect)
                        _=topk_static(full_raw,rect)
                torch.cuda.current_stream(dev).wait_stream(warm_stream)
                full_graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(full_graph):
                    full_raw,_=full_high(image,rect)
                    full_candidates=topk_static(full_raw,rect)
            meta['capture_counts']={'event_bucket_count':len(V61_BUCKETS)+len(caps),'dense':1,
                                    'full_high':int(full_graph is not None), 'complete_frame':int(whole is not None)}
            meta['cold_attention']={'height_tiles':image.shape[-2]//32,'width_tiles':image.shape[-1]//32,
                'tokens':(image.shape[-2]//32)*(image.shape[-1]//32), 'heads':8, 'blocks':2,
                'padded_token_sentinel':1,
                'note':'GPU peak includes graph pools; no assumption that attention matrix is materialized'}
            meta['gpu_peak_after_capture_bytes']={'allocated':torch.cuda.max_memory_allocated(dev),
                                                  'reserved':torch.cuda.max_memory_reserved(dev)}
            save()
            paired_ordinal=0
            for mode in ('dense','event'):
                (args.output/mode).mkdir()
                with (args.output/f'{mode}.timing.jsonl').open('x') as timing:
                    for sequence,frames in sequences:
                        with (args.output/mode/f'{sequence}.txt').open('x') as output:
                            for index,(frame_no,path) in enumerate(frames):
                                rgb=read_rgb(path)
                                geometry=eval_geometry(rgb.shape[:2],DET_HW)
                                rect.copy_(torch.tensor([geometry.valid_rect],device=dev,dtype=torch.float32))
                                def inference():
                                    image.copy_(prepare_rgb(torch.from_numpy(rgb).to(dev),geometry))
                                    info=None
                                    if mode=='dense':
                                        dense.replay();cand=dense_candidates
                                        active=tiles=None;bucket=None;fallback=False
                                    elif index==0:
                                        raw,new,info=model.step(image,None,512,valid_rects=rect)
                                        copy_tree(state,new);cand=detector_topk(raw,rect)
                                        active=None;tiles=info['active'].numel();bucket='cold';fallback=False
                                    else:
                                        graph,cand,info=whole
                                        launches_before=graph.launches
                                        graph.replay()
                                        if graph.launches-launches_before != 1:
                                            raise RuntimeError(f'{args.architecture} complete frame issued unexpected graph launch count')
                                        active=None;tiles=info['active'].numel();bucket=None;fallback=False
                                    pred=postprocess_graph_candidates(cand,geometry)
                                    return pred,active,tiles,info,bucket,fallback,cand
                                def baseline_inference():
                                    image.copy_(prepare_rgb(torch.from_numpy(rgb).to(dev),geometry))
                                    full_graph.replay()
                                    candidates=materialize_static(full_candidates)
                                    pred=postprocess_candidates(candidates,[geometry])[0]
                                    return pred,len(candidates[0]['scores'])
                                paired=(mode=='event' and full_graph is not None)
                                # Alternate per-frame order, with no JSON/output I/O between timings.
                                baseline_first=paired and paired_ordinal%2==0
                                if baseline_first:
                                    full_ms,(full_pred,full_count)=sync_time(dev,baseline_inference)
                                elapsed,(pred,active,tiles,info,bucket,fallback,cand)=sync_time(dev,inference)
                                if paired and not baseline_first:
                                    full_ms,(full_pred,full_count)=sync_time(dev,baseline_inference)
                                # Counters are transferred after both service intervals.
                                candidate_count=int(torch.cat([level['valid'][0] for level in cand]).sum().item())
                                dropped=None if info is None else int(info['dropped'].item())
                                if dropped:raise RuntimeError('active tiles lost')
                                if mode=='event':
                                    active=int(info['active_count'].item())
                                    if index>0:
                                        bucket=int(info['executed_slots'].item())
                                        fallback=active>512
                                write_predictions(output,frame_no,pred)
                                row={'mode':mode,'sequence':sequence,'frame':frame_no,'cold':mode=='dense' or index==0,
                                     'elapsed_ms':elapsed,'active':active,'tiles':tiles,'dropped':dropped,
                                     'bucket':bucket,'fallback':fallback,'candidates':candidate_count,'boxes':len(pred['boxes'])}
                                if whole is not None and mode=='event' and index>0:
                                    row['graph_launches_per_warm_frame']=1
                                    row['gpu_slots']=bucket
                                    row['padding_slots']=bucket-active
                                if paired:
                                    paired_ordinal+=1
                                    row.update(full_high_ms=full_ms,full_high_candidates=full_count,
                                               full_high_boxes=len(full_pred['boxes']),
                                               timing_order='full_then_event' if baseline_first else 'event_then_full')
                                timing.write(json.dumps(row)+'\n');rows.append(row)
                        output_count=sum(r['sequence']==sequence and r['mode']==mode for r in rows)
                        if output_count!=len(frames):raise RuntimeError('sequence frame count mismatch')
                        save()
            if len(rows)!=5692:raise RuntimeError('both modes must each process 2846 frames')
            if full_high is not None and sum(r.get('full_high_ms') is not None for r in rows)!=2846:
                raise RuntimeError('Full-high timing must cover every event frame')
            meta['gpu_peak_after_inference_bytes']={'allocated':torch.cuda.max_memory_allocated(dev),
                                                     'reserved':torch.cuda.max_memory_reserved(dev)}
            meta['phase']='inference_complete';meta['status']='inference_complete';save()
            if not args.inference_only:
                score_results(args,meta,sequences)

    except Exception as exc:
        meta['status']='error';meta['errors'].append({'type':type(exc).__name__,'message':str(exc)})
        save();raise
    finally:
        if whole is not None:
            whole[0].close()


if __name__=='__main__':
    main()
