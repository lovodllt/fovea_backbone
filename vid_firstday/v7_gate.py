"""V7 single-5090 gate, with independent camera and readout checks."""
import argparse
from collections import Counter
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import project_config as cfg
from stage1b.data import file_sha256
from . import v61_gate, v62_gate
from .device_job import put

PREFIX = 'v7_gate'


def quarter_history(model, device):
    import torch
    from v6_snn_backbone.v62_history import aligned_history
    h, w = 5, 7
    ids = torch.arange(h*w, device=device)[None]
    result = {}
    generator = torch.Generator(device=device).manual_seed(215)
    for dtype in (torch.float32, torch.bfloat16):
        obs = torch.randn((1,h*w,384), device=device, dtype=dtype, generator=generator)
        old = torch.randn(obs.shape, device=device, dtype=dtype, generator=generator)
        table = torch.zeros_like(obs[0])
        for dy, dx in ((.25,-.75),(-.25,.75),(.5,0.)):
            motion = dict(p5_shift=torch.tensor([[dy,dx]],device=device), shift_confidence=torch.ones(1,device=device))
            expected = model._history(obs,old,ids,h,w,motion,False,None)
            actual = aligned_history(obs,old,ids,h,w,motion,table,cfg.V62_CONF_MIN)
            result[f'{dtype}:{dy},{dx}'] = all(torch.equal(actual[i],expected[i]) for i in (0,2,3))
    return result


def independent(model, device, dtype):
    import torch
    from v6_snn_backbone.v62_check import image_frame
    from v6_snn_backbone.v7_model import registered_reference
    from v6_snn_backbone.v62_frontend import tile_foreground
    from .v7_reference import (motion, mosaic, router_motion_checks, router_tile_checks,
                               synthetic_router_checks)
    root = cfg.VID_VAL / 'sequences/uav0000086_00000_v'
    previous = None
    checks = {}
    for frame in (233, 234):
        image, rect = image_frame((root / f'{frame:07d}.jpg').read_bytes(), cfg.DET_HW, device, dtype)
        if dtype == torch.float32:
            image = image.contiguous(memory_format=torch.channels_last)
        preview = model.route_preview(image, previous)
        if previous is not None:
            back = previous['backbone']
            expected = motion(back['low'], preview['cur8'])
            checks['motion'] = bool(torch.equal(expected, preview['camera_delta']))
            checks['p5_shift'] = bool(torch.equal(-expected.float()/4, preview['p5_shift']))
            a, covered = mosaic(back['ref_low8'], back['tile_origin'], back['tile_stamp'], preview['camera_offset'])
            b, mask = registered_reference(back['ref_low8'], back['tile_origin'], back['tile_stamp'], preview['camera_offset'])
            checks['mosaic'] = bool(torch.equal(mask, covered) and torch.equal(a[covered.expand_as(a)], b[covered.expand_as(b)]))
            if dtype == torch.float32:
                # Compare the preview that the deployed Model actually consumes.
                real_motion = router_motion_checks(back['low'], preview['cur8'],
                    (preview['camera_delta'], preview['shift_index'], preview['shift_confidence']))
                foreground = tile_foreground(previous['preds'], image.shape[2] // 32, image.shape[3] // 32)
                real_tiles = router_tile_checks(back['ref_low8'], preview['cur8'], back['tile_origin'],
                    back['tile_stamp'], preview['camera_offset'], foreground, model.theta,
                    (preview['active'], preview['threshold'], preview['membrane']))
                checks.update({f'router_real_{key}': value for key, value in (real_motion | real_tiles).items()})
                checks.update({f'router_synthetic_{key}': value
                               for key, value in synthetic_router_checks(device, model.theta).items()})
        count = None if previous is None else int(preview['active'].sum())
        output, state, info = model.step(image, previous, None, preview=preview, host_capacity=count, valid_rects=rect)
        from v6_snn_backbone.v62_reference import features_from_state
        features = features_from_state(state)
        raw = model._raw(state['preds'], features, rect)
        delta = state['backbone']['camera_offset'][:,None] - state['backbone']['tile_origin']
        h,w = features[-1].shape[-2:]
        xy = (delta.flip(-1)*8).reshape(len(rect),h,w,2)
        for i,tile in enumerate((4,2,1)):
            offsets = xy.repeat_interleave(tile,1).repeat_interleave(tile,2).flatten(1,2)
            checks[f'readout_p{i+3}'] = bool(torch.equal(output[i]['points'],raw[i]['points']+offsets))
        if previous is not None:
            old = previous['backbone']; new = state['backbone']; live = info['active'].bool()
            checks['silent_origin'] = bool(torch.equal(old['tile_origin'][~live], new['tile_origin'][~live]))
            checks['silent_stamp'] = bool(torch.equal(old['tile_stamp'][~live], new['tile_stamp'][~live]))
            hh, ww = old['ref_low8'].shape[-2:]
            mask = (~live).reshape(len(image), 1, hh//4, ww//4).repeat_interleave(4, 2).repeat_interleave(4, 3).expand_as(old['ref_low8'])
            checks['silent_reference_bytes'] = bool(torch.equal(old['ref_low8'][mask].contiguous().view(torch.uint8), new['ref_low8'][mask].contiguous().view(torch.uint8)))
            stale = (preview['camera_offset'][:,None]-old['tile_origin']).abs().amax(-1) > 2
            checks['stale_forces_active'] = bool((~stale | live).all())
        previous = state
    return {'passed':bool(checks) and all(checks.values()),'checks':checks}


def measure(out, library):
    import gc
    import torch
    from v6_snn_backbone import modern_video_parity, stream_smoke, v62_reference
    from v6_snn_backbone.modern_checkpoint import capture_v61_frame
    from v6_snn_backbone.v61_model import enable_deployment
    from v6_snn_backbone.v62_check import configure_ieee
    from v6_snn_backbone.v7_model import Model
    from v6_snn_backbone.v62_frontend import THETA_BG
    from v6_snn_backbone.v7_train import load_initial, gradient_check
    configure_ieee(); device=torch.device('cuda:0')
    if '5090' not in torch.cuda.get_device_name(device): raise ValueError('RTX 5090 required')
    def factory(dtype):
        m=Model();load_initial(m,cfg.V7_INIT);return m.to(device=device,dtype=dtype)
    b2=gradient_check(cfg.V7_INIT,cfg.VID_TRAIN,out/'real_b2.json',(384,640),device)
    if not b2['passed']: raise RuntimeError('real B2 failed')
    with torch.no_grad():
        quarters = quarter_history(factory(torch.float32),device)
    v61_gate.write(out/"quarter_history.json",quarters)
    for dtype in (torch.float64,torch.float32):
        model=factory(dtype).eval()
        if dtype==torch.float32: model.to(memory_format=torch.channels_last);enable_deployment(model)
        with torch.no_grad():
            result=v62_reference.fullframe_crosscheck(
                model, cfg.VID_VAL, cfg.DET_HW, device, dtype, fp32_scaled=dtype == torch.float32)
            result['v7_independent']=independent(model,device,dtype)
        result['passed']=result['passed'] and result['v7_independent']['passed']
        v61_gate.write(out/f'full_{str(dtype).removeprefix("torch.")}.json',result)
        del model;gc.collect();torch.cuda.empty_cache()
    with patch.object(sys,'argv',['v7','--vid-root',str(cfg.VID_VAL),'--checkpoint',str(cfg.FULL_HIGH_CHECKPOINT),'--checkpoint-sha256',cfg.FULL_HIGH_SHA,'--official-weights',str(cfg.TEACHER),'--output',str(out/'stream.json')]), patch.object(v61_gate,'spatial_cache',v62_reference.spatial_cache):
        stream_smoke.main(Model,configure=enable_deployment,channels_last=True,overflow_graphs=True,
            architecture='v7',single_graph=True,theta=THETA_BG,initialize=lambda m:load_initial(m,cfg.V7_INIT),
            capture_frame=capture_v61_frame,inspect_frame=partial(v61_gate.inspect_frame,out),
            stability_check=v62_gate.deployment_stability,
            audit_video=partial(modern_video_parity.verify_stream,read_spatial_cache=v62_reference.spatial_cache,
                read_gold=v62_reference.video_gold,raw_keys=('cls','box_logits','phase'),probability_key='cls'))


def assess(out,rc,label,revision,library):
    def read(name):
        p=out/name
        return json.loads(p.read_text()) if p.exists() else {}
    stream=read('stream.json');device=read(label+'_device.json');rows=stream.get('frames',[])
    warm=[r for r in rows if not r['cold']];summary=stream.get('summary',{});parity=stream.get('video_math',{})
    band=summary.get('in_band',{}).get('full_over_v6',{});stable=stream.get('stability',{})
    checks={'quarter_history':len(read('quarter_history.json'))==6 and all(read('quarter_history.json').values()),'completed':rc==0 and stream.get('status')=='complete',
      'exclusive_5090':device.get('exclusive') is True and '5090' in stream.get('gpu',''),
      'fp64':read('full_float64.json').get('passed') is True,'fp32':read('full_float32.json').get('passed') is True,
      'real_b2':read('real_b2.json').get('passed') is True,
      'bf16_448':stream.get('precision')=='BF16 autocast' and len(rows)==448 and len(warm)==441 and len(Counter(r['sequence'] for r in rows))==7,
      'one_launch':stream.get('full_frame_launch_pass') is True and all(r.get('graph_launches_per_warm_frame')==1 for r in warm),
      'zero_drop':bool(warm) and all(r.get('dropped')==0 for r in warm) and parity.get('dropped_tiles')==0,
      'silent_zero':parity.get('finite') is True and parity.get('frames')==448 and parity.get('silent_changed_cache_points')==0 and parity.get('silent_shallow_changed_points')==0,
      'stability':stable.get('passed') is True and stable.get('warm_frames')==100 and stable.get('deployment_graph') is True and stable.get('min_active_tiles',0)>0,
      'speed':summary.get('in_band',{}).get('frames',0)>0 and all(band.get(k,0)>=1.8 for k in ('p50_ms','p95_ms'))}
    from v6_snn_backbone.modern_checkpoint import v7_sources
    result={'passed':all(checks.values()),'checks':checks,'code_revision':revision,'init_sha256':cfg.V7_INIT_SHA,'v7_sources':v7_sources(),'checkpoint_sha256':cfg.V7_INIT_SHA,
      'graph_library_sha256':file_sha256(library),'band_ratio':band,'all_warm_ratio':summary.get('full_over_v6',{}),
      'video_math_diagnostic':parity,'stability':stable}
    v61_gate.write(out/'gate.json',result);put(out/'gate.json','v6_v7_gate.json');print(json.dumps(result),flush=True)
    return result['passed']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gpu',type=int,required=True);p.add_argument('--graph-library',type=Path,required=True);p.add_argument('--output',type=Path,default=cfg.V7_GATE);p.add_argument('--worker',action='store_true');a=p.parse_args()
    library=a.graph_library.resolve(strict=True);out=a.output.resolve()
    if file_sha256(cfg.V7_INIT)!=cfg.V7_INIT_SHA: raise ValueError('V7 E48 SHA mismatch')
    revision=(cfg.CLUSTER_CODE/'.deployed_revision').read_text().strip()
    if len(revision)!=40 or any(c not in '0123456789abcdef' for c in revision): raise ValueError('invalid deployed revision')
    if a.worker:
        if os.environ.get('VID_RUN')!=str(out) or not os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-'): raise ValueError('worker requires admission')
        measure(out,library);return
    out.mkdir(parents=True,exist_ok=False);label='v6_v7_gate_'+hashlib.sha256(str(out).encode()).hexdigest()[:12]
    env=dict(os.environ,VID_RUN=str(out),V61_CONDITIONAL_LIBRARY=str(library),V61_CONDITIONAL_SHA256=file_sha256(library))
    rc=subprocess.run([sys.executable,'-m','vid_firstday.device_job',str(a.gpu),label,'vid_firstday.v7_gate',*sys.argv[1:],'--worker'],env=env).returncode
    raise SystemExit(0 if assess(out,rc,label,revision,library) else 2)

if __name__=='__main__': main()
