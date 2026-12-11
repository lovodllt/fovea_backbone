"""Bounded, disposable COCO640 effective-B16 runtime configuration selection."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from project_config import CMAP_COCO_CLASSES, CMAP_COCO_HW, SEED
from . import probe_joint as joint
from . import probe_runtime_switch as switch
from .coco20k import PortableRows
from .joint_model import JointModel
from .runtime_switch import configure_runtime


INITIAL='7102792528188683d3a4ba89a30b50ce68995702d823cd8dc4489f9b5dd32e07'
REPO=Path(__file__).resolve().parents[1]
CONFIGS=(('A',4,True),('B',8,True),('C',16,True),('D',4,False),('E',8,False),('F',16,False))


def run_arm(factory,rows,mass,device,batch,checkpoint,record,flush):
    joint.cleanup(device)
    baseline=joint.memory(device)
    model=factory(checkpoint_blocks=checkpoint).to(device).train()
    optim=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.05)
    ema=[p.detach().clone() for p in model.parameters()]
    available=baseline['device_free']+baseline['reserved']
    record.update(status='running',samples=[],capacity_probe_steps=0,capacity_probe_ema_updates=0,
                  resident=joint.memory(device),environment=dict(start=switch.environment()))
    torch.cuda.reset_peak_memory_stats(device)
    lerp=torch._foreach_lerp_
    def count(*args,**kwargs):
        result=lerp(*args,**kwargs)
        if args[0] is ema: record['capacity_probe_ema_updates']+=1
        return result
    flush()
    with patch.object(torch,'_foreach_lerp_',count):
        for iteration in range(4):
            sample=joint.train_update(model,optim,ema,rows,batch,16//batch,mass,device,iteration*16,record,hw=CMAP_COCO_HW)
            if iteration==0: record['warmup']=sample
            else: record['samples'].append(sample)
            samples=[record['warmup'],*record['samples']]
            peaks={key:max(x[key] for x in samples) for key in ('peak_allocated','peak_reserved')}
            free=max(0,min(sample['device_free'],available-peaks['peak_reserved']))
            headroom=free/sample['device_total']
            record.update(safety_peaks_including_warmup=peaks,peak_headroom_fraction=headroom,
                          peak_headroom_bytes=free,AdamW_state_entries=len(optim.state),EMA_tensor_count=len(ema))
            flush()
            if headroom<.15:
                record.update(status='blocked_below_headroom',stopped_after_update=iteration+1)
                break
            if len(optim.state)!=len(ema): raise RuntimeError('Incomplete AdamW state')
        else:
            times=[s['cpu_wall_with_preprocessing_and_finite_checks_ms'] for s in record['samples']]
            record.update(status='complete',mean_update_ms=float(np.mean(times)))
    record['environment']['end']=switch.environment()
    flush()


def validate_calibration(path,initial,probe_hash,asset_hash,settings):
    data=json.loads(path.read_text())
    device=data.get('device',{})
    if device.get('type')!='cuda' or '5090' not in device.get('name',''):
        raise ValueError('Calibration was not run on RTX5090')
    if (data['initialization_sha256']!=initial or data['probe_manifest_sha256']!=probe_hash
            or data['asset_zip_sha256']!=asset_hash):
        raise ValueError('Calibration initialization, probe manifest or portable archive differs')
    sources=data['model_source_sha256']
    if any(joint.file_sha256(REPO/name)!=sha for name,sha in sources.items()):
        raise ValueError('Calibration model source differs')
    if not isinstance(data['selected_deterministic'],bool):
        raise ValueError('Calibration selected_deterministic must be boolean')
    det=data['selected_deterministic']
    mode=data['modes'][switch.MODES[det]]
    if mode.get('passed') is not True or mode.get('runtime')!=settings[det]:
        raise ValueError('Selected calibration mode is not passed or runtime differs')
    if not det and data.get('training_allowed') is not True:
        raise ValueError('Non-deterministic calibration does not allow training')
    return det,sources


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    receipt=dict(status='preflight',formal_optimizer_steps=0,formal_EMA_updates=0,
                 capacity_probe_steps=0,capacity_probe_ema_updates=0,configs=[],selected=None,
                 command=sys.argv,training_allowed=False)
    def flush():
        arms=[arm for config in receipt['configs'] for arm in config.get('arms',{}).values()]
        for field in ('capacity_probe_steps','capacity_probe_ema_updates'):
            receipt[field]=sum(a.get(field,0) for a in arms)
        joint.atomic_json(args.output/'runtime_choice.json',receipt)
    flush()
    try:
        torch.set_num_threads(2)
        settings={x:configure_runtime(x) for x in (True,False)}
        if {k:v for k,v in settings[True].items() if k!='deterministic_algorithms'}!={k:v for k,v in settings[False].items() if k!='deterministic_algorithms'}:
            raise ValueError('Runtime settings differ beyond the global switch')
        if not torch.cuda.is_available(): raise RuntimeError('RTX5090 unavailable')
        device=torch.device(args.device);torch.cuda.set_device(device);props=torch.cuda.get_device_properties(device)
        if '5090' not in props.name: raise ValueError('Target is not RTX5090')
        phash=joint.file_sha256(args.probe_manifest); dataset=json.loads(args.dataset_manifest.read_text())
        if dataset['probe_manifest_sha256']!=phash: raise ValueError('Dataset/probe manifest mismatch')
        torch.manual_seed(SEED);initial=JointModel(num_classes=CMAP_COCO_CLASSES).cpu();initial_hash=joint.model_hash(initial)
        if initial_hash!=INITIAL: raise ValueError('80-class initial state mismatch')
        asset_hash=joint.file_sha256(args.asset_zip)
        det,sources=validate_calibration(args.calibration,initial_hash,phash,asset_hash,settings)
        configure_runtime(det);switch.require_mode(det,settings[det])
        rows=list(PortableRows(args.asset_zip,args.probe_manifest,split='train20k'))
        if len(rows)!=32: raise ValueError('Expected 32 frozen train images')
        def factory(*,checkpoint_blocks=False):
            m=JointModel(num_classes=CMAP_COCO_CLASSES,checkpoint_blocks=checkpoint_blocks).cpu()
            m.load_state_dict(initial.state_dict(),strict=True);return m
        receipt.update(status='running',deterministic=det,runtime=settings[det],device=props.name,
            device_total=props.total_memory,initialization_sha256=initial_hash,model_source_sha256=sources,
            dataset_manifest_sha256=joint.file_sha256(args.dataset_manifest),probe_manifest_sha256=phash,
            asset_zip_sha256=asset_hash,calibration_sha256=joint.file_sha256(args.calibration),
            selector_source_sha256=joint.file_sha256(Path(__file__)),environment_start=switch.environment())
        blocked={True:False,False:False}
        for label,batch,checkpoint in CONFIGS:
            config=dict(label=label,microbatch=batch,accumulation=16//batch,checkpoint_blocks=checkpoint,arms={})
            receipt['configs'].append(config)
            if blocked[checkpoint]:
                config.update(status='skipped_larger_after_unsafe');flush();continue
            for mass in (False,True):
                arm=switch.ARMS[mass]; state=dict(status='pending',capacity_probe_steps=0,capacity_probe_ema_updates=0)
                config['arms'][arm]=state;flush()
                switch.execute_condition(lambda:run_arm(factory,rows,mass,device,batch,checkpoint,state,flush),state)
                flush()
            if all(x['status']=='complete' for x in config['arms'].values()):
                config.update(status='safe',mean_update_ms=float(np.mean([x['mean_update_ms'] for x in config['arms'].values()])),
                              minimum_headroom_fraction=min(x['peak_headroom_fraction'] for x in config['arms'].values()))
            else:
                config['status']='unsafe';blocked[checkpoint]=True
            flush()
        candidates=[x for x in receipt['configs'] if x['status']=='safe']
        if candidates:
            fastest=min(x['mean_update_ms'] for x in candidates)
            near=[x for x in candidates if x['mean_update_ms']<=fastest*1.05]
            winner=max(near,key=lambda x:(x['minimum_headroom_fraction'],-x['mean_update_ms']))
            receipt['selected']={k:winner[k] for k in ('label','microbatch','accumulation','checkpoint_blocks','mean_update_ms','minimum_headroom_fraction')}
            receipt['selected'].update(deterministic=det,effective_batch=16)
            receipt.update(status='complete',training_allowed=True,selection_rule='fastest two-arm mean; within 5% choose larger minimum headroom')
        else:
            receipt.update(status='blocked_no_safe_configuration',training_allowed=False)
    except Exception as error:
        receipt.update(status='incomplete',exception=f'{type(error).__name__}: {error}');raise
    finally:
        receipt['environment_end']=switch.environment();flush()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('asset-zip','probe-manifest','dataset-manifest','calibration','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    run(parser.parse_args())


if __name__=='__main__': main()
