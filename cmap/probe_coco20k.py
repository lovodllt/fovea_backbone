"""Disposable paired COCO640 RTX5090 resource preflight; never trains a final model."""
import argparse
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from . import probe_joint as joint
from . import probe_runtime_switch as switch
from .joint_model import JointModel
from .runtime_switch import configure_runtime
from project_config import CMAP_COCO_HW, CMAP_COCO_CLASSES, CMAP_COCO_TRAIN, CMAP_COCO_VAL


HW=CMAP_COCO_HW
UPDATES_PER_EPOCH=CMAP_COCO_TRAIN//16
INITIAL_SHA256='7102792528188683d3a4ba89a30b50ce68995702d823cd8dc4489f9b5dd32e07'
REPOSITORY=Path(__file__).resolve().parents[1]


def numeric_gate(path,initial,settings):
    """Fail closed unless the matching 80-class device/weights/source/runtime passed."""
    try:
        data=json.loads(path.read_text())
        if data.get('device',{}).get('type')!='cuda' or '5090' not in data.get('device',{}).get('name',''):
            raise ValueError('numeric gate was not run on RTX5090')
        actual={name:joint.file_sha256(REPOSITORY/name) for name in data['model_source_sha256']}
        if actual!=data['model_source_sha256'] or data['initialization_sha256']!=initial:
            raise ValueError('numeric gate source or 80-class initialization differs')
        modes=data['modes']
        decisions={}
        for det in (True,False):
            name=switch.MODES[det]; item=modes[name]
            same=item['runtime']==settings[det]
            allowed=bool(item.get('passed') and item.get('training_allowed') and same)
            reason=None if allowed else ('numeric gate runtime differs' if not same else 'numeric gate did not pass')
            decisions[name]=dict(training_allowed=allowed,reason=reason,settings=settings[det])
        return decisions,actual,joint.file_sha256(path),data['model_config']
    except (OSError,KeyError,TypeError,ValueError) as error:
        raise ValueError(f'Unusable COCO numeric receipt: {error}') from error


def capacity(factory,rows,mass,device,record,partial,batch):
    accumulation=16//batch
    clean=joint.memory(device)
    model=factory(checkpoint_blocks=True).to(device).train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.05)
    ema=[p.detach().clone() for p in model.parameters()]
    record.update(status='running',microbatch=batch,accumulation=accumulation,effective_batch=16,
                  capacity_probe_steps=0,capacity_probe_ema_updates=0,samples=[],resident=joint.memory(device))
    initial_headroom=clean['device_free']+clean['reserved']
    torch.cuda.reset_peak_memory_stats(device)
    lerp=torch._foreach_lerp_
    def count_ema(*args,**kwargs):
        result=lerp(*args,**kwargs)
        if args[0] is ema:
            record['capacity_probe_ema_updates']+=1
        return result
    partial()
    with patch.object(torch,'_foreach_lerp_',count_ema):
        for iteration in range(3):
            sample=joint.train_update(model,optimizer,ema,rows,batch,accumulation,mass,device,iteration*16,record,hw=HW)
            if iteration==0: record['warmup']=sample
            else: record['samples'].append(sample)
            measured=[record['warmup'],*record['samples']]
            peaks={k:max(row[k] for row in measured) for k in ('peak_allocated','peak_reserved')}
            free=max(0,min(sample['device_free'],initial_headroom-peaks['peak_reserved']))
            record.update(safety_peaks_including_warmup=peaks,peak_headroom_fraction=free/sample['device_total'],
                          AdamW_state_entries=len(optimizer.state),EMA_tensor_count=len(ema))
            partial()
            if record['peak_headroom_fraction']<joint.MIN_HEADROOM:
                record.update(status='blocked_below_headroom'); return
            if len(optimizer.state)!=len(ema):
                raise RuntimeError('AdamW state was not fully materialized')
    record['status']='complete'


def val_estimate(factory,rows,mass,device,partial,record):
    """Measure a single pass over the frozen 32 val images; not official scoring."""
    model=factory().to(device).eval(); timings=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for row in rows:
            rgb,geometry=joint.cpu_image(row,HW)
            torch.cuda.synchronize(device); start=time.perf_counter()
            image,rect=joint.input_cuda(rgb,geometry,device)
            raw=model(image,rect,use_mass=mass); output=model.head.predict(raw,[geometry])
            torch.cuda.synchronize(device)
            if not joint.finite(raw) or not joint.finite(output): raise FloatingPointError('Nonfinite val output')
            timings.append((time.perf_counter()-start)*1000)
    record.update(status='complete',samples_ms=timings,estimated_val5000_seconds=float(np.mean(timings)*CMAP_COCO_VAL/1000),
                  scope='32 decoded val images, CPU RGB to CPU boxes; excludes disk/JPEG, official scoring')
    partial()


def run(args):
    from .coco20k import PortableRows
    args.output.mkdir(parents=True,exist_ok=False)
    receipt=dict(status='preflight',formal_optimizer_steps=0,formal_EMA_updates=0,
                 inference={},capacity={},optional_capacity={},val_estimate={},budget={},command=sys.argv)
    contract=dict(status='preflight',runtime_numeric_checks_sha256=joint.file_sha256(args.numeric_checks),
                  image_manifest_sha256=joint.file_sha256(args.probe_manifest),asset_zip_sha256=joint.file_sha256(args.asset_zip),
                  dataset_manifest_sha256=joint.file_sha256(args.dataset_manifest),
                  canvas=list(HW),classes=CMAP_COCO_CLASSES,compile_mode='eager',checkpoint='train only',
                  probe_source_sha256=joint.file_sha256(Path(__file__)))
    def partial():
        records=[*receipt['capacity'].values(),*receipt['optional_capacity'].values()]
        for field in ('capacity_probe_steps','capacity_probe_ema_updates'):
            receipt[field]=sum(row.get(field,0) for row in records)
        joint.atomic_json(args.output/'runtime_profile.json',receipt)
    try:
        torch.set_num_threads(2)
        dataset=json.loads(args.dataset_manifest.read_text())
        if dataset['probe_manifest_sha256']!=contract['image_manifest_sha256']:
            raise ValueError('Dataset manifest does not bind this portable probe manifest')
        settings={d:configure_runtime(d) for d in (True,False)}
        if {k:v for k,v in settings[True].items() if k!='deterministic_algorithms'}!={k:v for k,v in settings[False].items() if k!='deterministic_algorithms'}:
            raise RuntimeError('Runtime settings differ beyond deterministic switch')
        if not torch.cuda.is_available(): raise RuntimeError('RTX5090 unavailable')
        device=torch.device(args.device); torch.cuda.set_device(device); props=torch.cuda.get_device_properties(device)
        if '5090' not in props.name: raise RuntimeError('Target device is not RTX5090')
        torch.manual_seed(joint.SEED); initial=JointModel(num_classes=CMAP_COCO_CLASSES).cpu(); initial_hash=joint.model_hash(initial)
        if initial_hash!=INITIAL_SHA256: raise ValueError('80-class seeded initialization differs from frozen value')
        decisions,sources,numeric_sha,model_config=numeric_gate(args.numeric_checks,initial_hash,settings)
        def factory(*,checkpoint_blocks=False):
            model=JointModel(num_classes=CMAP_COCO_CLASSES,checkpoint_blocks=checkpoint_blocks).cpu()
            model.load_state_dict(initial.state_dict(),strict=True); return model
        start=time.perf_counter(); train=list(PortableRows(args.asset_zip,args.probe_manifest,split='train20k')); train_load=time.perf_counter()-start
        start=time.perf_counter(); val=list(PortableRows(args.asset_zip,args.probe_manifest,split='val2017')); val_load=time.perf_counter()-start
        if len(train)!=32 or len(val)!=32: raise ValueError('Expected frozen 32 train and 32 val images')
        contract.update(status='verified',initialization_sha256=initial_hash,model_source_sha256=sources,
                        numeric_sha256=numeric_sha,modes=decisions,device=props.name,device_total=props.total_memory,
                        model_config=model_config,torch_version=str(torch.__version__),cuda_build=torch.version.cuda,
                        coco_bbox_sha256=joint.file_sha256(REPOSITORY/'cmap/coco_bbox.py'),
                        loading=dict(train_32_seconds=train_load,val_32_seconds=val_load,
                                     scope='portable zip + JPEG decode; separate from GPU timing'))
        joint.atomic_json(args.output/'runtime_contract.json',contract)
        receipt.update(status='running',device=props.name,device_total=props.total_memory,
                       initial_environment=switch.environment(),warmup=joint.WARMUP,measured_samples=joint.REPEATS)
        partial()
        for det,mass in switch.CONDITIONS:
            configure_runtime(det); switch.require_mode(det,settings[det]); name=switch.key(det,mass)
            state=dict(status='running',settings=settings[det],hardware=dict(start=switch.environment()))
            receipt['inference'][name]=state; partial(); joint.cleanup(device)
            switch.execute_condition(lambda:joint.run_inference(factory,train,HW,mass,device,partial,state),state)
            state['hardware']['end']=switch.environment(); switch.require_mode(det,settings[det]);partial()
        for det,mass in switch.CONDITIONS:
            configure_runtime(det); name=switch.key(det,mass); decision=decisions[switch.MODES[det]]
            state=dict(status='pending',capacity_probe_steps=0,capacity_probe_ema_updates=0)
            receipt['capacity'][name]=state
            if not decision['training_allowed']: state.update(status='blocked_numeric_gate',reason=decision['reason'])
            elif receipt['inference'][name]['status']!='complete': state.update(status='blocked_inference')
            else:
                joint.cleanup(device); switch.execute_condition(lambda:capacity(factory,train,mass,device,state,partial,4),state)
            partial()
        # Higher microbatches are optional, only after both global-off arms pass B4 and have >=30% headroom.
        if all(receipt['capacity'][switch.key(False,m)].get('status')=='complete' and
               receipt['capacity'][switch.key(False,m)].get('peak_headroom_fraction',0)>=.30 for m in (False,True)):
            configure_runtime(False)
            for batch in (8,16):
                safe=True
                for mass in (False,True):
                    name=f'{switch.key(False,mass)}_B{batch}'; state=dict(status='pending',capacity_probe_steps=0,capacity_probe_ema_updates=0)
                    receipt['optional_capacity'][name]=state; joint.cleanup(device)
                    switch.execute_condition(lambda:capacity(factory,train,mass,device,state,partial,batch),state);partial()
                    if state['status']!='complete': safe=False; break
                if not safe: break
        configure_runtime(True)
        for mass in (False,True):
            state=dict(status='running');receipt['val_estimate'][switch.ARMS[mass]]=state
            joint.cleanup(device); switch.execute_condition(lambda:val_estimate(factory,val,mass,device,partial,state),state);partial()
        for name,row in receipt['capacity'].items():
            if row.get('status')=='complete':
                ms=float(np.mean([s['cpu_wall_with_preprocessing_and_finite_checks_ms'] for s in row['samples']]))
                receipt['budget'][name]=dict(update_ms=ms,hours_per_1000_updates=ms/3600,
                                            estimated_updates_per_epoch=UPDATES_PER_EPOCH)
        for det in (True,False):
            entries=[receipt['budget'].get(switch.key(det,mass)) for mass in (False,True)]
            receipt['budget'][switch.MODES[det]+'_both_arms_hours_per_1000_updates']=(
                sum(item['hours_per_1000_updates'] for item in entries) if all(entries) else None)
        candidates=[]
        for batch in (4,8,16):
            values=[receipt['capacity'].get(switch.key(False,mass),{}) if batch==4 else
                    receipt['optional_capacity'].get(f'{switch.key(False,mass)}_B{batch}',{}) for mass in (False,True)]
            if all(row.get('status')=='complete' for row in values):
                wall=sum(float(np.mean([s['cpu_wall_with_preprocessing_and_finite_checks_ms'] for s in row['samples']])) for row in values)
                candidates.append((wall,batch))
        if candidates:
            wall,batch=min(candidates)
            receipt['recommended_common_microbatch']=dict(deterministic=False,batch=batch,accumulation=16//batch,
                pair_update_wall_ms=wall,scope='shared-resource short probes, fastest measured safe pair')
        elif all(receipt['capacity'].get(switch.key(True,mass),{}).get('status')=='complete' for mass in (False,True)):
            receipt['recommended_common_microbatch']=dict(deterministic=True,batch=4,accumulation=4,
                scope='global-off route not admitted or not measured; B4 only')
        else:
            receipt['recommended_common_microbatch']=None
        all_primary=[*receipt['inference'].values(),*receipt['capacity'].values(),*receipt['val_estimate'].values()]
        receipt['status']='complete' if all(x['status']=='complete' for x in all_primary) else 'completed_with_blockers'
    except Exception as error:
        receipt.update(status='incomplete',exception=f'{type(error).__name__}: {error}'); raise
    finally:
        receipt['end_environment']=switch.environment(); partial()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ('asset-zip','probe-manifest','dataset-manifest','numeric-checks','output'):
        parser.add_argument('--'+flag,type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    run(parser.parse_args())


if __name__=='__main__': main()
