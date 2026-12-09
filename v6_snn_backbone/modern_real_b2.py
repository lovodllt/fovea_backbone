"""Real VID adjacent-frame, labelled two-stream warm B2 gradient audit.

The two explicitly fixed identity/frame/crop selections are mechanism probes,
not a dataset-level accuracy estimate. No weights or optimizer are updated.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from v5.model import DetectionHead as DeviceLoss, STAT_KEYS
from .modern_model import Model
from .prod_model import _slice_tree

CASES=(
    {'sequence':'uav0000086_00000_v','frames':(232,233),'track_id':32,'crop':(586,127,714,255),'pair_dir':'50'},
    {'sequence':'uav0000137_00458_v','frames':(117,118),'track_id':12,'crop':(288,732,544,988),'pair_dir':'50'},
)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frame_path(root, case, frame, pairs):
    p=(Path(pairs)/case['sequence']/case['pair_dir']/f'{frame:07}.jpg' if pairs else
       Path(root)/'sequences'/case['sequence']/f'{frame:07}.jpg')
    if not p.is_file():raise FileNotFoundError(p)
    return p


def load_case(root,case,device,pairs=None,annotations=None):
    ap=(Path(annotations) if annotations else Path(root)/'annotations')/(case['sequence']+'.txt')
    rows=[]
    for line in ap.read_text().splitlines():
        row=[int(x) for x in line.split(',')]
        if row[0] in case['frames'] and row[1]==case['track_id']:rows.append(row)
    rows.sort(key=lambda r:r[0])
    if len(rows)!=2 or tuple(r[0] for r in rows)!=case['frames']:raise ValueError('missing/duplicate annotated track frames')
    if not all(r[6]==1 and 1<=r[7]<=10 and r[7]==rows[0][7] and r[4]>0 and r[5]>0 for r in rows):raise ValueError('invalid object annotations')
    cx=lambda r:r[2]+r[4]/2;cy=lambda r:r[3]+r[5]/2
    motion=(cx(rows[1])-cx(rows[0]),cy(rows[1])-cy(rows[0]))
    if motion==(0,0):raise ValueError('GT center does not move')
    left,top,right,bottom=case['crop'];width=right-left;height=bottom-top
    tensors=[];paths=[]
    for fid in case['frames']:
        path=frame_path(root,case,fid,pairs);paths.append(path)
        with Image.open(path) as im:
            if not (0<=left<right<=im.width and 0<=top<bottom<=im.height):raise ValueError('crop outside image')
            arr=np.array(im.convert('RGB').crop(case['crop']).resize((128,128),Image.Resampling.BILINEAR),copy=True)
        x=torch.from_numpy(arr).permute(2,0,1).to(device).float()/255
        x=(x-x.new_tensor((.485,.456,.406))[:,None,None])/x.new_tensor((.229,.224,.225))[:,None,None]
        tensors.append(x)
    box=rows[1][2:6];x,y,w,h=box
    transformed=[(x-left)*128/width,(y-top)*128/height,(x+w-left)*128/width,(y+h-top)*128/height]
    if not (0<=transformed[0]<transformed[2]<=128 and 0<=transformed[1]<transformed[3]<=128):raise ValueError('GT is not fully inside crop')
    area=(transformed[2]-transformed[0])*(transformed[3]-transformed[1])
    target={'boxes':torch.tensor([transformed],device=device),'labels':torch.tensor([rows[1][7]],device=device),
            'ignore_boxes':torch.zeros((0,4),device=device),'small':torch.tensor([area<32**2],device=device)}
    meta={**case,'annotation_sha256':sha(ap),'image_sha256':[sha(x) for x in paths],
          'annotation_rows':rows,'center_motion_xy':motion,'transformed_box_xyxy':transformed,
          'crop_coverage':1.0,'resize_hw':[128,128]}
    return tensors,target,meta


def raw_slice(raw,index):
    return [{k:(v[index:index+1] if torch.is_tensor(v) and v.ndim and v.shape[0]==2 else v)
             for k,v in row.items()} for row in raw]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--vid-root',type=Path,required=True)
    p.add_argument('--pairs-root',type=Path);p.add_argument('--annotations',type=Path)
    p.add_argument('--expansion',type=int,choices=(2,3),default=3);p.add_argument('--device',default='cpu');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(215);device=torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    result={'expansion':a.expansion,'device':a.device,'status':'incomplete','source_sha256':sha(__file__),'passed':False,
            'float32_flags':{'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32},
            'model_sources':{n:sha(Path(__file__).with_name(n)) for n in ('modern_model.py','modern_shallow.py','zero_model.py','prod_model.py')},'model_seed':215}
    try:
        items=[load_case(a.vid_root,c,device,a.pairs_root,a.annotations) for c in CASES]
        initial=torch.stack([z[0][0] for z in items]);later=torch.stack([z[0][1] for z in items]);targets=[z[1] for z in items]
        result['inputs']=[z[2] for z in items];model=Model(expansion=a.expansion).to(device).train();rect=torch.tensor([[0.,0.,128.,128.]]*2,device=device)
        cold,state,_=model.step(initial,valid_rects=rect)
        batch,_,info=model.step(later,state,512,valid_rects=rect)
        if not isinstance(info,list) or len(info)!=2:raise ValueError('warm B2 must return both real per-sample routing results')
        counts=[int(i['active_count'].sum()) for i in info]
        with torch.no_grad():
            individual=[model.step(later[i:i+1],_slice_tree(state,i,2),512,valid_rects=rect[i:i+1])[0] for i in range(2)]
        comparisons=[]
        for level in range(3):
            for key in ('cls','box','ctr'):
                ref=torch.cat([one[level][key] for one in individual],0);delta=(batch[level][key]-ref).abs()
                comparisons.append({'level':level,'key':key,'max_abs':float(delta.detach().max()),'exact':torch.equal(batch[level][key],ref)})
        samples=[]
        for i in range(2):
            model.zero_grad(set_to_none=True)
            loss,counters=DeviceLoss.loss_batch_device(model.head,raw_slice(batch,i),[targets[i]],rect[i:i+1])
            loss.backward(retain_graph=i==0)
            bad=[];qkv={}
            for name,p in model.named_parameters():
                if not p.requires_grad:continue
                if p.grad is None or not bool(torch.isfinite(p.grad).all()) or not bool(p.grad.abs().sum()>0):bad.append(name)
                if 'cross_attn.in_proj_weight' in name:
                    qkv[name]=[bool(torch.isfinite(q).all() and q.abs().sum()>0) for q in p.grad.chunk(3)] if p.grad is not None else [False]*3
            positives=int(counters[0,STAT_KEYS.index('positive_points')]);qok=bool(qkv) and all(all(q) for q in qkv.values())
            samples.append({'index':i,'real_active_tiles':counts[i],'positive_points':positives,'detection_loss':float(loss.detach()),
                            'missing_nonfinite_or_zero_gradients':bad,'cross_attention_qkv_nonzero':qkv,
                            'passed':counts[i]>0 and positives>0 and bool(torch.isfinite(loss)) and not bad and qok})
        result.update(status='complete',warm_batch_size=2,warm_b2_vs_two_b1=comparisons,samples=samples,
                      passed=all(x['passed'] for x in samples) and all(x['max_abs']<1e-5 for x in comparisons))
    except Exception as exc:result.update(status='error',error=f'{type(exc).__name__}: {exc}',passed=False)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if not result['passed']:raise SystemExit(1)

if __name__=='__main__':main()
