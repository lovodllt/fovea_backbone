"""Independent dense point-head / packed-cache gate. No model training is run.

CUDA gate must be run with --cuda-overflow and a real video crop. CPU results
are diagnostic only and never satisfy the complete gate.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from PIL import Image
import numpy as np
from .modern_model import Model as ModernModel
EXPANSION=3
def ZeroModel():
    return ModernModel(expansion=EXPANSION)
from .smoke import clone_tree, copy_tree


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def leaves(x):
    if isinstance(x,dict):
        for v in x.values():yield from leaves(v)
    elif isinstance(x,(tuple,list)):
        for v in x:yield from leaves(v)
    elif torch.is_tensor(x):yield x


def stats(x,y):
    d=(x.detach().double()-y.detach().double()).abs()
    return {'max_abs':float(d.max()) if d.numel() else 0.,'exact':torch.equal(x,y),
            'rel_l2':float(d.norm()/y.detach().double().norm().clamp_min(1e-30))}


def ulp(a,b):
    a=a.detach().to(torch.bfloat16);b=b.detach().to(torch.bfloat16)
    def order(x):
        bits=x.contiguous().view(torch.int16).to(torch.int32)&65535
        return torch.where((bits&32768)!=0,32768-(bits&32767),32768+bits)
    diff=(order(a)-order(b)).abs()
    return {'max_ulp':int(diff.max()) if diff.numel() else 0,
            'count_over_1':int((diff>1).sum()),'finite':bool(torch.isfinite(a).all() and torch.isfinite(b).all())}



def bf16_contract(a,b,key):
    from .modern_video_parity import bf16_step_at_magnitude
    result=ulp(a,b);diff=(a.float()-b.float()).abs()
    bound=torch.maximum(bf16_step_at_magnitude(a,b),torch.full_like(diff,2.**-7))
    failures=int((diff>bound).sum());result['raw_tolerance_failures']=failures
    result['raw_rule']='abs <= max(upward BF16 ULP at max magnitude, 2^-7)'
    passed=result['finite'] and failures==0
    if key=='ctr':
        pa=torch.sigmoid(a.float());pb=torch.sigmoid(b.float())
        qa=pa.to(torch.bfloat16);qb=pb.to(torch.bfloat16)
        probability=ulp(qa,qb)
        abs_diff=(pa-pb).abs();abs_bound=bf16_step_at_magnitude(pa,pb)
        abs_failures=int((abs_diff>abs_bound).sum())
        result['sigmoid_probability_max_ulp']=probability['max_ulp']
        result['sigmoid_probability_count_over_1']=probability['count_over_1']
        result['sigmoid_probability_max_abs']=float(abs_diff.max()) if abs_diff.numel() else 0.
        result['sigmoid_probability_abs_ulp_failures']=abs_failures
        passed &= probability['finite'] and probability['max_ulp']<=1 and abs_failures==0
    return result,passed

def norm(x,norm):
    # Independent formula: eight per-point channel groups, with production
    # float32 moment arithmetic on BF16 inputs and float64 on FP64 inputs.
    z=x if x.dtype==torch.float64 else x.float()
    groups=z.reshape(*z.shape[:-1],8,z.shape[-1]//8)
    var,mean=torch.var_mean(groups,dim=-1,correction=0,keepdim=True)
    y=((groups-mean)*torch.rsqrt(var+1e-5)).reshape_as(z)
    return (y*norm.weight+norm.bias).to(x.dtype)


def dense_gold(model,features):
    c3,c4,c5=features
    p5=F.conv2d(c5,model.lateral5.weight,model.lateral5.bias)
    p4=F.conv2d(c4,model.lateral4.weight,model.lateral4.bias)+F.interpolate(p5,size=c4.shape[-2:],mode='nearest')
    p3=F.conv2d(c3,model.lateral3.weight,model.lateral3.bias)+F.interpolate(p4,size=c3.shape[-2:],mode='nearest')
    results={}
    for i,(p,stride) in enumerate(zip((p3,p4,p5),(8,16,32),strict=True)):
        points=p.flatten(2).transpose(1,2)
        def tower(t):
            q=points
            for layer,gn in zip(t.convs,t.norms,strict=True):q=F.relu(norm(F.linear(q,layer.weight,layer.bias),gn))
            return q
        cls=tower(model.head.cls_tower);box=tower(model.head.box_tower)
        cl=F.linear(cls,model.head.classifier.weight,model.head.classifier.bias)
        bl=F.linear(box,model.head.regressor.weight,model.head.regressor.bias)
        ct=F.linear(box,model.head.centerness.weight,model.head.centerness.bias)
        results[str(i)]={'cls':cl,'box_logits':bl,'ctr':ct,
                         'box':F.softplus(bl if bl.dtype==torch.float64 else bl.float())*stride}
    return results


def force(model,x,state,ids):
    route=model.route_preview(x,state);mem=torch.zeros_like(route['membrane'])
    if ids:mem[0,ids]=.5
    return {**route,'membrane':mem,'active':mem!=0,'active_count':(mem!=0).sum(1)}


def inactive_cache(old,new,active,th,tw):
    checks=[]
    for level,tile in enumerate((4,2,1)):
        mask=active.reshape(1,th,tw).repeat_interleave(tile,1).repeat_interleave(tile,2).reshape(1,-1)
        for key in ('cls','box_logits','ctr','box'):
            a=old['preds'][str(level)][key];b=new['preds'][str(level)][key]
            outside=(~mask)[...,None].expand_as(a)
            checks.append({'level':level,'key':key,'elements':int(outside.sum()),'exact':bool(torch.equal(a[outside],b[outside]))})
    return checks

def compare_case(model,x,state,ids,tolerance,bf16=False,pad=False):
    route=force(model,x,state,ids);ntiles=x.shape[-2]//32*(x.shape[-1]//32)
    cap=min(ntiles,len(ids)+(3 if pad else 0)) if ids else 0
    with torch.no_grad():
        features,_,_=model.forward_features(x,state['backbone'],None,route,cap)
        gold=dense_gold(model,features)
        _,next_state,info=model.step(x,state,None,preview=route,host_capacity=cap)
    rows=[];passed=True
    for level in ('0','1','2'):
        for key in ('cls','box_logits','ctr','box'):
            a=next_state['preds'][level][key];b=gold[level][key]
            r={'level':level,'key':key,**stats(a,b)}
            if bf16 and key!='box':
                extra,ok=bf16_contract(a,b,key);r.update(extra)
            elif bf16:
                r['legacy_008_pass']=r['max_abs']<=.08
                ok=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
            else:ok=r['max_abs'] < tolerance
            r['passed']=ok;rows.append(r);passed &= ok
    valid=int(info['valid'].sum());dropped=int(info['dropped'].sum())
    unchanged=inactive_cache(state,next_state,info['active'],x.shape[-2]//32,x.shape[-1]//32)
    return {'inactive_cache':unchanged,'rows':rows,'valid':valid,'dropped':dropped,'capacity':cap,
            'passed':bool(passed and all(v['exact'] for v in unchanged) and valid==len(ids) and dropped==0)},next_state


def test_precision(device,dtype,tol,bf16=False,deploy=False):
    torch.manual_seed(215);m=ZeroModel().to(device=device,dtype=dtype).eval();x=torch.randn(1,3,96,128,device=device,dtype=dtype)
    if deploy:
        from .modern_model import enable_deployment
        m.to(memory_format=torch.channels_last);x=x.contiguous(memory_format=torch.channels_last);enable_deployment(m)
    cases=[]
    with torch.no_grad(),torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=bf16):
        _,state,_=m.step(x)
        cold_features,_,_=m.forward_features(x)
        cold_gold=dense_gold(m,cold_features);cold=[]
        for level in ('0','1','2'):
            for key in ('cls','box_logits','ctr','box'):
                a=state['preds'][level][key];b=cold_gold[level][key];r={'level':level,'key':key,**stats(a,b)}
                if bf16 and key!='box':
                    extra,ok=bf16_contract(a,b,key);r.update(extra)
                elif bf16:r['legacy_008_pass']=r['max_abs']<=.08;ok=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
                else:ok=r['max_abs']<tol
                r['passed']=ok;cold.append(r)
        for name,ids in [('k0',[]),('corner',[0]),('adjacent',[0,1]),('disjoint',[0,5,11]),('padded',[2]),('multistep',[3,7])]:
            before_calls=m._zero_native_calls;before_rows=m._zero_native_rows
            row,state=compare_case(m,x,state,ids,tol,bf16,pad=name=='padded');row['name']=name
            row['native_calls']=m._zero_native_calls-before_calls
            row['native_point_rows']=m._zero_native_rows-before_rows
            row['native_active_tiles']=row['native_point_rows']//21
            row['passed'] &= row['native_calls']==(1 if ids else 0) and row['native_active_tiles']==len(ids) and row['native_point_rows']==len(ids)*21
            cases.append(row)
        _,state,_=m.step(x);_,state,_=m.step(x,state,0);original=clone_tree(state);spikes=0
        tiny=torch.nextafter(x,torch.full_like(x,float('inf')));p=m.route_preview(tiny,state);_,changed,_=m.step(tiny,state,0,preview=p)
        changed_k0={'input_changed':not torch.equal(x,tiny),'active':int(p['active_count'].sum()),'cache_exact':all(torch.equal(a,b) for a,b in zip(leaves(state['preds']),leaves(changed['preds']),strict=True))}
        for _ in range(32):
            _,state,info=m.step(x,state,0);spikes+=int(info['spikes'].count_nonzero())
        still={'spikes':spikes,'all_state_exact':all(torch.equal(a,b) for a,b in zip(leaves(original),leaves(state),strict=True))}
    return {'cold':cold,'cases':cases,'static':still,'changed_frame_k0':changed_k0,
            'passed':all(r['passed'] for r in cold) and all(c['passed'] for c in cases) and still['spikes']==0 and still['all_state_exact'] and changed_k0['input_changed'] and changed_k0['active']==0 and changed_k0['cache_exact']}


def training(device):
    from .prod_model import _slice_tree
    from v5.model import DetectionHead as DeviceLoss, STAT_KEYS
    torch.manual_seed(215);m=ZeroModel().to(device).train()
    # Two independent smooth RGB scenes. A local surface becomes brighter in
    # one scene and darker in the other; the background cannot explain this as
    # a global translation. Coordinates are in the 128x128 input canvas.
    base=F.interpolate(torch.rand(2,3,16,16,device=device),size=(128,128),mode='bilinear',align_corners=False)
    a=(base-.5)*2; b=a.clone();b[0,:,16:80,16:80]=2.;b[1,:,48:112,48:112]=-2.
    rect=torch.tensor([[0.,0.,128.,128.]]*2,device=device)
    boxes=([16.,16.,80.,80.],[48.,48.,112.,112.])
    targets=[{'boxes':torch.tensor([box],device=device), 'labels':torch.tensor([i+1],device=device),
              'ignore_boxes':torch.zeros(0,4,device=device),'small':torch.tensor([False],device=device)} for i,box in enumerate(boxes)]
    raw,state,_=m.step(a,valid_rects=rect)
    cold_loss,cold_stats=DeviceLoss.loss_batch_device(m.head,raw,targets,rect);cold_loss.backward()
    cold_missing=[n for n,p in m.named_parameters() if p.requires_grad and (p.grad is None or not bool(p.grad.abs().sum()>0))]
    m.zero_grad(set_to_none=True)
    _,state,_=m.step(a,valid_rects=rect)
    # One warm B2 call is the path under test, not two calls masquerading as B2.
    batch,new_state,infos=m.step(b,state,512,valid_rects=rect)
    counts=[int(v['active_count'].sum()) for v in infos]
    reference=[]
    with torch.no_grad():
        for i in range(2):
            out,_,_=m.step(b[i:i+1],_slice_tree(state,i,2),512,valid_rects=rect[i:i+1]);reference.append(out)
    checks=[stats(batch[level][key],torch.cat([z[level][key] for z in reference],0))
            for level in range(3) for key in ('cls','box','ctr')]
    per_sample=[]
    for i in range(2):
        m.zero_grad(set_to_none=True)
        sliced=[{k:(v[i:i+1] if torch.is_tensor(v) and v.ndim and v.shape[0]==2 else v) for k,v in row.items()} for row in batch]
        loss,telemetry=DeviceLoss.loss_batch_device(m.head,sliced,[targets[i]],rect[i:i+1])
        loss.backward(retain_graph=i==0)
        missing=[n for n,p in m.named_parameters() if p.requires_grad and (p.grad is None or not bool(torch.isfinite(p.grad).all()) or not bool(p.grad.abs().sum()>0))]
        qkv={}
        for name,p in m.named_parameters():
            if 'cross_attn.in_proj_weight' in name:
                qkv[name]=[bool(torch.isfinite(g).all() and g.abs().sum()>0) for g in p.grad.chunk(3,dim=0)] if p.grad is not None else [False]*3
        positive=int(telemetry[0,STAT_KEYS.index('positive_points')])
        per_sample.append({'index':i,'live':counts[i],'detection_loss':float(loss.detach()),'positive_points':positive,
                           'missing_or_zero':missing,'cross_attention_qkv_nonzero':qkv,
                           'passed':counts[i]>0 and positive>0 and bool(torch.isfinite(loss)) and not missing and bool(qkv) and all(all(v) for v in qkv.values())})
    return {'cold_no_signal':cold_missing,'cold_positive_points':[int(row[STAT_KEYS.index('positive_points')]) for row in cold_stats],
            'warm_batch_size':2,'warm_batch_vs_single':checks,'samples':per_sample,
            'passed':all(z['passed'] for z in per_sample) and all(z['max_abs']<1e-5 for z in checks)}



def video_check(device,first,second):
    if first is None or second is None:
        return {'status':'not_run','passed':False,'reason':'supply two adjacent real frames'}
    def read(p):
        with Image.open(p) as image:
            if image.width<128 or image.height<96:raise ValueError('real crop requires >=128x96')
            pixels=np.array(image.convert('RGB').crop((0,0,128,96)),copy=True)
        x=torch.from_numpy(pixels).permute(2,0,1)[None].to(device).float().div(255)
        mean=x.new_tensor((.485,.456,.406))[None,:,None,None]
        std=x.new_tensor((.229,.224,.225))[None,:,None,None]
        return (x-mean)/std
    torch.manual_seed(215)
    x,y=read(first),read(second);m=ZeroModel().to(device).eval()
    if device.type=='cuda':
        from .modern_model import enable_deployment
        m.to(memory_format=torch.channels_last);x=x.contiguous(memory_format=torch.channels_last);y=y.contiguous(memory_format=torch.channels_last);enable_deployment(m)
    with torch.no_grad(),torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
        _,state,_=m.step(x);route=m.route_preview(y,state);count=int(route['active_count'].sum())
        features,_,_=m.forward_features(y,state['backbone'],None,route,count)
        gold=dense_gold(m,features);_,next_state,info=m.step(y,state,None,preview=route,host_capacity=count)
        diffs=[]
        for level in ('0','1','2'):
            for key in ('cls','box_logits','ctr','box'):
                z=stats(next_state['preds'][level][key],gold[level][key])
                if device.type=='cuda' and key!='box':
                    extra,ok=bf16_contract(next_state['preds'][level][key],gold[level][key],key);z.update(extra)
                elif device.type=='cuda':
                    z['legacy_008_pass']=z['max_abs']<=.08
                    ok=bool(torch.isfinite(next_state['preds'][level][key]).all() and torch.isfinite(gold[level][key]).all())
                else:ok=z['max_abs'] < 1e-5
                diffs.append({'level':level,'key':key,**z,'passed':ok})
        # Allow any residual events after the actual motion to settle causally.
        settled=next_state;settle_steps=0
        for _ in range(32):
            route=m.route_preview(y,settled);remaining=int(route['active_count'].sum())
            if remaining==0:break
            _,settled,_=m.step(y,settled,None,preview=route,host_capacity=remaining);settle_steps+=1
        tiny=torch.nextafter(y,torch.full_like(y,float('inf')));p=m.route_preview(tiny,settled)
        _,tiny_state,_=m.step(tiny,settled,0,preview=p)
        k0=not torch.equal(y,tiny) and int(p['active_count'].sum())==0 and all(torch.equal(a,b) for a,b in zip(leaves(settled['preds']),leaves(tiny_state['preds']),strict=True))
    return {'status':'run','first_sha256':sha(first),'second_sha256':sha(second),'crop_xyxy':[0,0,128,96],
            'input_changed':not torch.equal(x,y),'active':count,'dropped':int(info['dropped'].sum()),'comparisons':diffs,
            'settle_steps':settle_steps,'changed_frame_k0':k0,'passed':not torch.equal(x,y) and count>0 and not int(info['dropped'].sum()) and k0 and all(z['passed'] for z in diffs)}


def overflow_graph(device):
    if device.type!='cuda':return {'status':'not_run','passed':False,'reason':'CUDA required'}
    torch.manual_seed(215);m=ZeroModel().to(device).eval();x=torch.randn(1,3,1024,1024,device=device).contiguous(memory_format=torch.channels_last)
    from .modern_model import enable_deployment
    m.to(memory_format=torch.channels_last);enable_deployment(m)
    cases=[]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        _,cold,_=m.step(x)
        for n,cap in ((513,768),(769,1024)):
            route=force(m,x,cold,list(range(n)));exact_ids=torch.arange(n,device=device,dtype=torch.long)[None]
            reference=m.step_exact(x,clone_tree(cold),route,exact_ids)
            state=clone_tree(cold);side=torch.cuda.Stream(device=device);side.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side):
                for _ in range(2):
                    _,new,_=m.step_exact(x,state,route,exact_ids);copy_tree(state,new)
            torch.cuda.current_stream(device).wait_stream(side);copy_tree(state,cold);graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                raw,new,info=m.step_exact(x,state,route,exact_ids);copy_tree(state,new)
            copy_tree(state,cold);graph.replay();torch.cuda.synchronize(device)
            comparisons=[stats(a,b) for a,b in zip(leaves(reference[1]),leaves(state),strict=True)]
            dropped=int(info['dropped'].sum());valid=int(info['valid'].sum())
            inactive=inactive_cache(cold,state,info['active'],32,32)
            cases.append({'active':n,'capacity':cap,'valid':valid,'dropped':dropped,'state':comparisons,'inactive_cache':inactive,
                          'passed':valid==n and dropped==0 and all(z['exact'] for z in comparisons+inactive)})
            del graph,state,raw,new,info,reference
    return {'status':'run','cases':cases,'passed':all(z['passed'] for z in cases)}


def shallow_dense_reference(shallow,rgb,old,active,*,contiguous_down=False):
    """Independent full-grid convolution per layer; commit only active tiles."""
    def pn(x,layer):
        pixels=x.permute(0,2,3,1);z=pixels if pixels.dtype==torch.float64 else pixels.float()
        groups=z.reshape(*z.shape[:-1],8,z.shape[-1]//8)
        var,mean=torch.var_mean(groups,dim=-1,correction=0,keepdim=True)
        out=((groups-mean)*torch.rsqrt(var+1e-5)).reshape_as(z)
        return (out*layer.weight+layer.bias).to(x.dtype).permute(0,3,1,2)
    def conv(x,layer,padding=0):
        return F.conv2d(x,layer.weight,layer.bias,layer.stride,padding,layer.dilation,layer.groups)
    def block(x,layer):
        z=conv(x,layer.dw,1);z=pn(z,layer.norm)
        z=conv(F.gelu(conv(z,layer.expand)),layer.shrink)
        return x+layer.gamma*z
    def select(new,prior,side):
        if old is None:return new
        b,_,h,w=new.shape
        mask=active.reshape(b,h//side,w//side).repeat_interleave(side,1).repeat_interleave(side,2)
        return torch.where(mask[:,None],new.to(prior.dtype),prior)
    stem=pn(conv(rgb,shallow.stem),shallow.stem_norm)
    stem=select(stem,None if old is None else old['stem'],8)
    stages2=[];field=stem
    for i,layer in enumerate(shallow.blocks2):
        value=block(field,layer);field=select(value,None if old is None else old['blocks2'][i],8);stages2.append(field)
    if contiguous_down:
        layer=shallow.down
        down=F.conv2d(field.contiguous(),layer.weight.contiguous(),layer.bias,stride=2)
    else:
        down=conv(field,shallow.down)
    down=pn(down,shallow.down_norm)
    down=select(down,None if old is None else old['down'],4)
    stages3=[];field=down
    for i,layer in enumerate(shallow.blocks3):
        value=block(field,layer);field=select(value,None if old is None else old['blocks3'][i],4);stages3.append(field)
    return {'stem':stem,'down':down,'blocks2':stages2,'blocks3':stages3,'c2':stages2[-1],'c3':stages3[-1]}


def shallow_check(device,dtype,tol,deploy=False):
    from .modern_shallow import ModernShallow
    torch.manual_seed(215);m=ModernShallow(expansion=EXPANSION).to(device=device,dtype=dtype).eval()
    x=torch.randn(1,3,96,128,device=device,dtype=dtype)
    if deploy:
        from types import SimpleNamespace
        from .prod_fast import enable_fast
        m.to(memory_format=torch.channels_last);x=x.contiguous(memory_format=torch.channels_last)
        enable_fast(SimpleNamespace(shallow=m))
    with torch.no_grad():
        _,_,state,_=m(x)
        gold=shallow_dense_reference(m,x,None,None)
        def comparisons(actual,reference):
            rows=[]
            for key in ('stem','down','c2','c3'):
                rows.append({'field':key,**stats(actual[key],reference[key])})
            for key in ('blocks2','blocks3'):
                rows.extend({'field':key+'.'+str(i),**stats(a,b)} for i,(a,b) in enumerate(zip(actual[key],reference[key],strict=True)))
            return rows
        cold=comparisons(state,gold);cases=[]
        for name,ids in [('empty',[]),('edge',[0,11]),('neighbors',[1,2]),('disjoint',[0,5,11])]:
            membrane=torch.zeros_like(state['residual']);membrane[0,ids]=.5
            active=membrane!=0;route={'membrane':membrane,'active':active,'exact_ids':torch.tensor([ids],device=device,dtype=torch.long)}
            expected=shallow_dense_reference(m,x,state,active)
            _,_,updated,info=m(x,state,None,route_precomputed=route,host_capacity=len(ids))
            rows=comparisons(updated,expected)
            cases.append({'case':name,'rows':rows,'dropped':int(info['dropped'].sum()),'passed':all(r['max_abs']<tol for r in rows) and int(info['dropped'].sum())==0})
            state=updated
    # Dense and packed gradients must start from the same detached caches.
    old={k:({str(i):v.detach() for i,v in enumerate(value)} if False else value) for k,value in state.items()}
    def detach_tree(v):
        if torch.is_tensor(v):return v.detach()
        if isinstance(v,dict):return {k:detach_tree(z) for k,z in v.items()}
        if isinstance(v,(tuple,list)):return type(v)(detach_tree(z) for z in v)
        return v
    old=detach_tree(old);x1=x.detach().clone().requires_grad_(True);x2=x.detach().clone().requires_grad_(True)
    membrane=torch.zeros_like(old['residual']);membrane[0,[0,5,11]]=.5
    active=membrane!=0;route={'membrane':membrane,'active':active,'exact_ids':torch.tensor([[0,5,11]],device=device,dtype=torch.long)}
    actual=m(x1,old,None,route_precomputed=route,host_capacity=3)[2]
    expected=shallow_dense_reference(m,x2,old,active)
    params=list(m.parameters());weight=torch.randn_like(actual['c3'])
    g1=torch.autograd.grad((actual['c3']*weight).mean(),[x1]+params,allow_unused=True,retain_graph=False)
    g2=torch.autograd.grad((expected['c3']*weight).mean(),[x2]+params,allow_unused=True,retain_graph=False)
    gradients=[]
    for index,(a,b) in enumerate(zip(g1,g2,strict=True)):
        gradients.append({'index':index,'both_none':a is None and b is None,**({} if a is None or b is None else stats(a,b))})
    grad_ok=all(row['both_none'] or ('max_abs' in row and row['max_abs']<tol) for row in gradients)
    dispatches=getattr(m,'_prod_fast_calls',0)
    return {'cold':cold,'cases':cases,'gradients':gradients,'stage_kernel_dispatches':dispatches,
            'passed':all(r['max_abs']<tol for r in cold) and all(c['passed'] for c in cases) and grad_ok and (not deploy or dispatches>0)}


def fullframe_crosscheck(device,first,second,dtype=torch.float32,target_hw=(1080,1920)):
    """Single B1 no-grad current-field comparison; never updates model weights."""
    from v3.data import eval_geometry,prepare_rgb
    from .prod_model import _decode_stream_tree
    if first is None or second is None:raise ValueError('two consecutive frames are required')
    def read(path):
        with Image.open(path) as image: raw=np.array(image.convert('RGB'),dtype=np.uint8,copy=True)
        geometry=eval_geometry(raw.shape[:2],target_hw)
        return prepare_rgb(torch.from_numpy(raw).to(device),geometry).to(dtype),geometry
    torch.manual_seed(215);m=ZeroModel().to(device=device,dtype=dtype).eval()
    if device.type=='cuda' and dtype==torch.float32:
        from .modern_model import enable_deployment
        m.to(memory_format=torch.channels_last);enable_deployment(m)
    x,g0=read(first);y,g1=read(second)
    if x.shape!=y.shape or g0.valid_rect!=g1.valid_rect:raise ValueError('consecutive frame geometry differs')
    with torch.no_grad():
        _,cold,_=m.step(x)
        old=_decode_stream_tree(cold['backbone']['shallow'])
        preview=m.route_preview(y,cold);ids=torch.nonzero(preview['active'][0],as_tuple=False).flatten()[None]
        if not ids.numel():raise ValueError('full-frame pair produced zero active tiles')
        # Match service stage barriers: finish every live chunk of one shallow
        # stage before advancing, then run global deep attention exactly once.
        back=clone_tree(cold['backbone']);staged=_decode_stream_tree(back['shallow'])
        for stage in range(8):
            for chunk in ids.split(256,dim=1):m.shallow.update_stage(stage,y,staged,chunk)
        valid=torch.ones_like(ids,dtype=torch.bool)
        features,new_back,info=m.deep_from_committed(y,back,preview,ids,valid,None)
        updated=_decode_stream_tree(new_back['shallow'])
        shallow_gold=shallow_dense_reference(m.shallow,y,old,preview['active'])
        shallow=[]
        for key in ('stem','down','c2','c3'):
            shallow.append({'field':key,**stats(updated[key],shallow_gold[key])})
        for key in ('blocks2','blocks3'):
            shallow.extend({'field':key+'.'+str(i),**stats(a,b)} for i,(a,b) in enumerate(zip(updated[key],shallow_gold[key],strict=True)))
        reference=dense_gold(m,features)
        preds=m.native_update(features,clone_tree(cold['preds']),ids,mutable_cache=False)
        # Report selected active pixels only: inactive cached predictions are
        # independently required to remain bitwise untouched.
        rows=[];th,tw=y.shape[-2]//32,y.shape[-1]//32
        for level,side in enumerate((4,2,1)):
            live=preview['active'].reshape(1,th,tw).repeat_interleave(side,1).repeat_interleave(side,2).reshape(1,-1)
            for key in ('cls','box_logits','ctr','box'):
                a=preds[str(level)][key];b=reference[str(level)][key];mask=live[...,None].expand_as(a)
                rows.append({'level':level,'key':key,'active_elements':int(mask.sum()),**stats(a[mask],b[mask])})
        inactive=inactive_cache(cold,{'preds':preds},preview['active'],th,tw)
    tolerance=1e-12 if dtype==torch.float64 else 1e-5
    passed=int(info['dropped'].sum())==0 and all(r['max_abs']<tolerance for r in shallow+rows) and all(z['exact'] for z in inactive)
    return {'passed':passed,'images_sha256':[sha(first),sha(second)],'target_hw':list(target_hw),
            'actual_tensor_shape':list(y.shape),'dtype':str(dtype),'active_tiles':ids.shape[1],
            'point_rows':ids.shape[1]*21,'shallow_chunk_limit':256,'stage_barriers':8,'deep_calls':1,'dropped':int(info['dropped'].sum()),
            'shallow_layers':shallow,'head':rows,'inactive_cache':inactive,
            'max_shallow_abs':max(r['max_abs'] for r in shallow),
            'max_head_abs':max(r['max_abs'] for r in rows),'tolerance':tolerance}

def main():
    p=argparse.ArgumentParser();p.add_argument('--expansion',type=int,choices=(2,3),default=3);p.add_argument('--fullframe-only',action='store_true');p.add_argument('--fullframe-dtype',choices=('float32','float64'),default='float32');p.add_argument('--device',default='cpu');p.add_argument('--output',type=Path,required=True);p.add_argument('--cuda-overflow',action='store_true');p.add_argument('--image',type=Path);p.add_argument('--next-image',type=Path);a=p.parse_args()
    global EXPANSION
    EXPANSION=a.expansion
    torch.set_num_threads(2);device=torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    names=('modern_model.py','modern_shallow.py','zero_model.py','zero_ops.py','prod_model.py','prod_fast.py','wide_route.py','model.py')
    result={'sources':{n:sha(Path(__file__).with_name(n)) for n in names},'fp64_tolerance':1e-12,'fp32_tolerance':1e-5,'bf16_rule':'abs <= max(upward BF16 ULP at maximum magnitude, 2^-7); sigmoid FP32: abs diff <= upward BF16 ULP at max probability; quantized BF16 distance <= 1 ULP','legacy_pixel_absolute':.08,'expansion':a.expansion,'float32_flags':{'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,'matmul_precision':torch.get_float32_matmul_precision()}}
    if a.fullframe_only:
        try:
            result['fullframe']=fullframe_crosscheck(device,a.image,a.next_image,getattr(torch,a.fullframe_dtype))
            result['passed']=result['fullframe']['passed']
        except Exception as exc:
            result.update(passed=False,error=f'{type(exc).__name__}: {exc}')
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        if not result['passed']:raise SystemExit(1)
        return
    try:
        result['shallow_fp64']=shallow_check(device,torch.float64,1e-12)
        result['shallow_fp32']=shallow_check(device,torch.float32,1e-5)
        result['fp64']=test_precision(device,torch.float64,1e-12)
        result['fp32']=test_precision(device,torch.float32,1e-5)
        result['training']=training(device)
        if device.type=='cuda':
            result['shallow_fp32_fast']=shallow_check(device,torch.float32,1e-5,deploy=True)
            result['fp32_fast']=test_precision(device,torch.float32,1e-5,deploy=True)
            result['bf16']=test_precision(device,torch.float32,1e-5,True,deploy=True)
        else:
            result['shallow_fp32_fast']={'status':'not_run','passed':False}
            result['fp32_fast']={'status':'not_run','passed':False}
            result['bf16']={'status':'not_run','passed':False}
        result['overflow_graph']=overflow_graph(device) if a.cuda_overflow else {'status':'not_run','passed':False}
        result['real_video_crop']=video_check(device,a.image,a.next_image)
    except Exception as exc:result['error']=f'{type(exc).__name__}: {exc}'
    result['passed']=all(result.get(k,{}).get('passed',False) for k in ('shallow_fp64','shallow_fp32','shallow_fp32_fast','fp64','fp32','fp32_fast','bf16','training','overflow_graph','real_video_crop'))
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    cpu_required=('shallow_fp64','shallow_fp32','fp64','fp32','training') + (('real_video_crop',) if a.image is not None or a.next_image is not None else ())
    if 'error' in result or (device.type=='cuda' and not result['passed']) or (device.type=='cpu' and not all(result.get(k,{}).get('passed',False) for k in cpu_required)):raise SystemExit(1)


if __name__=='__main__':main()
