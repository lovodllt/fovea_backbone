"""Frozen detection-versus-auxiliary gradient provenance; no optimizer/EMA updates."""
import math
import torch
from .joint_model import JointBlock
from .probe_joint import model_hash
from .static_data import make_static_batch
from project_config import CMAP_COCO_HW


def parameter_groups(model):
    """Assign each trainable parameter once by actual module ownership."""
    names={id(p):n for n,p in model.named_parameters() if p.requires_grad}
    parameters={id(p):p for p in model.parameters() if p.requires_grad}
    assigned={}
    groups={name:[] for name in ('stem','detection_head','center','retention','foreground','birth','region_read','other_update_state')}
    def assign(name,module):
        for p in module.parameters():
            key=id(p)
            if key not in parameters: continue
            if key in assigned and assigned[key]!=name: raise ValueError('Parameter belongs to multiple diagnostic groups')
            if key not in assigned: groups[name].append(key);assigned[key]=name
    assign('stem',model.stem);assign('stem',model.phase_project);assign('detection_head',model.head)
    for module in model.modules():
        if isinstance(module,JointBlock):
            for group,attr in (('center','center_head'),('retention','retention_head'),
                               ('foreground','foreground'),('birth','birth'),('region_read','region_read')):
                assign(group,getattr(module,attr))
    for key in parameters:
        if key not in assigned: groups['other_update_state'].append(key);assigned[key]='other_update_state'
    if set(assigned)!=set(parameters) or sum(map(len,groups.values()))!=len(parameters):
        raise ValueError('Parameter group partition is not exhaustive and exclusive')
    return groups,names,parameters


def _stats(keys,names,params,det,aux):
    result={};d2=a2=t2=dot=0.; dn=an=tn=dz=az=tz=0
    for key in keys:
        p=params[key]; gd=det.get(key);ga=aux.get(key)
        def one(g):
            if g is None: return dict(is_none=True,finite=True,nonzero_count=0,zero_count=None,l2=None,rms=None)
            v=g.detach().double();return dict(is_none=False,finite=bool(v.isfinite().all()),
                nonzero_count=int(v.count_nonzero()),zero_count=int(v.numel()-v.count_nonzero()),
                l2=float(v.norm()),rms=float(v.norm()/math.sqrt(v.numel())))
        gt=ga if gd is None else gd if ga is None else gd+ga
        sd,sa,st=one(gd),one(ga),one(gt)
        if not sd['finite'] or not sa['finite'] or not st['finite']: raise FloatingPointError('Nonfinite parameter gradient')
        dn+=gd is None;an+=ga is None
        dz+=gd is not None and sd['nonzero_count']==0;az+=ga is not None and sa['nonzero_count']==0
        tn+=gt is None;tz+=gt is not None and st['nonzero_count']==0
        if gd is not None: d2+=sd['l2']**2
        if ga is not None: a2+=sa['l2']**2
        if gt is not None: t2+=st['l2']**2
        if gd is not None and ga is not None: dot+=float((gd.detach().double()*ga.detach().double()).sum())
        result[names[key]]=dict(scalars=p.numel(),detection=sd,auxiliary=sa,total=st)
    count=sum(params[k].numel() for k in keys)
    return dict(parameter_tensors=len(keys),parameter_scalars=count,parameters=result,
                detection=dict(l2=math.sqrt(d2),rms=math.sqrt(d2/count) if count else None,none_tensors=dn,zero_tensors=dz),
                auxiliary=dict(l2=math.sqrt(a2),rms=math.sqrt(a2/count) if count else None,none_tensors=an,zero_tensors=az),
                total=dict(l2=math.sqrt(t2),rms=math.sqrt(t2/count) if count else None,none_tensors=tn,zero_tensors=tz,
                           construction='sum of detection and auxiliary gradients'),
                cosine=dot/math.sqrt(d2*a2) if d2>0 and a2>0 else None)


def _measure(model,rows,device,use_mass,groups,names,params):
    images,rect,targets,_=make_static_batch(rows,CMAP_COCO_HW,device,augment=False)
    with torch.enable_grad(),torch.autocast(device.type,dtype=torch.bfloat16):
        raw,details=model(images,rect,use_mass=use_mass,return_details='loss')
        det,records=model.loss(raw,targets,rect,details,auxiliary=False)
        total,_=model.loss(raw,targets,rect,details,auxiliary=True)
        aux=total-det
    if not bool(torch.stack((det.isfinite(),aux.isfinite(),total.isfinite())).all()):
        raise FloatingPointError('Nonfinite loss decomposition')
    ps=list(params.values());keys=list(params)
    dg=torch.autograd.grad(det,ps,retain_graph=True,allow_unused=True)
    ag=torch.autograd.grad(aux,ps,allow_unused=True)
    det_grad=dict(zip(keys,dg,strict=True));aux_grad=dict(zip(keys,ag,strict=True))
    stats={name:_stats(keys,names,params,det_grad,aux_grad) for name,keys in groups.items()}
    slices={}
    for key,name in names.items():
        if name.endswith('.update.0.0.weight'):
            d,a=det_grad[key],aux_grad[key]
            def slice_l2(g): return None if g is None else float(g.detach()[:,-36:-4].double().norm())
            slices[name]=dict(detection_l2=slice_l2(d),auxiliary_l2=slice_l2(a),input_channels='G: -36:-4')
    result=dict(images=len(rows),image_ids=[row[1].get('image_id',row[1]['id']) for row in rows],
                losses=dict(detection=float(det.detach()),auxiliary=float(aux.detach()),total=float(total.detach()),
                            decomposition_abs_error=float((total-(det+aux)).detach().abs())),
                image_records=records,groups=stats,hg_update_input_slices=slices)
    return result,[i for i,record in enumerate(records) if record['represented_targets']==0]


def gradient_sources(model, rows, device, use_mass):
    """B4 frozen forward, exact original losses; empty-positive images separately.

    ``rows`` are the same (native RGB, target) records accepted by make_static_batch.
    Eval mode uses no batch-statistics. Returned gradient values are pre-clip.
    """
    if len(rows)!=4: raise ValueError('Gradient source contract requires exactly B4')
    device=torch.device(device); old_training=model.training
    if next(model.parameters()).device!=device: raise ValueError('Model and requested device differ')
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError('Diagnostic requires no preexisting parameter gradients')
    groups,names,params=parameter_groups(model);before=model_hash(model)
    try:
        model.eval()
        batch,empty=_measure(model,rows,device,use_mass,groups,names,params)
        individual=[]
        for i in empty:
            item,_=_measure(model,[rows[i]],device,use_mass,groups,names,params)
            individual.append(item)
        if model_hash(model)!=before: raise RuntimeError('Frozen model state changed')
        return dict(status='complete',mode='eval',canvas=list(CMAP_COCO_HW),batch_size=4,
                    use_mass=bool(use_mass),optimizer_steps=0,EMA_updates=0,model_sha256=before,
                    group_partition='exclusive module ownership; all trainable parameters included once',
                    loss_definition='L_aux = original auxiliary=True total - original auxiliary=False detection; same forward',
                    empty_individual_scope='Single-image reruns, not additive shares of B4 auxiliary loss; normalization changes with batch',
                    batch=batch,empty_positive_indices=empty,empty_positive_individual=individual)
    finally:
        model.train(old_training)
