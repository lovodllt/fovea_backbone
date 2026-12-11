"""Paired CMAP COCO20k learning pilot. Exactly 1000 authorized optimizer updates."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from project_config import CMAP_COCO_ROOT, CMAP_COCO_HW as HW, SEED
from stage1b.data import file_sha256 as sha
from . import joint_model as network
from .coco20k import CocoRows, write_json
from .coco_bbox import CategoryMap, export_detections, score_bbox
from .probe_joint import memory, model_hash
from .runtime_switch import configure_runtime
from .static_data import make_static_batch


STEPS=1000
EFFECTIVE=16
CHECKPOINTS={250,500,1000}
LOG_EVERY=100
GRAD_GROUPS=("stem","center_head","retention_head","foreground","birth","region_read","update","head")


def lr_at(step):
    return 3e-5+(3e-4-3e-5)*min(step-1,99)/99


def load_choice(path,data_path):
    choice=json.loads(path.read_bytes())
    if (choice.get("training_allowed") is not True
            or choice.get("dataset_manifest_sha256")!=sha(data_path)):
        raise ValueError("Runtime selection did not authorize this frozen dataset")
    selected=choice["selected"]
    if (selected["microbatch"] not in (4,8,16) or selected["effective_batch"]!=EFFECTIVE
            or selected["accumulation"]*selected["microbatch"]!=EFFECTIVE
            or type(selected["deterministic"]) is not bool or type(selected["checkpoint_blocks"]) is not bool
            or selected["minimum_headroom_fraction"]<.15):
        raise ValueError("Selected common runtime violates the pilot contract")
    source=Path(__file__).resolve().parents[1]
    if not choice["model_source_sha256"] or any(
            sha(source/name)!=digest for name,digest in choice["model_source_sha256"].items()):
        raise ValueError("Current model or runtime source differs from the selected resource probe")
    return choice,selected


def seed_all():
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)


def rng_state():
    name,keys,pos,has,cached=np.random.get_state()
    return dict(torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state_all(),
                python=random.getstate(),numpy=(name,keys.tolist(),pos,has,cached))


def restore_rng(values):
    torch.set_rng_state(values["torch_cpu"])
    torch.cuda.set_rng_state_all(values["torch_cuda"])
    random.setstate(values["python"])
    name,keys,pos,has,cached=values["numpy"]
    np.random.set_state((name,np.asarray(keys,dtype=np.uint32),pos,has,cached))


def collate_native(rows):
    # Preserve the native canvas of each image, while exposing tensor storage
    # to DataLoader pinning and the existing nonblocking CUDA preprocessing.
    return [(torch.from_numpy(np.ascontiguousarray(image)), target) for image,target in rows]


def batches(dataset, indices, size, workers):
    """Bounded ordered multiprocess prefetch with independently seeded workers."""
    if len(indices)%size:
        raise ValueError("Probe loader expects whole microbatches")
    if not indices:
        return iter(())
    generator=torch.Generator().manual_seed(SEED)
    return iter(DataLoader(Subset(dataset,indices),batch_size=size,shuffle=False,
                           collate_fn=collate_native,num_workers=workers,prefetch_factor=1,
                           pin_memory=True,multiprocessing_context="spawn",generator=generator))


@torch.no_grad()
def ledger_valid(details):
    checks=[]
    for stride,level in details.items():
        state=level["state"]
        valid=level["valid"]
        count=state.ids.shape[-2]*state.ids.shape[-1]
        explicit=state.q.sum(1,keepdim=True)
        root_index=(state.ids.flatten(1).long()-1).clamp(0,count-1)
        valid_root=valid.flatten(1).gather(1,root_index).view_as(state.ids)
        checks.extend([state.h.isfinite().all(),state.m.isfinite().all(),state.p.isfinite().all(),
                       ((state.ids>=0)&(state.ids<=count)).all(),
                       (valid | (state.ids==0)).all(), (valid_root | (state.ids==0)).all(),
                       ((state.p>=0)&(state.p<=1)).all(), (state.m>=0).all(),
                       (state.q>=0).all(),(state.unknown>=0).all(),
                       (torch.abs(explicit+state.unknown-valid.float())<=5e-5).all(),
                       ((state.ids>0)|(state.q==0)).all(),(valid|(state.m==0)).all()])
    return torch.stack(checks).all()


def loss_with_taps(model,raw,targets,rect,details,collect,output_cores=None):
    if not collect:
        return model.loss(raw,targets,rect,details,auxiliary=True)[0],{}
    labels,affinity=[],[]
    def cores(*a,**kw):
        value=core_impl(*a,**kw)
        labels.append(value.detach())
        return value
    def identity(*a,**kw):
        value=id_impl(*a,**kw)
        affinity.append(value[0].detach())
        return value
    core_impl,id_impl=network.core_labels,network.identity_gate
    with patch.object(network,"core_labels",cores),patch.object(network,"identity_gate",identity):
        loss,records=model.loss(raw,targets,rect,details,auxiliary=True)
    if output_cores is not None:
        output_cores.extend(labels)
    diag={name:float(np.mean([row["losses"][name] for row in records])) for name in records[0]["losses"]}
    fg_sum,owner_sum=[],[]
    with torch.no_grad(),torch.autocast(rect.device.type,enabled=False):
        for row,core,cosine in zip(details.values(),labels,affinity,strict=True):
            state=row["state"]
            valid=core>=0
            fg=F.binary_cross_entropy(state.p.float().clamp(1e-6,1-1e-6),(core>0).float(),reduction="none")
            fg_sum.append((fg*valid).sum()/valid.sum().clamp_min(1))
            neighbour=torch.cat(network.neighbour_views(core)[1:],dim=1)
            pair=network.pair_mask(core,1-state.unknown)
            owner_sum.append(((cosine[:,1:]-(core==neighbour).float()).square()*pair).sum()/pair.sum().clamp_min(1))
        diag.update(foreground=float(torch.stack(fg_sum).mean()),ownership=float(torch.stack(owner_sum).mean()))
    return loss,diag


def gradient_summary(model):
    groups={name:[] for name in GRAD_GROUPS}
    groups["hg_update_weight_channels"]=[]
    found=0
    for name,p in model.named_parameters():
        if p.grad is None:
            continue
        found+=1
        for group in GRAD_GROUPS:
            if group in name:
                groups[group].append(p.grad.detach().float().square().sum())
        if name.endswith(".update.0.0.weight"):
            # Joint CMAP input ends in G[32] and four scalar ledger features.
            groups["hg_update_weight_channels"].append(p.grad.detach()[:,-36:-4].float().square().sum())
    if not found:
        raise RuntimeError("No actual gradient reached the model")
    return {"grad_"+key:float(torch.stack(values).sum().sqrt()) if values else None
            for key,values in groups.items()}


def raw_finite(raw):
    return torch.stack([x.isfinite().all() for row in raw for x in row.values()]).all()


def update(model,optimizer,ema,loader,step,selected,use_mass,device,counters):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group["lr"]=lr_at(step)
    started=time.perf_counter()
    accum=selected["accumulation"]
    diagnostics=[]
    for _ in range(accum):
        raw_rows=next(loader)
        counters["last_microbatch_image_ids"]=[row["image_id"] for _,row in raw_rows]
        images,rect,truth,_=make_static_batch(raw_rows,HW,device,epoch=1,augment=True,seed=SEED)
        with torch.autocast(device.type,dtype=torch.bfloat16):
            raw,details=model(images,rect,use_mass=use_mass,return_details="loss")
            loss,parts=loss_with_taps(model,raw,truth,rect,details,step%LOG_EVERY==0)
        num_ok, ledger_ok = torch.stack((loss.detach().isfinite() & raw_finite(raw), ledger_valid(details))).tolist()
        if not num_ok:
            raise FloatingPointError("Nonfinite loss or raw predictions before backward")
        if not ledger_ok:
            raise RuntimeError("Published ownership ledger or ID invariant failed before backward")
        (loss/accum).backward()
        diagnostics.append(dict(parts,total=float(loss.detach())))
        del loss,raw,details,images,rect,truth
    if step%LOG_EVERY==0:
        grads=gradient_summary(model)
    else:
        grads={}
    clip=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    counters["optimizer_steps"]+=1
    with torch.no_grad():
        finite=torch.stack([p.isfinite().all() for p in model.parameters()]).all()
        if not bool(finite):
            raise FloatingPointError("Updated parameter is nonfinite")
        torch._foreach_lerp_(ema,list(model.parameters()),.001)
        counters["EMA_updates"]+=1
    torch.cuda.synchronize(device)
    return dict(total=float(np.mean([p["total"] for p in diagnostics])),
                **{name:float(np.mean([p[name] for p in diagnostics]))
                   for name in diagnostics[0] if name!="total"},
                **grads,grad_preclip=float(clip),lr=lr_at(step),update_wall_seconds=time.perf_counter()-started)


def checkpoint(path,model,optimizer,ema,step,identity,history):
    pending=path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),ema=ema,step=step,
                    exposure_cursor=step*EFFECTIVE,rng=rng_state(),identity=identity,history=history),pending)
    pending.replace(path)
    return dict(path=str(path),sha256=sha(path),step=step,exposure_cursor=step*EFFECTIVE)


def save_curves(path,rows):
    tmp=path.with_suffix(".tmp")
    keys=list(dict.fromkeys(key for row in rows for key in row))
    with tmp.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def scalar_stats(x):
    x=x.detach().float()
    return None if not x.numel() else dict(min=float(x.min()),mean=float(x.mean()),max=float(x.max()))


@torch.inference_mode()
def replay(model,dataset,ids,use_mass,device):
    from .check_joint import ownership_diagnostics

    model.eval()
    results=[]
    for index in ids:
        row=dataset[index]
        images,rect,truth,_=make_static_batch([row],HW,device,epoch=1,augment=True,seed=SEED)
        cores=[]
        with torch.autocast(device.type,dtype=torch.bfloat16):
            raw,details=model(images,rect,use_mass=use_mass,return_details=True)
            loss,components=loss_with_taps(model,raw,truth,rect,details,True,cores)
        if not bool(loss.isfinite() & ledger_valid(details)):
            raise FloatingPointError("Fixed replay has nonfinite state or an illegal ledger")
        levels={}
        for (stride,item),assigned_core in zip(details.items(),cores,strict=True):
            state=item["state"]
            latest=item["last"]
            valid=item["valid"]
            core=assigned_core.masked_fill(assigned_core<=0,-1)
            zeros=torch.zeros_like(state.p)
            # Ownership ledger reports dropped mass and incoming denominator.
            ratio=latest["dropped"] / latest["denominator"].clamp_min(1e-12)
            birth=latest["birth"]/latest["denominator"].clamp_min(1e-12)
            if not torch.is_tensor(birth) or birth.shape!=zeros.shape:
                birth=zeros
            stats=ownership_diagnostics(state.ids,state.p,state.q,core,unknown=state.unknown,
                    kappa=latest["kappa"],rho=latest["rho"],birth_ratio=birth,
                    drop=latest["dropped"],low_support=~latest["region"]["active"],
                    legal_edges=latest["legal"])
            levels[str(stride)]=dict(p=scalar_stats(state.p[valid]),unknown=scalar_stats(state.unknown[valid]),
                    mass=scalar_stats(state.m[valid]),drop_ratio=scalar_stats(ratio[valid]),
                    root_mixing={k:stats[k] for k in ("contamination","denominator","valid_core_points","effective_roots")})
        results.append(dict(image_id=row[1]["image_id"],loss=float(loss),components=components,levels=levels))
    return results


def dev_ground_truth(path,ids):
    from pycocotools.coco import COCO
    gt=COCO(str(path))
    if set(gt.getImgIds())!=set(ids) or len(ids)!=2000:
        raise ValueError("Expected an official-area-preserving GT subset of all fixed dev2k IDs")
    return gt


def score(path, predictions, ids, out):
    report=score_bbox(dev_ground_truth(path,ids),predictions)
    report.update(scope="COCO dev2k from train2017, development metrics only",weight_source="current_step1000",
                  active_category_count=sum(x is not None for x in report["AP_per_official_category"].values()))
    write_json(out,report)


@torch.inference_mode()
def predict_dev(model,dataset,categories,use_mass,device,workers,out):
    model.eval()
    results=[]
    for source in batches(dataset,list(range(len(dataset))),1,workers):
        x,valid,truth,geo=make_static_batch(source,HW,device)
        with torch.autocast(device.type,dtype=torch.bfloat16):
            raw,details=model(x,valid,use_mass=use_mass,return_details="loss")
            prediction=model.head.predict(raw,geo)
        if not bool(ledger_valid(details) & raw_finite(raw)) or not all(
                bool(p["boxes"].isfinite().all() & p["scores"].isfinite().all()) for p in prediction):
            raise FloatingPointError("Nonfinite dev2k raw/decoded output or illegal published state")
        results.extend(export_detections(prediction,[truth[0]["image_id"]],categories))
    write_json(out,results,compact=True)
    return results


def run(args):
    args.output.mkdir(parents=True,exist_ok=args.resume is not None)
    cfg,selected=load_choice(args.choice,args.manifest)
    torch.set_num_threads(cfg["runtime"]["torch_num_threads"])
    runtime=configure_runtime(selected["deterministic"])
    if runtime!=cfg["runtime"]:
        raise ValueError("Runtime differs from the accepted capacity selection")
    device=torch.device(args.device)
    if device.type!="cuda" or not torch.cuda.is_available():
        raise RuntimeError("The approved CUDA training runtime is unavailable")
    torch.cuda.set_device(device)
    seed_all()
    model=network.JointModel(num_classes=80,checkpoint_blocks=selected["checkpoint_blocks"]).cpu()
    if model_hash(model)!=cfg["initialization_sha256"]:
        raise ValueError("The original 80-class initialization differs")
    train=CocoRows(args.root,args.manifest,"train20k")
    dev=CocoRows(args.root,args.manifest,"dev2k")
    ids=[int(r["image_id"]) for r in dev.rows]
    if len(train)!=20000 or len(dev)!=2000:
        raise ValueError("Original complete train20k/dev2k cohort changed")
    if not args.predictions_only:
        dev_ground_truth(args.annotation,ids)
    order=torch.randperm(len(train),generator=torch.Generator().manual_seed(SEED)).tolist()[:STEPS*EFFECTIVE]
    exposure_ids=[int(train.rows[i]["image_id"]) for i in order]
    replay_indices=order[:4]
    manifest=json.loads(args.manifest.read_bytes())
    categories=CategoryMap(tuple(x["category_id"] for x in manifest["category_map"]))
    config=dict(schema="cmap_coco20k_learning_pilot_v2",arm=args.arm,seed=SEED,
                optimizer_steps_target=STEPS,EMA_interpolation=.001,base_lr=3e-4,initial_lr=3e-5,
                linear_warmup=100,weight_decay=.05,betas=[.9,.999],eps=1e-8,clip_norm=1.,runtime=runtime,
                selection=selected,initialization_sha256=cfg["initialization_sha256"],model_source_sha256=cfg["model_source_sha256"],
                runtime_choice_sha256=sha(args.choice),dataset_manifest_sha256=sha(args.manifest),
                subset_ground_truth_sha256=sha(args.annotation), exposure_order_sha256=hashlib.sha256(
                    "".join(f"{x}\n" for x in exposure_ids).encode()).hexdigest(),
                replay_image_ids=[train.rows[i]["image_id"] for i in replay_indices],
                detector_inputs="Cold-start RGB/rect only",precision="BF16 autocast; FP32 ownership and HG",
                model_selection="Current step 1000 weights; continuously updated EMA saved separately, not scored",
                pilot_source_sha256=sha(Path(__file__)),command=sys.argv)
    identity={k:v for k,v in config.items() if k!="command"}
    if not args.resume:
        write_json(args.output/"pilot_config.json",config)
        (args.output/"exposure_order.ids").write_text("".join(f"{x}\n" for x in exposure_ids))
    elif {k:v for k,v in json.loads((args.output/"pilot_config.json").read_bytes()).items() if k!="command"}!=identity:
        raise ValueError("Resume directory does not match the frozen original launch")
    model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-5,betas=(.9,.999),eps=1e-8,weight_decay=.05)
    ema=[x.detach().clone() for x in model.parameters()]
    use_mass=args.arm=="ON"
    progress={"status":"initializing","optimizer_steps":0,"EMA_updates":0,"nonfinite_count":0,"ledger_error_count":0,
              "checkpoints":{},"checkpoint_rechecks":{}}
    def publish():
        write_json(args.output/"progress.json",progress)

    history=[]
    start=0
    try:
        if args.resume:
            state=torch.load(args.resume,map_location="cpu",weights_only=True)
            start=state["step"]
            if state["identity"]!=identity or start not in CHECKPOINTS or state["exposure_cursor"]!=start*EFFECTIVE:
                raise ValueError("Resume checkpoint identity or cursor differs")
            old_progress=json.loads((args.output/"progress.json").read_bytes())
            if (old_progress.get("optimizer_steps",0)!=start
                    or old_progress.get("EMA_updates",0)!=start
                    or old_progress.get("nonfinite_count",0)!=0 or old_progress.get("ledger_error_count",0)!=0
                    or (selected["checkpoint_blocks"] and start in (250,1000)
                        and old_progress.get("checkpoint_rechecks",{}).get(str(start),{}).get("passed") is not True)):
                raise ValueError("Resume would discard recorded updates, a numerical blocker or a required checkpoint check")
            progress.update(old_progress)
            model.load_state_dict(state["model"],strict=True)
            optimizer.load_state_dict(state["optimizer"])
            ema=[x.to(device) for x in state["ema"]]
            history=state["history"]
            restore_rng(state["rng"])
        else:
            publish()
            write_json(args.output/"replay_step0000.json",replay(model,train,replay_indices,use_mass,device))
        progress["status"]="training"
        progress["optimizer_steps"]=progress["EMA_updates"]=start
        publish()
        loader=batches(train,order[start*EFFECTIVE:],selected["microbatch"],args.workers)
        total_time,total_steps=0.,0
        torch.cuda.reset_peak_memory_stats(device)
        for step in range(start+1,STEPS+1):
            stats=update(model,optimizer,ema,loader,step,selected,use_mass,device,progress)
            total_time+=stats["update_wall_seconds"]
            total_steps+=1
            publish()
            if step%LOG_EVERY==0:
                row=dict(step=step,exposure_cursor=step*EFFECTIVE,nonfinite_count=progress["nonfinite_count"],
                         mean_update_wall_seconds=total_time/total_steps,**stats,**memory(device))
                history.append(row)
                save_curves(args.output/"training_curves.csv",history)
                progress["latest_curve"]=row
                publish()
                print(json.dumps(row,allow_nan=False),flush=True)
                torch.cuda.reset_peak_memory_stats(device)
                total_time,total_steps=0.,0
            if step in CHECKPOINTS:
                name=f"step_{step:04d}.pt"
                progress["checkpoints"][str(step)]=checkpoint(args.output/name,model,optimizer,ema,step,identity,history)
                publish()
                if selected["checkpoint_blocks"] and step in (250,1000):
                    from .calibrate_coco20k import checkpoint_recheck
                    frozen_rng=rng_state()
                    try:
                        copy=network.JointModel(num_classes=80,checkpoint_blocks=True).to(device).train()
                        copy.load_state_dict(model.state_dict(),strict=True)
                        evidence=checkpoint_recheck(copy,use_mass=use_mass)
                        del copy
                    finally:
                        restore_rng(frozen_rng)
                    passed=(evidence.get("exact_recomputed_routes")==22
                            and evidence.get("finite_virtual_first_AdamW_update") is True
                            and evidence.get("rng_restored") is True)
                    progress["checkpoint_rechecks"][str(step)]=dict(evidence,passed=passed)
                    publish()
                    if not passed:
                        raise RuntimeError(f"Checkpoint identity/positive-support verification blocked at step {step}")
        if (progress["optimizer_steps"],progress["EMA_updates"])!=(STEPS,STEPS):
            raise ValueError("Formal counters differ from the locked pilot budget")
        progress["status"]="dev_inference"
        publish()
        endpoint=model_hash(model)
        write_json(args.output/"replay_step1000.json",replay(model,train,replay_indices,use_mass,device))
        predictions=predict_dev(model,dev,categories,use_mass,device,args.workers,args.output/"dev2k_predictions.json")
        if not args.predictions_only:
            score(args.annotation,predictions,ids,args.output/"pilot_dev_metrics.json")
        progress.update(status="complete_predictions_pending_score" if args.predictions_only else "complete",
                        current_model_sha256=endpoint,dev_images=len(ids),
                        predictions_sha256=sha(args.output/"dev2k_predictions.json"))
        publish()
    except Exception as error:
        progress.update(status="blocked",exception=f"{type(error).__name__}: {error}")
        if isinstance(error,FloatingPointError) or any(s in str(error).lower() for s in ("nonfinite","non-finite")):
            progress["nonfinite_count"]+=1
        if "ledger or ID invariant failed" in str(error):
            progress["ledger_error_count"]+=1
        publish()
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=("OFF","ON"))
    parser.add_argument("--choice",type=Path)
    parser.add_argument("--root",type=Path,default=CMAP_COCO_ROOT)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--annotation",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--predictions-only",action="store_true")
    parser.add_argument("--score-only",action="store_true")
    args=parser.parse_args()
    if args.score_only:
        contract=json.loads((args.output/"pilot_config.json").read_bytes())
        if contract["subset_ground_truth_sha256"]!=sha(args.annotation) or contract["dataset_manifest_sha256"]!=sha(args.manifest):
            parser.error("Score-only must use the original GT subset and data manifest")
        rows=json.loads(args.manifest.read_bytes())["splits"]["dev2k"]
        ids_path=args.manifest.parent/rows["ids_file"]
        if sha(ids_path)!=rows["ids_sha256"]:
            parser.error("Dev2k IDs differ from the original selection")
        progress=json.loads((args.output/"progress.json").read_bytes())
        prediction_path=args.output/"dev2k_predictions.json"
        if (progress["optimizer_steps"]!=STEPS or progress["EMA_updates"]!=STEPS
                or progress["predictions_sha256"]!=sha(prediction_path)):
            parser.error("Score-only requires current-step1000 predictions with locked SHA")
        metrics_path=args.output/"pilot_dev_metrics.json"
        score(args.annotation,json.loads(prediction_path.read_bytes()),[int(s) for s in ids_path.read_text().splitlines()],
              metrics_path)
        progress.update(status="complete",dev_metrics_sha256=sha(metrics_path))
        write_json(args.output/"progress.json",progress)
    elif args.arm is None or args.choice is None or args.workers<1:
        parser.error("Training requires one arm, a verified runtime choice, and at least one prefetch worker")
    else:
        run(args)


if __name__=="__main__":
    main()
