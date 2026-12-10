"""Stage 0.5a, fixed diverse exposure stream and unchanged Stage 0 validation."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import train as original

ARMS = ("M320-D", "M640-D", "C640-D")
COUNT = original.BATCH * original.STEPS
QUOTAS = {("J4","1"):24, ("J8","1"):24, ("J4","0"):8, ("J8","0"):8}


def report(path, result):
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    temporary.replace(path)


def load_exposures(path, val_families):
    base = np.empty((COUNT,4),dtype=np.float32)
    gt = np.full_like(base,np.nan)
    positive = np.empty(COUNT,dtype=bool)
    labels = np.full(COUNT,-1,dtype=np.int64)
    jitter = np.empty(COUNT,dtype=bool)
    quotas = Counter()
    families = set()
    seen = 0
    with path.open(newline="") as stream:
        for index,row in enumerate(csv.DictReader(stream)):
            if index >= COUNT:
                raise ValueError("Exposure stream has extra rows")
            position = (int(row["exposure_index"]),int(row["update"]),int(row["slot"]))
            if position != (index,index//original.BATCH+1,index%original.BATCH):
                raise ValueError(f"Exposure ordering differs at {index}")
            key = (row["jitter"],row["presence"])
            if key not in QUOTAS or row.get("split","train") != "train":
                raise ValueError(f"Invalid training exposure at {index}")
            quotas[key] += 1
            seen += 1
            families.add(row["video_family"])
            positive[index] = row["presence"] == "1"
            jitter[index] = row["jitter"] == "J8"
            base[index] = [float(row[f"b{k}"]) for k in original.BOX_FIELDS]
            if positive[index]:
                gt[index] = [float(row[f"g{k}"]) for k in original.BOX_FIELDS]
                labels[index] = int(row["class_id"]) - 1
            if seen % original.BATCH == 0:
                if quotas != QUOTAS:
                    raise ValueError(f"Batch {seen//original.BATCH} has unexpected quotas {quotas}")
                quotas.clear()
    if seen != COUNT or families & val_families:
        raise ValueError("Incomplete exposure stream or source-family split leakage")
    for boxes in (base,gt[positive]):
        if not np.isfinite(boxes).all() or not np.all(boxes[:,2:] > boxes[:,:2]):
            raise ValueError("Invalid native xyxy coordinates")
    if (labels[positive]<0).any() or (labels[positive]>=10).any():
        raise ValueError("Positive labels need classes 1–10")
    return tuple(torch.from_numpy(value) for value in (base,positive,labels,gt)),jitter,sorted(families)


def train_batch(pixels, targets, start, device):
    stop = start + original.BATCH
    values = torch.from_numpy(pixels[start:stop].copy()).to(device)
    if not values.isfinite().all() or not ((values[...,-1]==0)|(values[...,-1]==1)).all():
        raise ValueError(f"Invalid sampled values at exposure {start}")
    return values,tuple(field[start:stop].to(device) for field in targets)


def distribution(x):
    if not len(x):
        raise ValueError("The fixed strata must not be empty")
    return dict(mean=float(x.mean()),p50=float(np.quantile(x,.5)),p95=float(np.quantile(x,.95)))


@torch.no_grad()
def train_replay(model,pixels,targets,jitter,device):
    """Evaluate all materialized exposures with final weights, including repeat views."""
    model.eval()
    pred = np.empty((COUNT,7),dtype=np.float32)
    for start in range(0,COUNT,original.BATCH):
        x,data = train_batch(pixels,targets,start,device)
        logits,classes,delta = model(x)
        boxes = original.decode_box(data[0],delta)
        hit = torch.full_like(logits,float("nan"))
        hit[data[1]] = original.iou(boxes[data[1]],data[3][data[1]])
        pred[start:start+len(x)] = torch.column_stack(
            (logits.sigmoid(),classes.argmax(1),hit,boxes)).cpu().numpy()
    base,pos,labels,gt = (x.numpy() for x in targets)
    b0 = np.full(COUNT,np.nan,dtype=np.float32)
    b0[pos] = original.iou(torch.from_numpy(base[pos]),torch.from_numpy(gt[pos])).numpy()
    mode = {}
    for name,selected in (("all",np.ones(COUNT,dtype=bool)),("J4",~jitter),("J8",jitter)):
        fg,bg = selected&pos,selected&~pos
        correct = pred[fg,1] == labels[fg]
        recovered = pred[fg,2]>=.75
        difficult = b0[fg]<.75
        valid = ~difficult
        baseline = b0[fg]>=.75
        mode[name] = dict(positive=int(fg.sum()),background=int(bg.sum()),
            baseline_hits=int(baseline.sum()),ciou75_hits=int(recovered.sum()),
            class_ciou75_hits=int((correct&recovered).sum()), ciou75=float(recovered.mean()),
            positive_class_accuracy=float(correct.mean()), baseline_ciou75=float(baseline.mean()),
            background_false_positive=float((pred[bg,0]>=original.PRESENCE_THRESHOLD).mean()),
            presence_positive=distribution(pred[fg,0]),presence_background=distribution(pred[bg,0]),
            iou=distribution(pred[fg,2]),iou_delta=distribution(pred[fg,2]-b0[fg]),
            boundary_mae_px=distribution(np.abs(pred[fg,3:]-gt[fg]).mean(1)),
            corrected=int((recovered&difficult).sum()),initial_missed=int(difficult.sum()),
            retained=int((recovered&valid).sum()),initial_recovered=int(valid.sum()))
    return dict(scope="128,000 training exposures replayed after step 2000; repeat views included",
                rows=COUNT,by_jitter=mode)


def fit(arm,root,pixels,targets,jitter,val_set,device,identity):
    torch.manual_seed(original.SEED)
    model = original.Encoder(arm[:-2]).to(device,memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(),lr=original.LR,weight_decay=original.WD)
    root.mkdir()
    query_ids,val_values,val_idx,val_targets = val_set
    history = []
    names = ("total",*original.LOSS_WEIGHTS)
    accum = torch.zeros(len(names)+1,device=device)
    begun = time.monotonic()
    for start in range(0,COUNT,original.BATCH):
        step = start//original.BATCH+1
        model.train()
        optimizer.zero_grad(set_to_none=True)
        x,data = train_batch(pixels,targets,start,device)
        loss,parts = original.losses(model(x),data)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(),original.CLIP,error_if_nonfinite=True)
        optimizer.step()
        accum += torch.stack([loss.detach(),*(parts[key].detach() for key in names[1:]),grad.detach()])
        if step % original.VALIDATE_EVERY == 0:
            pred,metrics,val_loss = original.validation(model,val_values,val_targets,val_idx,device)
            means = (accum/original.VALIDATE_EVERY).tolist()
            history.append(dict(step=step, **{f"train_{k}":v for k,v in zip(names,means[:-1],strict=True)},
                                gradient_l2_preclip=means[-1],**metrics,
                                **{f"val_{k}":v for k,v in val_loss.items()}))
            accum.zero_()
            report(root/"progress.json",history[-1])
            print(arm,step,metrics,flush=True)
    elapsed = time.monotonic()-begun
    with (root/"training_curves.csv").open("x",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    with (root/"predictions.csv").open("x",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(original.PREDICTION_FIELDS)
        for index,row in zip(val_idx.tolist(),pred.tolist(),strict=True):
            writer.writerow([query_ids[index],int(row[0]),*row[1:6],"" if np.isnan(row[6]) else row[6]])
    checkpoint = root/"step_2000.pt"
    state = {name:value.detach().cpu() for name,value in model.state_dict().items()}
    temporary = checkpoint.with_suffix(".tmp")
    torch.save({"state_dict":state,"identity":identity,"updates":step},temporary)
    temporary.replace(checkpoint)
    started = time.monotonic()
    replay = train_replay(model,pixels,targets,jitter,device)
    replay["elapsed_sec"] = time.monotonic()-started
    report(root/"train_side.json",replay)
    summary = dict(identity=identity,updates=step,training_seconds=elapsed,final=history[-1],
                   parameters=sum(p.numel() for p in model.parameters()),macs_per_query=model.macs(),
                   checkpoint_sha256=original.sha(checkpoint),
                   predictions_sha256=original.sha(root/"predictions.csv"),
                   training_curves_sha256=original.sha(root/"training_curves.csv"),
                   train_side_sha256=original.sha(root/"train_side.json"))
    report(root/"manifest.json",summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--val-queries",type=Path,required=True)
    p.add_argument("--val-pixels",type=Path,required=True)
    p.add_argument("--val-manifest",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--device",default="cpu")
    p.add_argument("--threads",type=int,default=4)
    args = p.parse_args()
    if args.threads < 1:
        p.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device = torch.device(args.device)
    data_manifest = args.data/"data_manifest.json"
    materialized = json.loads(data_manifest.read_bytes())
    parent = json.loads(args.val_manifest.read_bytes())
    val_queries_sha = original.sha(args.val_queries)
    val_pixels_sha = original.sha(args.val_pixels)
    if (val_queries_sha != parent["queries_sha256"] or val_pixels_sha != parent["pixels_sha256"]
            or val_queries_sha != materialized["validation_files"]["queries.csv"]["sha256"]
            or val_pixels_sha != materialized["validation_files"]["pixels.npz"]["sha256"]):
        raise ValueError("Validation queries and pixels must match both frozen data receipts")
    if (materialized.get("schema") != "v8_stage0_5a_frozen_exposure_v1"
            or materialized["updates"] != original.STEPS
            or materialized["batch_size"] != original.BATCH
            or materialized["exposure_rows"] != COUNT):
        raise ValueError("Diverse exposure manifest does not match the Stage 0.5a contract")
    with args.val_queries.open(newline="") as stream:
        val_families = {row["video_family"] for row in csv.DictReader(stream) if row["split"]=="val"}
    queries,_,val,val_targets = original.load_queries(args.val_queries)
    val_arrays = original.load_pixels(args.val_pixels,len(queries))
    exposure_path = args.data/"exposures.csv"
    exposure_sha = original.sha(exposure_path)
    if exposure_sha != materialized["files"]["exposures.csv"]["sha256"]:
        raise ValueError("Exposure CSV hash differs from the frozen data receipt")
    targets,jitter,families = load_exposures(exposure_path,val_families)
    if not set(families) <= set(materialized["train_families"]) or val_families != set(materialized["validation_families"]):
        raise ValueError("Exposure or validation families differ from the materialized split")
    args.output.mkdir(parents=True,exist_ok=False)
    result = {}
    for arm in (ARMS if args.arm is None else (args.arm,)):
        density = int(arm[1:4])
        name = f"x{density}.npy"
        path = args.data/name
        data_sha = original.sha(path)
        if data_sha != materialized["files"][name]["sha256"]:
            raise ValueError(f"Input SHA differs for {name}")
        pixels = np.load(path,mmap_mode="r",allow_pickle=False)
        if pixels.shape != (COUNT,density,6) or pixels.dtype != np.float32:
            raise ValueError(f"Unexpected exposure array shape for {name}")
        identity = dict(arm=arm,original_train_sha256=original.sha(Path(original.__file__)),
                        train_diverse_sha256=original.sha(Path(__file__)),data_manifest_sha256=original.sha(data_manifest),
                        exposures_sha256=exposure_sha, ordered_exposure_index_range=[0,COUNT-1],
                        pixels_sha256=data_sha,validation_queries_sha256=val_queries_sha,
                        validation_pixels_sha256=val_pixels_sha,parent_train_manifest_sha256=original.sha(args.val_manifest),
                        seed=original.SEED,batch_size=original.BATCH,optimizer="AdamW",lr=original.LR,
                        weight_decay=original.WD,gradient_clip_norm=original.CLIP,loss_weights=original.LOSS_WEIGHTS,
                        amp=False,data_order="CSV update/slot order, pre-generated augmentation only",
                        device=str(device),torch=torch.__version__,threads=args.threads)
        result[arm] = fit(arm,args.output/arm,pixels,targets,jitter,
                          (queries,val_arrays[density],val,val_targets),device,identity)
    report(args.output/"manifest.json",dict(stage="Stage 0.5a",exposures=COUNT,train_families=families,arms=result))


if __name__=="__main__":
    main()
