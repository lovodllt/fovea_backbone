"""Locked four-arm Stage 0 conditional localization experiment."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("M320", "M640", "C320", "C640")
SEED = 215
BATCH = 64
STEPS = 2000
VALIDATE_EVERY = 250
LR, WD, CLIP = 3e-4, 1e-4, 1.0
PRESENCE_THRESHOLD = .5
BOX_FIELDS = ("x1", "y1", "x2", "y2")
PREDICTION_FIELDS = ("query_id", "pred_class", "presence", "px1", "py1", "px2", "py2", "IoU")
LOSS_WEIGHTS = {"presence": 1., "class": 1., "box": 1., "iou": 1.}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024),b""):
            digest.update(block)
    return digest.hexdigest()


def load_queries(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({row["query_id"] for row in rows}) != len(rows):
        raise ValueError("Query IDs must be present and unique")
    if any(row["split"] not in ("train", "val") or row["presence"] not in ("0", "1") for row in rows):
        raise ValueError("Expected train/val split and 0/1 presence")
    query_ids = [row["query_id"] for row in rows]
    train = torch.tensor([i for i,row in enumerate(rows) if row["split"] == "train"], dtype=torch.long)
    val = torch.tensor([i for i,row in enumerate(rows) if row["split"] == "val"], dtype=torch.long)
    if len(train) != 4096 or len(val) != 2048:
        raise ValueError("Training and validation need the locked 4,096 and 2,048 queries")
    base = torch.tensor([[float(row[f"b{key}"]) for key in BOX_FIELDS] for row in rows],dtype=torch.float32)
    positive = torch.tensor([row["presence"] == "1" for row in rows])
    labels = torch.tensor([int(row["class_id"]) - 1 if present else -1
                           for row,present in zip(rows,positive.tolist(),strict=True)])
    gt = torch.full_like(base,float("nan"))
    gt[positive] = torch.tensor([[float(row[f"g{key}"]) for key in BOX_FIELDS]
                                 for row,present in zip(rows,positive.tolist(),strict=True) if present])
    for boxes in (base, gt[positive]):
        if not boxes.isfinite().all() or not (boxes[:,2:] > boxes[:,:2]).all():
            raise ValueError("Boxes require finite original-pixel xyxy coordinates and positive size")
    if not ((labels[positive]>=0)&(labels[positive]<10)).all():
        raise ValueError("Positive class IDs must be 1 to 10")
    for split in (train,val):
        if not positive[split].any() or positive[split].all():
            raise ValueError("Each split needs positive and background queries")
    return query_ids, train, val, (base,positive,labels,gt)


def load_pixels(path, n):
    with np.load(path, allow_pickle=False) as archive:
        fields = {count:archive[f"x{count}"] for count in (320,640)}
    for count,values in fields.items():
        if (values.shape != (n,count,6) or values.dtype != np.float32
                or not np.isfinite(values).all() or not np.isin(values[...,5],(0,1)).all()):
            raise ValueError(f"x{count} must contain finite FP32 RGB/xy/binary-mask rows")
    if not np.array_equal(fields[320][:,-64:], fields[640][:,-64:]):
        raise ValueError("The two densities must share exactly the same context branch")
    return {count:torch.from_numpy(values) for count,values in fields.items()}


def pool_bins(features, valid, bins):
    """Binned channel statistics. Empty bins give exactly zero."""
    b, side, _, c = features.shape
    factor = side // bins
    if factor * bins != side:
        raise ValueError("Grid dimensions must divide evenly across spatial bins")
    values = features.reshape(b,bins,factor,bins,factor,c).permute(0,1,3,2,4,5)
    mask = valid.reshape(b,bins,factor,bins,factor,1).permute(0,1,3,2,4,5)
    count = mask.sum(dim=(3,4))
    mean = values.masked_fill(~mask,0).sum(dim=(3,4)) / count.clamp_min(1)
    peak = values.masked_fill(~mask,-torch.inf).amax(dim=(3,4))
    peak = torch.where(count>0,peak,0.)
    return torch.cat((mean,peak),dim=-1).flatten(1)


class Encoder(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown Stage 0 arm")
        self.count = int(arm[1:])
        self.fine = 16 if self.count == 320 else 24
        self.cnn = arm[0] == "C"
        self.local = (nn.ModuleList(nn.Conv2d(a,b,3,padding=1)
                                    for a,b in zip((6,24,32),(24,32,32)))
                      if self.cnn else nn.ModuleList((nn.Linear(6,32),nn.Linear(32,32))))
        # Match the shared projection and heads across independent arms.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(SEED)
            self.projection = nn.Sequential(nn.Linear(1280,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU())
            self.presence = nn.Linear(64,1)
            self.classes = nn.Linear(64,10)
            self.box = nn.Linear(64,4)

    def branch(self, values, side, bins):
        grid = values.reshape(len(values),side,side,6)
        mask = grid[...,-1:].bool()
        x = grid.masked_fill(~mask,0)
        if self.cnn:
            x = x.permute(0,3,1,2).contiguous(memory_format=torch.channels_last)
            cnn_mask = mask.permute(0,3,1,2)
            for layer in self.local:
                x = layer(x).relu().masked_fill(~cnn_mask,0)
            x = x.permute(0,2,3,1)
        else:
            for layer in self.local:
                x = layer(x).relu()
        return pool_bins(x,mask,bins)

    def forward(self, samples):
        fine = self.branch(samples[:,:-64],self.fine,4)
        context = self.branch(samples[:,-64:],8,2)
        x = self.projection(torch.cat((fine,context),dim=1))
        return self.presence(x).squeeze(-1),self.classes(x),self.box(x)

    def macs(self):
        per_point = 9*(6*24+24*32+32*32) if self.cnn else 6*32+32*32
        return dict(local_encoder=self.count*per_point, projection=1280*128+128*64,
                    heads=64*(1+10+4), total=self.count*per_point+1280*128+128*64+64*15)


def center_size(boxes):
    return (boxes[:,2:]+boxes[:,:2])*.5, boxes[:,2:]-boxes[:,:2]


def relative_box(base, boxes):
    center,size = center_size(base)
    target,t_size = center_size(boxes)
    return torch.cat(((target-center)/size, (t_size/size).log()),dim=1)


def decode_box(base, delta):
    center,size = center_size(base)
    center = center + delta[:,:2]*size
    half = .5*size*delta[:,2:].clamp(-5.,5.).exp()
    return torch.cat((center-half,center+half),dim=1)


def iou(box, target):
    area = lambda rect:(rect[:,2:]-rect[:,:2]).clamp_min(0).prod(1)
    extent = torch.minimum(box[:,2:],target[:,2:])-torch.maximum(box[:,:2],target[:,:2])
    intersection = extent.clamp_min(0).prod(1)
    return intersection / (area(box)+area(target)-intersection).clamp_min(1e-8)


def losses(output, data):
    present,classes,residual = output
    base,positive,labels,gt = data
    loss = {"presence":F.binary_cross_entropy_with_logits(present,positive.float())}
    if positive.any():
        estimate = residual[positive]
        offset = relative_box(base[positive],gt[positive])
        loss.update({"class":F.cross_entropy(classes[positive],labels[positive]),
                     "box":F.smooth_l1_loss(estimate,offset),
                     "iou":(1-iou(decode_box(base[positive],estimate),gt[positive])).mean()})
    else:
        loss.update({name:present.new_zeros(()) for name in ("class","box","iou")})
    return sum(loss[key]*LOSS_WEIGHTS[key] for key in LOSS_WEIGHTS),loss


def order(indices):
    if len(indices) % BATCH:
        raise ValueError("Train queries need complete 64-row batches")
    rng = torch.Generator().manual_seed(SEED)
    previous = 0
    while True:
        indices_epoch = indices[torch.randperm(len(indices),generator=rng)]
        for rows in indices_epoch.split(BATCH):
            yield rows
            previous += 1
            if previous == STEPS:
                return


def get_batch(values,targets,indices,device):
    return values[indices].to(device), tuple(value[indices].to(device) for value in targets)


@torch.no_grad()
def validation(model, values, targets, val, device):
    predictions = []
    total_loss = dict.fromkeys(LOSS_WEIGHTS,0.)
    positive_count = 0
    model.eval()
    for rows in val.split(BATCH):
        inputs,data = get_batch(values,targets,rows,device)
        out = model(inputs)
        _, parts = losses(out,data)
        n_positive = int(data[1].sum())
        positive_count += n_positive
        for name,value in parts.items():
            total_loss[name] += float(value) * (len(rows) if name=="presence" else n_positive)
        boxes = decode_box(data[0],out[2])
        overlaps = torch.full_like(out[0],float("nan"))
        overlaps[data[1]] = iou(boxes[data[1]],data[3][data[1]])
        predictions.append(torch.column_stack((out[1].argmax(1)+1,out[0].sigmoid(),boxes,overlaps)).cpu())
    pred = torch.cat(predictions)
    positive = targets[1][val]
    class_correct = pred[:,0].long() == targets[2][val]+1
    success = pred[:,6]>=.75
    fixed_false_positive = pred[~positive,1]>=PRESENCE_THRESHOLD
    metrics = dict(cIoU75=float(success[positive].float().mean()),
                   class_cIoU75=float((success & class_correct)[positive].float().mean()),
                   background_false_positive=float(fixed_false_positive.float().mean()),
                   positive_denominator=int(positive.sum()), background_denominator=int((~positive).sum()))
    means = {name:value / (len(val) if name=="presence" else max(1,positive_count))
             for name,value in total_loss.items()}
    return pred, metrics, {"total":sum(means[key]*LOSS_WEIGHTS[key] for key in LOSS_WEIGHTS), **means}


def train_arm(arm,path,query_ids,values,targets,train,val,device):
    torch.manual_seed(SEED)
    model = Encoder(arm).to(device,memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WD)
    path.mkdir()
    history, order_hash = [], hashlib.sha256()
    started = time.monotonic()
    sums = {key:0. for key in ("total",*LOSS_WEIGHTS)}
    norm_sum = 0.
    for step, rows in enumerate(order(train),1):
        order_hash.update(rows.numpy().astype("<i8",copy=False).tobytes())
        model.train()
        x,data = get_batch(values,targets,rows,device)
        optimizer.zero_grad(set_to_none=True)
        loss, parts = losses(model(x),data)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),CLIP,error_if_nonfinite=True)
        optimizer.step()
        for k,v in ({"total":loss}|parts).items():
            sums[k] += float(v.detach())
        norm_sum += float(norm)
        if step % VALIDATE_EVERY == 0:
            pred,metrics,val_loss = validation(model,values,targets,val,device)
            history.append(dict(step=step, **{f"train_{k}":v/VALIDATE_EVERY for k,v in sums.items()},
                                gradient_l2_preclip=norm_sum/VALIDATE_EVERY, **metrics,
                                **{f"val_{k}":v for k,v in val_loss.items()}))
            sums = dict.fromkeys(sums,0.)
            norm_sum = 0.
            print(arm,step,metrics,flush=True)
    with (path/"training_curves.csv").open("x",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    with (path/"predictions.csv").open("x",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(PREDICTION_FIELDS)
        for index,row in zip(val.tolist(),pred.tolist(),strict=True):
            writer.writerow([query_ids[index],int(row[0]),*row[1:6],"" if np.isnan(row[6]) else row[6]])
    report = dict(arm=arm, seed=SEED, updates=step, batch_size=BATCH,
                  training_queries=len(train), validation_queries=len(val), elapsed_sec=time.monotonic()-started,
                  train_order_sha256=order_hash.hexdigest(), parameters=sum(p.numel() for p in model.parameters()),
                  macs_per_query=model.macs(), mac_scope="Linear and dense same-padded Conv only; pooling, mask, activation excluded",
                  losses=dict(weights=LOSS_WEIGHTS,box="SmoothL1 on center displacement divided by B0 size and log size ratios",
                              box_decode_log_size_clamp=[-5,5],iou="1 - aligned xyxy IoU"),
                  final=history[-1], predictions_sha256=sha(path/"predictions.csv"),
                  training_curves_sha256=sha(path/"training_curves.csv"))
    (path/"manifest.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--queries",type=Path,required=True)
    p.add_argument("--pixels",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--arm",choices=ARMS)
    args=p.parse_args()
    if args.threads < 1:
        p.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    device=torch.device(args.device)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    query_ids,train,val,targets=load_queries(args.queries)
    values=load_pixels(args.pixels,len(query_ids))
    args.output.mkdir(parents=True,exist_ok=False)
    arms={}
    for arm in (ARMS if args.arm is None else (args.arm,)):
        arms[arm]=train_arm(arm,args.output/arm,query_ids,values[int(arm[1:])],targets,train,val,device)
    if len({receipt["train_order_sha256"] for receipt in arms.values()}) != 1:
        raise RuntimeError("Arms did not see the same ordered queries")
    report = dict(stage="conditional localization; not AP", queries_sha256=sha(args.queries),
                  pixels_sha256=sha(args.pixels), device=str(device), precision="FP32",
                  torch=torch.__version__, threads=args.threads, seed=SEED, batch=BATCH, updates=STEPS,
                  optimizer="AdamW", lr=LR, weight_decay=WD, clip=CLIP, validate_every=VALIDATE_EVERY,
                  augmentation="none", presence_threshold=PRESENCE_THRESHOLD, arms=arms)
    (args.output/"manifest.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
