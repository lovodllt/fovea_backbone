"""COCO image-only cold-feature distillation; launch with torchrun.

Cosine reaches its floor at the configured final epoch. Reads local extracted data and weights.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms as T
from torchvision.models import convnext_tiny
from .modern_checkpoint import (
    architecture_args, backbone_keys, model_for_v61, v61_sources,
)
from stage1b.fast.runner import state_sha
from project_config import (
    COCO_TRAIN_IMAGES, COCO_VAL_IMAGES, DISTILL_LR, DISTILL_LR_FLOOR,
    DISTILL_MICROBATCH, DISTILL_SIZE, EMA_DECAY, EPOCHS, GPU_COUNT, GRAD_CLIP_NORM,
    PROBE_SECONDS, SEED, WEIGHT_DECAY,
)

EFFECTIVE_BATCH = GPU_COUNT * DISTILL_MICROBATCH

TEACHER_SHA = '983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d'
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for buf in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(buf)
    return h.hexdigest()


class Images(Dataset):
    def __init__(self, root, split, train, seed=SEED, size=DISTILL_SIZE):
        self.paths = sorted((Path(root) / (split + '2017')).glob('*.jpg'))
        expected = COCO_TRAIN_IMAGES if train else COCO_VAL_IMAGES
        if len(self.paths) != expected:
            raise ValueError(f'{split}: expected {expected} JPEGs, found {len(self.paths)}')
        self.train, self.seed, self.epoch = train, seed, 0
        self.transform = (T.Compose([T.RandomResizedCrop(size, scale=(.45, 1.), ratio=(.75, 1.3333)),
            T.RandomHorizontalFlip(), T.ColorJitter(.1, .1, .1, .03)]) if train else
            T.Compose([T.Resize(size), T.CenterCrop(size)]))
        self.identity = hashlib.sha256('\n'.join(p.name for p in self.paths).encode()).hexdigest()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        # Independent of worker scheduling and restart; no repeated padding samples.
        seed = self.seed + self.epoch * 1000003 + index
        random.seed(seed)
        torch.manual_seed(seed)
        with Image.open(self.paths[index]) as image:
            image = self.transform(image.convert('RGB'))
            return np.asarray(image, dtype=np.uint8).copy()


class NumpyBatch:
    def __init__(self, rows):
        self.array = np.stack(rows)
    def pin_memory(self):
        self.array = torch.from_numpy(self.array).pin_memory()
        return self
    def tensor(self):
        return self.array if isinstance(self.array, torch.Tensor) else torch.from_numpy(self.array)


def collate(rows):
    return NumpyBatch(rows)


class RankBatches(Sampler):
    def __init__(self, count, rank, epoch, train, seed, batch=DISTILL_MICROBATCH, world=GPU_COUNT):
        order = np.random.default_rng(seed + epoch).permutation(count) if train else np.arange(count)
        self.batches = []
        for start in range(0, count, batch * world):
            group = order[start:start + batch * world]
            # Balanced tail: 15 -> 4,4,4,3. No duplicated samples.
            parts = np.array_split(group, world) if len(group) < batch * world else [group[i*batch:(i+1)*batch] for i in range(world)]
            if any(len(p) == 0 for p in parts):
                raise ValueError('a distributed tail would leave a rank empty')
            self.batches.append([int(x) for x in parts[rank]])
    def __iter__(self):
        return iter(self.batches)
    def __len__(self):
        return len(self.batches)


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = model_for_v61()
        # Detection and pyramid are absent from this feature-only objective.
        for name in ('lateral3','lateral4','lateral5','smooth3','smooth4','smooth5','head'):
            if hasattr(self.backbone,name): getattr(self.backbone, name).requires_grad_(False)
        self.project = nn.ModuleList(nn.Conv2d(a, b, 1) for a, b in zip((192,256,384),(192,384,768)))
    def forward(self, x):
        features, _, _ = self.backbone.forward_features(x)
        return [proj(f) for proj, f in zip(self.project, features)]


class Teacher(nn.Module):
    def __init__(self, weights):
        super().__init__()
        if sha256(weights) != TEACHER_SHA:
            raise ValueError('official ConvNeXt-T checkpoint SHA256 mismatch')
        model = convnext_tiny(weights=None)
        model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
        self.features = model.features.requires_grad_(False).eval()
    def forward(self, x):
        y = x
        result = []
        for i, layer in enumerate(self.features):
            y = layer(y)
            if i in (3, 5, 7):
                result.append(y)
        return result


def per_image_loss(pred, target):
    losses = []
    for x, y in zip(pred, target):
        x, y = x.float(), y.float()
        x = (x - x.mean((-2,-1), keepdim=True)) / x.var((-2,-1), unbiased=False, keepdim=True).add(1e-6).sqrt()
        y = (y - y.mean((-2,-1), keepdim=True)) / y.var((-2,-1), unbiased=False, keepdim=True).add(1e-6).sqrt()
        mse = (x-y).square().mean((1,2,3))
        cosine = 1 - F.cosine_similarity(x, y, dim=1, eps=1e-6).mean((1,2))
        losses.append(torch.stack((mse, cosine), dim=1))
    return torch.stack(losses, dim=1)


def lr_at(step, per_epoch):
    if step < per_epoch:
        return DISTILL_LR * (step + 1) / per_epoch
    t = min(1., (step - per_epoch) / ((EPOCHS - 1) * per_epoch - 1))
    return DISTILL_LR_FLOOR + (DISTILL_LR - DISTILL_LR_FLOOR) * (1 + math.cos(math.pi*t)) / 2


def atomic_save(obj, path):
    tmp = str(path) + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json(path, obj):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def export_clean_backbone(out, winner, full_sha):
    path = out / 'best_backbone_ema.pt'
    full = torch.load(out / 'best_ema.pt', weights_only=True, map_location='cpu')
    identity = full['identity']
    prefixes = backbone_keys()
    state = {key.removeprefix('backbone.'): value for key, value in full['ema'].items()
             if key.startswith('backbone.') and key.removeprefix('backbone.').startswith(prefixes)}
    if not state or any(not any(key.startswith(prefix) for key in state) for prefix in prefixes):
        raise ValueError('Missing modern EMA backbone groups')
    if full['epoch'] != winner['epoch'] or full['score'] != winner['val_score']:
        raise ValueError('Full EMA and committed history disagree')
    metadata = {'format': 'v61_backbone_ema' if identity['architecture'] == 'v61' else 'v6_modern_backbone_ema', 'epoch': full['epoch'],
                'score': full['score'], 'identity': identity,
                'full_ema_sha256': full_sha, 'state_sha256': state_sha(state)}
    if path.exists():
        old = torch.load(path, weights_only=True, map_location='cpu')
        if ({key: value for key, value in old.items() if key != 'backbone'} == metadata
            and state_sha(old['backbone']) == metadata['state_sha256']):
            return path
    atomic_save({**metadata, 'backbone': state}, path)
    return path


def publish_checkpoint(out, history, best, stale):
    record = history[-1]
    epoch, step = record['epoch'], record['step']
    scored = [row for row in history if 'val_score' in row]
    if scored:
        winner = min(scored, key=lambda row: row['val_score'])
        frozen = out / f"best_candidate_e{winner['epoch']:03}.pt"
        dest = out / 'best_ema.pt'
        if not dest.exists() or not frozen.samefile(dest):
            tmp = out / 'best_ema.link.tmp'
            tmp.unlink(missing_ok=True)
            os.link(frozen, tmp)
            os.replace(tmp, dest)
    atomic_json(out / 'curves.json', history)
    atomic_json(out / 'progress.json', dict(epoch=epoch, step=step, best=best if scored else None,
                                           stale=stale, last=record))
    if epoch == EPOCHS:
        full_sha = sha256(out / 'best_ema.pt')
        done = dict(epoch=epoch, step=step, checkpoint_sha256=full_sha)
        clean = export_clean_backbone(out, winner, full_sha)
        done['backbone_checkpoint_sha256'] = sha256(clean)
        atomic_json(out / 'COMPLETE.json', done)



def image_batch(batch, device):
    x = batch.tensor().to(device, non_blocking=True).permute(0,3,1,2).float().div_(255)
    if not hasattr(image_batch, 'constants'):
        image_batch.constants = (torch.tensor(MEAN,device=device)[None,:,None,None], torch.tensor(STD,device=device)[None,:,None,None])
    mean,std = image_batch.constants
    return (x - mean) / std


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', required=True, choices=('preflight_probe','train'))
    architecture_args(p)
    p.add_argument('--data-root', required=True); p.add_argument('--weights', required=True); p.add_argument('--out', required=True)
    p.add_argument('--resume', action='store_true'); p.add_argument('--workers', type=int, default=4)
    p.add_argument('--probe-seconds', type=int, default=PROBE_SECONDS); p.add_argument('--memory-fraction', type=float, default=None)
    args = p.parse_args()
    rank = int(os.environ.get('RANK','0')); local = int(os.environ.get('LOCAL_RANK','0')); world = int(os.environ.get('WORLD_SIZE','1'))
    if world != GPU_COUNT or not torch.cuda.is_available():
        raise RuntimeError('production/probe requires torchrun with exactly four CUDA ranks')
    torch.cuda.set_device(local); device = torch.device('cuda',local)
    fractions = os.environ.get('PROD_MEMORY_FRACTIONS', os.environ.get('V5_MEMORY_FRACTIONS', ''))
    fraction = args.memory_fraction if args.memory_fraction is not None else (float(fractions.split(',')[local]) if fractions else 1.0)
    torch.cuda.set_per_process_memory_fraction(fraction, local)
    dist.init_process_group('nccl')
    torch.backends.cudnn.benchmark = True; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    train = Images(args.data_root,'train',True); val = Images(args.data_root,'val',False)
    teacher = Teacher(args.weights).to(device).eval(); model = Student().to(device)
    ddp = nn.parallel.DistributedDataParallel(model, device_ids=[local], find_unused_parameters=True)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=DISTILL_LR, weight_decay=WEIGHT_DECAY)
    out = Path(args.out); out.mkdir(parents=True,exist_ok=True)
    identity = {
        'architecture':'v61', 'v61_sources':v61_sources(), 'teacher_sha256':TEACHER_SHA,
        'train_names_sha256':train.identity, 'val_names_sha256':val.identity,
        'world_size':GPU_COUNT, 'physical_batch':DISTILL_MICROBATCH, 'size':DISTILL_SIZE, 'schedule_horizon':EPOCHS,
        'pretrain_sha256':sha256(__file__),
        'recipe': {'lr':DISTILL_LR, 'floor':DISTILL_LR_FLOOR, 'ema_decay':EMA_DECAY,
                   'weight_decay':WEIGHT_DECAY, 'grad_clip_norm':GRAD_CLIP_NORM, 'seed':SEED},
    }
    epoch0 = step = stale = 0; best = float('inf'); history = []
    if args.resume:
        ck = torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        if ck['identity'] != identity: raise ValueError('resume identity mismatch')
        model.load_state_dict(ck['model']); ema.load_state_dict(ck['ema']); opt.load_state_dict(ck['optimizer'])
        epoch0,step,stale,best,history = ck['epoch'],ck['step'],ck['stale'],ck['best'],ck['history']
        torch.set_rng_state(ck['rng'][rank]['torch']); torch.cuda.set_rng_state(ck['rng'][rank]['cuda'],local)
        random.setstate(ck['rng'][rank]['python']); np.random.set_state(ck['rng'][rank]['numpy'])
    per_epoch = math.ceil(len(train)/EFFECTIVE_BATCH); probe_start = None; probe_images = 0; probe_steps = 0
    if args.resume:
        if step != epoch0 * per_epoch or len(history) != epoch0 or history[-1]['epoch'] != epoch0:
            raise ValueError('resume epoch/update history mismatch')
        if rank == 0:
            publish_checkpoint(out, history, best, stale)
        dist.barrier()
        if epoch0 == EPOCHS:
            dist.destroy_process_group()
            return
    for epoch in range(epoch0,EPOCHS):
        train.epoch = epoch
        sampler = RankBatches(len(train),rank,epoch,True,SEED)
        loader = DataLoader(train,batch_sampler=sampler,num_workers=args.workers,pin_memory=True,collate_fn=collate,prefetch_factor=1 if args.workers else None)
        model.train(); sums = torch.zeros(3,2,device=device); seen = 0
        for i,batch in enumerate(loader):
            x=image_batch(batch,device); local_n=x.shape[0]; total_n=min(EFFECTIVE_BATCH,len(train)-i*EFFECTIVE_BATCH)
            for group in opt.param_groups: group['lr']=lr_at(step,per_epoch)
            opt.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16): targets=teacher(x)
            with torch.autocast('cuda',dtype=torch.bfloat16): pred=ddp(x); losses=per_image_loss(pred,targets)
            loss=losses.sum((1,2)).mean()/3 * (GPU_COUNT*local_n/total_n)
            loss.backward(); norm=torch.nn.utils.clip_grad_norm_(model.parameters(),GRAD_CLIP_NORM,error_if_nonfinite=False)
            torch._assert_async(torch.isfinite(norm), 'nonfinite gradient')
            opt.step()
            with torch.no_grad():
                for e,m in zip(ema.parameters(),model.parameters()): e.lerp_(m, 1 - EMA_DECAY)
                for e,m in zip(ema.buffers(),model.buffers()): e.copy_(m)
                sums += losses.detach().sum(0); seen += local_n
            step += 1
            if rank == 0 and args.mode == 'train' and i % 64 == 0:
                atomic_json(out/'progress.json', {'epoch':epoch+1,'batch':i+1,'batches':per_epoch,'step':step,'best':best if math.isfinite(best) else None,'stale':stale})
            if args.mode == 'preflight_probe':
                if i == 5 and probe_start is None: torch.cuda.synchronize(); probe_start=time.monotonic(); probe_images=probe_steps=0
                if probe_start is not None:
                    probe_images+=total_n; probe_steps+=1
                    if probe_steps % 16 == 0:
                        done=torch.tensor(int(rank == 0 and time.monotonic()-probe_start >= args.probe_seconds),device=device)
                        dist.broadcast(done,src=0)
                    else:
                        done=None
                    if done is not None and bool(done.item()):
                        torch.cuda.synchronize(); elapsed=time.monotonic()-probe_start
                        peaks=[None]*world
                        dist.all_gather_object(peaks,torch.cuda.max_memory_reserved())
                        if rank == 0:
                            (out/'probe.json').write_text(json.dumps({'status':'pass','seconds':elapsed,'images':probe_images,'steps':probe_steps,'images_per_second':probe_images/elapsed,'peak_reserved_bytes_by_rank':peaks,'identity':identity},indent=2))
                        dist.destroy_process_group(); return
        if args.mode == 'preflight_probe': continue
        record={'epoch':epoch+1,'step':step,'lr':opt.param_groups[0]['lr']}
        dist.all_reduce(sums); counts=torch.tensor(float(seen),device=device); dist.all_reduce(counts)
        record['train_layers']= (sums/counts).cpu().tolist()
        record['train_loss'] = sum(sum(row) for row in record['train_layers'])/3
        record['train_cosine_similarity_by_layer'] = [1-row[1] for row in record['train_layers']]
        record['train_cosine_similarity'] = sum(record['train_cosine_similarity_by_layer'])/3
        if (epoch+1)%2 == 0:
            ema.eval(); vsums=torch.zeros(3,2,device=device); vn=0
            vl=DataLoader(val,batch_sampler=RankBatches(len(val),rank,epoch,False,SEED),num_workers=args.workers,pin_memory=True,collate_fn=collate,prefetch_factor=1 if args.workers else None)
            with torch.no_grad():
                for batch in vl:
                    x=image_batch(batch,device)
                    with torch.autocast('cuda',dtype=torch.bfloat16): a=ema(x); b=teacher(x); l=per_image_loss(a,b)
                    vsums+=l.sum(0); vn+=x.shape[0]
            dist.all_reduce(vsums); count=torch.tensor(float(vn),device=device); dist.all_reduce(count)
            layers=(vsums/count).cpu().tolist(); score=float(sum(sum(z) for z in layers)/3)
            record.update(val_layers=layers,val_score=score,val_loss=score,val_count=int(count.item()),
                          val_cosine_similarity_by_layer=[1-row[1] for row in layers],
                          val_cosine_similarity=sum(1-row[1] for row in layers)/3)
            if score < best:
                best=score; stale=0
                if rank==0: atomic_save({'epoch':epoch+1,'score':score,'identity':identity,'ema':ema.state_dict()},out/f'best_candidate_e{epoch+1:03}.pt')
            else: stale+=1
        if epoch + 1 == EPOCHS:
            record['decision'] = f'stop_at_{EPOCHS}: fixed V6.1 budget'
        history.append(record)
        rng={'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state(local),'python':random.getstate(),'numpy':np.random.get_state()}
        all_rng=[None]*world; dist.all_gather_object(all_rng,rng)
        if rank==0:
            atomic_save({'epoch':epoch+1,'step':step,'identity':identity,'model':model.state_dict(),'ema':ema.state_dict(),'optimizer':opt.state_dict(),'rng':all_rng,'stale':stale,'best':best,'history':history},out/'last.pt')
            publish_checkpoint(out, history, best, stale)
        dist.barrier()
        if record.get('decision', '').startswith('stop'):
            break
    dist.destroy_process_group()


if __name__ == '__main__':
    try:
        main()
    except torch.cuda.OutOfMemoryError as exc:
        import sys
        print(f'CUDA OOM rank={os.environ.get("RANK","0")}: {exc}', file=sys.stderr, flush=True)
        raise
