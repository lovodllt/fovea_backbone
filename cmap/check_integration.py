"""Run a complete paired CMAP forward, detection loss, and backward on real images."""

import argparse
import hashlib
import json
from pathlib import Path
import resource

import torch

from .static_data import StaticData, make_static_batch
from .static_detector import StaticDetector


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def state_sha(state):
    digest=hashlib.sha256()
    for name,value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def gradient_stats(model):
    groups = {}
    for name, parameter in model.named_parameters():
        names = name.split(".")
        key = f"S{4*2**int(names[1])}.{names[2]}" if names[0]=="layers" else names[0]
        group = groups.setdefault(key,dict(parameters=0,no_gradient=0,l2_squared=0.))
        group["parameters"]+=parameter.numel()
        if parameter.grad is None:
            group["no_gradient"]+=parameter.numel()
        else:
            gradient=parameter.grad.detach().float()
            if not gradient.isfinite().all():
                raise ValueError(f"Nonfinite real gradient for {name}")
            group["l2_squared"]+=float(gradient.square().sum())
    for group in groups.values():
        group["gradient_l2"]=group.pop("l2_squared")**.5
    return groups


def run(args):
    torch.set_num_threads(args.threads)
    model_config = json.loads(args.model.read_bytes())
    recipe = json.loads(args.training.read_bytes())
    torch.manual_seed(recipe["seed"])
    device=torch.device(args.device)
    train=StaticData(args.data,"train")
    if len(train)!=recipe["train_images"] or len(StaticData(args.data,"dev"))!=recipe["development_images"]:
        raise ValueError("Dataset sizes differ from the locked training recipe")
    batch=[train[i] for i in (0,1)]
    images,rects,targets,geometry=make_static_batch(batch,tuple(recipe["geometry"]["visible_hw"]),device,
                                                   epoch=1,augment=True,seed=recipe["seed"])
    images=images.contiguous(memory_format=torch.channels_last)
    model=StaticDetector(model_config).to(device,memory_format=torch.channels_last)
    initial={key:value.cpu().detach().clone() for key,value in model.state_dict().items()}
    arm_records={}
    for arm,use_mass in recipe["arms"].items():
        model.load_state_dict(initial,strict=True)
        if state_sha(model.state_dict())!=state_sha(initial):
            raise ValueError("Arm initialization hashes differ")
        model.zero_grad(set_to_none=True)
        model.train()
        with torch.autocast(device.type,dtype=torch.bfloat16):
            raw,centers=model(images,rects,use_mass=use_mass,supervision=True)
        loss,record=model.head.loss_batch(raw,targets,rects,centers)
        if not loss.isfinite() or any(r["represented_targets"]!=r["targets"] or r["supervised_background"]<=0 for r in record):
            raise ValueError("Nonfinite loss or unrepresented legal target/background")
        loss.backward()
        groups=gradient_stats(model)
        for name in ("center_head","retention_head","message","update"):
            if sum(g["gradient_l2"] for key,g in groups.items() if key.endswith("."+name))<=0:
                raise ValueError(f"The full detection loss is disconnected from {name}")
        with torch.no_grad():
            predictions=model.head.predict(raw,geometry)
        for item,geom in zip(predictions,geometry,strict=True):
            boxes=item["boxes"]
            height,width=geom.original_hw
            if (len(boxes)>500 or not boxes.isfinite().all() or (boxes<0).any()
                    or (boxes>boxes.new_tensor([width,height,width,height])).any()
                    or ((item["labels"]<1)|(item["labels"]>10)).any()):
                raise ValueError("The common readout returned an invalid native-frame prediction")
        arm_records[arm]=dict(finite_full_image_forward_backward=True,loss=float(loss.detach()),targets=record,
            gradients=groups,valid_native_prediction_counts=[len(item["boxes"]) for item in predictions],
            pyramid_shapes=[list(level["cls"].shape) for level in raw],
            center_trace_dtype=[str(value.dtype) for value in centers])
        print(arm,arm_records[arm]["loss"],[(r["targets"],r["represented_targets"]) for r in record],flush=True)
        del raw,centers,loss,predictions
    parameters=sum(p.numel() for p in model.parameters())
    value=dict(passed=True,device=str(device),torch=str(torch.__version__),feature_precision="BF16 autocast",
        visible_hw=recipe["geometry"]["visible_hw"],batch_shape=list(images.shape),image_ids=[target["id"] for target in targets],
        geometry=[dict(original_hw=g.original_hw,padded_hw=g.padded_hw,valid_rect=g.valid_rect,flip=g.flip) for g in geometry],
        parameters=parameters,initial_state_sha256=state_sha(initial),optimizer_updates=0,
        train_manifest_sha256=sha(args.data),model_config_sha256=sha(args.model),training_config_sha256=sha(args.training),
        peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,arms=arm_records)
    args.output.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","model","training","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--threads",type=int,default=6)
    args=p.parse_args()
    run(args)


if __name__=="__main__":
    main()
