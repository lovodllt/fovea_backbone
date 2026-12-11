"""Observe dtype boundaries and saved tensor storage outside steady resource timing."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from .joint_model import JointModel
from .probe_joint import DET_ROOT, SEED, deterministic_ieee, load_rows, model_hash
from .static_data import make_static_batch


def info(tensor):
    return dict(dtype=str(tensor.dtype),shape=list(tensor.shape),logical_bytes=tensor.numel()*tensor.element_size())


def dtype_audit(model, row, device):
    measured, norms = {}, {}

    def record(level, **tensors):
        measured.setdefault(str(level),[]).append({name:info(value) for name,value in tensors.items()})

    def scope(name):
        def hook(module, args, result):
            norms.setdefault(name,info(result))
        return hook

    selected = ("stem.0.1","phase_project.1","down.4.0.update.0.1","up.4.update.0.1",
                "down.8.0.update.0.1","down.16.0.update.0.1","down.32.0.update.0.1")
    modules = dict(model.named_modules())
    hooks = [modules[name].register_forward_hook(scope(name)) for name in selected]
    images,rects,_,_=make_static_batch([row],(1088,1920),device)
    model.dtype_audit=record
    model.eval()
    try:
        with torch.inference_mode(),torch.autocast(device.type,dtype=torch.bfloat16):
            model(images,rects,use_mass=True)
        torch.cuda.synchronize(device)
    finally:
        for hook in hooks:
            hook.remove()
        model.dtype_audit=None
    for stride,n in ((4,6),(8,6),(16,6),(32,4)):
        records=measured[str(stride)]
        if len(records)!=n:
            raise ValueError(f"Wrong number of dtype observation calls on S{stride}")
        for item in records:
            assert all(item[key]["dtype"]=="torch.bfloat16" for key in ("evidence","h","semantic","combined","next_h"))
            assert all(item[key]["dtype"]=="torch.float32" for key in ("aggregate","boundary","G","log1p_mass","p","resolved","kappa"))
    return dict(canvas=[1088,1920],image_id=row[1]["id"],use_mass=True,rows=measured,
                observed_groupnorm_outputs=norms,passed=True)


def saved_tensors(model, row, device, checkpointed):
    images,rects,targets,_=make_static_batch([row],(96,128),device)
    parameters={value.untyped_storage().data_ptr() for value in model.parameters()}
    logical,by_dtype,storage=0,defaultdict(int),{}
    model.train()
    model.checkpoint_blocks=checkpointed

    def pack(x):
        nonlocal logical
        pointer=x.untyped_storage().data_ptr()
        if pointer not in parameters:
            size=x.element_size()*x.numel()
            logical+=size
            by_dtype[str(x.dtype)]+=size
            if size:
                storage[pointer]=max(storage.get(pointer,0),x.untyped_storage().nbytes())
        return x

    with torch.autograd.graph.saved_tensors_hooks(pack,lambda x:x):
        with torch.autocast(device.type,dtype=torch.bfloat16):
            raw,details=model(images,rects,use_mass=True,return_details="loss")
            loss,_=model.loss(raw,targets,rects,details,auxiliary=True)
    if not loss.isfinite().item():
        raise ValueError("Nonfinite loss in saved-tensor fixture")
    return dict(checkpoint_blocks=checkpointed,canvas=[96,128],image_id=row[1]["id"],
                saved_logical_bytes=logical,saved_logical_bytes_by_dtype=dict(by_dtype),
                distinct_saved_storage_bytes=sum(storage.values()),distinct_storages=len(storage),
                scope="Forward plus loss saved tensors, exempting FP32 parameter storage. Aliases are deduplicated by storage. Neither figure is peak allocated.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--image-manifest",type=Path,required=True)
    parser.add_argument("--asset-zip",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--deterministic-ieee",action="store_true")
    args=parser.parse_args()
    if args.deterministic_ieee:
        deterministic_ieee()
    device=torch.device("cuda:0")
    if "5090" not in torch.cuda.get_device_name(device):
        raise ValueError("Target-device audit requires RTX 5090")
    rows=load_rows(args.image_manifest,args.manifest,args.asset_zip,DET_ROOT)
    torch.manual_seed(SEED)
    model=JointModel().to(device)
    initial=model_hash(model)
    dtypes=dtype_audit(model,rows[0],device)
    saved=[saved_tensors(model,rows[0],device,value) for value in (False,True)]
    if model_hash(model)!=initial:
        raise ValueError("Dtype diagnostic changed the formal initialization")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(passed=True,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(device),
        deterministic_ieee=args.deterministic_ieee,
        initialization_sha256=initial,optimizer_steps=0,ema_updates=0,actual_dtypes=dtypes,saved_tensors=saved),indent=2)+"\n")


if __name__=="__main__":
    main()
