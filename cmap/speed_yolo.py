"""One same-runtime randomly initialized YOLO-s reference for CMAP speed V1."""
from dataclasses import dataclass
import importlib
import inspect
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from stage1b.data import file_sha256
from v3.data import MEAN, STD
from .probe_joint import model_hash


REFERENCE="YOLO26s"
MODELS=(("YOLO26s","26/yolo26.yaml"),("YOLO11s","11/yolo11.yaml"),("YOLOv8s","v8/yolov8.yaml"))
EFFECTIVE_BATCH=16
MICROBATCH=4


@dataclass
class Reference:
    model: torch.nn.Module
    metadata: dict
    config_root: TemporaryDirectory | None = None


def package(site_packages):
    active_torch=(torch.__version__,str(Path(torch.__file__).resolve()),torch.version.cuda)
    if site_packages is not None:
        extra=Path(site_packages)
        if not (extra/"ultralytics"/"__init__.py").is_file():
            raise ValueError("The explicit existing Ultralytics site-packages does not contain Ultralytics")
        if str(extra) not in sys.path:
            # Add only below the already selected torch/vision runtime.
            sys.path.append(str(extra))
        importlib.invalidate_caches()
    ultra=importlib.import_module("ultralytics")
    if getattr(ultra,"__file__",None) is None:
        raise RuntimeError("No real Ultralytics module was imported (namespace shadowing)")
    if site_packages is not None and not Path(ultra.__file__).resolve().is_relative_to(Path(site_packages).resolve()):
        raise RuntimeError(f"Ultralytics came from unexpected source {ultra.__file__}")
    if active_torch!=(torch.__version__,str(Path(torch.__file__).resolve()),torch.version.cuda):
        raise RuntimeError("The active Torch changed while importing YOLO")
    return ultra


def build_reference(device, seed, *, site_packages=None, config_dir=None):
    """Random YAML initialization. Only a missing YAML permits model selection fallback."""
    scratch=TemporaryDirectory(prefix="cmap-yolo-") if config_dir is None else None
    requested=Path(scratch.name if scratch is not None else config_dir)
    requested.mkdir(parents=True,exist_ok=True)
    # Isolate settings, network discovery, and optional integration metadata.
    os.environ.setdefault("YOLO_CONFIG_DIR",str(requested))
    os.environ.setdefault("YOLO_OFFLINE","true")
    ultra=package(site_packages)
    from ultralytics.cfg import DEFAULT_CFG_DICT
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils import YAML

    model_dir=Path(ultra.__file__).resolve().parent/"cfg"/"models"
    options=[(name,model_dir/relative) for name,relative in MODELS if (model_dir/relative).is_file()]
    if not options:
        raise RuntimeError("Existing Ultralytics has no supported YOLO-s YAML")
    name,path=options[0]
    cfg=YAML.load(path)
    if not isinstance(cfg.get("scales"),dict) or "s" not in cfg["scales"]:
        raise ValueError(f"Frozen YAML has no explicit s scale: {path}")
    cfg["scale"]="s"
    cfg["yaml_file"]=str(path)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model=DetectionModel(cfg=cfg,ch=3,nc=80,verbose=False)
    model.args=SimpleNamespace(**DEFAULT_CFG_DICT)
    if getattr(model.model[-1],"nc",None)!=80:
        raise ValueError("The native YOLO detection head must have 80 classes")
    state=model_hash(model)
    model=model.to(device).train()
    criterion=model.init_criterion()
    model.criterion=criterion
    metadata=dict(name=name,preferred_name=REFERENCE,
        fallback_reason=None if name==REFERENCE else "Preferred YAML absent in the existing Ultralytics",
        ultralytics_version=ultra.__version__,ultralytics_file=str(Path(ultra.__file__).resolve()),
        torch_version=torch.__version__,torch_file=str(Path(torch.__file__).resolve()),cuda=torch.version.cuda,
        yaml_path=str(path),yaml_sha256=file_sha256(path),model_source_sha256=file_sha256(
            Path(inspect.getfile(DetectionModel))),criterion_source_sha256=file_sha256(Path(inspect.getfile(type(criterion)))),
        training_graph_parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        train_source="Random CPU initialization from explicit s scale YAML; no pretrained checkpoint",
        initialization_sha256=state,seed=seed,native_criterion=type(criterion).__name__,
        end2end=bool(model.end2end),box=float(model.args.box),cls=float(model.args.cls),dfl=float(model.args.dfl),
        input_geometry="Identical frozen 640 canvas and canvas labels; undo the CMAP ImageNet mean/std before timing. "
                       "Padding remains the same source-equivalent RGB, not a second resize or crop.",
        crowd_contract="No crowd box becomes a positive. Native YOLO criterion does not consume the extra "
                       "CMAP training ignore mask; its data and loss paths are not asserted mathematically equivalent.",
        native_loss_scale="Ultralytics returns its loss vector multiplied by the microbatch size. Sum components "
                          "and normalize once by effective batch16 across the four microbatches.",
        checkpoint=False,torch_precision="BF16 CUDA autocast, existing runtime flags unmodified")
    return Reference(model,metadata,scratch)


@torch.no_grad()
def prepare_batches(resident):
    """Convert the shared (images, rect, targets [, geoms]) microbatches outside timing."""
    batches=[]
    for item in resident:
        images,rect,targets=item[:3]
        if images.shape!=(MICROBATCH,3,640,640) or len(targets)!=MICROBATCH or rect.shape!=(MICROBATCH,4):
            raise ValueError("Y must use the same frozen B4×640 resident geometry")
        mean=images.new_tensor(MEAN).view(1,3,1,1)
        std=images.new_tensor(STD).view(1,3,1,1)
        # Only remove harmless normalization roundoff, without changing geometry.
        pixels=(images*std+mean).clamp_(0,1).contiguous()
        boxes,index,classes=[],[],[]
        for row,target in enumerate(targets):
            xyxy=target["boxes"].float()
            cls=target["labels"].long()
            if (xyxy.shape!=(len(cls),4) or ((cls<0)|(cls>=80)).any()
                    or not xyxy.isfinite().all() or not (xyxy[:,2:]>xyxy[:,:2]).all()
                    or (xyxy<0).any() or (xyxy>640).any()):
                raise ValueError("Invalid frozen COCO label or native YOLO canvas coordinates")
            boxes.append(torch.cat(((xyxy[:,:2]+xyxy[:,2:])*.5,xyxy[:,2:]-xyxy[:,:2]),dim=1)/640.)
            classes.append(cls[:,None].float())
            index.append(torch.full((len(cls),),row,dtype=torch.long,device=images.device))
        batches.append(dict(img=pixels,cls=torch.cat(classes),bboxes=torch.cat(boxes),batch_idx=torch.cat(index)))
    if len(batches)!=4:
        raise ValueError("Reference Y expects exactly four B4 microbatches")
    return batches


def optimizer_ema(reference):
    model=reference.model
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,betas=(.9,.999),eps=1e-8,weight_decay=.05)
    ema=[p.detach().clone() for p in model.parameters()]
    return optimizer,ema


def update(reference,batches,optimizer,ema):
    """Exactly one B4×4 update. CUDA timing/synchronization is owned by the runner."""
    if len(batches)!=4:
        raise ValueError("Reference Y must keep B4×4")
    model=reference.model
    device=next(model.parameters()).device
    if device.type!="cuda" or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Reference Y is incomparable without the target native BF16 CUDA path")
    if not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("Reference Y must share the deterministic single-device runtime")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_stats=[]
    for batch in batches:
        if batch["img"].shape!=(MICROBATCH,3,640,640):
            raise ValueError("Reference Y resident batch changed")
        with torch.autocast("cuda",dtype=torch.bfloat16):
            losses,_=model.loss(batch)
            objective=losses.sum()/EFFECTIVE_BATCH
        objective.backward()
        loss_stats.append(objective.detach())
    gradnorm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    with torch.no_grad():
        torch._foreach_lerp_(ema,list(model.parameters()),.001)
    return dict(loss=torch.stack(loss_stats).sum(),grad_preclip=gradnorm)


@torch.no_grad()
def validate_update(reference,stats):
    """Outside the throughput window, reject unsupported/nonfinite Y rather than fallback."""
    if not all(bool(value.isfinite().all()) for value in stats.values()):
        raise FloatingPointError("Nonfinite native YOLO loss or gradient")
    if not bool(torch.stack([p.isfinite().all() for p in reference.model.parameters()]).all()):
        raise FloatingPointError("Nonfinite native YOLO parameters")
    return {name:float(value) for name,value in stats.items()}
