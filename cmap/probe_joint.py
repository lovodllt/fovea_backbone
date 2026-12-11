"""Disposable RTX 5090 profiling for the frozen joint CMAP integration."""
import argparse
import gc
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import time
from unittest.mock import patch
from xml.etree import ElementTree
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from PIL import Image
import torch
from torch.profiler import ProfilerActivity, profile, record_function

from project_config import LOCAL_DATASETS, SEED
from stage1.data import parse_annotations
from stage1b.data import file_sha256, read_manifest
from v3.data import eval_geometry, prepare_rgb
from .static_data import make_static_batch


CONDITIONS = tuple((hw, mass) for hw in ((768,1344),(1088,1920)) for mass in (False,True))
WARMUP = 20
REPEATS = 200
CAPACITY = (1,2,4,8,16)
COMMON_BATCH = 16
BUDGET_UPDATES = 27792
PROTOCOL = "CMAP_joint_RTX5090_v2"
MIN_HEADROOM = .15
SCOPES = ("cmap.stem","cmap.scale_projection","cmap.S4.step","cmap.S8.step","cmap.S16.step",
          "cmap.S32.step","cmap.ownership","cmap.HG","cmap.head","cmap.decode_nms")
DET_ROOT = LOCAL_DATASETS/"visdrone_det2019"


def atomic_json(path, obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(path)


def freeze_paths(authority, data_root):
    inventory=json.loads(authority.read_bytes())
    approved=inventory["data"]["train"]
    source=read_manifest(data_root,"train")
    source_path=data_root/"train_manifest.json"
    if file_sha256(source_path)!=approved["manifest_sha256"]:
        raise ValueError("Official train source differs from the CMAP authority")
    keep=set(approved["proposed_train_ids"])
    eligible=[r for r in source["images"] if r["id"] in keep]
    if len(keep)!=6174 or len(eligible)!=6174:
        raise ValueError("Unexpected approved source set")
    eligible.sort(key=lambda r:(sum(r["objects_by_category"].values()),r["id"]))
    # Equal image count from each full population density quartile. Hash-ranking
    # ensures selection is independent of any detector prediction or measured cost.
    chosen=[]
    for i in range(4):
        block=eligible[i*len(eligible)//4:(i+1)*len(eligible)//4]
        block.sort(key=lambda r:hashlib.sha256(f"CMAP-joint-v1/32/{r['id']}".encode()).hexdigest())
        chosen.extend(dict(r,density_quartile=i+1,legal_boxes=sum(r["objects_by_category"].values())) for r in block[:8])
    return dict(schema="cmap_joint_probe_32_v1",authority_sha256=file_sha256(authority),
                source_train_manifest_sha256=file_sha256(source_path),
                source_train_zip_sha256=source["source_zip_sha256"],
                rule="8 SHA-ordered images in each legal-object-count training density quartile, sparse to dense",
                images=chosen)


def freeze(args):
    receipt=freeze_paths(args.manifest,args.det)
    if args.image_manifest.exists() or (args.asset_zip and args.asset_zip.exists()):
        raise FileExistsError("Choose fresh frozen manifest/transport paths")
    args.image_manifest.parent.mkdir(parents=True,exist_ok=True)
    if args.asset_zip:
        if file_sha256(args.det/"train.zip")!=receipt["source_train_zip_sha256"]:
            raise ValueError("Official train archive SHA differs")
        args.asset_zip.parent.mkdir(parents=True,exist_ok=True)
        with ZipFile(args.det/"train.zip") as source, ZipFile(args.asset_zip,"x",compression=ZIP_STORED) as out:
            for row in receipt["images"]:
                for key in ("image","annotation"):
                    member=row[key+"_member"]
                    payload=source.read(member)
                    if hashlib.sha256(payload).hexdigest()!=row[key+"_sha256"]:
                        raise ValueError(f"Source image/annotation changed: {member}")
                    out.writestr(member,payload)
        receipt["transport_sha256"]=file_sha256(args.asset_zip)
    atomic_json(args.image_manifest,receipt)


def load_rows(image_manifest, authority, asset_zip, det):
    plan=json.loads(image_manifest.read_bytes())
    source=json.loads(authority.read_bytes())["data"]["train"]
    approved=set(source["proposed_train_ids"])
    images=plan["images"]
    ids={r["id"] for r in images}
    if (plan["schema"]!="cmap_joint_probe_32_v1" or len(images)!=32 or len(ids)!=32 or not ids<=approved
            or file_sha256(authority)!=plan["authority_sha256"] or len(approved)!=6174
            or source["zip_sha256"]!=plan["source_train_zip_sha256"]):
        raise ValueError("Unexpected probe image manifest")
    path=asset_zip or det/"train.zip"
    wanted=plan["transport_sha256"] if asset_zip else plan["source_train_zip_sha256"]
    if file_sha256(path)!=wanted:
        raise ValueError("Probe RGB archive differs")
    rows=[]
    with ZipFile(path) as source_zip:
        for row in images:
            image=source_zip.read(row["image_member"])
            gt=source_zip.read(row["annotation_member"])
            if hashlib.sha256(image).hexdigest()!=row["image_sha256"] or hashlib.sha256(gt).hexdigest()!=row["annotation_sha256"]:
                raise ValueError(f"Probe member changed: {row['id']}")
            with Image.open(BytesIO(image)) as im:
                image=np.array(im.convert("RGB"),copy=True)
            h,w=image.shape[:2]
            if (h,w)!=(row["height"],row["width"]):
                raise ValueError("Probe image native size changed")
            objects=parse_annotations(gt,w,h)
            labels=[o.category_id for o in objects if not o.ignore]
            if len(labels)!=row["legal_boxes"]:
                raise ValueError("Probe annotation density changed")
            rows.append((image,dict(id=row["id"],original_hw=(h,w),
                boxes=torch.tensor([o.xyxy for o in objects if not o.ignore],dtype=torch.float32).reshape(-1,4),
                labels=torch.tensor(labels,dtype=torch.long),
                ignore_boxes=torch.tensor([o.xyxy for o in objects if o.ignore],dtype=torch.float32).reshape(-1,4))))
    return rows


def system_evidence():
    xml=subprocess.run(["nvidia-smi","-q","-x"],capture_output=True,text=True,check=False)
    if xml.returncode:
        return dict(error=xml.stderr)
    root=ElementTree.fromstring(xml.stdout)
    evidence=[]
    for gpu in root.findall("gpu"):
        evidence.append(dict(uuid=gpu.findtext("uuid"),name=gpu.findtext("product_name"),
            total=gpu.findtext("fb_memory_usage/total"),used=gpu.findtext("fb_memory_usage/used"),
            temperature=gpu.findtext("temperature/gpu_temp"),
            processes=[{p.tag:p.text for p in node} for node in gpu.findall("processes/process_info")]))
    return dict(driver=root.findtext("driver_version"),cuda_driver_support=root.findtext("cuda_version"),devices=evidence)


def model_hash(model):
    digest=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def cleanup(device):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)


def memory(device):
    free,total=torch.cuda.mem_get_info(device)
    return dict(allocated=torch.cuda.memory_allocated(device),reserved=torch.cuda.memory_reserved(device),
                peak_allocated=torch.cuda.max_memory_allocated(device),
                peak_reserved=torch.cuda.max_memory_reserved(device),device_free=int(free),device_total=int(total))


def percentiles(values):
    return {f"p{p}":float(np.percentile(values,p)) for p in (50,95,99)} if values else {}


def reducer(tensors):
    if torch.is_tensor(tensors):
        return [tensors] if tensors.is_floating_point() else []
    if isinstance(tensors,dict):
        return [value for row in tensors.values() for value in reducer(row)]
    if isinstance(tensors,(tuple,list)):
        return [value for row in tensors for value in reducer(row)]
    return []


def finite(raw):
    values=reducer(raw)
    return bool(torch.stack([x.isfinite().all() for x in values]).all()) if values else False


def cpu_image(row,hw):
    rgb,target=row
    return torch.from_numpy(rgb),eval_geometry(target["original_hw"],hw)


def input_cuda(source, geometry, device):
    image=prepare_rgb(source.to(device),geometry)
    rect=torch.tensor([geometry.valid_rect],dtype=torch.float32,device=device)
    return image,rect


def count_scores(raw, geometry, head):
    counts=[]
    for stride,level in zip(head.strides,raw,strict=True):
        score=(level["cls"][0].flatten(1).T.float().sigmoid()*
               level["centerness"][0].flatten().float().sigmoid()[:,None]).sqrt()
        points=head._points(level,stride)
        inside=head._inside(points,points.new_tensor(geometry.valid_rect))
        counts.append(dict(stride=int(stride),valid_points=int(inside.sum()),raw_point_classes=score.numel(),
                           above_threshold=int(((score>.01)&inside[:,None]).sum()),
                           topk_slots=min(1000,score.numel())))
    return counts


def run_inference(factory, rows, hw, mass, device, partial, record):
    model=factory().to(device).eval()
    primary=[]
    original=model.head.decode_candidates
    pre_nms=[]
    def bounded(raw,geometry):
        out=original(raw,geometry)
        pre_nms[:]=[len(r["scores"]) for r in out]
        return out
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16),patch.object(model.head,"decode_candidates",bounded):
        record.update(status="running",resident=memory(device),samples=primary)
        partial()
        for i in range(WARMUP+REPEATS):
            row=rows[i%len(rows)]
            cpu,geometry=cpu_image(row,hw)
            image,rect=input_cuda(cpu,geometry,device)
            torch.cuda.synchronize(device)
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            raw=model(image,rect,use_mass=mass)
            end.record()
            end.synchronize()
            model_ms=start.elapsed_time(end)
            if not finite(raw):
                raise FloatingPointError("Nonfinite GPU raw detections")
            del raw,image,rect
            started=time.perf_counter_ns()
            image,rect=input_cuda(cpu,geometry,device)
            raw=model(image,rect,use_mass=mass)
            output=model.head.predict(raw,[geometry])
            torch.cuda.synchronize(device)
            wall_ms=(time.perf_counter_ns()-started)/1e6
            if not finite(raw) or not finite(output):
                raise FloatingPointError("Nonfinite pipeline detections")
            if i==WARMUP-1:
                del raw,output,image,rect
                record["warm_resident"]=memory(device)
                torch.cuda.reset_peak_memory_stats(device)
                continue
            if i>=WARMUP:
                # The candidate audit is outside both timed intervals and after the
                # pipeline memory sample, so it cannot inflate either measurement.
                sample_memory=memory(device)
                counts=count_scores(raw,geometry,model.head)
                primary.append(dict(sample=i-WARMUP,image_id=row[1]["id"],model_gpu_ms=model_ms,
                    pipeline_wall_ms=wall_ms,levels=counts,before_nms=pre_nms[0],
                    after_nms_and_final_cap=len(output[0]["boxes"]),memory=sample_memory))
                partial()
            del raw,output,image,rect
            if i>=WARMUP:
                torch.cuda.reset_peak_memory_stats(device)
        fields=("model_gpu_ms","pipeline_wall_ms")
        record.update(status="complete",percentiles={k:percentiles([r[k] for r in primary]) for k in fields},
            forward_peak_bytes={key:max(s["memory"][key] for s in primary) for key in ("peak_allocated","peak_reserved")},
            device_free_min=min(s["memory"]["device_free"] for s in primary))
        partial()


def run_trace(factory, rows, device):
    model=factory().to(device).eval()
    model.profile_scopes=True
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        source,geometry=cpu_image(rows[-1],(1088,1920))
        image,rect=input_cuda(source,geometry,device)
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],
                     profile_memory=True,record_shapes=True) as trace:
            raw=model(image,rect,use_mass=True)
            with record_function("cmap.decode_nms"):
                model.head.predict(raw,[geometry])
            torch.cuda.synchronize(device)
    events=trace.key_averages()
    by_key={event.key:event for event in events}
    categories={}
    for name in SCOPES:
        event=by_key.get(name)
        categories[name]=None if event is None else dict(calls=event.count,
            cpu_total_ms=event.cpu_time_total/1000,device_total_ms=event.device_time_total/1000,
            inclusive_memory_delta_bytes=event.device_memory_usage,
            self_memory_delta_bytes=event.self_device_memory_usage)
    allocations=[{"operator":e.key,"bytes":int(e.self_device_memory_usage),"calls":int(e.count)}
                 for e in sorted(events,key=lambda ev:ev.self_device_memory_usage,reverse=True)[:12]
                 if e.self_device_memory_usage>0]
    largest_events=sorted((record for record in trace.events() if record.self_device_memory_usage>0),
                          key=lambda event:event.self_device_memory_usage,reverse=True)[:12]
    def where(event):
        pointer=event
        while pointer is not None:
            if pointer.name=="cmap.decode_nms":
                return "decode_nms"
            if pointer.name.startswith("cmap."):
                return "model"
            pointer=pointer.cpu_parent
        return "other_or_unattributed"
    dynamic={}
    for event in trace.events():
        if "nonzero" in event.name or "unique" in event.name:
            key=f"{where(event)}:{event.name}"
            dynamic[key]=dynamic.get(key,0)+1
    return dict(status="complete",scope="One independent 1088×1920 ON trace. Inclusive nested times must not be summed.",
                timed_scopes=categories,top_net_self_allocation_events=allocations,
                largest_observed_operator_allocations=[dict(operator=e.name,bytes=e.self_device_memory_usage,
                                                             input_shapes=e.input_shapes) for e in largest_events],
                dynamic_shape_operations=dynamic,
                synchronization_operations={e.key:e.count for e in events if any(x in e.key.lower() for x in
                    ("synchronize","_local_scalar_dense","cudaMemcpy"))},
                prototype_layout="Model's actual eager PyTorch storage with fixed-shape assignment path; "
                    "profiler allocation attributed to operator, not allocator-reserved peak.",
                forward_scope_note="Trace includes configured inference decoder, which may use dynamic candidate NMS.")


def train_update(model,optimizer,ema,rows,batch,iterations,mass,device,offset,record=None,*,hw=(1088,1920)):
    phase_names=("preprocessing_h2d","forward","loss","backward","optimizer_with_clip","EMA")
    host={name:0. for name in phase_names}
    events={name:[] for name in phase_names}
    def measured(name,fn):
        begin,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        started=time.perf_counter_ns()
        result=fn()
        host[name]+=(time.perf_counter_ns()-started)/1e6
        end.record()
        events[name].append((begin,end))
        return result

    torch.cuda.synchronize(device)
    started=time.perf_counter_ns()
    optimizer.zero_grad(set_to_none=True)
    for index in range(iterations):
        picked=[rows[(offset+index*batch+i)%len(rows)] for i in range(batch)]
        images,rect,targets,_=measured("preprocessing_h2d",lambda:make_static_batch(
            picked,hw,device,epoch=1,augment=True))
        with torch.autocast("cuda",dtype=torch.bfloat16):
            raw,details=measured("forward",lambda:model(images,rect,use_mass=mass,return_details="loss"))
            loss,_=measured("loss",lambda:model.loss(raw,targets,rect,details,auxiliary=True))
        if not bool(loss.isfinite()):
            raise FloatingPointError("Nonfinite dry-run detection loss")
        measured("backward",lambda:(loss/iterations).backward())
        del raw,details,loss,images,rect,targets
    def step():
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
    measured("optimizer_with_clip",step)
    if record is not None:
        record["capacity_probe_steps"]+=1
    with torch.no_grad():
        measured("EMA",lambda:torch._foreach_lerp_(ema,list(model.parameters()),.001))
    valid=torch.stack([p.isfinite().all() for p in model.parameters()])
    if not bool(valid.all()):
        raise FloatingPointError("Nonfinite dry-run parameter after AdamW")
    torch.cuda.synchronize(device)
    wall=(time.perf_counter_ns()-started)/1e6
    phases={name:sum(begin.elapsed_time(end) for begin,end in pairs) for name,pairs in events.items()}
    return dict(cpu_wall_with_preprocessing_and_finite_checks_ms=wall,
                preprocessing_h2d_ms=phases["preprocessing_h2d"],
                phase_cuda_event_ms=phases,phase_cpu_dispatch_ms=host,**memory(device))


def run_training(factory,rows,batch,iterations,mass,device,repeats,record):
    clean=memory(device)
    model=factory(checkpoint_blocks=True).to(device).train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.05)
    ema=[p.detach().clone() for p in model.parameters()]
    record.update(status="running",resident=memory(device),capacity_probe_steps=0,samples=[],checkpoint_blocks=True)
    torch.cuda.reset_peak_memory_stats(device)
    for i in range(repeats):
        result=train_update(model,optimizer,ema,rows,batch,iterations,mass,device,i*batch*iterations,record)
        if i==0 and repeats==3:
            record["warmup"]=result
            torch.cuda.reset_peak_memory_stats(device)
        else:
            record["samples"].append(result)
    result=memory(device)
    window=[record["warmup"],*record["samples"]] if "warmup" in record else record["samples"]
    peak=max(r["peak_reserved"] for r in window)
    peak_free=max(0,clean["device_free"]+clean["reserved"]-peak)
    free=min(result["device_free"],peak_free)
    record.update(status="complete",peak=result,
                  safety_peaks_including_warmup={key:max(r[key] for r in window)
                                            for key in ("peak_allocated","peak_reserved")},peak_headroom_bytes=free,
                  peak_headroom_fraction=free/result["device_total"],
                  AdamW_state_entries=len(optimizer.state),EMA_tensor_count=len(ema))
    if len(optimizer.state)!=len(ema):
        raise RuntimeError("Dry run did not materialize AdamW state for every optimized parameter")


def attempt(call,record):
    try:
        call()
    except (torch.cuda.OutOfMemoryError,FloatingPointError) as error:
        record.update(status="oom" if isinstance(error,torch.cuda.OutOfMemoryError) else "nonfinite",
                      error=str(error),memory_at_failure=memory(torch.cuda.current_device()))
    except RuntimeError as error:
        if "nonfinite" not in str(error).lower() and "non-finite" not in str(error).lower():
            raise
        record.update(status="nonfinite",error=str(error))


def safe(record):
    return record["status"]=="complete" and record["peak_headroom_fraction"]>=MIN_HEADROOM


def capacity(factory,rows,device,receipt,partial):
    inference=receipt["inference"]
    if any(inference[f"1088x1920_{a}"]["status"]!="complete" for a in ("OFF","ON")):
        return dict(status="blocked_native_B1_inference")
    aims={False:"OFF",True:"ON"}
    result=dict(status="running",checkpoint_blocks=True,min_peak_headroom=MIN_HEADROOM,
                native_B1={},attempts=[],confirmation=[],effective16={},
                stage_timing="CUDA events bracket each stage; CPU dispatch is separate. Full wall is synced once "
                             "at update completion and includes safety checks and in-memory preprocessing.",
                no_checkpoint_comparison="Not rerun; v1 remains historical context, not a v2 checkpoint ablation.")
    receipt["capacity"]=result
    dense=sorted(rows,key=lambda r:(-len(r[1]["labels"]),r[1]["id"]))[:16]

    def trial(mass,batch,repeats,aggregation=1):
        cleanup(device)
        record=dict(arm=aims[mass],batch=batch,accumulation=aggregation)
        attempt(lambda:run_training(factory,dense,batch,aggregation,mass,device,repeats,record),record)
        return record

    # Never let either arm progress beyond B1 until both actual AdamW+EMA
    # updates have been measured on the native canvas and passed headroom.
    for mass,arm in aims.items():
        result["native_B1"][arm]=trial(mass,1,1)
        partial()
    blocked = [arm for arm,record in result["native_B1"].items() if not safe(record)]
    if blocked:
        result.update(status="blocked_native_B1_training",blocked_arms=blocked,common_microbatch=None)
        partial()
        return result

    heavier=min(aims,key=lambda mass:result["native_B1"][aims[mass]]["peak_headroom_fraction"])
    result["first_expansion_arm"]=aims[heavier]
    safe_batches=[1]
    for batch in CAPACITY[1:]:
        record=trial(heavier,batch,1)
        result["attempts"].append(record)
        partial()
        if not safe(record):
            break
        safe_batches.append(batch)

    common=1
    for batch in reversed(safe_batches[1:]):
        record=trial(not heavier,batch,1)
        result["confirmation"].append(record)
        partial()
        if safe(record):
            common=batch
            break
    result["common_microbatch"]=common
    steps=COMMON_BATCH//common
    for mass,arm in aims.items():
        record=trial(mass,common,3,steps)
        record.update(effective_batch=COMMON_BATCH,warmup_updates=1,measured_updates=2)
        result["effective16"][arm]=record
        partial()
    if all(safe(record) for record in result["effective16"].values()):
        for record in result["effective16"].values():
            update_ms=float(np.mean([r["cpu_wall_with_preprocessing_and_finite_checks_ms"] for r in record["samples"]]))
            record["budget_projection"]={"updates_per_arm":BUDGET_UPDATES,
                "measured_accumulated_update_wall_ms_mean":update_ms,
                "hours_including_in_memory_preprocessing_excluding_decode_load_validation_and_saving":
                    update_ms*BUDGET_UPDATES/3.6e6}
        result["status"]="complete"
    else:
        result["status"]="blocked_effective16"
    return result


def deterministic_ieee():
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False


def run(args):
    from .joint_model import JointModel

    if args.deterministic_ieee:
        deterministic_ieee()
    # Write a truthful partial receipt even if the target device cannot be initialized.
    args.output.mkdir(parents=True,exist_ok=args.resume_capacity)
    def unsupported(reason):
        atomic_json(args.output/"profile.json",dict(status="incomplete",reason=reason,
              formal_training_updates=0,capacity_probe_steps=0,CUDA_Graph={"status":"not_attempted"}))
        raise RuntimeError(reason)
    if not torch.cuda.is_available():
        unsupported("RTX 5090 device evidence unavailable")
    device=torch.device(args.device)
    torch.cuda.set_device(device)
    gpu=torch.cuda.get_device_properties(device)
    if "5090" not in gpu.name:
        unsupported(f"Resource receipt requires RTX 5090, actual {gpu.name}")
    start_evidence=system_evidence()
    start_devices=start_evidence.get("devices",[])
    external=[p for gpu_row in start_devices if gpu_row.get("name")==gpu.name
              for p in gpu_row["processes"] if p.get("pid")!=str(os.getpid())]
    receipt=dict(status="running",probe_protocol=PROTOCOL,formal_training_updates=0,formal_EMA_updates=0,
                 geometry_contract="Every forward starts from a fresh empty image state",
                 training_activation_checkpointing="Non-reentrant JointModel blocks enabled in train only; eval disabled",
                 device=dict(name=gpu.name,total_memory=gpu.total_memory,torch=torch.__version__,cuda=torch.version.cuda,
                             torch_device=str(device),start=start_evidence,external_processes_at_start=external,
                             exclusivity="Shared or graphics occupied" if external else "No external process observed at start; no exclusive lease certified"),
                 compile_mode="PyTorch eager",CUDA_Graph=dict(status="not_attempted",reason="outside this frozen eager scope"),
                 numeric_runtime=dict(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                                      cudnn_deterministic=torch.backends.cudnn.deterministic,
                                      cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                                      matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                                      cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG")),
                 precision="BF16 representation under autocast and model FP32 ledger/HG",
                 boundaries=dict(model_gpu_ms="normalized GPU input to raw GPU readout; CUDA event",
                                 pipeline_wall_ms="already decoded CPU RGB to original-coordinate CPU predictions; synced wall",
                                 includes_jpeg_or_disk=False,component_p95_addition=False),
                 warmup=WARMUP,measurement_count=REPEATS,serial=True,
                 raw_init_candidate_workload_is_not_trained=True, image_manifest_sha256=file_sha256(args.image_manifest),
                 profile_source_sha256=file_sha256(Path(__file__)),
                 preliminary_diagnostic_receipts=[dict(name=p.name,sha256=file_sha256(p)) for p in args.diagnostic_receipt],
                 command=__import__("sys").argv,inference={})
    def partial():
        measured=receipt.get("capacity",{})
        trials=(*measured.get("native_B1",{}).values(),*measured.get("attempts",[]),*measured.get("confirmation",[]),
                *measured.get("effective16",{}).values())
        receipt["capacity_probe_steps"]=sum(r.get("capacity_probe_steps",0) for r in trials)
        atomic_json(args.output/"profile.json",receipt)
    if args.resume_capacity:
        existing=json.loads((args.output/"profile.json").read_text())
        required={f"{hw[0]}x{hw[1]}_{'ON' if mass else 'OFF'}" for hw,mass in CONDITIONS}
        if (existing.get("probe_protocol")!=PROTOCOL or existing.get("status")!="incomplete" or set(existing["inference"])!=required
                or not all(v["status"]=="complete" and len(v["samples"])==REPEATS
                           for v in existing["inference"].values())
                or existing["image_manifest_sha256"]!=receipt["image_manifest_sha256"]
                or existing["device"]["name"]!=receipt["device"]["name"]
                or existing.get("profile_source_sha256")!=receipt["profile_source_sha256"]
                or existing.get("numeric_runtime")!=receipt["numeric_runtime"]
                or existing.get("preliminary_diagnostic_receipts")!=receipt["preliminary_diagnostic_receipts"]):
            raise ValueError("Capacity resume requires the four completed original inference measurements")
        prior_attempt=existing.get("capacity",{})
        if any(r.get("capacity_probe_steps",0) for r in (*prior_attempt.get("native_B1",{}).values(),
                    *prior_attempt.get("attempts",[]),*prior_attempt.get("confirmation",[]),
                    *prior_attempt.get("effective16",{}).values())):
            raise ValueError("Capacity resume expects the previous attempt to have stopped before optimizer update")
        existing["capacity_resume"]=dict(previous_exception=existing.pop("exception",None),
            previous_capacity=existing.pop("capacity",None),new_start=start_evidence,command=receipt["command"])
        existing["status"]="running"
        receipt=existing
    partial()
    try:
        rows=load_rows(args.image_manifest,args.manifest,args.asset_zip,args.det)
        torch.manual_seed(SEED)
        initial=JointModel().cpu()
        initialization=model_hash(initial)
        if args.resume_capacity and initialization!=receipt["initialization_sha256"]:
            raise ValueError("Capacity resume initialization differs from original probe")
        receipt["initialization_sha256"]=initialization
        def factory(*,checkpoint_blocks=False):
            model=JointModel(checkpoint_blocks=checkpoint_blocks).cpu()
            model.load_state_dict(initial.state_dict(),strict=True)
            return model

        if not args.resume_capacity:
            # The profiler is a separate cold trace. It is never enabled in the
            # formal loop and its allocations are cleared before warming that loop.
            trace={}
            def collect():
                trace.update(run_trace(factory,rows,device))
            cleanup(device)
            attempt(collect,trace)
            receipt["component_trace"]=trace
            partial()
            for hw,mass in CONDITIONS:
                cleanup(device)
                key=f"{hw[0]}x{hw[1]}_{'ON' if mass else 'OFF'}"
                state=dict(status="pending",hw=hw,use_mass=mass)
                receipt["inference"][key]=state
                partial()
                attempt(lambda:run_inference(factory,rows,hw,mass,device,partial,state),state)
                partial()
        cleanup(device)
        receipt["capacity"]=capacity(factory,rows,device,receipt,partial)
        complete=all(r["status"]=="complete" for r in receipt["inference"].values())
        receipt["status"]="complete" if complete and receipt["capacity"]["status"]=="complete" else "incomplete"
    except Exception as error:
        receipt.update(status="incomplete",exception=f"{type(error).__name__}: {error}")
        raise
    finally:
        receipt["device"]["end"]=system_evidence()
        partial()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--image-manifest",type=Path,required=True)
    parser.add_argument("--asset-zip",type=Path)
    parser.add_argument("--det",type=Path,default=DET_ROOT)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--prepare-manifest",action="store_true")
    parser.add_argument("--resume-capacity",action="store_true")
    parser.add_argument("--deterministic-ieee",action="store_true")
    parser.add_argument("--diagnostic-receipt",type=Path,action="append",default=[],
                        help="Optional existing upstream correctness/dtype audit receipt to fingerprint")
    args=parser.parse_args()
    if args.prepare_manifest:
        freeze(args)
    elif args.output is None:
        parser.error("--output required for an authorized device probe")
    else:
        run(args)


if __name__=="__main__":
    main()
