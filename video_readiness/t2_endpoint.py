"""Frozen T2 endpoint VID predictions, locked-frame diagnostics, and DET retention."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from project_config import DET, DET_HW, DET_VAL_IMAGES, VID_TRAIN, VID_VAL
from stage1b.fast.runner import atomic_json, compile_arm, evaluate, prepare_image, read_gt, state_sha
from v3.data import NativeData, make_batch
from v4.decode import MAX_PER_LEVEL, SCORE_THRESHOLD
from v6_snn_backbone.prod_video import list_sequences, write_predictions
from v6_snn_backbone.read_relax_t2_train import (E10_SHA, E10_STATE, HEAD, PADDED, TOTAL,
                                              UNFREEZE_AFTER, base_weights, digest_frozen, make_model,
                                              trainable_state)
from v6_snn_backbone.smoke import digest
from v6_snn_backbone.v61_model import enable_deployment
from v6_snn_backbone.v61_runtime import postprocess_graph_candidates
from v6_snn_backbone.v62_loss import detection_loss
from v6_snn_backbone.v62_model import topk_static, up
from v6_snn_backbone.v7_data import Clips
from v6_snn_backbone.v7_model import Model
from .r0_candidate_export import gt_for_frame
from .t2_level_audit import audit_frame
from .t2_precheck import canonical_hash, max_delta, nms_trace, sample_geometry

MODES = ("t2_single", "t2_carry_r4", "t2_cold_r4")
R0_DIAGNOSTIC_SHA = "f585face5c9e782374f22ba9d0b30f382aa5eef34bf874fff589c188a923b2e8"
AUTHOR = "b5712fbf787a96dea4343475bcea2c849328215b"
BASE = "e10_dense"


def read(path):
    return json.loads(path.read_bytes())


def load_endpoint(arm, path, receipt_path, weights):
    receipt = read(receipt_path)
    file_sha = digest(path)
    if (receipt.get("status") != "passed" or receipt.get("updates") != TOTAL
            or receipt.get("final_checkpoint_sha256") != file_sha):
        raise ValueError(f"{arm} requires its completed checkpoint and matching train receipt")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["configuration"]
    identity = receipt["identity"]
    expected = dict(arm=arm, e10_checkpoint_sha256=E10_SHA, e10_state_sha256=E10_STATE,
                    total_updates=TOTAL, hidden_channels=32, visible_hw=list(DET_HW),
                    padded_hw=list(PADDED), relax_steps=4 if arm=="state" else 0,
                    injection="lateral5_before_topdown", unfreeze_after=UNFREEZE_AFTER,
                    state_precision="FP32", model_compute="BF16 autocast")
    micro = receipt.get("physical_batch")
    if type(micro) is not int or micro not in (1,2,4,8,16) or receipt.get("effective_batch") != 16:
        raise ValueError(f"{arm} effective batch contract differs")
    if (checkpoint.get("updates") != TOTAL or checkpoint.get("phase") != "adapter_and_head"
            or config != (identity | {"microbatch":micro, "accumulation":16//micro})
            or any(config.get(k) != v for k,v in expected.items())):
        raise ValueError(f"{arm} does not match the committed full T2 recipe")
    model = make_model(arm, weights, "cpu")
    inherited = digest_frozen(model)
    trained = checkpoint["model"]
    if (inherited != checkpoint["frozen_sha256"] or inherited != receipt["frozen_sha256"]
            or set(trained) != set(trainable_state(model))):
        raise ValueError(f"{arm} inherited tensors or saved trainable key set differs")
    head_sha = state_sha({name:value for name,value in trained.items() if name.startswith(HEAD)})
    if (head_sha != checkpoint["head_sha256"] or head_sha != receipt["head_sha256"]
            or any(not value.isfinite().all() for value in trained.values())):
        raise ValueError(f"{arm} trained head hash or finite-value check failed")
    missing, unexpected = model.load_state_dict(trained, strict=False)
    if unexpected or set(missing) != set(model.state_dict())-set(trained):
        raise ValueError(f"{arm} load did not preserve exactly the inherited tensors")
    if digest_frozen(model) != inherited or state_sha(trainable_state(model)) != state_sha(trained):
        raise ValueError(f"{arm} loaded values differ from checkpoint")
    return model.eval().requires_grad_(False), dict(
        checkpoint_sha256=file_sha, receipt_sha256=digest(receipt_path), trainable_sha256=state_sha(trained),
        head_sha256=head_sha, inherited_sha256=inherited, configuration=config)


def frozen_hashes(base, models):
    return {BASE: canonical_hash(base.state_dict()),
            **{arm:canonical_hash(model.state_dict()) for arm,model in models.items()}}


def baseline_raw(detector, visual, rect):
    p4 = visual.p4_lateral + up(visual.p5_lateral)
    p3 = visual.p3_lateral + up(p4)
    preds = detector.head.dense((p3,p4,visual.p5_lateral),visual.phase)
    return detector.readout(preds,visual.features,rect,visual.back)


def plan_vid(args):
    sequences = list_sequences(args.vid_root)
    expected = {f"{name}.txt" for name,_ in sequences}
    author = read(args.e10_author)
    if (author.get("author_commit") != AUTHOR
            or set(author["gt_sha256"]) != expected or set(author["predictions_sha256"]) != expected
            or {p.name for p in (args.vid_root/"annotations").glob("*.txt")} != expected):
        raise ValueError("Expected seven frozen R0 author-scored sequences")
    for name in expected:
        if digest(args.vid_root/"annotations"/name) != author["gt_sha256"][name]:
            raise ValueError(f"R0 GT differs at {name}")
        if args.reuse_e10 and digest(args.reuse_e10/name) != author["predictions_sha256"][name]:
            raise ValueError(f"R0 reused prediction bytes differ at {name}")
    if digest(args.diagnostic_frames) != R0_DIAGNOSTIC_SHA:
        raise ValueError("Expected the exact R0 28-frame selection")
    locked = read(args.diagnostic_frames)["frames"]
    selected = {(row["sequence"], int(row["frame"])):row["jpeg_sha256"] for row in locked}
    paths = {(name,frame):path for name,frames in sequences for frame,path in frames}
    if len(selected) != 28 or not selected.keys() <= paths.keys():
        raise ValueError("Incomplete R0 diagnostic selection")
    if any(digest(paths[key]) != expected_sha for key,expected_sha in selected.items()):
        raise ValueError("At least one locked diagnostic JPEG differs")
    return sequences, selected, author


def add_audit(summary, row):
    summary["frames"] += 1
    for label,count in row["gt"].items():
        summary["gt"][label] = summary["gt"].get(label,0) + count
    for tier,stats in row["assigner"].items():
        target = summary["assigner"].setdefault(tier,{})
        for kind,count in stats.items():
            target[kind] = target.get(kind,0) + count
    for stage,entry in row["stages"].items():
        group = summary["stages"].setdefault(stage, {"candidates":{}, "matched_iou75":{}})
        for tier,count in entry["candidates"].items():
            group["candidates"][tier] = group["candidates"].get(tier,0) + count
        for kind,per_level in entry["matched_iou75"].items():
            target = group["matched_iou75"].setdefault(kind,{})
            for tier,count in per_level.items():
                target[tier] = target.get(tier,0) + count


def audit_update(event, value, row):
    if event == "residual":
        residual = value.detach().float()
        row.setdefault("residual", []).append(
            {"mean": float(residual.mean()), "maximum": float(residual.max())})
    if event == "correction":
        delta, p5 = (value.detach().float().norm() for value in value)
        row["correction_l2"] = float(delta)
        row["p5_l2"] = float(p5)
        row["correction_over_p5"] = float(delta / p5.clamp_min(1e-12))


def resume_prefix(args, sequences, selected, predictions, aggregate, audit_log, first_equal):
    if args.resume_vid is None:
        return set(), set(), None
    prefix = set()
    for name, frames in sequences:
        if name == args.resume_before:
            break
        prefix.add(name)
        valid = {frame for frame, _ in frames}
        for mode in MODES:
            source = args.resume_vid/"predictions"/mode/f"{name}.txt"
            with source.open() as lines:
                observed = {int(line.split(",", 1)[0]) for line in lines if line.strip()}
            if not observed or not observed <= valid:
                raise ValueError(f"Invalid prediction file in the completed prefix: {source}")
            shutil.copyfile(source,predictions/mode/source.name)
        # Every frame of this sequence was written after the old first-frame guard passed.
        first_equal[name] = 0.0
    else:
        raise ValueError("Unknown first unfinished VID sequence")
    if not prefix:
        raise ValueError("No completed sequences to recover")
    seen = set()
    source = args.resume_vid/"level_rows.jsonl"
    with source.open() as rows:
        for line in rows:
            row = json.loads(line)
            if row["sequence_id"] in prefix:
                key = (row["sequence_id"],row["frame_id"],row["mode"])
                if key in seen:
                    raise ValueError(f"Duplicate audit row in the completed prefix: {key}")
                seen.add(key)
                add_audit(aggregate[row["mode"]],row)
                audit_log.write(line)
    inherited = {(seq,frame) for seq,frame in selected if seq in prefix}
    expected = {(seq,frame,mode) for seq,frame in inherited for mode in (BASE,*MODES)}
    if seen != expected:
        raise ValueError("The saved prefix is missing selected-frame diagnostics")
    return prefix, inherited, digest(source)


def predict_vid(args, base, models, device):
    sequences, selected, author = plan_vid(args)
    predictions = args.output/"predictions"
    for mode in (*MODES, *((BASE,) if args.reuse_e10 else ())):
        (predictions/mode).mkdir(parents=True)
    if args.reuse_e10:
        for name in author["predictions_sha256"]:
            shutil.copyfile(args.reuse_e10/name, predictions/BASE/name)
    audit_modes = (BASE, *MODES)
    aggregate = {mode:dict(frames=0,gt={},assigner={},stages={}) for mode in audit_modes}
    seen = set()
    processed = 0
    first_equal = {}
    frame_manifest = [[sequence, frame, str(path.relative_to(args.vid_root))]
                      for sequence, frames in sequences for frame,path in frames]
    updates = []
    with (args.output/"level_rows.jsonl").open("x") as audit_log:
        completed_prefix, seen, prefix_audit_sha = resume_prefix(
            args,sequences,selected,predictions,aggregate,audit_log,first_equal)
        processed = sum(len(frames) for sequence,frames in sequences if sequence in completed_prefix)
        for sequence, frames in sequences:
            if sequence in completed_prefix:
                continue
            state = None
            with ExitStack() as stack:
                files = {mode:stack.enter_context((predictions/mode/f"{sequence}.txt").open("x"))
                         for mode in MODES}
                for index,(frame,path) in enumerate(frames):
                    image, rect, geometry = sample_geometry(path,DET_HW,device)
                    if tuple(geometry.padded_hw) != PADDED:
                        raise RuntimeError("VID padded geometry differs from the R0 contract")
                    visual = models["single"].encode_visual(image,rect)
                    selected_frame = (sequence,frame) in selected
                    raw = {}
                    for mode, adapter, prior in (
                        ("t2_single", models["single"], None),
                        ("t2_cold_r4", models["state"], None),
                        ("t2_carry_r4", models["state"], state),
                    ):
                        data = dict(mode=mode, sequence=sequence, frame=frame)

                        def observe(event, value):
                            audit_update(event, value, data)

                        if index == 0 and mode == "t2_carry_r4":
                            # Both modes start with the same empty state. Reuse
                            # the cold computation and carry only its hidden state.
                            raw[mode], updated = raw["t2_cold_r4"], initial
                        else:
                            raw[mode], updated = adapter.from_visual(
                                visual, rect, prior, audit=observe if selected_frame else None)
                            if index == 0 and mode == "t2_cold_r4":
                                initial = updated
                        if mode == "t2_carry_r4":
                            state = updated
                        if selected_frame:
                            updates.append(data)
                    if index == 0:
                        first_equal[sequence] = max_delta(raw["t2_carry_r4"], raw["t2_cold_r4"])
                        if first_equal[sequence] != 0:
                            raise RuntimeError(f"T2 first-frame cold/carry equivalence failed at {sequence}")
                    if selected_frame:
                        seen.add((sequence,frame))
                        gt, integral = gt_for_frame(args.vid_root/"annotations"/f"{sequence}.txt",frame,geometry)
                        ref = baseline_raw(base,visual,rect)
                        raw[BASE] = ref
                    for mode, item in raw.items():
                        top = topk_static(item,rect)
                        if selected_frame:
                            prediction,keep = nms_trace(top,geometry)
                            row = audit_frame(raw=item,top=top,keep=keep,pred=prediction,geometry=geometry,
                                              gt=gt,integral=integral,reference_raw=ref,sequence_id=sequence,
                                              frame_id=frame,mode=mode)
                            add_audit(aggregate[mode],row)
                            row.pop("indices")
                            audit_log.write(json.dumps(row,allow_nan=False)+"\n")
                        else:
                            prediction = postprocess_graph_candidates(top,geometry)
                        if mode != BASE:
                            write_predictions(files[mode],frame,prediction)
                    processed += 1
                    if processed % 100 == 0:
                        atomic_json(args.output/"progress.json",dict(phase="vid",processed_frames=processed))
    if seen != set(selected) or processed != 2846 or any(x["frames"] != 28 for x in aggregate.values()):
        raise RuntimeError("Incomplete T2 VID or diagnostic frame coverage")
    atomic_json(args.output/"validation_frames.json",frame_manifest)
    atomic_json(args.output/"level_summary.json",dict(
        scope="R0 28 frames; author ignore; global one-to-one matching IoU>=0.75 then source tiers",
        modes=aggregate))
    atomic_json(args.output/"state_diagnostics.json", updates)
    hashes = {mode:{path.name:digest(path) for path in sorted((predictions/mode).glob("*.txt"))}
              for mode in (*MODES,*((BASE,) if args.reuse_e10 else ()))}
    if any(len(files) != 7 for files in hashes.values()):
        raise RuntimeError("Each VID arm must emit seven prediction files")
    return dict(frames=processed, sequence_counts={s:len(f) for s,f in sequences},
                diagnostic_frames=len(seen), first_frame_max_abs=first_equal, predictions_sha256=hashes,
                gt_sha256=author["gt_sha256"], author_commit=AUTHOR,
                recovered_sequences=[s for s,_ in sequences if s in completed_prefix],
                prefix_audit_sha256=prefix_audit_sha, state_diagnostic_frames=len(updates)//3,
                reused_e10_author_sha256=digest(args.e10_author) if args.reuse_e10 else None)


def predict_det(args, base, models, device):
    data = NativeData(args.det_root,"val")
    data.verify_each_read = True
    if len(data) != DET_VAL_IMAGES:
        raise ValueError(f"Expected {DET_VAL_IMAGES} DET validation images")
    modes = (BASE,"t2_single","t2_cold_r4")
    records = {mode:[] for mode in modes}
    predictions = {mode:{} for mode in modes}
    input_keys = []
    for index in range(len(data)):
        image,rect,targets,geometries = make_batch([data[index]],DET_HW,device)
        image = image.contiguous(memory_format=torch.channels_last)
        image_id = targets[0]["id"]
        if image_id in predictions[BASE]:
            raise ValueError("Duplicate DET validation image")
        geometry = geometries[0]
        annotation = data.raw_annotation(index)
        gt = read_gt(annotation)
        input_keys.append([image_id,hashlib.sha256(annotation).hexdigest()])
        visual = models["single"].encode_visual(image,rect)
        raw = (baseline_raw(base,visual,rect), models["single"].from_visual(visual,rect)[0],
               models["state"].from_visual(visual,rect)[0])
        for mode,item in zip(modes,raw,strict=True):
            pred = postprocess_graph_candidates(topk_static(item,rect),geometry)
            boxes = pred["boxes"].clone()
            boxes[:,2:] -= boxes[:,:2]
            rows = torch.cat((boxes,pred["scores"][:,None],pred["labels"][:,None]),dim=1)
            predictions[mode][image_id] = rows.tolist()
            records[mode].append(prepare_image(gt,rows.numpy().astype(np.float64),*targets[0]["original_hw"]))
        if (index+1) % 100 == 0:
            atomic_json(args.output/"progress.json",dict(phase="det",processed_frames=index+1))
    result = {}
    for mode,items in records.items():
        points,_ = evaluate(compile_arm(items),np.ones(len(data),dtype=np.int64))
        result[mode] = dict(zip(("AP","AP50","AP_small","AP50_small"),(100*float(x) for x in points),strict=True))
        path = args.output/f"det_{mode}.json"
        atomic_json(path,predictions[mode])
        result[mode]["predictions_sha256"] = digest(path)
    report = dict(images=len(data),identity_sha256=hashlib.sha256(json.dumps(input_keys).encode()).hexdigest(),
                  protocol="Locked DET validation; B1 cold, same v3 evaluator and production decode",modes=result)
    atomic_json(args.output/"det_metrics.json",report)
    return report


def cross_frame_gradient(path, models, device):
    """One fixed training clip; only ask for gradients with respect to evidence."""
    data = Clips(path)
    sequence = "uav0000013_00000_v"
    frames = (1, 2, 3, 4)
    result = {}
    for arm, model in models.items():
        taped = []
        def remember(_module, _inputs, evidence):
            taped.append(evidence)

        handle = model.evidence.register_forward_hook(remember)
        model.evidence.requires_grad_(True)
        try:
            state = None
            for frame in frames:
                row = data.frame(sequence, frame, 0, "t2_endpoint_gradient_train_clip")
                image, rect, truth, _ = make_batch([row], DET_HW, device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    raw, state = model(image.contiguous(memory_format=torch.channels_last), rect, state)
                    loss = detection_loss(raw, truth, rect)[0]
            first, last = torch.autograd.grad(loss, (taped[0], taped[-1]), allow_unused=True)
            if any(not torch.isfinite(value).all() for value in (first,last) if value is not None):
                raise RuntimeError("Nonfinite cross-frame gradient at the T2 endpoint")
            result[arm] = {"last_loss": float(loss.detach()),
                           "last_loss_to_first_evidence_l2": None if first is None else float(first.float().norm()),
                           "last_loss_to_last_evidence_l2": None if last is None else float(last.float().norm())}
        finally:
            handle.remove()
            model.evidence.requires_grad_(False)
    return dict(scope="One fixed full-resolution training clip; no optimizer step",
                sequence=sequence, frames=frames, modes=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("e10","single","single-receipt","state","state-receipt","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--revision",required=True,help="Git revision of the evaluated source archive")
    p.add_argument("--scope",choices=("vid","det","both"),default="both")
    p.add_argument("--diagnostic-frames",type=Path)
    p.add_argument("--e10-author",type=Path)
    p.add_argument("--reuse-e10",type=Path)
    p.add_argument("--vid-root",type=Path,default=VID_VAL)
    p.add_argument("--det-root",type=Path,default=DET)
    p.add_argument("--train-vid",type=Path,default=VID_TRAIN)
    p.add_argument("--resume-vid",type=Path,help="Read-only endpoint work directory with completed earlier sequences")
    p.add_argument("--resume-before",help="First unfinished sequence in the original author order")
    args = p.parse_args()
    if args.scope != "det" and not (args.diagnostic_frames and args.e10_author):
        p.error("VID requires --diagnostic-frames and --e10-author")
    if args.scope == "det" and args.reuse_e10:
        p.error("Reusing E10 VID predictions requires the VID scope")
    if (args.resume_vid is None) != (args.resume_before is None) or (args.resume_vid and args.scope=="det"):
        p.error("Provide both resume flags with a VID evaluation scope")
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise ValueError("Expose one GPU")
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(device)
    if "5090" not in gpu:
        raise ValueError("Expected the R0 GPU class")
    torch.set_num_threads(1)
    weights = base_weights(args.e10)
    base = Model().eval().requires_grad_(False)
    base.load_state_dict(weights,strict=True)
    models, identities = {}, {}
    for arm, file, receipt in (("single",args.single,args.single_receipt),("state",args.state,args.state_receipt)):
        models[arm], identities[arm] = load_endpoint(arm,file,receipt,weights)
    cfgs = [row["configuration"] for row in identities.values()]
    common = ("revision","ordered_data_sha256","seed","augmentation","visible_hw","padded_hw",
              "effective_batch","e10_checkpoint_sha256","e10_state_sha256")
    if any(cfgs[0][key]!=cfgs[1][key] for key in common):
        raise ValueError("T2 arms do not share checkpoint, ordered data and training recipe")
    for model in (base,*models.values()):
        model.to(device,memory_format=torch.channels_last).eval()
        enable_deployment(model.detector if hasattr(model,"detector") else model)
    before = frozen_hashes(base,models)
    if before[BASE] != E10_STATE:
        raise RuntimeError("E10 tensors changed during runtime preparation")
    if args.resume_vid:
        original = read(args.resume_vid/"manifest.json")
        same_recipe = (original["endpoints"] == identities and original["e10_state_sha256"] == E10_STATE
                       and original["visible_hw"] == list(DET_HW) and original["padded_hw"] == list(PADDED)
                       and original["gpu"] == gpu and original["precision"] == "BF16 autocast")
        if not same_recipe:
            raise ValueError("The earlier predictions belong to a different endpoint evaluation")
    args.output.mkdir(parents=True,exist_ok=False)
    report = dict(status="running", source_revision=args.revision, script_sha256=digest(Path(__file__)),
                  gpu=gpu, torch=torch.__version__, cuda=torch.version.cuda, precision="BF16 autocast",
                  visible_hw=DET_HW,padded_hw=PADDED, batch=1,e10_file_sha256=E10_SHA,e10_state_sha256=E10_STATE,
                  endpoints=identities, scope=args.scope, state_precision="FP32",
                  postprocess=dict(cutoff=SCORE_THRESHOLD,topk_per_level=MAX_PER_LEVEL,nms_iou=.6,final_cap=500))
    atomic_json(args.output/"manifest.json",report)
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        if args.scope != "det":
            report["vid"] = predict_vid(args,base,models,device)
            if frozen_hashes(base,models)!=before:
                raise RuntimeError("Immutable endpoint tensors changed during VID evaluation")
            report.update(status="vid_complete", vid_weights_unchanged=True, runtime_state_sha256=before)
            atomic_json(args.output/"manifest.json",report)
        if args.scope != "vid":
            report["det"] = predict_det(args,base,models,device)
            if frozen_hashes(base,models)!=before:
                raise RuntimeError("Immutable endpoint tensors changed during DET evaluation")
            report.update(status="det_complete", det_weights_unchanged=True, runtime_state_sha256=before)
            atomic_json(args.output/"manifest.json",report)
    if args.scope != "vid":
        gradient = cross_frame_gradient(args.train_vid, models, device)
        atomic_json(args.output/"cross_frame_gradient.json", gradient)
    if frozen_hashes(base,models)!=before:
        raise RuntimeError("Immutable endpoint tensors changed during evaluation")
    report.update(status="complete", weights_unchanged=True, runtime_state_sha256=before)
    atomic_json(args.output/"manifest.json",report)


if __name__ == "__main__":
    main()
