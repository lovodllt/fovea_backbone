"""CPU Gate 3 pilot with genuine localized E10 V7 Read and frozen T1 Relax."""

import argparse
from dataclasses import fields, replace
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from project_config import DET_HW, VID_VAL_ZIP
from stage1.data import parse_annotations
from stage1b.data import file_sha256
from stage1b.fast.runner import atomic_json, state_sha
from v3.data import eval_geometry, prepare_rgb, transform_target
from v6_snn_backbone.prod_model import _decode_stream_tree
from v6_snn_backbone.read_relax_model import FullReadP5
from v6_snn_backbone.smoke import clone_tree
from v6_snn_backbone.v62_loss import detection_loss
from v6_snn_backbone.v62_reference import features_from_state
from v6_snn_backbone.v7_model import Model, registered_reference

SEQUENCE = "uav0000268_05773_v"
FRAMES = (490, 491, 492, 493)
CANDIDATES = 8
JOINT_K = 2
E10_FILE = "a1a85b7fbbf39dafb3d05b47d59be143b7224a3d507b93013b6ab01a0a03634e"
E10_STATE = "4cde19bf943843276b1b8e60e0d9cb9cb91da9edea290527ca7cb1a8aa537cf1"
T1_FILE = "02ec4467fd0c514cd87fe13ea033195600b8ab0f66e4ba9934ada3bdf9008942"
T1_STATE = "81fa60aa3e16f86c8da1aeb2b02e8f63112618cfaa0c856d55c578e285fd3dee"


def ms(started):
    return (time.monotonic() - started) * 1000


def load_inputs(path):
    root = "VisDrone2019-VID-val"
    items = []
    with ZipFile(path) as archive:
        annotation = archive.read(f"{root}/annotations/{SEQUENCE}.txt")
        grouped = {frame: [] for frame in FRAMES}
        for line in annotation.splitlines():
            if line.strip():
                frame, _, rest = line.split(b",", 2)
                if int(frame) in grouped:
                    grouped[int(frame)].append(rest)
        for frame in FRAMES:
            jpeg = archive.read(f"{root}/sequences/{SEQUENCE}/{frame:07d}.jpg")
            begun = time.monotonic()
            with Image.open(BytesIO(jpeg)) as image:
                rgb = np.asarray(image.convert("RGB")).copy()
            h, w = rgb.shape[:2]
            geo = eval_geometry((h, w), DET_HW)
            pixels = prepare_rgb(torch.from_numpy(rgb), geo).contiguous(memory_format=torch.channels_last)
            prep_ms = ms(begun)
            rows = parse_annotations(b"\n".join(grouped[frame]), w, h)
            target = transform_target(dict(original_hw=(h,w),
                        boxes=torch.tensor([r.xyxy for r in rows if not r.ignore],
                                           dtype=torch.float32).reshape(-1,4),
                        labels=torch.tensor([r.category_id for r in rows if not r.ignore],dtype=torch.long),
                        ignore_boxes=torch.tensor([r.xyxy for r in rows if r.ignore],
                                                  dtype=torch.float32).reshape(-1,4)), geo)
            items.append(dict(frame=frame, pixels=pixels, rect=torch.tensor([geo.valid_rect],dtype=torch.float32),
                              targets=[target], jpeg_sha256=hashlib.sha256(jpeg).hexdigest(),
                              jpeg_decode_and_geometry_ms=prep_ms))
    return items, hashlib.sha256(annotation).hexdigest()


def load_models(e10, t1, hw):
    if file_sha256(e10) != E10_FILE or file_sha256(t1) != T1_FILE:
        raise ValueError("Expected frozen E10 export and T1 checkpoint")
    ck = torch.load(e10, map_location="cpu", weights_only=True)
    trained = torch.load(t1, map_location="cpu", weights_only=True)
    if (ck["epoch"] != 10 or state_sha(ck["model"]) != E10_STATE
            or trained["updates"] != 100 or state_sha(trained["model"]) != T1_STATE):
        raise ValueError("Unexpected E10 or T1 tensor identity")
    detector = Model()
    detector.load_state_dict(ck["model"], strict=True)
    adapter = FullReadP5(detector, hw, relax_steps=1).eval()
    expected = {name for name,p in adapter.named_parameters() if p.requires_grad}
    if set(trained["model"]) != expected:
        raise ValueError("T1 parameter schema mismatch")
    adapter.load_state_dict(trained["model"], strict=False)
    return adapter


def frozen_state(state):
    return replace(state, **{field.name: getattr(state, field.name).clone()
                             for field in fields(state) if torch.is_tensor(getattr(state, field.name))})


def relaxed_loss(adapter, historical, back, motion, state, rect, targets):
    features = features_from_state({"backbone": back})
    c2 = _decode_stream_tree(back["shallow"])["c2"]
    p3, p4, p5 = historical
    correction = adapter.readout(state.h).transpose(1, 2).reshape_as(p5)
    preds = adapter.detector.head.dense((p3, p4, p5 + correction), adapter.detector.phase_offset(c2))
    geometry_back = dict(back, camera_offset=motion["camera_offset"])
    raw = adapter.detector.readout(preds, features, rect, geometry_back)
    return detection_loss(raw, targets, rect)[0]


def forced_features(model, pixels, back, motion, ids):
    active = torch.zeros((1, back["memory32"].shape[1]), dtype=torch.bool)
    active[0, ids] = True
    # Every selected tile has a nonzero sign, even if its cheap residual is zero.
    threshold = motion["low"].new_full(active.shape, model.theta)
    preview = dict(motion, active=active, active_count=active.sum(1), threshold=threshold,
                   membrane=active.to(threshold.dtype)*(threshold + 1))
    features, refreshed, info = model.step(pixels, {"backbone": back}, None, preview=preview,
                                           return_features=True, host_capacity=len(ids))
    sent = torch.where(info["spikes"][0] != 0)[0]
    if not torch.equal(sent, torch.sort(ids).values) or int(info["dropped"].sum()) != 0:
        raise RuntimeError("V7 did not execute exactly the forced tile Read")
    return features, refreshed


def score_candidates(model, pixels, old, age, ids):
    started = time.monotonic()
    motion = model.fast_step(pixels, {"backbone": old})
    motion_ms = ms(started)
    started = time.monotonic()
    ref, covered = registered_reference(old["ref_low8"], old["tile_origin"],
                                         old["tile_stamp"], motion["camera_offset"])
    diff = (motion["cur8"] - ref).abs().amax(1, keepdim=True).masked_fill(~covered, 0)
    residual = F.max_pool2d(diff, 4).flatten()[ids]
    residual_ms = ms(started)
    started = time.monotonic()
    stale = age[ids].tolist()
    age_ms = ms(started)
    return motion, dict(cheap_residual=residual.tolist(), age=stale), dict(
        motion_and_low8=motion_ms, cheap_residual=residual_ms, age=age_ms)


def action(adapter, sample, historical, old_back, old_state, motion, read_ids, relax_ids):
    started = time.monotonic()
    back = clone_tree(old_back)
    state = frozen_state(old_state)
    restore = ms(started)
    stem_calls = []
    stem = adapter.detector.shallow.stem
    with patch.object(stem, "forward", wraps=stem.forward) as called:
        started = time.monotonic()
        if len(read_ids):
            features, _ = forced_features(adapter.detector,sample["pixels"],back,motion,read_ids)
            c5 = features[-1].flatten(2).transpose(1, 2)[0, read_ids]
            evidence = adapter.evidence(c5).float()
            state = adapter.solver.read(state, torch.stack((torch.zeros_like(read_ids),read_ids),-1), evidence)
        read_ms = ms(started) if len(read_ids) else 0.
        stem_calls = [list(call.args[0].shape) for call in called.call_args_list]
    expected = [[len(read_ids),3,32,32]] if len(read_ids) else []
    if stem_calls != expected:
        raise RuntimeError(f"Unexpected nonlinear HR stem input: {stem_calls}")
    if int((state.b_version != old_state.b_version).sum()) != len(read_ids):
        raise RuntimeError("Read changed the wrong evidence rows")
    started = time.monotonic()
    state = adapter.solver.relax(state, relax_ids)
    relax_ms = ms(started)
    started = time.monotonic()
    loss = float(relaxed_loss(adapter,historical,old_back,motion,state,sample["rect"],sample["targets"]))
    output_ms = ms(started)
    if not np.isfinite(loss):
        raise RuntimeError("Nonfinite intervention loss")
    return dict(loss=loss, read_ids=read_ids.tolist(), actual_read=len(read_ids),
                actual_relax=len(relax_ids), stem_inputs=stem_calls,
                timing_cpu_ms=dict(restore=restore, read=read_ms, relax=relax_ms, decode_loss=output_ms))


def ranks(x):
    return np.array([(np.count_nonzero(x < v) + (np.count_nonzero(x == v)-1)/2) for v in x])


def spearman(scores, outcomes):
    x, y = ranks(np.asarray(scores)), ranks(np.asarray(outcomes))
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x,y)[0,1])


def tile_ids(r, height, width):
    ids = torch.arange(height*width)
    xy = torch.stack(((ids%width+.5)*32, (ids//width+.5)*32), -1)
    valid = ids[((xy >= r[0,:2]) & (xy < r[0,2:])).all(-1)]
    if len(valid) < CANDIDATES:
        raise ValueError("Too few fixed visible candidate centers")
    return valid[torch.linspace(0,len(valid)-1,CANDIDATES).round().long()]


@torch.no_grad()
def run(args):
    torch.set_num_threads(4)
    samples, annotation = load_inputs(args.vid_zip)
    adapter = load_models(args.e10,args.t1,samples[0]["pixels"].shape[-2:])
    model = adapter.detector
    first = samples[0]
    init, back, _ = model.step(first["pixels"],return_features=True,valid_rects=first["rect"])
    state = adapter.solver.cold(adapter.evidence(init[-1].flatten(2).transpose(1,2)).float())
    n = adapter.solver.nodes
    relax_ids = torch.stack((torch.zeros(n,dtype=torch.long),torch.arange(n)), -1)
    state = adapter.solver.relax(state,relax_ids)
    candidates = tile_ids(first["rect"],*init[-1].shape[-2:])
    if any(not torch.equal(sample["rect"],first["rect"]) for sample in samples):
        raise ValueError("Pilot requires fixed geometry for this sequence")
    age = torch.zeros(n,dtype=torch.long)
    fixed_prior_read = candidates[::2][:JOINT_K]
    rows = []
    for ordinal,sample in enumerate(samples[1:],1):
        motion,scores,cost = score_candidates(model,sample["pixels"],back,age,candidates)
        if ordinal >= 2:
            old_features = features_from_state({"backbone":back})
            started = time.monotonic()
            fpn = model.fpn(_decode_stream_tree(back["shallow"])["c2"],old_features)
            cost["historical_fpn"] = ms(started)
            baseline = action(adapter,sample,fpn,back,state,motion,candidates[:0],relax_ids)
            singles = [action(adapter,sample,fpn,back,state,motion,i[None],relax_ids) for i in candidates]
            for arm in singles:
                arm["delta_loss"] = baseline["loss"] - arm["loss"]
            outcomes = [arm["delta_loss"] for arm in singles]
            scores["uniform_grid"] = [-i for i in range(len(candidates))]
            jointly = {}
            for name, ranking in scores.items():
                order = sorted(range(len(candidates)), key=lambda i:(-ranking[i],int(candidates[i])))
                read = candidates[order[:JOINT_K]]
                result = action(adapter,sample,fpn,back,state,motion,read,relax_ids)
                jointly[name] = dict(result, delta_loss=baseline["loss"]-result["loss"])
            rows.append(dict(frame=sample["frame"], jpeg_sha256=sample["jpeg_sha256"],
                             cheap_and_common_ms=cost, jpeg_decode_and_geometry_ms=sample["jpeg_decode_and_geometry_ms"],
                             camera_delta_low8=motion["camera_delta"].tolist(), candidate_ids=candidates.tolist(),
                             baseline=baseline, singles=singles, joint=jointly, online_scores=scores,
                             spearman={name:spearman(score,outcomes) for name,score in scores.items()}))
        if ordinal < len(samples)-1:
            fresh,back = forced_features(model,sample["pixels"],back,motion,fixed_prior_read)
            evidence = adapter.evidence(fresh[-1].flatten(2).transpose(1,2)[0,fixed_prior_read]).float()
            actions = torch.stack((torch.zeros_like(fixed_prior_read), fixed_prior_read),-1)
            state = adapter.solver.relax(adapter.solver.read(state,actions,evidence),relax_ids)
            age += 1
            age[fixed_prior_read] = 0
    return dict(scope="CPU FP32 mechanism pilot, not formal Gate 3 or AP",
                source="VisDrone-VID val 0268, four fixed consecutive frames",
                input_frames=[dict(frame=s["frame"],jpeg_sha256=s["jpeg_sha256"]) for s in samples],
                annotation_sha256=annotation,
                checkpoint=dict(e10_file=E10_FILE,t1_file=T1_FILE,t1_state=T1_STATE),
                visible_hw=list(DET_HW),padded_hw=list(first["pixels"].shape[-2:]),
                fixed_history_read_ids=fixed_prior_read.tolist(),fixed_followup_relax_nodes=n,
                fixed_followup_relax_steps=1,
                label="same historical decoder scaffold; loss(no Read + Relax) - loss(Read + same Relax)",
                scorer_inputs="Current low8 and historical registration for residual; committed tile age; fixed grid order. "
                              "No current HR features are available before selecting the action.",
                unavailable={"asil_conditional":"Actual sensor covariance/PSF and calibrated gate mapping not verified",
                             "maximum_variance":"No calibrated posterior on these real frames",
                             "learned_gate":"No independently train-only supervised rescue model"},
                timing_scope="CPU action measurements only; snapshot restoration separately itemized",
                frames=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e10",type=Path,required=True)
    p.add_argument("--t1",type=Path,required=True)
    p.add_argument("--vid-zip",type=Path,default=VID_VAL_ZIP)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    result=run(args)
    atomic_json(args.output,result)
    print(json.dumps([dict(frame=row["frame"],baseline=row["baseline"]["loss"],
                           joint={k:v["delta_loss"] for k,v in row["joint"].items()}) for row in result["frames"]]))


if __name__=="__main__":
    main()
