"""CPU Gate 3 pilot with genuine localized E10 V7 Read and frozen T1 Relax."""

import argparse
from collections import Counter
from contextlib import ExitStack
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
from torch.utils._python_dispatch import TorchDispatchMode
from torchvision.ops import box_iou

from project_config import DET_HW, VID_TRAIN_ZIP, VID_VAL_ZIP
from stage1.data import parse_annotations
from stage1b.data import file_sha256
from stage1b.fast.runner import atomic_json, state_sha
from v3.data import clip_boxes, eval_geometry, invert_boxes, prepare_rgb, transform_boxes, transform_target
from v6_snn_backbone.prod_model import _decode_stream_tree
from v6_snn_backbone.read_relax_model import FullReadP5
from v6_snn_backbone.smoke import clone_tree
from v6_snn_backbone.v61_runtime import postprocess_graph_candidates
from v6_snn_backbone.v62_loss import detection_loss
from v6_snn_backbone.v62_model import topk_static
from v6_snn_backbone.v62_reference import features_from_state
from v6_snn_backbone.v7_model import Model, registered_reference

SEQUENCE = "uav0000268_05773_v"
FRAMES = (490, 491, 492, 493)
CANDIDATES = 8
JOINT_K = 2
E10_FILE = "a1a85b7fbbf39dafb3d05b47d59be143b7224a3d507b93013b6ab01a0a03634e"
E10_STATE = "4cde19bf943843276b1b8e60e0d9cb9cb91da9edea290527ca7cb1a8aa537cf1"
T1_FILE = "02ec4467fd0c514cd87fe13ea033195600b8ab0f66e4ba9934ada3bdf9008942"
TRAIN_CLIPS = ("uav0000013_00000_v", "uav0000020_00406_v")
TRAIN_FRAMES = (10, 11, 12, 13)
FOLLOWUP = "one_all_nodes_jacobi_raster_v1"
SCORE_INPUTS = "registered_low8_max_residual_and_committed_age_v1"
LOSS_ATOL = 1e-6
T1_STATE = "81fa60aa3e16f86c8da1aeb2b02e8f63112618cfaa0c856d55c578e285fd3dee"


def ms(started):
    return (time.monotonic() - started) * 1000


def load_inputs(path, sequence, frames, split):
    root = f"VisDrone2019-VID-{split}"
    items = []
    with ZipFile(path) as archive:
        annotation = archive.read(f"{root}/annotations/{sequence}.txt")
        grouped = {frame: [] for frame in frames}
        for line in annotation.splitlines():
            if line.strip():
                frame, _, rest = line.split(b",", 2)
                if int(frame) in grouped:
                    grouped[int(frame)].append(rest)
        for frame in frames:
            jpeg = archive.read(f"{root}/sequences/{sequence}/{frame:07d}.jpg")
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
            items.append(dict(frame=frame, pixels=pixels, geometry=geo, rect=torch.tensor([geo.valid_rect],dtype=torch.float32),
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


def relaxed_raw(adapter, historical, back, motion, state, rect):
    features = features_from_state({"backbone": back})
    c2 = _decode_stream_tree(back["shallow"])["c2"]
    p3, p4, p5 = historical
    correction = adapter.readout(state.h).transpose(1, 2).reshape_as(p5)
    preds = adapter.detector.head.dense((p3, p4, p5 + correction), adapter.detector.phase_offset(c2))
    geometry_back = dict(back, camera_offset=motion["camera_offset"])
    return adapter.detector.readout(preds, features, rect, geometry_back)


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


def score_candidates(model, pixels, old, age, ids, posterior_callback=None):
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
    scores = dict(cheap_residual=residual.tolist(), age=stale)
    begun = time.monotonic()
    cheap = dict(age=tuple(stale), cheap_residual=tuple(scores["cheap_residual"]))
    if posterior_callback is not None:
        for name, field in (("current_low8",motion["cur8"]),("registered_low8",ref),
                            ("registered_coverage",covered.float())):
            cheap[name] = F.unfold(field,kernel_size=4,stride=4)[0,:,ids].T.numpy().copy()
        cheap["candidate_ids"] = tuple(ids.tolist())
    gains, variance, unavailable = asil_scores(cheap, posterior_callback)
    scores.update(asil_conditional=gains, maximum_variance=variance)
    return motion, scores, dict(motion_and_low8=motion_ms, cheap_residual=residual_ms, age=age_ms,
                                asil_scoring_and_callback_inclusive=None if unavailable else ms(begun)), unavailable


class TileOperationTiming(TorchDispatchMode):
    """Sample the real eager gathers/scatters without recomputing either."""
    def __init__(self, recorder, operations):
        self.recorder = recorder
        self.operations = operations

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        key = self.operations.get(func)
        if key is None:
            return func(*args, **(kwargs or {}))
        begun = time.monotonic()
        output = func(*args, **(kwargs or {}))
        self.recorder.milliseconds[key] += ms(begun)
        self.recorder.calls[key] += 1
        return output


class ReadTiming:
    """Timing taps on unchanged eager methods. RGB gather/pack is a fused operation."""
    def __init__(self, stack, model):
        self.milliseconds = Counter()
        self.calls = Counter()
        self.stem_inputs = []
        self.stack = stack
        shallow = model.shallow
        self.tap(shallow, "_cores", slot=lambda args: "rgb_crop_pack" if args[2] == 32 else "feature_core_pack")
        self.tap(shallow, "_addresses", "halo_addresses")
        self.tap(shallow, "_stage", "halo_stage_inclusive")
        self.tap(model, "_read_patches", "deep_feature_pack")
        self.tap(shallow, "_write_core", "cache_core_write")
        self.tap(model, "_write", "cache_memory_write")
        self.tap(model, "_commit_reference", "reference_commit")
        self.tap(model, "_readout", "nonlinear_attention")
        self.tap(shallow.stem, "forward", "nonlinear_stem", stem=True)
        for module in (shallow.stem_norm, shallow.down, shallow.down_norm,
                       model.c4_down, model.c4_norm, model.c5_down, model.c5_norm):
            self.tap(module, "forward", "nonlinear_down_and_norm")
        for module in (*shallow.blocks2, *shallow.blocks3, *model.c4_blocks, *model.c5_blocks):
            self.tap(module, "forward", "nonlinear_halo_blocks")

    def tap(self, obj, method, name=None, *, slot=None, stem=False):
        original = getattr(obj, method)
        def measured(*args, **kwargs):
            key = slot(args) if slot else name
            if stem:
                self.stem_inputs.append(list(args[0].shape))
            started = time.monotonic()
            if key == "rgb_crop_pack":
                with TileOperationTiming(self, {torch.ops.aten.gather.default: "rgb_indexed_crop"}):
                    out = original(*args, **kwargs)
            elif key == "halo_stage_inclusive":
                operations = {torch.ops.aten.gather.default: "halo_gather",
                              torch.ops.aten.scatter.src: "halo_cache_scatter"}
                with TileOperationTiming(self, operations):
                    out = original(*args, **kwargs)
            else:
                out = original(*args, **kwargs)
            self.milliseconds[key] += ms(started)
            self.calls[key] += 1
            return out
        self.stack.enter_context(patch.object(obj, method, measured))


def asil_scores(cheap, callback):
    """Request only pre-action low8/age. Callback must supply the conditional P, H and R.
    The real replay payload has canonical IDs, same-tile current and registered
    4x4 low8 blocks, coverage masks, residuals and age. It contains no target or HR.

    Each row expects PSD P=Cov(latent|cheap), H=[measurement, latent] and
    independent positive-definite R. Units and operator identity belong to caller.
    """
    if callback is None:
        return None, None, "No real pre-action posterior/operator/noise callback is configured"
    covariance, operator, noise = [np.asarray(value, dtype=float) for value in callback(cheap)]
    if covariance.ndim != 3 or operator.ndim != 3 or noise.ndim != 3:
        raise ValueError("Expected batched covariance, observation operator and noise matrices")
    n, d, other = covariance.shape
    m = operator.shape[1]
    if (n != len(cheap["age"]) or d != other or min(m,d) < 1 or operator.shape != (n,m,d)
            or noise.shape != (n,m,m) or not all(np.isfinite(x).all() for x in (covariance,operator,noise))
            or not np.allclose(covariance,covariance.transpose(0,2,1))
            or not np.allclose(noise,noise.transpose(0,2,1))
            or np.min(np.linalg.eigvalsh(covariance)) < -1e-10
            or np.min(np.linalg.eigvalsh(noise)) <= 0):
        raise ValueError("Invalid finite PSD conditional covariance, operator, or positive noise")
    ph = covariance @ operator.transpose(0,2,1)
    gains = np.trace(ph @ np.linalg.solve(operator @ ph + noise, ph.transpose(0,2,1)), axis1=1, axis2=2)
    return gains.tolist(), np.diagonal(covariance,axis1=1,axis2=2).max(axis=1).tolist(), None


def target_overlap(raw, sample, original_box, label):
    gt = torch.as_tensor(original_box, dtype=torch.float32).reshape(1,4)
    geo = sample["geometry"]
    rect = sample["rect"]
    best = dict(raw=0., scored=0.)
    for level in raw:
        xy, d = level["points"][0], level["box"][0]
        decoded = clip_boxes(torch.cat((xy-d[:,:2], xy+d[:,2:]),1), geo.valid_rect)
        legal = level["valid"][0] & decoded.isfinite().all(1) & (decoded[:,2:]>decoded[:,:2]).all(1)
        score = level["cls"][0,:,label-1].float().sigmoid()
        legal &= score.isfinite()
        if legal.any():
            matches = box_iou(gt, invert_boxes(decoded[legal],geo))[0]
            best["raw"] = max(best["raw"],float(matches.max()))
            use = score[legal] > .01
            if use.any():
                best["scored"] = max(best["scored"],float(matches[use].max()))
    final = postprocess_graph_candidates(topk_static(raw,rect),geo)
    boxes = final["boxes"][final["labels"]==label]
    best["final"] = float(box_iou(gt,boxes).max()) if len(boxes) else 0.
    return best


def action(adapter, sample, historical, old_back, old_state, motion, read_ids, relax_ids, target=None):
    started = time.monotonic()
    back = clone_tree(old_back)
    state = frozen_state(old_state)
    restore = ms(started)
    counts, timings, stem_calls = {}, {}, []
    started = time.monotonic()
    if len(read_ids):
        with ExitStack() as stack:
            tap = ReadTiming(stack, adapter.detector)
            inner = time.monotonic()
            features, _ = forced_features(adapter.detector,sample["pixels"],back,motion,read_ids)
            timings["v7_refresh_inclusive"] = ms(inner)
        timings.update(tap.milliseconds)
        if tap.calls["rgb_indexed_crop"] != 1 or not tap.calls["halo_cache_scatter"]:
            raise RuntimeError("Real CPU local crop/cache write instrumentation did not fire")
        timings["rgb_address_and_layout_plus_instrumentation"] = (
            timings["rgb_crop_pack"] - timings["rgb_indexed_crop"])
        counts, stem_calls = dict(tap.calls), tap.stem_inputs
        inner = time.monotonic()
        c5 = features[-1].flatten(2).transpose(1, 2)[0, read_ids]
        actions = torch.stack((torch.zeros_like(read_ids),read_ids),-1)
        timings["evidence_pack"] = ms(inner)
        inner = time.monotonic()
        evidence = adapter.evidence(c5).float()
        timings["evidence_projection"] = ms(inner)
        inner = time.monotonic()
        state = adapter.solver.read(state, actions, evidence)
        timings["solver_evidence_writeback"] = ms(inner)
    read_ms = ms(started) if len(read_ids) else 0.
    expected = [[len(read_ids),3,32,32]] if len(read_ids) else []
    if stem_calls != expected:
        raise RuntimeError(f"Unexpected nonlinear HR stem input: {stem_calls}")
    if int((state.b_version != old_state.b_version).sum()) != len(read_ids):
        raise RuntimeError("Read changed the wrong evidence rows")
    started = time.monotonic()
    state = adapter.solver.relax(state, relax_ids)
    relax_ms = ms(started)
    started = time.monotonic()
    raw = relaxed_raw(adapter,historical,old_back,motion,state,sample["rect"])
    loss = float(detection_loss(raw,sample["targets"],sample["rect"])[0])
    output_ms = ms(started)
    if not np.isfinite(loss):
        raise RuntimeError("Nonfinite intervention loss")
    overlap = None if target is None else target_overlap(raw,sample,*target)
    return dict(loss=loss, target_same_class_max_iou=overlap,
                read_ids=read_ids.tolist(), actual_read=len(read_ids),
                actual_relax=len(relax_ids), stem_inputs=stem_calls,
                timing_cpu_ms=dict(restore=restore, read=read_ms, relax=relax_ms, decode_loss=output_ms,
                                   read_breakdown=timings), read_operation_calls=counts)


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


def replay_clip(adapter, samples, sequence, learned=None, posterior_callback=None):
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
        motion,scores,cost,asil_unavailable = score_candidates(
            model,sample["pixels"],back,age,candidates,posterior_callback=posterior_callback if ordinal >= 2 else None)
        if ordinal >= 2:
            learned_started = time.monotonic()
            scores["learned_gate"] = None if learned is None else (
                (score_matrix(scores) - learned["mean"])/learned["std"] @ learned["weights"]
                + learned["intercept"]).tolist()
            cost["learned_gate"] = None if learned is None else ms(learned_started)
            uniform_started = time.monotonic()
            scores["uniform_grid"] = [-i for i in range(len(candidates))]
            cost["uniform_grid"] = ms(uniform_started)
            snapshot = f"{sequence}/{sample['frame']}/fixed-prior-v1"

            old_features = features_from_state({"backbone":back})
            started = time.monotonic()
            fpn = model.fpn(_decode_stream_tree(back["shallow"])["c2"],old_features)
            cost["historical_fpn"] = ms(started)
            baseline = action(adapter,sample,fpn,back,state,motion,candidates[:0],relax_ids)
            singles = [action(adapter,sample,fpn,back,state,motion,i[None],relax_ids) for i in candidates]
            for arm in singles:
                arm["delta_loss"] = baseline["loss"] - arm["loss"]
            outcomes = [arm["delta_loss"] for arm in singles]
            rankings = {key: value for key,value in scores.items() if value is not None}
            jointly = {}
            for name, ranking in {**rankings, "singleton_oracle_reference":outcomes}.items():
                order = sorted(range(len(candidates)), key=lambda i:(-ranking[i],int(candidates[i])))
                read = candidates[order[:JOINT_K]]
                result = action(adapter,sample,fpn,back,state,motion,read,relax_ids)
                delta = baseline["loss"]-result["loss"]
                action_ms = sum(result["timing_cpu_ms"][key] for key in ("read","relax","decode_loss"))
                jointly[name] = dict(result, delta_loss=delta, action_ms=action_ms,
                                     strategy_scoring_ms=cost.get(
                                         "asil_scoring_and_callback_inclusive" if name in
                                         ("asil_conditional","maximum_variance") else name),
                                     common_motion_low8_ms=cost["motion_and_low8"],
                                     restore_ms=result["timing_cpu_ms"]["restore"],
                                     snapshot_id=snapshot,
                                     K_read=JOINT_K, K_relax=n, followup_plan_id=FOLLOWUP)
            repeated = action(adapter,sample,fpn,back,state,motion,candidates[:0],relax_ids)
            restore_exact = repeated["loss"] == baseline["loss"]
            if not restore_exact:
                raise RuntimeError("No-Read loss changed after independent interventions")
            oracle = jointly["singleton_oracle_reference"]["delta_loss"]
            for name, row in jointly.items():
                row["capture_vs_singleton_reference"] = row["delta_loss"]/oracle if oracle > LOSS_ATOL else None
            for i, arm in enumerate(singles):
                tile = int(candidates[i])
                width = sample["pixels"].shape[-1]//32
                x,y = tile%width*32,tile//width*32
                arm.update(snapshot_id=snapshot, sequence_id=sequence, frame_id=sample["frame"],
                           candidate_id=tile, candidate_support_xyxy=[x,y,x+32,y+32],
                           checkpoint={"e10":E10_FILE,"t1":T1_FILE}, score_inputs_version=SCORE_INPUTS,
                           scores={name:None if values is None else values[i] for name,values in scores.items()},
                           score_G=None if scores["asil_conditional"] is None else scores["asil_conditional"][i],
                           score_variance=None if scores["maximum_variance"] is None else scores["maximum_variance"][i],
                           score_age=scores["age"][i], score_residual=scores["cheap_residual"][i],
                           score_learned=None if scores["learned_gate"] is None else scores["learned_gate"][i],
                           loss_no_read_after_followup=baseline["loss"],
                           loss_read_after_followup=arm["loss"], read_cost_ms=arm["timing_cpu_ms"]["read"],
                           followup_plan_id=FOLLOWUP, restore_check="exact repeated no-Read loss")
            rows.append(dict(frame=sample["frame"], sequence=sequence, snapshot_id=snapshot,
                             jpeg_sha256=sample["jpeg_sha256"], cheap_and_common_ms=cost,
                             jpeg_decode_and_geometry_ms=sample["jpeg_decode_and_geometry_ms"],
                             camera_delta_low8=motion["camera_delta"].tolist(), candidate_ids=candidates.tolist(),
                             baseline=baseline, singles=singles, joint=jointly, online_scores=scores,
                             asil_unavailable=asil_unavailable, restore_no_read_exact=restore_exact,
                             status="INCONCLUSIVE" if abs(oracle) <= LOSS_ATOL else "observed",
                             spearman={name:None if score is None else spearman(score,outcomes)
                                       for name,score in scores.items()}))
        if ordinal < len(samples)-1:
            fresh,back = forced_features(model,sample["pixels"],back,motion,fixed_prior_read)
            evidence = adapter.evidence(fresh[-1].flatten(2).transpose(1,2)[0,fixed_prior_read]).float()
            actions = torch.stack((torch.zeros_like(fixed_prior_read), fixed_prior_read),-1)
            state = adapter.solver.relax(adapter.solver.read(state,actions,evidence),relax_ids)
            age += 1
            age[fixed_prior_read] = 0
    meta = dict(sequence=sequence, input_frames=[dict(frame=s["frame"],jpeg_sha256=s["jpeg_sha256"]) for s in samples],
                visible_hw=list(DET_HW), padded_hw=list(first["pixels"].shape[-2:]),
                fixed_history_read_ids=fixed_prior_read.tolist(), fixed_followup_relax_nodes=n)
    return rows, meta


def score_matrix(scores):
    return np.stack((scores["cheap_residual"],scores["age"]), axis=1)


def fit_gate(rows):
    x = np.vstack([score_matrix(row["online_scores"]) for row in rows])
    y = np.asarray([candidate["delta_loss"] for row in rows for candidate in row["singles"]])
    mean, std = x.mean(0), x.std(0)
    std[std == 0] = 1.
    x = (x-mean)/std
    # Frozen, untuned ridge; no validation labels or features in the fit.
    w = np.linalg.solve(x.T@x + np.eye(x.shape[1]), x.T@(y-y.mean()))
    return dict(mean=mean, std=std, weights=w, intercept=float(y.mean()), samples=len(y),
                target_nonzero=int(np.count_nonzero(np.abs(y)>LOSS_ATOL)))


@torch.no_grad()
def run_target_oracle(args):
    torch.set_num_threads(4)
    frames = (853,854,855,856)
    samples, annotation = load_inputs(args.vid_zip, SEQUENCE, frames, "val")
    target = ([2232.,780.,2281.,813.],4)  # documented offline 0268/f856/GT8
    last = samples[-1]
    if last["jpeg_sha256"] != "e971eadaf3e242474f2fadaa28d29798fa1b4d7c041cd7057145dec2d3b8d102":
        raise ValueError("Previously locked case frame hash changed")
    bbox = transform_boxes(torch.as_tensor([target[0]]),last["geometry"])
    gt = last["targets"][0]
    if not ((gt["labels"] == target[1]) & torch.isclose(gt["boxes"],bbox).all(1)).any():
        raise ValueError("Previously locked case GT no longer matches source annotation")
    first = samples[0]
    adapter = load_models(args.e10,args.t1,first["pixels"].shape[-2:])
    model = adapter.detector
    init, back, _ = model.step(first["pixels"],return_features=True,valid_rects=first["rect"])
    state = adapter.solver.cold(adapter.evidence(init[-1].flatten(2).transpose(1,2)).float())
    h,w = init[-1].shape[-2:]
    n = adapter.solver.nodes
    relax_ids = torch.stack((torch.zeros(n,dtype=torch.long),torch.arange(n)), -1)
    state = adapter.solver.relax(state,relax_ids)
    fixed = tile_ids(first["rect"],h,w)[::2][:JOINT_K]
    for sample in samples[1:-1]:
        motion = model.fast_step(sample["pixels"],{"backbone":back})
        fresh,back = forced_features(model,sample["pixels"],back,motion,fixed)
        evidence = adapter.evidence(fresh[-1].flatten(2).transpose(1,2)[0,fixed]).float()
        state = adapter.solver.relax(adapter.solver.read(
            state,torch.stack((torch.zeros_like(fixed),fixed),-1),evidence),relax_ids)
    motion = model.fast_step(last["pixels"],{"backbone":back})
    historical = model.fpn(_decode_stream_tree(back["shallow"])["c2"],
                           features_from_state({"backbone":back}))
    center = (bbox[0,:2]+bbox[0,2:])*.5
    tx,ty = (center/32).floor().long().tolist()
    assert 0<=tx<w and 0<=ty<h
    prefer_left = (center[0] % 32 < 16 and tx > 0) or tx == w-1
    other_x = tx - 1 if prefer_left else tx + 1
    reads = (torch.tensor([],dtype=torch.long),torch.tensor([ty*w+tx]),
             torch.tensor([ty*w+tx,ty*w+other_x]))
    trials = [action(adapter,last,historical,back,state,motion,ids,relax_ids,target) for ids in reads]
    baseline = trials[0]
    repeated = action(adapter,last,historical,back,state,motion,reads[0],relax_ids,target)
    if repeated["loss"] != baseline["loss"] or repeated["target_same_class_max_iou"] != baseline["target_same_class_max_iou"]:
        raise RuntimeError("Targeted probe restoration mismatch")
    for ix, row in enumerate(trials):
        row.update(name=("no_read","center_read","center_and_horizontal_neighbor_read")[ix],
                   delta_loss=baseline["loss"]-row["loss"], restore_check="exact repeated no-Read loss and target IoU")
    return dict(scope="Offline diagnostic, GT-selected Read only; never used in gate fit or scores",
                sequence_id=SEQUENCE, frames=[dict(frame=f["frame"],jpeg_sha256=f["jpeg_sha256"]) for f in samples],
                annotation_sha256=annotation, gt_id=8, class_id=target[1], gt_xyxy=target[0],
                model_xyxy=bbox[0].tolist(), center_tile_xy=[tx,ty],
                checkpoint=dict(e10_file=E10_FILE,t1_file=T1_FILE,t1_state=T1_STATE),
                historical_ids=fixed.tolist(), relax_nodes=n, followup_plan_id=FOLLOWUP,
                geometry=dict(visible_hw=last["geometry"].visible_hw,padded_hw=last["geometry"].padded_hw),
                overlap_scope="Raw considers a legal box as available for the queried class when its score is finite; scored requires >0.01; final uses the frozen decoder and original coords.",
                archived_reference=dict(f856_gt8_e10_dense=.813269680467638,f856_gt8_e10_event=.72545653022519,
                    caveat="Archive is full production context. Pilot has short fixed history and E10+T1 decoder."),
                trials=trials)


@torch.no_grad()
def run(args, posterior_callback=None):
    torch.set_num_threads(4)
    samples, annotation = load_inputs(args.vid_zip, SEQUENCE, FRAMES, "val")
    adapter = load_models(args.e10,args.t1,samples[0]["pixels"].shape[-2:])
    train_rows, train_clips, learned = [], [], None
    if args.learned_gate:
        for seq in TRAIN_CLIPS:
            if seq.split("_")[0] == SEQUENCE.split("_")[0]:
                raise ValueError("Train and validation video families intersect")
            clip, train_ann = load_inputs(args.train_zip, seq, TRAIN_FRAMES, "train")
            labels, meta = replay_clip(adapter, clip, seq)
            train_rows.extend(labels)
            train_clips.append(dict(meta, annotation_sha256=train_ann))
        train_jpeg = {f["jpeg_sha256"] for clip in train_clips for f in clip["input_frames"]}
        if train_jpeg.intersection(sample["jpeg_sha256"] for sample in samples):
            raise ValueError("Identical JPEG in train and validation pilot")
        learned = fit_gate(train_rows)
    rows, meta = replay_clip(adapter, samples, SEQUENCE, learned, posterior_callback)
    return dict(scope="CPU FP32 mechanism and schema pilot; no formal Gate 3, AP, confidence interval, or same-time deployment assessment",
                status="INCONCLUSIVE", oracle_abs_threshold=LOSS_ATOL,
                status_reason="Two held-out interventions within a single validation video cannot support inference; per-snapshot flags also report near-zero reference gain.",
                validation=dict(meta, annotation_sha256=annotation),
                checkpoint=dict(e10_file=E10_FILE,t1_file=T1_FILE,t1_state=T1_STATE),
                fixed_followup_relax_steps=1, followup_plan_id=FOLLOWUP, score_inputs_version=SCORE_INPUTS,
                label="same historical decoder scaffold; loss(no Read + Relax) - loss(Read + same Relax)",
                learned_gate=None if learned is None else {
                    key:value.tolist() if isinstance(value,np.ndarray) else value for key,value in learned.items()},
                train=dict(clips=train_clips, frames=train_rows,
                           leakage_check=None if learned is None else "Disjoint official split, video family prefixes, and sampled JPEG SHA; fit consumes only train label and pre-action feature rows.",
                           method=None if learned is None else "Uncalibrated ridge (lambda=1) over registered low8 residual and age; offline train clips only."),
                timing_scope={
                    "read":"Inclusive CPU time, including timestamp taps, cache refresh, packing and T1 evidence write",
                    "v7_refresh_inclusive":"Inside read. Actual unchanged forced V7 step; includes shallow/deep routing and all V7 timing taps",
                    "rgb_crop_pack":"Inclusive fused raw RGB tile address/gather/layout path. rgb_indexed_crop measures its actual aten gather; remainder includes address/layout/instrumentation, not an independent kernel.",
                    "feature_core_pack_deep_feature_pack_evidence_pack":"Explicit feature packs and T1 evidence/action index gather; RGB crop measured separately",
                    "halo_stage_inclusive":"Nested in refresh. Includes inline halo gathers/cache scatters and measured halo addresses and nonlinear halo blocks. Do not sum parent and child.",
                    "nonlinear":"Timed stem, norm/down projection, halo blocks and attention methods; T1 projection separately timed",
                    "cache_writes":"Named core/memory write and reference commit; inline halo_cache_scatter is nested under halo_stage_inclusive; solver_evidence_writeback measured separately",
                    "relax":"Independent fixed all-node solver microbatch, exclusive of Read, restore, and loss",
                    "cost_limits":"Instrumented CPU envelope with no GPU or deployment timing, no same-time cohorts and no physical peak-memory accounting"},
                cost_curve=cost_curve(rows), frames=rows)


def cost_curve(rows):
    measurements = {}
    for row in rows:
        for run in (row["baseline"], *row["singles"], *row["joint"].values()):
            times = run["timing_cpu_ms"]
            batch = run["actual_read"]
            for name, value in {**times["read_breakdown"], **{
                    key:times[key] for key in ("read","relax","restore","decode_loss")}}.items():
                measurements.setdefault((batch,name), []).append(value)
    report = []
    for (batch,name), values in sorted(measurements.items()):
        p50,p95,p99 = np.percentile(values,[50,95,99]).tolist()
        report.append(dict(action=name, batch_K=batch, valid_count=batch, precision="FP32",
                           shape=[batch,3,32,32] if name.startswith("rgb") or name == "nonlinear_stem" else None,
                           halo=1 if name in ("halo_gather","halo_cache_scatter","halo_stage_inclusive") else None,
                           device="cpu", p50_ms=p50,p95_ms=p95,p99_ms=p99,
                           peak_memory=None,repeats=len(values)))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e10",type=Path,required=True)
    p.add_argument("--t1",type=Path,required=True)
    p.add_argument("--vid-zip",type=Path,default=VID_VAL_ZIP)
    p.add_argument("--train-zip",type=Path,default=VID_TRAIN_ZIP)
    p.add_argument("--learned-gate",action="store_true")
    p.add_argument("--target-oracle",action="store_true",help="Offline documented 0268/f856/GT8 intervention")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    if args.target_oracle:
        if args.learned_gate:
            p.error("Targeted oracle is separate from learned fitting and validation")
        result=run_target_oracle(args)
        atomic_json(args.output,result)
        print(json.dumps([{key:row[key] for key in ("name","target_same_class_max_iou","delta_loss")}
                          for row in result["trials"]]))
        return
    result=run(args)
    atomic_json(args.output,result)
    print(json.dumps([dict(frame=row["frame"],baseline=row["baseline"]["loss"],
                           joint={k:v["delta_loss"] for k,v in row["joint"].items()}) for row in result["frames"]]))


if __name__=="__main__":
    main()
