"""Fixed CPU checks of T1 weights and Read/no-Read, with no optimizer."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from project_config import SEED, VID_TRAIN_ZIP
from stage1.data import parse_annotations
from stage1b.data import file_sha256
from stage1b.fast.runner import atomic_json, state_sha
from v3.data import Augmentation, geometry_from_parameters, prepare_rgb, transform_target
from v6_snn_backbone.read_relax_model import FullReadP5
from v6_snn_backbone.v62_loss import detection_loss
from v6_snn_backbone.v7_model import Model

E10_STATE = "4cde19bf943843276b1b8e60e0d9cb9cb91da9edea290527ca7cb1a8aa537cf1"
SEQUENCES = ("uav0000013_00000_v", "uav0000079_00480_v")
FRAMES = (1, 2, 3, 4)
GROUPS = ("evidence", "readout", "solver.edge_logits", "solver.channel_gain")


def load_samples(path, canvas):
    prefix = "VisDrone2019-VID-train"
    samples, manifest = [], []
    with ZipFile(path) as archive:
        labels = {seq: {frame: [] for frame in FRAMES} for seq in SEQUENCES}
        for seq in SEQUENCES:
            for line in archive.read(f"{prefix}/annotations/{seq}.txt").splitlines():
                if line.strip():
                    frame, _, rest = line.split(b",", 2)
                    if int(frame) in FRAMES:
                        labels[seq][int(frame)].append(rest)
        for frame in FRAMES:
            images, rects, targets = [], [], []
            for seq in SEQUENCES:
                content = archive.read(f"{prefix}/sequences/{seq}/{frame:07d}.jpg")
                manifest.append(dict(sequence=seq, frame=frame, sha256=hashlib.sha256(content).hexdigest()))
                with Image.open(BytesIO(content)) as image:
                    rgb = np.asarray(image.convert("RGB")).copy()
                h, w = rgb.shape[:2]
                geo = geometry_from_parameters((h, w), canvas,
                                               Augmentation((w//8, h//8, w-w//8, h-h//8)))
                rows = parse_annotations(b"\n".join(labels[seq][frame]), w, h)
                target = dict(original_hw=(h,w),
                              boxes=torch.tensor([r.xyxy for r in rows if not r.ignore],
                                                 dtype=torch.float32).reshape(-1,4),
                              labels=torch.tensor([r.category_id for r in rows if not r.ignore],
                                                  dtype=torch.long),
                              ignore_boxes=torch.tensor([r.xyxy for r in rows if r.ignore],
                                                        dtype=torch.float32).reshape(-1,4))
                images.append(prepare_rgb(torch.from_numpy(rgb), geo))
                rects.append(geo.valid_rect)
                targets.append(transform_target(target, geo))
            samples.append((torch.cat(images), torch.tensor(rects, dtype=torch.float32), targets))
    return samples, manifest


def tensor_groups(model):
    return {name: param for name, param in model.named_parameters() if param.requires_grad}


def describe_gradient(tensor):
    if tensor is None:
        return dict(status="grad_none", l2=None)
    if not tensor.isfinite().all():
        return dict(status="nonfinite", l2=None)
    return dict(status="finite_nonzero" if tensor.count_nonzero() else "all_zero",
                l2=float(tensor.double().norm()))


def summarize_gradients(params):
    return {group: {name: describe_gradient(param.grad) for name, param in params.items()
                    if name == group or name.startswith(group + ".")} for group in GROUPS}


def same_raw(left, right):
    return all(torch.equal(a[k], b[k]) for a, b in zip(left, right, strict=True)
               for k in a if torch.is_tensor(a[k]))


def gradient_checks(model, samples):
    params = tensor_groups(model)
    original = state_sha(model.state_dict())
    report = {}
    for label, clip in (("cold_one", samples[:1]), ("warm_four", samples)):
        model.zero_grad(set_to_none=True)
        state = None
        for image, rects, targets in clip:
            raw, state = model(image, rects, state)
            if state.b_version.max() == 1:
                first_b = state.b
        loss, stats = detection_loss(raw, targets, rects)
        across_time = None
        if len(clip) > 1:
            across_time, = torch.autograd.grad(loss, first_b, retain_graph=True)
        loss.backward()
        report[label] = dict(loss=float(loss.detach()), positive_points=stats[:,0].tolist(),
                             groups=summarize_gradients(params),
                             final_loss_to_first_evidence=describe_gradient(across_time))
        assert all(p.grad is None for p in model.detector.parameters())
    cold = report["cold_one"]["groups"]
    warm = report["warm_four"]["groups"]
    assert all(t["status"] in ("all_zero","grad_none")
               for g in ("solver.edge_logits","solver.channel_gain") for t in cold[g].values())
    assert all(t["status"] == "finite_nonzero" for g in GROUPS for t in warm[g].values())
    assert report["warm_four"]["final_loss_to_first_evidence"]["status"] == "finite_nonzero"
    assert state_sha(model.state_dict()) == original
    report["model_state_sha256_after"] = original
    return report


@torch.no_grad()
def contract_checks(model, samples):
    image, rect, _ = samples[0]
    visual = model.encode_visual(image, rect)
    bypass, _ = model(image, rect, enabled=False)
    original, _, _ = model.detector.step(image, valid_rects=rect)
    assert same_raw(bypass, original)
    first, shared = model.from_visual(visual, rect)
    first_direct, _ = model(image, rect)
    assert same_raw(first, first_direct)
    assert shared.b_version.eq(1).all()
    image, rect, _ = samples[1]
    visual = model.encode_visual(image, rect)
    try:
        model.from_visual(visual, rect, read=False)
    except ValueError:
        pass
    else:
        raise AssertionError("No-Read unexpectedly accepted an empty history")
    scan = {}
    for read in (True,False):
        audits = []
        def audit(event, payload):
            if event == "readout":
                audits.append((payload["read_nodes"],payload["relax_nodes"]))
        raw, updated = model.from_visual(visual, rect, shared, read=read, audit=audit)
        scan[read] = raw, updated, audits
    read_raw, read_state, read_audit = scan[True]
    no_raw, no_state, no_audit = scan[False]
    assert no_state.b is shared.b and no_state.b_version is shared.b_version
    assert shared.b_version.eq(1).all() and read_state.b_version.eq(2).all()
    assert shared.graph_version == read_state.graph_version == no_state.graph_version
    assert read_audit == [(model.solver.nodes, model.solver.nodes)]
    assert no_audit == [(0, model.solver.nodes)]
    assert torch.equal(read_state.consumed_aggregate_version,no_state.consumed_aggregate_version)
    assert torch.equal(no_state.consumed_b_version,shared.b_version)
    assert torch.equal(no_state.h, model.solver.relax(shared, torch.cartesian_prod(
        torch.arange(len(image)), torch.arange(model.solver.nodes))).h)
    assert not torch.equal(read_state.b, no_state.b)
    assert all(same_raw((a,), (b,)) for a,b in zip(read_raw[:2],no_raw[:2],strict=True))
    return dict(bypass_bitwise=True, first_frame_split_bitwise=True, first_frame_version=1,
                no_read_empty_rejected=True, no_read_preserved_b_and_version=True,
                identical_relax_count=True, graph_version_unchanged=True,
                p3_p4_raw_bitwise=True, p5_cls_max_abs_diff=float(
                    (read_raw[2]["cls"]-no_raw[2]["cls"]).abs().max()),
                read_nodes=read_audit[0][0], no_read_nodes=no_audit[0][0],
                relax_nodes_per_lane=read_audit[0][1])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e10", type=Path, required=True)
    parser.add_argument("--e10-sha256", required=True)
    parser.add_argument("--t1", type=Path, required=True)
    parser.add_argument("--t1-receipt", type=Path, required=True)
    parser.add_argument("--vid-zip", type=Path, default=VID_TRAIN_ZIP)
    parser.add_argument("--output", type=Path, required=True)
    args=parser.parse_args()
    torch.set_num_threads(4)
    receipt=json.loads(args.t1_receipt.read_bytes())
    if (file_sha256(args.e10)!=args.e10_sha256
            or file_sha256(args.t1)!=receipt["checkpoint_sha256"]
            or receipt["identity"]["state_sha256"]!=E10_STATE
            or receipt["status"]!="passed" or receipt["updates"]!=100):
        raise ValueError("Checkpoint or committed T1 identity mismatch")
    e10=torch.load(args.e10,map_location="cpu",weights_only=True)
    t1=torch.load(args.t1,map_location="cpu",weights_only=True)
    canvas=tuple(receipt["identity"]["canvas"])
    if (e10["epoch"]!=10 or state_sha(e10["model"])!=E10_STATE
            or t1["v7_state_sha256"]!=E10_STATE or t1["updates"]!=100
            or tuple(t1["canvas"])!=canvas or state_sha(t1["model"])!=receipt["trained_state_sha256"]):
        raise ValueError("E10 or T1 tensor identity mismatch")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Choose a fresh audit directory")
    args.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(SEED)
    detector=Model()
    detector.load_state_dict(e10["model"],strict=True)
    model=FullReadP5(detector,canvas,relax_steps=1).train()
    initial={name:p.detach().clone() for name,p in tensor_groups(model).items()}
    initial_sha=state_sha(initial)
    history=dict(recorded_initial_sha256=receipt["initial_trainable_sha256"],
                 reconstructed_initial_sha256=initial_sha,
                 verified=initial_sha==receipt["initial_trainable_sha256"])
    if history["verified"]:
        history["groups_l2"]={group:float(sum((t1["model"][key]-value).double().square().sum()
                                   for key,value in initial.items()
                                   if key==group or key.startswith(group+"." )).sqrt()) for group in GROUPS}
    else:
        history["note"]="历史分组参数差分无法核验"
    missing, unexpected=model.load_state_dict(t1["model"],strict=False)
    if unexpected or set(missing)!={f"detector.{key}" for key in detector.state_dict()}:
        raise ValueError("T1 state must contain exactly the new adapter, evidence and solver tensors")
    if state_sha(tensor_groups(model))!=receipt["trained_state_sha256"]:
        raise ValueError("Loaded T1 state differs from committed state")
    samples, manifest=load_samples(args.vid_zip,canvas)
    original=state_sha(model.state_dict())
    identity=dict(e10_file_sha256=args.e10_sha256,e10_state_sha256=E10_STATE,
                  t1_file_sha256=receipt["checkpoint_sha256"],t1_state_sha256=receipt["trained_state_sha256"],
                  canvas=list(canvas),device="CPU",precision="FP32",relax_steps=1,frames=manifest,
                  model_state_sha256_before=original)
    gradients=gradient_checks(model,samples)
    contracts=contract_checks(model,samples)
    assert state_sha(model.state_dict())==original and state_sha(detector.state_dict())==E10_STATE
    atomic_json(args.output/"gradient_audit.json",dict(identity=identity,history=history,**gradients))
    atomic_json(args.output/"contract_checks.json",dict(identity=identity,checks=contracts,
                                                        model_sha256_unchanged=True))
    print(json.dumps(dict(history=history,contracts=contracts,output=str(args.output)),ensure_ascii=False))


if __name__=="__main__":
    main()
