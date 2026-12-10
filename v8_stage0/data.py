"""Create the fixed Stage 0 local-query corpus from the official VID train ZIP."""
import argparse
from collections import Counter
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from project_config import VID_TRAIN_ZIP


SEED = 215
COUNTS = {"train": 4096, "val": 2048}
JITTERS = ("J4", "J8")
ROOT = "VisDrone2019-VID-train"
POINTS = (320, 640)
BOX_NAMES = ("x1", "y1", "x2", "y2")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for contents in iter(lambda: file.read(1 << 20), b""):
            digest.update(contents)
    return digest.hexdigest()


def index(archive):
    videos, totals = {}, Counter()
    members = set(archive.namelist())
    for path in sorted(members):
        if not path.startswith(f"{ROOT}/annotations/") or not path.endswith(".txt"):
            continue
        video = Path(path).stem
        rows = np.loadtxt(BytesIO(archive.read(path)), delimiter=",", ndmin=2, dtype=np.int32,
                          usecols=tuple(range(10)))
        native_wh = rows[:, 4:6]
        eligible = ((native_wh > 0).all(1) & (rows[:, 6] > 0) & (rows[:, 7] >= 1) &
                    (rows[:, 7] <= 10) & (native_wh.max(1) >= 6) & (native_wh.max(1) <= 20))
        eligible_frames = set(rows[eligible, 0].tolist())
        original_index = np.arange(len(rows))
        rows = np.column_stack((rows, original_index, eligible)).astype(np.int32)
        rows = rows[np.argsort(rows[:, 0], kind="stable")]
        frames = {}
        for chunk in np.split(rows, np.flatnonzero(np.diff(rows[:, 0])) + 1):
            if not len(chunk) or int(chunk[0, 0]) not in eligible_frames:
                continue
            frame = int(chunk[0, 0])
            image = f"{ROOT}/sequences/{video}/{frame:07d}.jpg"
            if image not in members:
                raise ValueError(f"Missing official source frame: {image}")
            frames[frame] = (image, chunk)
        if frames:
            family = video.split("_", 1)[0]
            videos[video] = (family, frames)
            totals[family] += int(eligible.sum())
    return videos, totals


def split_families(totals):
    rng = np.random.default_rng(SEED)
    ordered = sorted(totals, key=lambda family: (-totals[family], family))
    val = {str(rng.choice(ordered[i:i+3])) for i in range(0, len(ordered), 3)}
    return {"train": set(ordered) - val, "val": val}


def bbox(center, wh):
    return np.r_[center - wh / np.float32(2), center + wh / np.float32(2)].astype(np.float32)


def windows(center, wh):
    fine_wh = np.maximum(np.float32(16), np.float32(2) * wh)
    return bbox(center, wh), bbox(center, fine_wh), bbox(center, np.float32(2) * fine_wh)


def overlap(a, b):
    return np.maximum(0, np.minimum(a[..., 2:], b[..., 2:])
                      - np.maximum(a[..., :2], b[..., :2])).prod(axis=-1)


def fields(prefix, box):
    return dict(zip((prefix + key for key in BOX_NAMES), box, strict=True))


def prepare_shapes(rows, width, height):
    boxes = rows[:, 2:6].astype(np.float32)
    boxes[:, 2:] += boxes[:, :2]
    native = np.asarray([0, 0, width, height], dtype=np.float32)
    centers = (boxes[:, :2] + boxes[:, 2:]) / np.float32(2)
    valid_box = (boxes[:, 2:] > boxes[:, :2]).all(1) & (overlap(boxes, native) > 0)
    legal = (valid_box & (rows[:, 6] > 0) & (rows[:, 7] >= 1) & (rows[:, 7] <= 10) &
             (centers >= native[:2]).all(1) & (centers < native[2:]).all(1))
    return boxes, centers, native, valid_box, legal


def positive(rows, geometry, anchor, jitter, rng):
    boxes, centers, native, _, legal = geometry
    offset = rng.uniform(-int(jitter[1:]), int(jitter[1:]), 2).astype(np.float32)
    scale = np.exp(rng.uniform(np.log(.8), np.log(1.25), 2)).astype(np.float32)
    center = centers[anchor] + offset
    wh = (boxes[anchor, 2:] - boxes[anchor, :2]) * scale
    init, fine, context = windows(center, wh)

    in_fine = legal & (centers >= fine[:2]).all(1) & (centers < fine[2:]).all(1)
    candidate = np.flatnonzero(in_fine)
    if not len(candidate):
        return None
    distance = np.linalg.norm(centers[candidate]-center, axis=1)
    order = np.lexsort((rows[candidate, 10], distance))
    closest = candidate[order[0]]
    if not rows[closest, 11]:
        return None
    gt = boxes[closest]
    target_area = (gt[2:] - gt[:2]).prod()
    observed_fine = np.r_[np.maximum(fine[:2], native[:2]), np.minimum(fine[2:], native[2:])]
    observed_context = np.r_[np.maximum(context[:2], native[:2]), np.minimum(context[2:], native[2:])]
    fine_coverage = float(overlap(gt, observed_fine) / target_area)
    context_coverage = float(overlap(gt, observed_context) / target_area)
    max_side = float((gt[2:] - gt[:2]).max())
    if fine_coverage >= .95:
        coverage = "full"
    elif fine_coverage > 0:
        coverage = "partial"
    else:
        coverage = "context_only" if context_coverage > 0 else "none"
    tie = len(order) > 1 and distance[order[1]] - distance[order[0]] <= 1
    return dict(presence=1, class_id=int(rows[closest, 7]), track_id=int(rows[closest, 1]),
                annotation_row=int(rows[closest, 10]), **fields("g", gt),
                **fields("b", init), **fields("f", fine), **fields("c", context),
                jitter=jitter, size_bin="6-10" if max_side <= 10 else "11-15" if max_side <= 15 else "16-20",
                coverage_bin=coverage, fine_coverage=fine_coverage, context_coverage=context_coverage,
                multiflag=int((legal & (overlap(boxes, fine) > 0)).sum() > 1),
                near_tie=int(tie), truncated=int(rows[closest, 8] > 0 or overlap(gt, native) < target_area),
                reassigned=int(closest != anchor), jitter_dx=offset[0], jitter_dy=offset[1],
                scale_w=scale[0], scale_h=scale[1])


def background(prior, geometry, rng):
    boxes, _, native, valid_box, _ = geometry
    # The background donor is this query's exact perturbed B0 size.  Avoid the
    # entire support and the one-pixel bilinear neighborhood, including ignore.
    wh = np.asarray([prior["bx2"] - prior["bx1"], prior["by2"] - prior["by1"]], dtype=np.float32)
    context_half = np.maximum(np.float32(16), 2 * wh)
    low = context_half + 1
    high = native[2:] - context_half - 1
    if (low >= high).any():
        return None
    centers = rng.uniform(low, high, (64, 2)).astype(np.float32)
    broad = np.column_stack((centers-context_half-1, centers+context_half+1))
    valid = ~(overlap(broad[:, None], boxes[valid_box][None]) > 0).any(axis=1)
    if not valid.any():
        return None
    init, fine, context = windows(centers[np.flatnonzero(valid)[0]], wh)
    return dict(presence=0, class_id=0, track_id="", annotation_row="",
                **fields("g", ("",)*4), **fields("b", init), **fields("f", fine), **fields("c", context),
                jitter=prior["jitter"], size_bin="background", coverage_bin="background",
                fine_coverage="", context_coverage="", multiflag=0, near_tie=0, truncated=0,
                reassigned=0, jitter_dx="", jitter_dy="", scale_w="", scale_h="")


def grid(image_box, side):
    phase = (np.arange(side, dtype=np.float32) + np.float32(.5)) / np.float32(side)
    xy = image_box[:2] + phase[:, None] * (image_box[2:] - image_box[:2])
    x, y = np.meshgrid(xy[:, 0], xy[:, 1], indexing="xy")
    return np.stack((x, y), -1).reshape(-1, 2)


def sample(rgb, query):
    bb, fine, context = (np.asarray([query[p + k] for k in BOX_NAMES], dtype=np.float32)
                         for p in ("b", "f", "c"))
    cx, cy = ((bb[:2] + bb[2:]) / 2).tolist()
    h, w = rgb.shape[:2]
    lo = np.maximum(0, np.floor(context[:2] - np.float32(1))).astype(int)
    hi = np.minimum((w, h), np.ceil(context[2:] + np.float32(1))).astype(int)
    left, top = lo.tolist()
    right, bottom = hi.tolist()
    if right <= left or bottom <= top:
        raise ValueError("Query has no native source crop")
    crop = torch.from_numpy(rgb[top:bottom, left:right].copy()).permute(2, 0, 1).contiguous()
    crop = crop.unsqueeze(0).float().div_(255)
    coordinates = np.concatenate((grid(fine, 16), grid(fine, 24), grid(context, 8)))
    valid = ((coordinates >= 0) & (coordinates < np.asarray((w, h), dtype=np.float32))).all(1)
    # Physical units use pixel centers at i+.5 and a half-open native canvas.
    # x_crop_pixel = x_physical - left - .5. Align_corners=False maps this
    # convention to normalized grid coordinate 2*(x_physical-left)/crop_w - 1.
    crop_coords = ((coordinates - lo.astype(np.float32)) * np.float32(2) /
                   (hi - lo).astype(np.float32)) - np.float32(1)
    colors = F.grid_sample(crop, torch.from_numpy(crop_coords)[None, None], mode="bilinear",
                           padding_mode="zeros", align_corners=False)[0, :, 0].T.numpy()
    colors[~valid] = 0
    rel = np.float32(2) * (coordinates - np.asarray([cx, cy], dtype=np.float32)) / (bb[2:]-bb[:2])
    points = np.column_stack((colors, rel, valid.astype(np.float32))).astype(np.float32, copy=False)
    query.update(crop_x1=left, crop_y1=top, crop_x2=right, crop_y2=bottom,
                 image_w=w, image_h=h, fine_valid320=int(valid[:256].sum()),
                 fine_valid640=int(valid[256:832].sum()), context_valid=int(valid[832:].sum()))
    return (np.concatenate((points[:256], points[832:])),
            np.concatenate((points[256:832], points[832:])))


def generate(zip_file, out):
    torch.set_num_threads(1)
    rows = []
    arrays = {size: np.empty((sum(COUNTS.values()), size, 6), dtype=np.float32) for size in POINTS}
    log = {}
    frame_sha = {}
    with ZipFile(zip_file) as archive:
        videos, totals = index(archive)
        partitions = split_families(totals)
        for split_no, (split, expected) in enumerate(COUNTS.items()):
            rng = np.random.default_rng(SEED + split_no + 1)
            frame_pool = [(video, family, num, name, raw)
                          for video, (family, frames) in videos.items() if family in partitions[split]
                          for num, (name, raw) in frames.items()]
            fg_goal, bg_goal = (expected * 3 // 8), (expected // 8)
            fg, bg = Counter(), Counter()
            decoded = 0
            for i in rng.permutation(len(frame_pool)):
                video, family, frame, path, raw = frame_pool[i]
                jpeg = archive.read(path)
                with Image.open(BytesIO(jpeg)) as image:
                    rgb = np.array(image.convert("RGB"))
                decoded += 1
                h, w = rgb.shape[:2]
                geometry = prepare_shapes(raw, w, h)
                frame_gt = set()
                new = []
                used_fg = 0
                for anchor in rng.permutation(np.flatnonzero(raw[:, 11] & geometry[-1])):
                    # Allow at most four positive objects per source frame and
                    # alternate the two jitter budgets before reading a model.
                    jitter = min(JITTERS, key=lambda name: (fg[name], name))
                    if fg[jitter] >= fg_goal or used_fg >= 4:
                        break
                    obj = positive(raw, geometry, anchor, jitter, rng)
                    if obj is None or obj["annotation_row"] in frame_gt:
                        continue
                    frame_gt.add(obj["annotation_row"])
                    new.append(obj)
                    fg[jitter] += 1
                    used_fg += 1
                    if bg[jitter] < bg_goal and fg[jitter] >= (bg[jitter] + 1) * 3:
                        negative = background(obj, geometry, rng)
                        if negative is not None:
                            new.append(negative)
                            bg[jitter] += 1
                for obj in new:
                    ix = len(rows)
                    obj.update(query_id=f"{split}_{fg['J4']+fg['J8']+bg['J4']+bg['J8']:04d}_{ix:05d}",
                               split=split, video=video, video_family=family, frame=frame, image_member=path)
                    for size, pixels in zip(POINTS, sample(rgb, obj), strict=True):
                        arrays[size][ix] = pixels
                    rows.append(obj)
                    frame_sha.setdefault(path, hashlib.sha256(jpeg).hexdigest())
                if all(fg[name] == fg_goal and bg[name] == bg_goal for name in JITTERS):
                    break
            if any(fg[name] != fg_goal or bg[name] != bg_goal for name in JITTERS):
                raise RuntimeError(f"Could not meet fixed {split} quota: {fg=}, {bg=}")
            log[split] = dict(positives=dict(fg), backgrounds=dict(bg), families=sorted(partitions[split]),
                              attempted_frames=decoded)
    if len(rows) != len(arrays[320]) or not np.array_equal(arrays[320][:, -64:], arrays[640][:, -64:]):
        raise RuntimeError("Unexpected corpus size or context mismatch")
    return rows, arrays, log, totals, frame_sha


def summarize(rows, log):
    for split, receipt in log.items():
        subset = [row for row in rows if row["split"] == split]
        for field in ("video_family", "video", "jitter", "presence", "class_id", "size_bin",
                      "coverage_bin", "multiflag", "near_tie", "truncated", "reassigned"):
            receipt[field + "_counts"] = dict(sorted(Counter(str(row[field]) for row in subset).items()))
        receipt["distinct_sampled_frames"] = len({(row["video"], row["frame"]) for row in subset})
        receipt["distinct_positive_video_tracks"] = len({(row["video"], row["track_id"]) for row in subset
                                                          if row["presence"]})
        positive_wh = np.array([[row["bx2"]-row["bx1"], row["by2"]-row["by1"]]
                                for row in subset if row["presence"]])
        negative_wh = np.array([[row["bx2"]-row["bx1"], row["by2"]-row["by1"]]
                                for row in subset if not row["presence"]])
        receipt["B0_width_height_median_pos"] = np.median(positive_wh, axis=0).tolist()
        receipt["B0_width_height_median_neg"] = np.median(negative_wh, axis=0).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=VID_TRAIN_ZIP)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    paths = {name:args.out/name for name in ("queries.csv", "pixels.npz", "data_manifest.json")}
    if any(path.exists() for path in paths.values()):
        parser.error("Existing dataset files, choose a fresh destination")
    rows, arrays, log, family_counts, frame_sha = generate(args.zip, args.out)
    summarize(rows, log)
    csv_path, npz_path, manifest_path = paths.values()
    with csv_path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez(npz_path, x320=arrays[320], x640=arrays[640])
    manifest = dict(schema="v8_stage0_local_query_v1", seed=SEED,
                    source_zip=str(args.zip.resolve()), source_zip_sha256=sha(args.zip),
                    source_code_sha256=sha(Path(__file__)), expected_counts=COUNTS,
                    family_definition="Substring before first underscore of official sequence name",
                    split_rule="Family eligible GT counts descending, seed215 picks one validation family from each triple",
                    annotated_eligible_by_family=family_counts, splits=log, frame_jpeg_sha256=frame_sha,
                    files={path.name:{"sha256":sha(path), "bytes":path.stat().st_size}
                           for path in (csv_path,npz_path)},
                    array_layout="CSV order, float32, RGB in [0,1], relative x/y in B0 half-side units, validity is 0 or 1. "
                                 "One row per query: row-major native fine sample then row-major common 8x8 context.",
                    coordinates="Native image pixel center at (column+.5,row+.5). Half-open original xyxy. "
                                "FP32 bilinear PyTorch grid_sample align_corners=False zero padding, explicit zero RGB outside native canvas.",
                    geometry_columns="g=original annotated GT (blank for background), b=actual perturbed B0, "
                                     "f=physical fine window, c=physical context window, crop_=clipped native integer RGB extraction with interpolation halo.",
                    positive_scope="Closest legal GT center in fine after perturbation; annotation file order breaks exact ties. "
                                   "Skip if closest GT is outside 6–20px original maximum side. Annotated GT size is not clipped. "
                                   "Each accepted positive source row appears at most once. Label metadata and GT IDs are never inputs.",
                    background_scope="Matched exact B0 size to positive donor of same frame and jitter, "
                                     "recentered in image with zero GT/ignore overlap across context + one native pixel halo.",
                    labels="multiflag=two or more legal GT intersect fine; near_tie=two nearest legal centers in fine differ by <=1px; "
                           "truncated=VID annotation or GT not wholly inside image",
                    coverage="Intersection of visible image and view and GT divided by full annotated GT area. "
                             "Fine >=.95 full; fine>0 partial; context-only and none are structurally rare with center-in-fine selection.",
                    counts={key:list(value.shape) for key,value in (("x320",arrays[320]),("x640",arrays[640]))})
    with manifest_path.open("x") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps({split:{key:entry[key] for key in ("positives","backgrounds","distinct_sampled_frames")}
                      for split,entry in log.items()}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
