"""Freeze a shared Stage 0.5a schedule and pre-sample it into read-only-ready NPY arrays."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from project_config import VID_TRAIN_ZIP
from v8_stage0 import data


UPDATES = 2000
BATCH_SIZE = 64
BALANCE = {(jitter, presence):count for jitter in data.JITTERS for presence,count in ((1,24),(0,8))}
SCHEDULE_SEED = 215


def query_meta(geometry, width, height, raw):
    return dict(geometry=geometry, width=width, height=height, raw=raw)


def native_index(archive, assigned, val):
    indexed, counts = data.index(archive)
    if set(data.split_families(counts)["train"]) != assigned:
        raise ValueError("Training family assignment differs from original Stage0")
    if assigned & val:
        raise ValueError("Training and validation family assignments overlap")
    frames, anchors = {}, []
    available = tuple(sorted(assigned))
    for video, (family, source_frames) in indexed.items():
        if family not in assigned:
            continue
        for frame, (name, raw) in source_frames.items():
            with archive.open(name) as stream, Image.open(stream) as image:
                w,h = image.size
            geometry = data.prepare_shapes(raw,w,h)
            legal = np.flatnonzero(raw[:,11] & geometry[-1])
            if not len(legal):
                continue
            frames[name] = dict(query_meta(geometry,w,h,raw), video=video, video_family=family, frame=frame)
            anchors.extend((name, int(a)) for a in legal)
    if {x["video_family"] for x in frames.values()} != set(available):
        raise ValueError("An assigned family has no legal local-crop source")
    return frames, anchors


def source_inventory(frames, anchors):
    group = defaultdict(Counter)
    frames_by_family, tracks_by_family = defaultdict(set), defaultdict(set)
    for path, anchor in anchors:
        record = frames[path]
        family, video, frame = (record[k] for k in ("video_family","video","frame"))
        row = record["raw"][anchor]
        max_side = int(row[4:6].max())
        size = "6-10" if max_side <= 10 else "11-15" if max_side <= 15 else "16-20"
        group[family]["annotation_rows"] += 1
        group[family]["class_" + str(int(row[7]))] += 1
        group[family]["size_" + size] += 1
        frames_by_family[family].add((video,frame))
        tracks_by_family[family].add((video,int(row[1])))
    return {family:dict(info, frames=len(frames_by_family[family]), tracks=len(tracks_by_family[family]))
            for family,info in sorted(group.items())}


def anchor_stream(anchors, rng):
    while True:
        for ix in rng.permutation(len(anchors)):
            yield anchors[ix]


def seed(rng):
    return int(rng.integers(0, np.iinfo(np.int64).max))


def add_source(query, path, frame, exposure_seed, flip, anchor="", donor=""):
    query.update({key:frame[key] for key in ("video","video_family","frame")})
    query.update(image_member=path, source_anchor_annotation_row=anchor, recipe_seed=exposure_seed,
                 donor_exposure_index=donor, flip=int(flip), split="train")
    width = frame["width"]
    if flip:
        for prefix in ("b","f","c","g"):
            low, high = prefix+"x1", prefix+"x2"
            if query[low] != "":
                query[low], query[high] = np.float32(width)-query[high], np.float32(width)-query[low]
        if query["jitter_dx"] != "":
            query["jitter_dx"] = -query["jitter_dx"]
    return query


def make_schedule(frames, anchors):
    rng = np.random.default_rng(SCHEDULE_SEED)
    anchor_streams = {jitter:anchor_stream(anchors,np.random.default_rng(seed(rng))) for jitter in data.JITTERS}
    rows = []
    for update in range(1,UPDATES+1):
        batch = []
        for jitter in data.JITTERS:
            positives, backgrounds = [], []
            stream = anchor_streams[jitter]
            while len(positives) < BALANCE[jitter,1]:
                member, anchor = next(stream)
                frame = frames[member]
                recipe_seed = seed(rng)
                query = data.positive(frame["raw"],frame["geometry"],anchor,jitter,np.random.default_rng(recipe_seed))
                if query is not None:
                    positives.append((query,member,anchor,recipe_seed))
            for index in rng.permutation(len(positives)):
                donor, member, _, _ = positives[index]
                recipe_seed = seed(rng)
                negative = data.background(donor,frames[member]["geometry"],np.random.default_rng(recipe_seed))
                if negative is not None:
                    backgrounds.append((negative,member,recipe_seed,index))
                if len(backgrounds) == BALANCE[jitter,0]:
                    break
            if len(backgrounds) != BALANCE[jitter,0]:
                raise RuntimeError(f"Insufficient legal background donors at exposure update {update} {jitter}")
            for index, (query, member, anchor, recipe_seed) in enumerate(positives):
                frame = frames[member]
                source_row = int(frame["raw"][anchor,10])
                query = add_source(query,member,frame,recipe_seed,rng.random()<.5,source_row)
                batch.append((query,(jitter,index)))
            for query, member, recipe_seed, index in backgrounds:
                query = add_source(query,member,frames[member],recipe_seed,rng.random()<.5,donor=(jitter,index))
                batch.append((query,None))
        offset = len(rows)
        permutation = rng.permutation(BATCH_SIZE)
        donor_by_token = {batch[ix][1]:offset+slot for slot,ix in enumerate(permutation) if batch[ix][1] is not None}
        for slot, ix in enumerate(permutation):
            row = batch[ix][0]
            number = len(rows)
            row.update(query_id=f"exposure_{number:06d}", exposure_index=number, update=update, slot=slot)
            if row["donor_exposure_index"] != "":
                row["donor_exposure_index"] = donor_by_token[row["donor_exposure_index"]]
            rows.append(row)
    return rows


def exposure_inventory(rows):
    totals = {}
    for jitter in data.JITTERS:
        positive = [row for row in rows if row["presence"] and row["jitter"]==jitter]
        negative = [row for row in rows if not row["presence"] and row["jitter"]==jitter]
        totals[jitter] = {
            "positive":len(positive), "background":len(negative),
            "classes":dict(sorted(Counter(row["class_id"] for row in positive).items())),
            "size":dict(sorted(Counter(row["size_bin"] for row in positive).items())),
            "families":dict(sorted(Counter(row["video_family"] for row in positive).items())),
            "frames":len({(row["video"],row["frame"]) for row in positive}),
            "tracks":len({(row["video"],row["track_id"]) for row in positive}),
            "labeled_annotation_rows":len({(row["video"],row["annotation_row"]) for row in positive}),
            "background_frames":len({(row["video"],row["frame"]) for row in negative}),
            "horizontal_flip":sum(row["flip"] for row in positive+negative),
        }
    positive = [row for row in rows if row["presence"]]
    totals["combined_unique"] = dict(frames=len({(x["video"],x["frame"]) for x in rows}),
        positive_frames=len({(x["video"],x["frame"]) for x in positive}),
        source_anchor_rows=len({(x["video"],x["source_anchor_annotation_row"]) for x in positive}),
        labeled_annotation_rows=len({(x["video"],x["annotation_row"]) for x in positive}),
        tracks=len({(x["video"],x["track_id"]) for x in positive}),
        videos=len({x["video"] for x in rows}),
        families=len({x["video_family"] for x in rows}),
        recipe_seeds=len({x["recipe_seed"] for x in rows}))
    return totals


def sample_all(archive, rows, out):
    entry = defaultdict(list)
    for row in rows:
        entry[row["image_member"]].append(row)
    arrays = {size:np.lib.format.open_memmap(out/f"x{size}.npy",mode="w+",dtype=np.float32,
                                            shape=(len(rows),size,6)) for size in data.POINTS}
    source_sha = {}
    for ordinal,(name, queries) in enumerate(sorted(entry.items()),1):
        jpeg = archive.read(name)
        source_sha[name] = hashlib.sha256(jpeg).hexdigest()
        with Image.open(BytesIO(jpeg)) as image:
            rgb = np.array(image.convert("RGB"))
        flipped = rgb[:,::-1]
        for row in queries:
            tensors = data.sample(flipped if row["flip"] else rgb,row)
            if not np.array_equal(tensors[0][-64:],tensors[1][-64:]):
                raise RuntimeError("Paired context observations differ")
            for size,tensor in zip(data.POINTS,tensors,strict=True):
                arrays[size][row["exposure_index"]] = tensor
        if ordinal%500 == 0:
            print(f"sampled {ordinal}/{len(entry)} distinct JPEGs",flush=True)
    for array in arrays.values():
        array.flush()
    return source_sha


def validate(rows, assigned, val):
    if len(rows) != UPDATES*BATCH_SIZE or len({row["recipe_seed"] for row in rows}) != len(rows):
        raise ValueError("Exposure count or seed uniqueness has drifted")
    used_families = {row["video_family"] for row in rows}
    if used_families != assigned or used_families & val:
        raise ValueError("Exposure family inventory mismatch")
    for start in range(0,len(rows),BATCH_SIZE):
        batch = rows[start:start+BATCH_SIZE]
        if Counter((row["jitter"],row["presence"]) for row in batch) != BALANCE:
            raise ValueError("Unbalanced exposure batch")
        for row in batch:
            if row["presence"]:
                continue
            ref = rows[row["donor_exposure_index"]]
            if ref["image_member"] != row["image_member"] or ref["jitter"] != row["jitter"]:
                raise ValueError("Background donor has wrong frame/jitter")
            for axis in ("x","y"):
                w = row["b"+axis+"2"]-row["b"+axis+"1"]
                original_w = ref["b"+axis+"2"]-ref["b"+axis+"1"]
                if abs(w-original_w) > .001:
                    raise ValueError("Unmatched background scale")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip",type=Path,default=VID_TRAIN_ZIP)
    p.add_argument("--prior",type=Path,required=True,help="Original Stage0 data directory")
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    names = ("exposures.csv","x320.npy","x640.npy","data_manifest.json")
    if any((args.out/name).exists() for name in names):
        p.error("Exposure destination already contains dataset files")
    previous_path = args.prior/"data_manifest.json"
    previous = json.loads(previous_path.read_text())
    zip_sha = data.sha(args.zip)
    if zip_sha != previous["source_zip_sha256"]:
        raise ValueError("Official source ZIP bytes differ from Stage0")
    for name,receipt in previous["files"].items():
        if data.sha(args.prior/name) != receipt["sha256"]:
            raise ValueError(f"Frozen validation artifact differs from Stage0: {name}")
    assigned = set(previous["splits"]["train"]["families"])
    held_out = set(previous["splits"]["val"]["families"])
    with ZipFile(args.zip) as archive:
        frames, anchors = native_index(archive,assigned,held_out)
        inventory = source_inventory(frames,anchors)
        print(f"indexed {len(anchors)} legal annotations / {len(frames)} frames / {len(assigned)} train families",flush=True)
        rows = make_schedule(frames,anchors)
        validate(rows,assigned,held_out)
        observed = exposure_inventory(rows)
        print(f"froze {len(rows)} exposures across {observed['combined_unique']['frames']} frames; materializing",flush=True)
        source_frames = sample_all(archive,rows,args.out)
    with (args.out/"exposures.csv").open("x",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(schema="v8_stage0_5a_frozen_exposure_v1", seed=SCHEDULE_SEED, updates=UPDATES,
                  batch_size=BATCH_SIZE, exposure_rows=len(rows), train_families=sorted(assigned),
                  validation_families=sorted(held_out), source_zip=str(args.zip.resolve()),
                  source_zip_sha256=zip_sha, previous_manifest_sha256=data.sha(previous_path),
                  validation_files=previous["files"],
                  source_code_sha256={"generator":data.sha(Path(__file__)),"stage0_sampler":data.sha(Path(data.__file__))},
                  source_inventory=inventory, exposure_inventory=observed, sampled_jpeg_sha256=source_frames,
                  files={name:dict(sha256=data.sha(args.out/name),bytes=(args.out/name).stat().st_size)
                         for name in names[:-1]},
                  arrays={f"x{size}":dict(shape=[len(rows),size,6],dtype="float32") for size in data.POINTS},
                  batch_contract="Rows consumed in CSV/NPY order, 64 rows per update (1-based), slots 0..63. "
                                 "Both jitters have 24 positives + 8 same-jitter scale-matched negatives each, shuffled once within batch.",
                  source_sampling="Each jitter independently cycles deterministic shuffled legal native anchor rows across the frozen train families. "
                                  "Perturbation draws per exposure are independent, reassign nearest legal center after jitter. "
                                  "Each negative draws matching B0 scale from a same-batch, same-frame, same-jitter positive and excludes all GT/ignore in context + halo.",
                  flip="Independent Bernoulli p=.5 before sampling, reflect the actual native RGB and g/b/f/c continuous xyxy around image width. "
                       "RGB, projected geometry and branch grids share orientation. Retain original video/frame/track identity.",
                  size_bin="Native annotated max side is integer. 6–10 is [6,10], 11–15 is (10,15], 16–20 is (15,20]. "
                           "Positions and perturbations have floating native units. Background has no target size.",
                  geometry=previous["geometry_columns"], array_layout=previous["array_layout"],
                  coordinates=previous["coordinates"])
    with (args.out/"data_manifest.json").open("x") as file:
        json.dump(result,file,ensure_ascii=False,indent=2,allow_nan=False)
        file.write("\n")
    print(json.dumps(observed["combined_unique"]),flush=True)


if __name__ == "__main__":
    main()
