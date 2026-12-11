"""Locked COCO-2017 20k selection, bbox-only rows and assignment inventory."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from PIL import Image
import torch

from project_config import (CMAP_COCO_ROOT, CMAP_COCO_DATASET, CMAP_COCO_DATASET_SEED as SEED,
                            CMAP_COCO_HW as HW, CMAP_COCO_CLASSES, CMAP_COCO_TRAIN,
                            CMAP_COCO_DEV, CMAP_COCO_VAL)
from stage1b.data import file_sha256 as sha
from v3.data import eval_geometry, transform_target


SCHEMA = "cmap_coco20k_v1"
SPLITS = {"train20k":"train2017","dev2k":"train2017","val2017":"val2017"}
STRIDES = (4,8,16,32)


def write_json(path, data, compact=False):
    pending=path.with_suffix(path.suffix+".tmp")
    pending.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,
                                 **({"separators":(",",":")} if compact else {"indent":2}))+"\n")
    pending.replace(path)


def priority(image_id):
    return hashlib.sha256(f"{CMAP_COCO_DATASET}:{SEED}:{image_id}".encode("utf8")).hexdigest(),image_id


def original_annotation(root, source):
    return root/"annotations"/f"instances_{source}.json"


def read_source(root, source):
    path=original_annotation(root,source)
    original=json.loads(path.read_bytes())
    categories=sorted((dict(category_id=int(x["id"]),name=x["name"]) for x in original["categories"]),
                      key=lambda x:x["category_id"])
    if len(categories)!=CMAP_COCO_CLASSES or len({c["category_id"] for c in categories})!=CMAP_COCO_CLASSES:
        raise ValueError("Expected all 80 original COCO category IDs")
    category_map={c["category_id"]:i for i,c in enumerate(categories)}
    for i,row in enumerate(categories):
        row["label"]=i
    rows={int(x["id"]):dict(image_id=int(x["id"]),file_name=x["file_name"],width=int(x["width"]),
                            height=int(x["height"]),source=source,objects=[],raw_annotation_count=0,
                            invalid_count=0) for x in original["images"]}
    if len(rows)!=len(original["images"]) or not all(r["width"]>0 and r["height"]>0 for r in rows.values()):
        raise ValueError("Duplicate ID or illegal original image canvas")
    invalid=Counter()
    bad_examples=[]
    for ann in original["annotations"]:
        record=rows[ann["image_id"]]
        record["raw_annotation_count"]+=1
        cat=ann["category_id"]
        bbox=ann["bbox"]
        if cat not in category_map or ann["iscrowd"] not in (0,1):
            raise ValueError(f"Unknown COCO category/crowd flag for {ann['id']}")
        if len(bbox)!=4 or not all(math.isfinite(k) for k in bbox) or min(bbox[2:])<=0:
            reason="nonfinite_or_nonpositive_bbox"
        else:
            x,y,w,h=bbox
            box=[max(0,x),max(0,y),min(record["width"],x+w),min(record["height"],y+h)]
            reason=None if box[0]<box[2] and box[1]<box[3] else "outside_native_canvas"
        if reason:
            invalid[reason]+=1
            record["invalid_count"]+=1
            if len(bad_examples)<30:
                bad_examples.append(dict(annotation_id=ann["id"],image_id=ann["image_id"],reason=reason))
            continue
        record["objects"].append([ann["id"],category_map[cat],int(ann["iscrowd"]),*box,float(bbox[2]),float(bbox[3])])
    return rows,categories,dict(path=str(path),sha256=sha(path),images=len(rows),
                invalid_bbox_annotations=dict(invalid),invalid_examples=bad_examples)


def select(training):
    per_image={i:{obj[1] for obj in row["objects"] if not obj[2]} for i,row in training.items()}
    ranked=sorted(training,key=priority)
    class_images=defaultdict(list)
    for i in ranked:
        for c in per_image[i]:
            class_images[c].append(i)
    taken=set()
    selected=[]
    counts=Counter()
    def add(i):
        taken.add(i)
        selected.append(i)
        counts.update(per_image[i])
    for category in sorted(range(CMAP_COCO_CLASSES),key=lambda c:(len(class_images[c]),c)):
        floor=min(50,len(class_images[category]))
        for i in class_images[category]:
            if counts[category]>=floor:
                break
            if i not in taken:
                add(i)
    coverage=len(selected)
    for i in ranked:
        if len(selected)==CMAP_COCO_TRAIN:
            break
        if i not in taken:
            add(i)
    development=[i for i in ranked if i not in taken][:CMAP_COCO_DEV]
    if len(selected)!=CMAP_COCO_TRAIN or len(development)!=CMAP_COCO_DEV or any(
            counts[c]<min(50,len(class_images[c])) for c in range(CMAP_COCO_CLASSES)):
        raise ValueError("Invalid train/dev size or insufficient per-class floor")
    return selected,development,dict(coverage_selected=coverage,fill_selected=len(selected)-coverage)


class ImageStore:
    """Readable official archive or flat native JPEG folder; no mask files."""
    def __init__(self, root, split):
        self.root=Path(root)
        self.split=split
        self.folder=self.root/split
        self.archive=self.root/f"{split}.zip"
        self.index=None
        if not self.folder.is_dir():
            with ZipFile(self.archive) as z:
                self.index={Path(p.filename).name:p.filename for p in z.infolist() if p.filename.lower().endswith(".jpg")}

    def mode(self):
        return "native_folder" if self.index is None else "zip"

    def bytes(self, name):
        if Path(name).name!=name:
            raise ValueError(f"Invalid original COCO file name {name}")
        if self.index is None:
            return (self.folder/name).read_bytes()
        with ZipFile(self.archive) as z:
            return z.read(self.index[name])

    def headers(self, rows):
        issues=[]
        present=0
        context=ZipFile(self.archive) if self.index is not None else None
        try:
            for row in rows:
                name=row["file_name"]
                try:
                    payload=context.open(self.index[name]) if context else (self.folder/name).open("rb")
                    with payload,Image.open(payload) as image:
                        present+=1
                        if image.format!="JPEG" or image.size!=(row["width"],row["height"]):
                            raise ValueError(f"JPEG header mismatch: {image.format}, {image.size}")
                        image.verify()
                except (FileNotFoundError,ValueError,OSError,KeyError) as error:
                    issues.append(dict(image_id=row["image_id"],file_name=name,error=str(error)))
        finally:
            if context is not None:
                context.close()
        return dict(mode=self.mode(),expected=len(rows),readable_headers=present,
                    fully_decoded=False,issues=issues,ready=not issues)


def target(row):
    objects=row["objects"]
    standard=[x for x in objects if not x[2]]
    boxes=torch.tensor([x[3:7] for x in standard],dtype=torch.float32).reshape(-1,4)
    return dict(id=Path(row["file_name"]).stem,image_id=row["image_id"],original_hw=(row["height"],row["width"]),
                boxes=boxes,boxes_original=boxes.clone(),
                labels=torch.tensor([x[1] for x in standard],dtype=torch.long),
                ignore_boxes=torch.tensor([x[3:7] for x in objects if x[2]],dtype=torch.float32).reshape(-1,4))


def decode(row, raw):
    with Image.open(BytesIO(raw)) as src:
        image=np.array(src.convert("RGB"),copy=True)
    if image.shape!=(row["height"],row["width"],3):
        raise ValueError(f"Decoded original canvas changed: {row['image_id']}")
    return image,target(row)


class CocoRows:
    """Consume only the frozen bbox projection, never the official segmentation fields."""
    def __init__(self,root,manifest_path,split):
        path=Path(manifest_path)
        manifest=json.loads(path.read_bytes())
        record=manifest["splits"][split]
        rows_path=path.parent/record["rows_file"]
        ids_path=path.parent/record["ids_file"]
        if (manifest["schema"]!=SCHEMA or sha(rows_path)!=record["rows_sha256"]
                or sha(ids_path)!=record["ids_sha256"] or not record["image_inventory"]["ready"]):
            raise ValueError("Frozen COCO rows are unavailable or differ")
        self.rows=json.loads(rows_path.read_bytes())
        if [r["image_id"] for r in self.rows]!=[int(line) for line in ids_path.read_text().splitlines()]:
            raise ValueError("BBox projection does not retain the frozen image order")
        self.store=ImageStore(root,SPLITS[split])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index]
        return decode(row,self.store.bytes(row["file_name"]))


class PortableRows:
    def __init__(self,asset_zip,probe_manifest,split):
        self.asset_zip=Path(asset_zip)
        receipt=json.loads(Path(probe_manifest).read_bytes())
        if receipt["schema"]!=SCHEMA or receipt["asset_zip_sha256"]!=sha(self.asset_zip):
            raise ValueError("Frozen COCO probe transport differs")
        self.rows=receipt["splits"][split]
        if len(self.rows)!=32 or len({r["image_id"] for r in self.rows})!=32:
            raise ValueError("Expected exact 32 frozen probe rows")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index]
        with ZipFile(self.asset_zip) as archive:
            raw=archive.read(row["member"])
        if hashlib.sha256(raw).hexdigest()!=row["image_sha256"]:
            raise ValueError("Probe JPEG bytes changed")
        return decode(row,raw)


def choose_probe(rows):
    ordered=sorted(rows,key=lambda r:(sum(not x[2] for x in r["objects"]),r["image_id"]))
    normal=[r for r in ordered if not any(x[2] for x in r["objects"])]
    crowd=[r for r in ordered if any(x[2] for x in r["objects"])]
    n=len(normal)
    groups={"sparse":normal[:n//4],"general":normal[n//4:3*n//4],"dense":normal[3*n//4:],"crowd":crowd}
    result=[]
    for kind,pool in groups.items():
        if len(pool)<8:
            raise ValueError(f"Insufficient locked {kind} probe examples")
        result.extend(dict(row,probe_stratum=kind)
                      for row in sorted(pool,key=lambda r:priority(r["image_id"]))[:8])
    return result


def probe_bundle(out,train,val,stores):
    selections={split:choose_probe(rows) for split,rows in (("train20k",train),("val2017",val))}
    path=out/"probe_images.zip"
    with ZipFile(path,"x",compression=ZIP_STORED) as archive:
        for rows in selections.values():
            for row in rows:
                raw=stores[row["source"]].bytes(row["file_name"])
                decode(row,raw)
                member=f"{row['source']}/{row['file_name']}"
                row.update(image_sha256=hashlib.sha256(raw).hexdigest(),member=member)
                archive.writestr(member,raw)
    receipt=dict(schema=SCHEMA,asset_zip_sha256=sha(path),splits=selections,
                 rule="Four mutually exclusive 8-image strata: noncrowd bottom/middle/top density bands and crowd, SHA-priority in each")
    write_json(out/"probe_images.json",receipt)
    return {split:[r["image_id"] for r in rows] for split,rows in selections.items()}


def bounding_stats(records):
    ps,counts=Counter(),Counter()
    dimensions={key:[] for key in ("raw_width","raw_height","visible_width","visible_height","width640","height640")}
    shortest=Counter()
    for row in records:
        scale=eval_geometry((row["height"],row["width"]),HW).scale_xy
        objects=row["objects"]
        normal=[x for x in objects if not x[2]]
        ps.update({x[1] for x in normal})
        counts["raw_annotations"]+=row["raw_annotation_count"]
        counts["empty_raw_annotation_images"]+=row["raw_annotation_count"]==0
        counts["empty_legal_noncrowd_images"]+=not normal
        counts["crowd_only_images"]+=not normal and bool(objects)
        counts["images_with_crowd"]+=any(x[2] for x in objects)
        counts["illegal_annotations"]+=row["invalid_count"]
        for x in objects:
            counts[x[1],x[2]]+=1
            if x[2]:
                continue
            w,h=x[5]-x[3],x[6]-x[4]
            rw,rh=x[7:9]
            ww,hh=w*scale[0],h*scale[1]
            for key,value in zip(dimensions,(rw,rh,w,h,ww,hh),strict=True):
                dimensions[key].append(value)
            length=min(ww,hh)
            shortest["<6" if length<6 else "6-10" if length<10 else "10-20" if length<20 else ">=20"]+=1
    spread={key:dict(zip(("min","p05","median","p95","max"),np.percentile(values,(0,5,50,95,100)).tolist()))
            if values else None for key,values in dimensions.items()}
    result={key:n for key,n in counts.items() if isinstance(key,str)}
    result.update(images=len(records),classes={str(i):{"noncrowd_images":ps[i],"noncrowd_instances":counts[i,0],
                                                       "crowd":counts[i,1]} for i in range(CMAP_COCO_CLASSES)},
                  original_and_input_box_dimensions_px=spread,shortest_input_side=dict(shortest),
                  shortest_bins="half-open [0,6), [6,10), [10,20), [20,infinity); legal noncrowd only")
    return result


def inventory(root,out):
    out.mkdir(parents=True,exist_ok=False)
    train,categories,train_source=read_source(root,"train2017")
    train_ids,dev_ids,allocation=select(train)
    val,val_categories,val_source=read_source(root,"val2017")
    if val_categories!=categories or train.keys()&val.keys() or len(val)!=CMAP_COCO_VAL:
        raise ValueError("Official category mapping, full val size or train/val membership differs")
    ids=dict(train20k=train_ids,dev2k=dev_ids,val2017=sorted(val))
    records={name:[(val if name=="val2017" else train)[i] for i in names] for name,names in ids.items()}
    stores={name:ImageStore(root,name) for name in ("train2017","val2017")}
    artifacts={}
    for split,items in records.items():
        id_file=out/f"{split}.ids"
        id_file.write_text("".join(f"{i}\n" for i in ids[split]))
        row_file=out/f"{split}_rows.json"
        write_json(row_file,items,compact=True)
        header=stores[SPLITS[split]].headers(items)
        artifacts[split]=dict(source=SPLITS[split],count=len(items),ids_file=id_file.name,ids_sha256=sha(id_file),
                              rows_file=row_file.name,rows_sha256=sha(row_file),image_inventory=header)
        print(f"{split}: {len(items)} locked IDs, {len(header['issues'])} header issues",flush=True)
    ready=all(x["image_inventory"]["ready"] for x in artifacts.values())
    probed=probe_bundle(out,records["train20k"],records["val2017"],stores) if ready else {}
    manifest=dict(schema=SCHEMA,status="ready" if ready else "blocked_source_images",dataset=CMAP_COCO_DATASET,
                  dataset_seed=SEED,category_map=categories,source={"train2017":train_source,"val2017":val_source},
                  selection=allocation,splits=artifacts,probe_image_ids=probed.get("train20k",[]),
                  probe_val_image_ids=probed.get("val2017",[]),visible_hw=list(HW),
                  probe_manifest_sha256=sha(out/"probe_images.json") if ready else None,
                  script_sha256=sha(Path(__file__)),
                  priority="SHA256(CMAP-COCO-train2017-20k-v1:20261211:{integer image_id}), then image ID",
                  bbox_projection="Rows contain clipped native xyxy, raw bbox width/height, official annotation ID, "
                                  "contiguous label and crowd flag. Official annotation files and area remain unmodified.")
    write_json(out/"dataset_manifest.json",manifest)
    stats={"all_train2017":bounding_stats(train.values())}
    for split,rows in records.items():
        stats[split]=bounding_stats(rows)
    write_json(out/"dataset_stats.json",dict(data=stats,assignment_status="PENDING",selection=allocation))


@lru_cache(maxsize=1)
def audit_setup():
    from .joint_model import JointHead, core_labels, pair_mask, xy_grid
    torch.set_num_threads(1)
    head=JointHead(num_classes=CMAP_COCO_CLASSES)
    raw=[{"cls":torch.empty(1,1,HW[0]//stride,HW[1]//stride)} for stride in STRIDES]
    points=tuple(head._points(a,s) for a,s in zip(raw,STRIDES,strict=True))
    total=torch.cat(points)
    strides=torch.cat([torch.full((len(p),),s) for p,s in zip(points,STRIDES,strict=True)])
    grid=tuple(xy_grid(a["cls"],s) for a,s in zip(raw,STRIDES,strict=True))
    return head,core_labels,pair_mask,raw,total,strides,grid


@torch.inference_mode()
def audit_one(row):
    head,core_labels,pair_mask,raw,points,strides,grid=audit_setup()
    geometry=eval_geometry((row["height"],row["width"]),HW)
    truth=transform_target(target(row),geometry)
    rect=torch.tensor(geometry.valid_rect,dtype=torch.float32)
    matched,usable,fallback=head.assign_all(raw,truth,rect,points,strides)
    positive=matched>=0
    visible=head._inside(points,rect)
    outside=fallback.clone()
    outside[positive]&=~head._inside(points[positive],truth["boxes"][matched[positive]])
    result=[]
    for stride,g in zip(STRIDES,grid,strict=True):
        level=strides==stride
        valid=visible[level].view(1,1,*g.shape[-2:])
        labels=core_labels(g,valid,[truth],outside[level].reshape_as(valid))
        # At initialization no model has predicted identity eligibility. This is
        # the GT-only upper-bound denominator for the actual pair loss.
        pairs=pair_mask(labels,torch.ones_like(labels))
        intersections=matched[level][positive[level]].unique()
        result.append(dict(stride=stride,positive=int((positive&level).sum()),
             gt_covered=len(intersections),fallback=int((fallback&level).sum()),
             outside_fallback=int((outside&level).sum()),core=int((labels>0).sum()),
             core_gt_covered=int((labels[labels>0]).unique().numel()),potential_directed_pairs=int(pairs.sum()),
             background=int((level&visible&usable&~positive).sum()),ignore=int((level&visible&~usable).sum()),
             padding=int((level&~visible).sum()),valid_points=int((level&visible).sum())))
    return len(truth["boxes"]),int(matched[positive].unique().numel()),result


def audit(root,workers):
    manifest=json.loads((root/"dataset_manifest.json").read_bytes())
    path=root/"dataset_stats.json"
    result=json.loads(path.read_bytes())
    result["assignment"]={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split,info in manifest["splits"].items():
            rows_path=root/info["rows_file"]
            if sha(rows_path)!=info["rows_sha256"]:
                raise ValueError(f"Frozen bbox rows differ for {split}")
            rows=json.loads(rows_path.read_bytes())
            levels={size:Counter() for size in STRIDES}
            totals=Counter()
            for gt_count,covered,counts in pool.map(audit_one,rows,chunksize=32):
                totals.update(legal_gt=gt_count,gt_covered_any_level=covered,images=1)
                for row in counts:
                    levels[row.pop("stride")].update(row)
            result["assignment"][split]=dict(totals,levels=levels)
            result["assignment_status"]="complete" if split=="val2017" else "partial"
            result["assignment_contract"]="Exact JointHead.assign_all, core_labels, pair_mask on frozen 640 letterbox; pairs count directed GT-eligible neighbors before model-resolved support. Native crowd ignored unless exact detection assignment retains a positive."
            result["assignment_sources_sha256"]={name:sha(Path(__file__).resolve().parent/name) for name in
                                                 ("joint_model.py","static_detector.py")}
            write_json(path,result)
            print(split,dict(totals),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("inventory","assignment"))
    parser.add_argument("--root",type=Path,default=CMAP_COCO_ROOT)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--skip-assignment",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    if args.command=="inventory":
        inventory(args.root,args.output)
    if args.command=="assignment" or not args.skip_assignment:
        audit(args.output,args.workers)


if __name__=="__main__":
    main()
