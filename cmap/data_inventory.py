"""Static VisDrone inventory with E10 ancestry and family quarantine provenance."""
import argparse
from collections import Counter
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from project_config import LOCAL_DATASETS
from v8_stage0.data import sha


DATASET_DOC = "https://github.com/VisDrone/VisDrone-Dataset/blob/4364e8265275dfa44fd8f767b5180af58580194d/README.md"
DETECTOR_DOC = "https://github.com/VisDrone/VisDrone2018-DET-toolkit"
TEST_DEV = "https://drive.google.com/file/d/1PFdW_VFSCfZ_sTSZAGjQdifF_Xd5mf0V/view"
TEST_LENGTH = 311045829
BINS = ("<6","6-10","11-20",">20")
CLASSES = ("pedestrian","people","bicycle","car","van","truck","tricycle","awning-tricycle","bus","motor")


class ZipRanges(io.RawIOBase):
    """A read-only sparse ZIP view with explicitly available HTTP byte ranges."""
    def __init__(self, length, segments):
        self.length=length
        self.segments=segments
        self.offset=0

    def seek(self, amount, whence=io.SEEK_SET):
        base={io.SEEK_SET:0,io.SEEK_CUR:self.offset,io.SEEK_END:self.length}[whence]
        self.offset=base+amount
        return self.offset

    def tell(self):
        return self.offset

    def read(self, count=-1):
        end=self.length if count<0 else min(self.offset+count,self.length)
        if end<=self.offset:
            return b""
        for start,data in self.segments:
            if start<=self.offset and end<=start+len(data):
                result=data[self.offset-start:end-start]
                self.offset=end
                return result
        raise OSError(f"Requested ZIP bytes {self.offset}:{end} were not retrieved")


def family(identity):
    return identity.removeprefix("uav").split("_",1)[0]


def frames(archive, video=False):
    found={}
    marker="/sequences/" if video else "/images/"
    for member in archive.infolist():
        path=Path(member.filename)
        if path.suffix.lower()!=".jpg" or marker not in "/"+member.filename:
            continue
        identity=f"{path.parent.name}/{path.stem}" if video else path.stem
        if identity in found:
            raise ValueError(f"Duplicate RGB member identity: {identity}")
        key=family(path.parent.name if video else path.stem)
        found[identity]=(key,(member.CRC,member.file_size),member.filename)
    return found


def annotation(payload):
    values=[list(map(int,line.strip().rstrip(b",").split(b",")))
            for line in payload.splitlines() if line.strip()]
    return np.asarray(values,dtype=np.int32).reshape(-1,8)


def size_counts(extents,classes):
    longest=extents.max(1)
    bins=np.digitize(longest,[6,11,21])
    total=Counter(BINS[i] for i in bins)
    by_class=Counter((BINS[i],int(c)) for i,c in zip(bins,classes,strict=True))
    return total,by_class


def overlap_counts(boxes, classes, small):
    """Per-target positive visible area overlap, explicit descriptive crowd proxy."""
    lo=np.maximum(boxes[:,None,:2],boxes[None,:,:2])
    hi=np.minimum(boxes[:,None,2:],boxes[None,:,2:])
    touch=(hi>lo).all(-1)
    np.fill_diagonal(touch,False)
    any_neighbor=touch.any(1)
    same=(touch&(classes[:,None]==classes[None,:])).any(1)
    return Counter(images_with_any_visible_gt_overlap=int(any_neighbor.any()),
                   visible_objects_overlapping_any_other=int(any_neighbor.sum()),
                   visible_objects_overlapping_same_class=int(same.sum()),
                   visible_size_6_20_objects_overlapping_any_other=int((any_neighbor&small).sum()))


def scan_static(archive, sources, metadata=None, quarantined=frozenset()):
    available=set(archive.namelist())
    totals,by_class,truncation,occlusion,draw_sizes,draw_class=(Counter() for _ in range(6))
    native_sizes,native_class,crowd,kept_counts,kept_sizes=(Counter() for _ in range(5))
    for identity,(key,signature,image) in sources.items():
        annotation_name=image.replace("/images/","/annotations/") if "/images/" in image else (
            "annotations/"+Path(image).name)
        annotation_name=annotation_name.removesuffix(".jpg")+".txt"
        if annotation_name not in available:
            raise ValueError(f"Missing source annotation for {identity}")
        payload=archive.read(annotation_name)
        if metadata is not None:
            row=metadata[identity]
            if (image!=row["image_member"] or annotation_name!=row["annotation_member"]
                    or format(signature[0],"08x")!=row["image_crc32"]
                    or archive.getinfo(annotation_name).CRC!=int(row["annotation_crc32"],16)):
                raise ValueError(f"Official ZIP and locked member manifest differ at {identity}")
        rows=annotation(payload)
        boxes=rows[:,:4].copy()
        boxes[:,2:]+=boxes[:,:2]
        extent=rows[:,2:4].copy()
        label,score=rows[:,5],rows[:,4]
        nominal=(extent>0).all(1)&(score>0)&(label>=1)&(label<=10)
        usable=nominal.copy()
        visible=boxes
        if metadata is not None:
            w,h=metadata[identity]["width"],metadata[identity]["height"]
            visible=np.concatenate((np.maximum(boxes[:,:2],0),np.minimum(boxes[:,2:],(w,h))),1)
            usable&=(visible[:,2:]>visible[:,:2]).all(1)
        classes=label[usable]
        positive=len(classes)
        useful=rows[usable]
        ignored=(score<=0)|(label<1)|(label>10)
        totals.update(images=1,annotation_rows=len(rows),targets=positive,
                      ignored_annotation_rows=int(ignored.sum()),score_zero_rows=int((score==0).sum()),
                      ignored_region_category_zero_rows=int((label==0).sum()),
                      other_category_11_rows=int((label==11).sum()),
                      nonpositive_extent_rows=int((~(extent>0).all(1)).sum()),
                      images_containing_ignore=int(ignored.any()),images_without_legal_target=int(positive==0),
                      person_posture_category_2_boxes=int((classes==2).sum()),
                      images_with_person_posture_category_2=int((classes==2).any()))
        if metadata is not None:
            totals.update(legal_positive_extent_rows_outside_image=int((nominal & ~usable).sum()),
                          target_boxes_clipped_to_native_canvas=int((visible[usable]!=boxes[usable]).any(1).sum()))
        by_class.update(classes.tolist())
        truncation.update(useful[:,6].tolist())
        occlusion.update(useful[:,7].tolist())
        raw_size, raw_classes = size_counts(extent[usable],classes)
        draw_sizes.update(raw_size)
        draw_class.update(raw_classes)
        for n in (10,25,50,100):
            crowd[f"images_with_at_least_{n}_legal_objects"]+=int(positive>=n)
        if metadata is not None:
            visible_extent=visible[usable,2:]-visible[usable,:2]
            native,nclass=size_counts(visible_extent,classes)
            native_sizes.update(native)
            native_class.update(nclass)
            small=(visible_extent.max(1)>=6)&(visible_extent.max(1)<=20)
            crowd.update(overlap_counts(visible[usable],classes,small))
        if key not in quarantined:
            kept_counts.update(images=1,targets=positive)
            kept_sizes.update(native if metadata is not None else raw_size)
    arrays=dict(totals)
    arrays.update(classes={str(i):by_class[i] for i in range(1,11)},
                  truncation_flag_counts={str(k):x for k,x in sorted(truncation.items())},
                  occlusion_flag_counts={str(k):x for k,x in sorted(occlusion.items())},
                  density_and_overlap_proxy=dict(crowd),
                  raw_max_side={key:draw_sizes[key] for key in BINS},
                  raw_max_side_by_class={key:{str(i):draw_class[key,i] for i in range(1,11)} for key in BINS},
                  visible_native_max_side={key:native_sizes[key] for key in BINS} if metadata is not None else None,
                  visible_native_max_side_by_class={key:{str(i):native_class[key,i] for i in range(1,11)}
                                                   for key in BINS} if metadata is not None else None,
                  family_guarded=dict(kept_counts)|{"size_counts":{b:kept_sizes[b] for b in BINS}})
    return arrays


def overlap(left,right):
    a=Counter(x[0] for x in left.values())
    b=Counter(x[0] for x in right.values())
    both=sorted(a.keys()&b.keys())
    byte_signature={x[1] for x in left.values()}&{x[1] for x in right.values()}
    return dict(family_prefixes_shared=both,left_images_in_shared_families=sum(a[k] for k in both),
                right_images_in_shared_families=sum(b[k] for k in both),
                same_image_ids=len(left.keys()&right.keys()),
                jpeg_crc32_and_byte_count_candidates=len(byte_signature))


def local_manifest(root,split):
    archive=root/f"{split}.zip"
    path=root/f"{split}_manifest.json"
    receipt=json.loads(path.read_bytes())
    if receipt["source_zip_sha256"]!=sha(archive) or len(receipt["images"])!=receipt["images_count"]:
        raise ValueError(f"Original DET {split} archive or source manifest changed")
    index={r["id"]:r for r in receipt["images"]}
    with ZipFile(archive) as source:
        rgb=frames(source)
    if index.keys()!=rgb.keys():
        raise ValueError(f"Original DET {split} member IDs differ")
    return archive,receipt,path,index,rgb


def e10_chain(checkpoint,initial,train_path,dev_path):
    import torch

    child=sha(checkpoint)
    child_metadata=torch.load(checkpoint,map_location="cpu",weights_only=True)
    initial_sha=sha(initial)
    old=torch.load(initial,map_location="cpu",weights_only=True)
    got=old["identity"]["manifests"]
    if (child_metadata["epoch"]!=10 or old["epoch"]!=48 or child_metadata["identity"]["initial_sha256"]!=initial_sha
            or got!={"train":sha(train_path),"val":sha(dev_path)}):
        raise ValueError("Historical E10/E48 and original DET manifest provenance differ")
    current=child_metadata["identity"]
    return dict(E10_checkpoint_sha256=child,E10_epoch=10,E48_checkpoint_sha256=initial_sha,E48_epoch=48,
                E48_train_and_development_manifest_sha256=got,E10_recorded_det_root=current["det"],
                E10_recorded_vid_train_root=current["vid"],E10_recorded_training_code_revision=current["code_revision"],
                conclusion="E48 directly binds the exact local official DET train/val manifests; E10 inherits E48, "
                           "replays Stage1B DET train and was evaluated/selected using DET val. E10 additionally draws "
                           "from official VID-train. The E10 live VID archive bytes are not independently checkpoint-bound.")


def inventory(args):
    tr,train,tr_path,tr_index,tr_imgs=local_manifest(args.det,"train")
    dv,dev,dv_path,dv_index,dv_imgs=local_manifest(args.det,"val")
    with ZipFile(args.vid_train) as z:
        vid_train=frames(z,video=True)
    with ZipFile(args.vid_val) as z:
        vid_val=frames(z,video=True)
    if len(vid_train)!=24201 or len(vid_val)!=2846:
        raise ValueError("Unexpected historical VID train/val asset counts")
    dt_dd=overlap(tr_imgs,dv_imgs)
    train_quarantine=set(dt_dd["family_prefixes_shared"])
    with ZipFile(tr) as z:
        train_counts=scan_static(z,tr_imgs,tr_index,train_quarantine)
    with ZipFile(dv) as z:
        dev_counts=scan_static(z,dv_imgs,dv_index)
    hist=e10_chain(args.e10,args.e48,tr_path,dv_path)
    final=None
    comparisons={"DET_train_to_DET_dev":dt_dd,
                 "DET_train_to_VID_train":overlap(tr_imgs,vid_train),
                 "DET_dev_to_VID_train":overlap(dv_imgs,vid_train),
                 "DET_train_to_VID_val":overlap(tr_imgs,vid_val),
                 "DET_dev_to_VID_val":overlap(dv_imgs,vid_val)}
    if args.test_head and args.test_tail:
        head,tail=args.test_head.read_bytes(),args.test_tail.read_bytes()
        if (len(head),len(tail))!=(729739,524288):
            raise ValueError("Official DET-test-dev range boundaries changed")
        with ZipFile(ZipRanges(TEST_LENGTH,[(0,head),(TEST_LENGTH-len(tail),tail)])) as z:
            src=frames(z)
            if len(src)!=1610:
                raise ValueError("Official DET-test-dev central directory does not describe 1610 images")
            test_pairs={name:overlap(src,table) for name,table in (
                ("DET_train",tr_imgs),("DET_dev",dv_imgs),("VID_train",vid_train),("VID_val",vid_val))}
            caution=set().union(*(value["family_prefixes_shared"] for value in test_pairs.values()))
            shards=scan_static(z,src,quarantined=caution)
        final=dict(status="official_metadata_recovered_rgb_for_full_run_unavailable",
                   source=TEST_DEV,original_archive_length=TEST_LENGTH,
                   captured_ranges=[dict(start=0,end=len(head)-1,sha256=sha(args.test_head),scope="all 1610 annotation bytes, CRC verified"),
                                    dict(start=TEST_LENGTH-len(tail),end=TEST_LENGTH-1,sha256=sha(args.test_tail),
                                         scope="complete ZIP directory of RGB and labels")],
                   original_families=len({x[0] for x in src.values()}),inventory=shards,
                   overlaps=test_pairs,proposed_quarantine_families=sorted(caution),
                   proposed_quarantine_image_ids=sorted(q for q,x in src.items() if x[0] in caution),
                   proposed_final_image_ids=sorted(q for q,x in src.items() if x[0] not in caution),
                   limitations="The two official byte ranges preserve the original annotations and index; "
                               "RGB bodies, per-image canvas dimensions and visually re-encoded duplicates have not been audited. "
                               "Size bins here use raw annotation extent only. No final split is executable locally.")
    if args.official_access_receipt:
        access = json.loads(args.official_access_receipt.read_bytes())
        if (final is None or access["status"] != "blocked_by_official_full_download_quota"
                or access["official_archive_expected_bytes"] != TEST_LENGTH
                or access["metadata_ranges_preserved"] != final["captured_ranges"]
                or access["full_archive_staged"] or access["full_rgb_readiness"] != "UNKNOWN"):
            raise ValueError("Official DET-test-dev access receipt does not match the recovered metadata")
        final.update(status="official_annotations_and_index_verified_full_rgb_unknown_quota_blocked",
                     official_full_access=access,official_full_access_sha256=sha(args.official_access_receipt),
                     limitations="Official annotations and JPEG index were read from the verified byte ranges. "
                                 "The provider returned a download-quota HTML response for the full archive. "
                                 "RGB bodies and per-image native canvas dimensions remain unknown; visible legal counts "
                                 "and re-encoded-image overlap are unverified. No final evaluation is executable from the staged files.")
    return dict(schema="cmap_static_visdrone_inventory_v1",
                roles=dict(development="Use complete original annotated static DET-val; historical E10 selection split.",
                           proposed_training="Original DET train, quarantine all images in any observed DET-val numeric family; "
                                             "the quarantine depends on source naming only.",
                           final="No final evaluation in this inventory. Prefer archived official DET-test-dev candidate set, "
                                 "quarantine historical training/development family overlap before any scoring; RGB not staged."),
                sources=dict(author_data=DATASET_DOC,author_evaluation_toolkit=DETECTOR_DOC,
                    raw_source_provenance="Archive/member manifests and SHA verified locally for complete DET train/dev; "
                                          "test-dev is an official provider byte-range inventory only."),
                data=dict(train=dict(archive_path=str(tr),zip_sha256=train["source_zip_sha256"],
                                     manifest_sha256=sha(tr_path),families=len({x[0] for x in tr_imgs.values()}),
                                     inventory=train_counts,quarantine_families=sorted(train_quarantine),
                                     proposed_train_ids=[x for x,v in tr_imgs.items() if v[0] not in train_quarantine]),
                          development=dict(archive_path=str(dv),zip_sha256=dev["source_zip_sha256"],manifest_sha256=sha(dv_path),
                                           families=len({x[0] for x in dv_imgs.values()}),inventory=dev_counts),
                          final_candidate=final,
                          historical_vid=dict(train_frames=len(vid_train),development_frames=len(vid_val),
                                           train_families=len({x[0] for x in vid_train.values()}),
                                           development_families=len({x[0] for x in vid_val.values()}))),
                overlap=comparisons, E10_provenance=hist,
                bins=dict(native_max_side="Maximum of box width and height in original native pixel units. "
                                          "Bins are [0,6), [6,11), [11,21), and [21,infinity).",
                          legal_targets="Original score >0, class 1–10, positive box extent, nonempty visible area for local DET. "
                                        "Official test-dev annotation-only counts cannot check native clipping.",
                          ignored_count="score <=0 or category outside 1–10. The component counts can overlap. "
                                        "No evaluation-time author mask or crop policy is applied for inventory.",
                          crowd="The published annotation layout has no per-item iscrowd field. Class 2 means people, "
                                "so it is reported separately. Density/visible-box overlap are descriptive crowd proxies, "
                                "computed directly on native legal boxes where canvas dimensions are known.",
                          classes={str(i):name for i,name in enumerate(CLASSES,1)},
                          family="Filename prefix before first underscore, normalizing optional uav prefix. "
                                 "A shared prefix flags potential capture family overlap; absence does not establish scene independence. "
                                 "Equal CRC32 and byte count is a screening key for exact JPEG candidates, not perceptual deduplication.",
                          truncation_and_occlusion="Raw official integer flag distributions on legal targets."),
                pipeline_scope="Only static asset and annotation inventory; no filtering by model outputs, training, scoring, or new final evidence.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--det",type=Path,default=LOCAL_DATASETS/"visdrone_det2019")
    parser.add_argument("--vid-train",type=Path,default=LOCAL_DATASETS/"VisDrone2019-VID-train.zip")
    parser.add_argument("--vid-val",type=Path,default=LOCAL_DATASETS/"VisDrone2019-VID-val.zip")
    parser.add_argument("--e10",type=Path,required=True)
    parser.add_argument("--e48",type=Path,required=True)
    parser.add_argument("--test-head",type=Path)
    parser.add_argument("--test-tail",type=Path)
    parser.add_argument("--official-access-receipt",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if bool(args.test_head)!=bool(args.test_tail) or args.output.exists():
        parser.error("Use both optional official ranges and a fresh output")
    result=inventory(args)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as file:
        file.write(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print(args.output,sha(args.output),flush=True)


if __name__=="__main__":
    main()
