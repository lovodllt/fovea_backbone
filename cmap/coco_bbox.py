"""COCO 80-class detection decode, official bbox export, and adapter acceptance."""

import argparse
from dataclasses import dataclass
from functools import cached_property
import hashlib
from importlib.metadata import version
import inspect
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import batched_nms

from v3.data import invert_boxes

NUM_CLASSES=80
TOPK_PER_LEVEL=1000
SCORE_THRESHOLD=.01
NMS_IOU=.6
MAX_DETECTIONS=100


@dataclass(frozen=True)
class CategoryMap:
    category_ids: tuple[int,...]

    @classmethod
    def from_categories(cls,categories):
        ids=tuple(sorted(int(row["id"]) for row in categories))
        if len(ids)!=NUM_CLASSES or len(set(ids))!=NUM_CLASSES or min(ids)<1:
            raise ValueError("Expected 80 distinct positive official categories")
        return cls(ids)

    @cached_property
    def category_to_label(self):
        return {cat:i for i,cat in enumerate(self.category_ids)}

    def encode(self,category_id):
        return self.category_to_label[category_id]

    def decode(self,label):
        if not 0<=label<len(self.category_ids):
            raise ValueError(f"COCO internal label out of range: {label}")
        return self.category_ids[label]


@torch.no_grad()
def decode_candidates(head,raw,geometries):
    """Same score/ranking as VisDrone with zero-based labels and 80 channels."""
    if len(geometries)!=raw[0]["cls"].shape[0]:
        raise ValueError("One geometry per image is required")
    grids=[head._points(level,stride) for level,stride in zip(raw,head.strides,strict=True)]
    result=[]
    for index,geometry in enumerate(geometries):
        boxes,scores,labels=[],[],[]
        for level,points in zip(raw,grids,strict=True):
            rect=points.new_tensor(geometry.valid_rect)
            cls=level["cls"][index].flatten(1).T.float().sigmoid()
            ctr=level["centerness"][index].flatten().float().sigmoid()
            if cls.shape[1]!=NUM_CLASSES:
                raise ValueError("COCO decode expects all 80 internal class channels")
            score=(cls*ctr[:,None]).sqrt()
            score=score.masked_fill(~head._inside(points,rect)[:,None],0)
            values,indices=score.flatten().topk(min(TOPK_PER_LEVEL,score.numel()))
            keep=values>SCORE_THRESHOLD
            values,indices=values[keep],indices[keep]
            point_idx=torch.div(indices,NUM_CLASSES,rounding_mode="floor")
            distance=level["box"][index].flatten(1).T[point_idx]
            decoded=head._decode(points[point_idx],distance)
            decoded=torch.minimum(torch.maximum(decoded,rect[:2].repeat(2)),rect[2:].repeat(2))
            keep=(decoded[:,2:]>decoded[:,:2]).all(dim=1)
            boxes.append(decoded[keep])
            scores.append(values[keep])
            labels.append(indices[keep]%NUM_CLASSES)
        result.append(dict(boxes=torch.cat(boxes),scores=torch.cat(scores),labels=torch.cat(labels)))
    return result


@torch.no_grad()
def postprocess_candidates(candidates,geometries):
    result=[]
    for candidate,geometry in zip(candidates,geometries,strict=True):
        boxes,scores,labels=(candidate[key] for key in ("boxes","scores","labels"))
        keep=batched_nms(boxes,scores,labels,NMS_IOU)[:MAX_DETECTIONS]
        result.append(dict(boxes=invert_boxes(boxes[keep],geometry).cpu(),
                           scores=scores[keep].cpu(),labels=labels[keep].cpu()))
    return result


def export_detections(predictions,image_ids,categories):
    """Convert native xyxy and internal zero-based class indices to COCO JSON records."""
    rows=[]
    if len(set(image_ids))!=len(image_ids):
        raise ValueError("Expected distinct image IDs at export")
    for pred,image_id in zip(predictions,image_ids,strict=True):
        boxes,scores,labels=(pred[key].detach().cpu() for key in ("boxes","scores","labels"))
        if (boxes.shape!=(len(scores),4) or labels.shape!=scores.shape or scores.ndim!=1
                or labels.is_floating_point() or len(scores)>MAX_DETECTIONS
                or not torch.isfinite(boxes).all() or not torch.isfinite(scores).all()
                or (boxes[:,:2]<0).any() or (boxes[:,2:]<=boxes[:,:2]).any()
                or ((scores<0)|(scores>1)).any()):
            raise ValueError(f"Invalid native predictions for image {image_id}")
        xywh=torch.cat((boxes[:,:2],boxes[:,2:]-boxes[:,:2]),dim=1)
        for box,score,label in zip(xywh.tolist(),scores.tolist(),labels.tolist(),strict=True):
            rows.append(dict(image_id=int(image_id),category_id=categories.decode(label),bbox=box,score=score))
    return rows


def score_bbox(ground_truth, predictions):
    """Run unmodified pycocotools COCOeval on every supplied GT image and class."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if isinstance(ground_truth,(str,Path)):
        ground_truth=COCO(str(ground_truth))
    cats=CategoryMap.from_categories(ground_truth.dataset["categories"])
    all_ids=sorted(ground_truth.getImgIds())
    if not all_ids:
        raise ValueError("COCO evaluator needs a nonempty GT image set")
    images=set(all_ids)
    counts={}
    for row in predictions:
        iid,cid=row["image_id"],row["category_id"]
        counts[iid]=counts.get(iid,0)+1
        if iid not in images or cid not in cats.category_to_label or counts[iid]>MAX_DETECTIONS:
            raise ValueError("Prediction image/category ID or per-image count violates the COCO contract")
    if predictions:
        detections=ground_truth.loadRes([dict(row,bbox=list(row["bbox"])) for row in predictions])
    else:
        # loadRes indexes anns[0]; an actual empty result needs the equivalent API index.
        detections=COCO()
        detections.dataset=dict(images=ground_truth.dataset["images"],
                                categories=ground_truth.dataset["categories"],annotations=[])
        detections.createIndex()
    scorer=COCOeval(ground_truth,detections,iouType="bbox")
    scorer.params.imgIds=all_ids
    scorer.params.catIds=list(cats.category_ids)
    scorer.evaluate()
    scorer.accumulate()
    scorer.summarize()
    precision=scorer.eval["precision"][:,:,:,0,-1]
    per_category={}
    for i,cid in enumerate(scorer.params.catIds):
        valid=precision[:,:,i]
        valid=valid[valid>=0]
        per_category[str(cid)]=float(valid.mean()) if len(valid) else None
    keys=("AP","AP50","AP75","APs","APm","APl","AR1","AR10","AR100","ARs","ARm","ARl")
    return dict(zip(keys,scorer.stats.astype(float).tolist(),strict=True)) | dict(
        AP_per_official_category=per_category,imgs=len(all_ids),imgIds=all_ids,
        catIds=list(cats.category_ids),iouType="bbox",maxDets=scorer.params.maxDets,
        iouThrs=scorer.params.iouThrs.tolist(),pycocotools=version("pycocotools"))


def check_adapter(val_annotation):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from v3.data import eval_geometry, prepare_rgb, transform_boxes
    from .joint_model import JointModel, core_labels, xy_grid
    from .check_operator import state_hash

    torch.set_num_threads(2)
    official=COCO(str(val_annotation))
    cats=CategoryMap.from_categories(official.dataset["categories"])
    if (len(official.getImgIds())!=5000 or tuple(cats.category_ids)==tuple(range(1,81))
            or any(cats.decode(cats.encode(cid))!=cid for cid in cats.category_ids)):
        raise ValueError("Full official val or sparse category round trip is invalid")
    params=COCOeval(official,iouType="bbox").params
    if params.maxDets!=[1,10,100] or not np.allclose(params.iouThrs,np.arange(.5,1.,.05)):
        raise ValueError("Installed COCOeval bbox defaults differ from the expected official contract")

    g=eval_geometry((373,619),(640,640))
    native=torch.tensor([[3.5,8.,121.,94.],[0.,0.,619.,373.]])
    restore=invert_boxes(transform_boxes(native,g),g)
    torch.testing.assert_close(restore,native,atol=5e-5,rtol=0)

    torch.manual_seed(215)
    vis=JointModel()
    vtotal=sum(p.numel() for p in vis.parameters())
    if state_hash(vis)!="8f1ea528206088238134f8fd2f240531928c554272abec0658ac4a6135df8516":
        raise ValueError("Default VisDrone initialization changed")
    vgeometry=eval_geometry((32,64),(32,64))
    fake=dict(cls=torch.full((1,10,1,1),-50.),box=torch.ones(1,4,1,1),
              centerness=torch.full((1,1,1,1),50.))
    fake["cls"][0,9]=50.
    vr=vis.head.predict([fake]*4,[vgeometry])[0]
    if len(vr["labels"])<1 or not (vr["labels"]==10).all():
        raise ValueError("Default VisDrone decode no longer returns 1-based labels")
    del vis
    torch.manual_seed(215)
    model=JointModel(num_classes=NUM_CLASSES).eval()
    total=sum(p.numel() for p in model.parameters())
    if (vtotal,total)!=(10279631,10288661):
        raise ValueError(f"Unexpected parameter counts: {(vtotal,total)}")
    target=dict(boxes=torch.tensor([[8.,8.,28.,28.]]),labels=torch.tensor([0]),
                ignore_boxes=torch.tensor([[0.,0.,36.,32.]]))
    crowd_only=dict(boxes=torch.empty(0,4),labels=torch.empty(0,dtype=torch.long),
                    ignore_boxes=target["ignore_boxes"])
    rect=torch.tensor([[0.,0.,64.,32.]])
    blank={}
    raw=[]
    centers=[]
    for stride in model.head.strides:
        h,w=32//stride,64//stride
        def tile(c,fill):
            return torch.full((1,c,h,w),float(fill))
        level=dict(cls=tile(80,0).requires_grad_(),box=tile(4,stride),centerness=tile(1,0))
        raw.append(level)
        centers.append(model.head._points(level,stride))
        blank[stride]=level
    center=torch.cat(centers)[None]
    loss,records,assign=model.head.loss_batch(raw,[target],rect,[center],return_assignments=True)
    grad=torch.autograd.grad(loss,raw[0]["cls"])[0]
    positive=assign[4]["positive"][0,0]
    usable=assign[4]["usable"][0,0]
    if (records[0]["represented_targets"]!=1 or not positive.any() or not usable[positive].all()
            or not (grad[0,0][positive]<0).all() or grad[0,:,0,0].count_nonzero()):
        raise ValueError("Crowd ignore confused the class-0 positive or failed to suppress negatives")
    core=core_labels(xy_grid(raw[0]["cls"],4),torch.ones_like(raw[0]["centerness"],dtype=torch.bool),[target])
    if (core[0,0,4,4]>=0 or core[0,0,0,10]!=0):
        raise ValueError("Crowd is not excluded from auxiliary supervision")
    crowd_loss,crowd_rows,ca=model.head.loss_batch(raw,[crowd_only],rect,[center],return_assignments=True)
    crowd_grad=torch.autograd.grad(crowd_loss,raw[0]["cls"])[0]
    if (not crowd_loss.isfinite() or crowd_rows[0]["positive_points"] or ca[4]["usable"][0,0,0,0]
            or not ca[4]["usable"][0,0,0,10] or crowd_grad[0,:,0,0].count_nonzero()
            or crowd_grad[0,:,0,10].count_nonzero()==0):
        raise ValueError("Crowd-only image failed loss and background isolation")

    synth_geometry=eval_geometry((32,64),(32,64))
    with torch.no_grad():
        blank[4]["cls"].fill_(50.)
        for stride in (8,16,32):
            blank[stride]["cls"].fill_(-50.)
        before=model.head.decode_candidates(raw,[synth_geometry])
        after=model.head.postprocess_candidates(before,[synth_geometry])
        if len(before[0]["boxes"])<101 or len(after[0]["boxes"])!=100:
            raise ValueError("Raw candidates and official per-image cap were conflated")
        for level in raw:
            level["cls"].fill_(-50.)
        empty_model=model.head.predict(raw,[synth_geometry])
        if len(empty_model[0]["boxes"]) or export_detections(empty_model,[1],cats):
            raise ValueError("Empty detections did not round trip")
        blank[4]["cls"][0,79,0,0]=50.
        last=model.head.predict(raw,[synth_geometry])
        if last[0]["labels"].tolist()!=[79] or export_detections(last,[1],cats)[0]["category_id"]!=90:
            raise ValueError("Final class did not export as official category 90")

    coco=COCO()
    coco.dataset=dict(
        images=[dict(id=1,width=320,height=240),dict(id=2,width=320,height=240),dict(id=3,width=320,height=240)],
        categories=official.dataset["categories"],annotations=[
            dict(id=i+1,image_id=1,category_id=cats.category_ids[i],iscrowd=0,area=s*s,bbox=[x,y,s,s])
            for i,(x,y,s) in enumerate(((5,5,12),(40,40,42),(120,40,110)))
        ]+[dict(id=4,image_id=2,category_id=cats.category_ids[0],iscrowd=1,area=1600,bbox=[5,5,40,40])])
    coco.createIndex()
    ideal=[dict(score=1.0,**{k:row[k] for k in ("image_id","category_id","bbox")})
           for row in coco.dataset["annotations"]]
    score=score_bbox(coco,ideal)
    empty=score_bbox(coco,[])
    for key in ("AP","AP50","AP75","APs","APm","APl","AR100"):
        if not np.isclose(score[key],1) or not np.isclose(empty[key],0):
            raise ValueError(f"GT-perfect/empty COCOeval fixture score differs for {key}")
    if len(score["AP_per_official_category"])!=80 or score["imgs"]!=3:
        raise ValueError("COCOeval fixture did not keep all categories/images")
    model_sha=state_hash(model)
    input_geometry=eval_geometry((27,53),(32,64))
    rgb=torch.arange(27*53*3,dtype=torch.int32).remainder(256).to(torch.uint8).reshape(27,53,3)
    fixture_images=prepare_rgb(rgb,input_geometry)
    fixture_rect=torch.tensor([input_geometry.valid_rect],dtype=torch.float32)
    fixture_target=dict(boxes=transform_boxes(torch.tensor([[2.,2.,19.,20.],[30.,6.,47.,24.]]),input_geometry),
                        labels=torch.tensor([0,79]),ignore_boxes=torch.empty(0,4))
    routes={}
    for arm,on in (("OFF",False),("ON",True)):
        with torch.autocast("cpu",dtype=torch.bfloat16):
            out,detail=model(fixture_images,fixture_rect,use_mass=on,return_details="loss")
            complete,metrics=model.loss(out,[fixture_target],fixture_rect,detail,auxiliary=True)
        if not complete.isfinite() or metrics[0]["represented_targets"]!=2:
            raise ValueError(f"COCO tiny-model {arm} full bbox loss failed")
        grad=torch.autograd.grad(complete,model.head.classifier.weight)[0]
        if not grad.isfinite().all() or not grad[[0,79]].abs().sum((1,2,3)).gt(0).all():
            raise ValueError(f"Classifier endpoints did not receive {arm} gradients")
        pred=model.head.predict(out,[input_geometry])
        exported=export_detections(pred,[1],cats)
        routes[arm]=dict(output_channels=[level["cls"].shape[1] for level in out],
                         loss=float(complete.detach()),represented_targets=metrics[0]["represented_targets"],
                         final_detections=len(exported),finite_class_zero_and_79_gradients=True)
    if model_sha!=state_hash(model):
        raise ValueError("CPU fixture modified the COCO initialization")
    info=dict(passed=True,scope="CPU adapter fixture; no full-val model inference, no training",
        category_mapping=dict(round_trip=True,internal_first_last=[0,79],category_ids=list(cats.category_ids)),
        model=dict(init_sha256_80=state_hash(model),num_classes=80,params_10=vtotal,params_80=total,
                   params_difference=total-vtotal,visdrone_10class_retained=True,
                   tiny_full_model_BF16=routes,optimizer_updates=0),
        letterbox=dict(original_hw=g.original_hw,resized_hw=g.resized_hw,offset_xy=g.offset_xy,
                       scale_xy=g.scale_xy,valid_rect=g.valid_rect,max_roundtrip_abs_px=float((native-restore).abs().max())),
        crowd=dict(matched_non_crowd_gt=records[0]["represented_targets"],class_zero_positive=True,
                   crowd_negatives_suppressed=True,crowd_excluded_from_aux=True,crowd_only_loss_finite=True,
                   outside_crowd_background_supervised=True),
        decode=dict(raw_candidates=len(before[0]["boxes"]),capped_final=len(after[0]["boxes"]),
                    zero_prediction_roundtrip=True,topk_per_level=TOPK_PER_LEVEL,score_threshold=SCORE_THRESHOLD,
                    score_rule="sqrt(sigmoid(class)*sigmoid(quality))",nms_iou=NMS_IOU),
        official_val=dict(annotation_sha256=hashlib.sha256(val_annotation.read_bytes()).hexdigest(),
            image_ids_count=len(official.getImgIds()),image_ids_sha256=hashlib.sha256(
                json.dumps(sorted(official.getImgIds()),separators=(",",":")).encode()).hexdigest(),
            scorer="pycocotools.COCOeval",iouType="bbox",maxDets=params.maxDets,iouThrs=params.iouThrs.tolist(),
            pycocotools=version("pycocotools"),
            scorer_python_source_sha256=hashlib.sha256(Path(inspect.getfile(COCOeval)).read_bytes()).hexdigest()),
        scorer_fixture=dict(perfect=score,empty=empty))
    return info


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-annotation",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True,help="Path to coco_adapter_checks.json")
    args=parser.parse_args()
    value=check_adapter(args.val_annotation)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
