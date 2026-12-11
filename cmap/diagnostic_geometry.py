"""Frozen diagnostic A: box geometry, scores and exact production candidate funnel."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import csv

import numpy as np
import torch
from torchvision.ops import batched_nms

from v3.data import invert_boxes
from .coco_bbox import MAX_DETECTIONS, NMS_IOU, NUM_CLASSES, SCORE_THRESHOLD, TOPK_PER_LEVEL


IOU_THRESHOLDS=(.50,.75)
STRIDES=(4,8,16,32)
FunnelStages=("topk","score","clip","nms","max100")
SIZE_NAMES=("<6","6-10","10-20",">=20")


def iou_matrix(gt,boxes):
    lo=np.maximum(gt[:,None,:2],boxes[None,:,:2])
    hi=np.minimum(gt[:,None,2:],boxes[None,:,2:])
    area=np.maximum(hi-lo,0).prod(-1)
    union=(gt[:,2:]-gt[:,:2]).prod(-1)[:,None]+(boxes[:,2:]-boxes[:,:2]).prod(-1)[None,:]-area
    return np.divide(area,union,out=np.zeros_like(area),where=union>0)


def max_match(links,n_candidates):
    """Exact cardinality at fixed IoU threshold, never score-greedy."""
    if not len(links) or not n_candidates or not any(len(x) for x in links):
        return np.full(len(links),-1,dtype=int)
    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import maximum_bipartite_matching
    except ImportError:
        owner={}
        def augment(gt,seen):
            for box in links[gt]:
                if box in seen:
                    continue
                seen.add(box)
                if box not in owner or augment(owner[box],seen):
                    owner[box]=gt
                    return True
            return False
        for gt in sorted(range(len(links)),key=lambda i:len(links[i])):
            augment(gt,set())
        result=np.full(len(links),-1,dtype=int)
        for box,gt in owner.items():
            result[gt]=box
        return result
    indptr=np.r_[0,np.cumsum([len(x) for x in links])]
    indices=np.concatenate(links)
    graph=csr_matrix((np.ones(len(indices),dtype=np.int8),indices,indptr),shape=(len(links),n_candidates))
    return maximum_bipartite_matching(graph,perm_type="column")


def native_unclipped(boxes,geometry):
    """Inverse v3 geometry before its final native-image clamp."""
    x0,y0,x1,_=geometry.crop_xyxy
    sx,sy=geometry.scale_xy
    ox,oy=geometry.offset_xy
    x=(boxes[:,0::2]-ox)/sx
    y=(boxes[:,1::2]-oy)/sy+y0
    x=(x1-x).flip(-1) if geometry.flip else x+x0
    return torch.stack((x[:,0],y[:,0],x[:,1],y[:,1]),dim=1)


def cpu(value):
    return value.detach().cpu().numpy()


def is_box(boxes):
    return boxes.isfinite().all(1)&(boxes[:,2:]>boxes[:,:2]).all(1)


@dataclass
class Candidates:
    boxes: np.ndarray
    labels: np.ndarray
    stride: np.ndarray
    point: np.ndarray


def pack(boxes,labels,strides,points,keep):
    return Candidates(cpu(boxes[keep]).astype(np.float64),cpu(labels[keep]),cpu(strides[keep]),cpu(points[keep]))


def matching_evidence(gt,gt_labels,size_groups,candidates,same_class=True,want_best=False):
    n=len(gt)
    links={t:[[] for _ in gt] for t in IOU_THRESHOLDS}
    best_iou=np.zeros(n)
    best_pos=np.full(n,-1,dtype=int)
    for start in range(0,len(candidates.boxes),2048):
        boxes=candidates.boxes[start:start+2048]
        overlap=iou_matrix(gt,boxes)
        if want_best and n:
            ind=overlap.argmax(1)
            values=overlap[np.arange(n),ind]
            improve=(values>best_iou)|(best_pos<0)
            best_iou[improve]=values[improve]
            best_pos[improve]=start+ind[improve]
        agreement=(gt_labels[:,None]==candidates.labels[None,start:start+len(boxes)]) if same_class else None
        for t in IOU_THRESHOLDS:
            accepted=overlap>=t
            if agreement is not None:
                accepted &= agreement
            for i,row in enumerate(accepted):
                selected=np.flatnonzero(row)
                if len(selected):
                    links[t][i].append(start+selected)
    counts={}
    matched={}
    slices={"all":np.arange(n),**size_groups}
    for t,edges in links.items():
        formed=[np.concatenate(row) if row else np.empty(0,dtype=int) for row in edges]
        for name,indices in slices.items():
            match=max_match([formed[i] for i in indices],len(candidates.boxes))
            label=f"{name}/IoU{int(t*100)}"
            counts[label]={"matched":int((match>=0).sum()),"gt":len(indices)}
            if name=="all":
                matched[t]=match
        for stride in STRIDES:
            subset=[row[candidates.stride[row]==stride] for row in formed]
            match=max_match(subset,len(candidates.boxes))
            counts[f"S{stride}/IoU{int(t*100)}"]={"matched":int((match>=0).sum()),"gt":n}
    return counts,matched,best_iou,best_pos


def stage_members(top,score,clip,nms,final):
    return {stage:set(map(int,cpu(value))) for stage,value in zip(FunnelStages,(top,score,clip,nms,final),strict=True)}


def first_exclusion(identity,members):
    return next((stage for stage in FunnelStages if identity not in members[stage]),"kept_max100")


def rank_values(sorted_scores,target_scores):
    """One plus number strictly higher; exact ties share rank."""
    if not len(target_scores):
        return torch.empty_like(target_scores,dtype=torch.long)
    return len(sorted_scores)-torch.searchsorted(sorted_scores,target_scores.contiguous(),right=True)+1


def compact_gt(gt,pred):
    iou=float(iou_matrix(gt[None],pred[None])[0,0])
    delta=(pred[:2]+pred[2:]-gt[:2]-gt[2:])*.5
    size=(pred[2:]-pred[:2])-(gt[2:]-gt[:2])
    return dict(iou=iou,center_error_px=float(np.linalg.norm(delta)),abs_width_error_px=abs(float(size[0])),
                abs_height_error_px=abs(float(size[1])))


@torch.inference_mode()
def analyze_image(head,raw,target,geometry,*,image_id=None,gt_sizes=None):
    """One frozen B1 output. Geometry consumes canvas targets, RGB is never needed."""
    device=raw[0]["cls"].device
    if raw[0]["cls"].shape[0]!=1:
        raise ValueError("Diagnostic A requires one image per frozen forward")
    rect=torch.tensor(geometry.valid_rect,dtype=torch.float32,device=device)
    original_boxes=target.get("boxes_original")
    gt=(original_boxes if original_boxes is not None else invert_boxes(target["boxes"],geometry)).to(device).float()
    gt_labels=target["labels"].to(device).long()
    input_sizes=np.asarray(SIZE_NAMES)[np.digitize(
        cpu((target["boxes"][:,2:]-target["boxes"][:,:2]).amin(1)),[6,10,20])]
    official_sizes=None if gt_sizes is None else np.asarray(gt_sizes,dtype=str)
    size_groups={f"input_short_side={s}":np.flatnonzero(input_sizes==s) for s in SIZE_NAMES}
    if official_sizes is not None:
        if official_sizes.shape!=(len(gt),) or not set(official_sizes)<=set("sml"):
            raise ValueError("Expected size labels s/m/l from the frozen official area in GT order")
        size_groups.update({f"official_area={s}":np.flatnonzero(official_sizes==s) for s in "sml"})
    gt_np=cpu(gt).astype(np.float64)
    label_np=cpu(gt_labels)
    parts=[]
    top_ids=[]
    cursor=0
    for stride,level in zip(head.strides,raw,strict=True):
        points=head._points(level,stride)
        distances=level["box"][0].flatten(1).T
        # Same dtype/operations as the live reader, then create diagnostic views.
        decoded=head._decode(points,distances)
        logits=level["cls"][0].flatten(1).T.float()
        cls=logits.sigmoid()
        argclass=logits.argmax(1)
        quality=level["centerness"][0].flatten().float().sigmoid()
        if cls.shape[1]!=NUM_CLASSES:
            raise ValueError("Diagnostic expects 80 COCO classifier outputs")
        inside=head._inside(points,rect)
        scores=(cls*quality[:,None]).sqrt().masked_fill(~inside[:,None],0)
        _,local=scores.flatten().topk(min(TOPK_PER_LEVEL,scores.numel()))
        top_ids.append(local+cursor*NUM_CLASSES)
        parts.append((points,decoded,cls,quality,inside,scores,argclass,
                      torch.full((len(points),),stride,dtype=torch.long,device=device)))
        cursor+=len(points)
    points,canvas,cls,quality,inside,scores,argclass,strides=(torch.cat(items) for items in zip(*parts,strict=True))
    original=native_unclipped(canvas,geometry)
    clipped=torch.minimum(torch.maximum(canvas,rect[:2].repeat(2)),rect[2:].repeat(2))
    legal=is_box(canvas)
    ordinal=torch.arange(len(points),device=device)
    raw_selection=inside&legal
    retained=pack(original,argclass,strides,ordinal,raw_selection)
    geo,geomatch,best_iou,best_index=matching_evidence(gt_np,label_np,size_groups,retained,False,True)
    argmax,argmatch,_,_=matching_evidence(gt_np,label_np,size_groups,retained)
    cover={"raw_geometry":geo,"raw_argmax":argmax}
    gt_matched={"raw_geometry":geomatch,"raw_argmax":argmatch}

    top=torch.cat(top_ids)
    flatten=scores.flatten()
    score=top[flatten[top]>SCORE_THRESHOLD]
    score_point=score//NUM_CLASSES
    ok=is_box(clipped[score_point])
    clip_ids=score[ok]
    clip_point=clip_ids//NUM_CLASSES
    # Same device kernel/tie behavior as official live COCO postprocess.
    keep=batched_nms(clipped[clip_point],flatten[clip_ids],clip_ids%NUM_CLASSES,NMS_IOU)
    nms=clip_ids[keep]
    final=nms[:MAX_DETECTIONS]
    member=stage_members(top,score,clip_ids,nms,final)
    selected_steps=tuple(zip(FunnelStages,(top,score,clip_ids,nms,final),strict=True))
    stage_counts={}
    for name,values in selected_steps:
        ip=values//NUM_CLASSES
        stage_boxes=original[ip] if name in ("topk","score") else invert_boxes(clipped[ip],geometry)
        keep=inside[ip]&is_box(stage_boxes)
        bundle=pack(stage_boxes,values%NUM_CLASSES,strides[ip],ip,keep)
        cover[name],gt_matched[name],_,_=matching_evidence(gt_np,label_np,size_groups,bundle)
        stage_counts[name]=dict(production_slots=len(values),comparable_non_degenerate_valid=len(bundle.boxes),
                                 per_stride={str(s):int((bundle.stride==s).sum()) for s in STRIDES})
    # Independent parity on the actual reader and CPU returned selection.
    expected=head.predict(raw,[geometry])[0]
    finalp=final//NUM_CLASSES
    if (not torch.equal(expected["boxes"],invert_boxes(clipped[finalp],geometry).cpu())
            or not torch.equal(expected["scores"],flatten[final].cpu())
            or not torch.equal(expected["labels"],(final%NUM_CLASSES).cpu())):
        raise ValueError("Diagnostic replay diverged from the actual COCO decoder")

    mapped_target={k:v.to(device) if torch.is_tensor(v) else v for k,v in target.items()}
    assignment,usable,fallback=head.assign_all(raw,mapped_target,rect,points,strides.float())
    assigned=torch.where(assignment>=0)[0]
    gt_at=assignment[assigned]
    any_best=best_index>=0
    best_gtid=torch.from_numpy(np.flatnonzero(any_best)).to(device)
    best_points=torch.from_numpy(retained.point[best_index[any_best]]).to(device)
    inspected=torch.cat((assigned,best_points))
    inspected_gt=torch.cat((gt_at,best_gtid))
    inspected_cls=gt_labels[inspected_gt]
    gt_scores=scores[inspected,inspected_cls]
    sorted_global=torch.sort(scores[inside].flatten()).values
    global_rank=rank_values(sorted_global,gt_scores)
    local_rank=torch.zeros_like(global_rank)
    for stride in STRIDES:
        ix=strides[inspected]==stride
        if ix.any():
            local_rank[ix]=rank_values(torch.sort(scores[(strides==stride)&inside].flatten()).values,gt_scores[ix])
    arglabel=argclass[inspected]
    number=np.column_stack((cpu(inspected),cpu(inspected_gt),cpu(inspected_cls),cpu(arglabel),
                           cpu(strides[inspected]),cpu(global_rank),cpu(local_rank))).astype(np.int64)
    inspected_box=cpu(original[inspected]).astype(np.float64)
    inspected_valid=cpu(legal[inspected])
    scalar=np.column_stack((cpu(cls[inspected,inspected_cls]),cpu(cls[inspected,arglabel]),
                            cpu(quality[inspected]),cpu(gt_scores)))
    observed=[]
    for (point,gid,category,arg,stride,overall,local),box,valid,prob in zip(
            number,inspected_box,inspected_valid,scalar,strict=True):
        finite_probability=[float(p) if np.isfinite(p) else None for p in prob]
        observed.append(dict(point_id=int(point),gt_index=int(gid),gt_class=int(category),argmax_class=int(arg),
             input_short_side_bin=str(input_sizes[gid]),
             official_area_bin=None if official_sizes is None else str(official_sizes[gid]),
             stride=int(stride),gt_class_global_rank=int(overall),gt_class_level_rank=int(local),
             gt_class_sigmoid=finite_probability[0],argmax_sigmoid=finite_probability[1],
             quality_sigmoid=finite_probability[2],joint_score=finite_probability[3],box_xyxy=box.tolist() if np.isfinite(box).all() else None,
             first_eliminated_at=first_exclusion(int(point*NUM_CLASSES+category),member),
             errors=compact_gt(gt_np[gid],box) if valid else None))
    best={x["gt_index"]:x for x in observed[len(assigned):]}
    per_gt=[dict(gt_index=i,gt_class=int(c),input_short_side_bin=str(input_sizes[i]),
                 official_area_bin=None if official_sizes is None else str(official_sizes[i]),gt_xyxy=gt_np[i].tolist(),
                 best_raw=best.get(i),iou75_matched={stage:bool(found[.75][i]>=0)
                                                     for stage,found in gt_matched.items()})
            for i,c in enumerate(label_np)]
    bg=inside&usable&(assignment<0)
    bins=np.linspace(0,1,11)
    background_hist={name:np.histogram(cpu(values),bins=bins)[0].tolist() for name,values in (
        ("best_class_sigmoid",cls[bg].amax(1)),("quality_sigmoid",quality[bg]),("best_joint_score",scores[bg].amax(1)))}
    geometry_counts={str(s):dict(all_points=int((strides==s).sum()),valid_points=int(((strides==s)&inside).sum()),
        nonfinite_boxes=int(((strides==s)&inside&~canvas.isfinite().all(1)).sum()),
        degenerate_finite_boxes=int(((strides==s)&inside&canvas.isfinite().all(1)&~legal).sum()),
        canvas_clip_changed=int(((strides==s)&raw_selection&(canvas!=clipped).any(1)).sum()),
        canvas_clip_degenerate=int(((strides==s)&raw_selection&~is_box(clipped)).sum()))
        for s in STRIDES}
    assigned_points=observed[:len(assigned)]
    for entry,was_fallback in zip(assigned_points,cpu(fallback[assigned]).tolist(),strict=True):
        entry["fallback"]=bool(was_fallback)
    return dict(image_id=image_id if image_id is not None else target.get("image_id",target.get("id")),
                gt_count=len(gt),coverage=cover,per_gt=per_gt,assigned=assigned_points,
                stage_counts=stage_counts,geometry_counts=geometry_counts,background_histograms=background_hist,
                final_predictions={key:value.tolist() for key,value in expected.items()},
                official_decode_exact_parity=True)


def stat(values):
    data=np.asarray(values,dtype=float)
    data=data[np.isfinite(data)]
    if not len(data):
        return None
    return {"n":len(data),"mean":float(data.mean()),"p50":float(np.percentile(data,50)),
            "p95":float(np.percentile(data,95))}


def ranks(values):
    order=np.argsort(values,kind="stable")
    a=values[order]
    borders=np.r_[0,np.flatnonzero(a[:-1]!=a[1:])+1,len(a)]
    means=(borders[:-1]+borders[1:]-1)*.5
    result=np.empty(len(a))
    result[order]=np.repeat(means,np.diff(borders))
    return result


def scored_summary(rows):
    known=[row for row in rows if row["errors"] is not None]
    calibrated=[row for row in known if row["quality_sigmoid"] is not None]
    quality=np.asarray([row["quality_sigmoid"] for row in calibrated],dtype=float)
    iou=np.asarray([row["errors"]["iou"] for row in calibrated],dtype=float)
    corr=float(np.corrcoef(ranks(quality),ranks(iou))[0,1]) if len(quality)>1 and np.ptp(quality)>0 and np.ptp(iou)>0 else None
    calibration=[]
    for b in range(10):
        selected=(quality>=b/10)&((quality<(b+1)/10) if b<9 else (quality<=1))
        calibration.append(dict(bin=b,n=int(selected.sum()),
                                quality_mean=float(quality[selected].mean()) if selected.any() else None,
                                iou_mean=float(iou[selected].mean()) if selected.any() else None,
                                iou75_rate=float((iou[selected]>=.75).mean()) if selected.any() else None))
    score_stats={key:stat([x[key] for x in rows]) for key in (
        "gt_class_sigmoid","argmax_sigmoid","quality_sigmoid","joint_score","gt_class_level_rank","gt_class_global_rank")}
    errors={key:stat([item["errors"][key] for item in known]) for key in (
        "iou","center_error_px","abs_width_error_px","abs_height_error_px")}
    return dict(count=len(rows),invalid_boxes=len(rows)-len(known),scores=score_stats,errors=errors,
                assigned_or_best_class_correct=sum(r["argmax_class"]==r["gt_class"] for r in rows),
                quality_iou_spearman=corr,quality_iou_calibration=calibration,
                first_eliminated_at=dict(Counter(r["first_eliminated_at"] for r in rows)))


class GeometryRunner:
    """Call image once per raw image and optionally aggregate it with add."""
    def __init__(self):
        self.rows=[]
    def image(self,head,raw,target,geometry,*,image_id=None,gt_sizes=None):
        return analyze_image(head,raw,target,geometry,image_id=image_id,gt_sizes=gt_sizes)
    def add(self,image_result):
        self.rows.append(image_result)
    def finish(self):
        count=defaultdict(lambda:defaultdict(Counter))
        shape=defaultdict(Counter)
        slots=defaultdict(Counter)
        bg=defaultdict(lambda:np.zeros(10,dtype=np.int64))
        assigned=[]
        gt=[]
        for row in self.rows:
            identifier=row["image_id"]
            for stage,blocks in row["coverage"].items():
                for label,sub in blocks.items():
                    count[stage][label].update(sub)
            for stride,geometry in row["geometry_counts"].items():
                shape[stride].update(geometry)
            for stage,col in row["stage_counts"].items():
                slots[stage].update({k:v for k,v in col.items() if k!="per_stride"})
                slots[stage].update({f"S{s}":n for s,n in col["per_stride"].items()})
            for name,values in row["background_histograms"].items():
                bg[name]+=values
            assigned.extend(dict(copy,image_id=identifier) for copy in row["assigned"])
            gt.extend(dict(copy,image_id=identifier) for copy in row["per_gt"])
        if len({row["image_id"] for row in self.rows})!=len(self.rows):
            raise ValueError("Duplicate matched image in one diagnostic condition")
        by_stride={str(s):scored_summary([x for x in assigned if x["stride"]==s]) for s in STRIDES}
        best=[row["best_raw"] for row in gt if row["best_raw"] is not None]
        def histogram(field):
            values=np.asarray([x[field] for x in assigned],dtype=float)
            return np.histogram(values[np.isfinite(values)],bins=np.linspace(0,1,11))[0].tolist()
        for item in shape.values():
            legal=item["valid_points"]-item["nonfinite_boxes"]-item["degenerate_finite_boxes"]
            item["canvas_clip_changed_fraction_given_legal"]=item["canvas_clip_changed"]/legal if legal else None
        return dict(images=len(self.rows),gt=len(gt),coverage=count,geometry_counts=shape,funnel_counts=slots,
                    assigned=scored_summary(assigned),assigned_by_stride=by_stride,
                    assigned_by_official_area={a:scored_summary([x for x in assigned if x["official_area_bin"]==a])
                                                for a in "sml"},
                    assigned_by_input_short_side={a:scored_summary([x for x in assigned if x["input_short_side_bin"]==a])
                                                  for a in SIZE_NAMES},
                    assigned_score_histograms={k:histogram(k) for k in ("gt_class_sigmoid","argmax_sigmoid",
                                                "quality_sigmoid","joint_score")},
                    best_raw_per_gt=scored_summary(best),background_score_histograms={k:v.tolist() for k,v in bg.items()},
                    histogram_edges=np.linspace(0,1,11).tolist(),
                    per_gt=gt,assigned_points=assigned,
                    official_decode_exact_parity=all(r["official_decode_exact_parity"] for r in self.rows),
                    matching_scope="IoU thresholded max bipartite matching, independently rematched within each GT slice. "
                                   "Per-GT matching identity is one admissible optimum, not unique; stride slices each share the complete denominator.",
                    box_scope="Native original xyxy. Raw/topk/score use unclipped geometric boxes; clip/nms/max100 use clipped boxes. "
                              "Only valid point centers and finite nondegenerate boxes are included in each matching graph.",
                    score_rank_scope="Ranks are 1 + number of strictly higher scores amongst valid point/class slots. "
                                     "Tie membership and all eliminations use actual device TopK/NMS, not inferred ranks.")


def export_rows(path,records):
    """Flatten diagnostic scalars; leave nested values as explicit JSON cells."""
    import json
    keys=list(dict.fromkeys(key for row in records for key in row))
    with path.open("x",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=keys)
        writer.writeheader()
        for row in records:
            writer.writerow({k:json.dumps(v,allow_nan=False,separators=(",",":")) if isinstance(v,(list,dict)) else v
                             for k,v in row.items()})
