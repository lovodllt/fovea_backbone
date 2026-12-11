"""Full-image CMAP detector with paired quality modes and shared FCOS-style readout."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet34
from torchvision.ops import generalized_box_iou_loss, sigmoid_focal_loss

from stage1b.fast.runner import state_sha  # legacy stage1 import initialization
from v3.detector import DetectionHead

from .dynamic import DynamicLayer


def flat(x):
    return x.flatten(2).transpose(1,2)


class StaticHead(DetectionHead):
    def __init__(self, width, strides, edges, depth, classes, loss_weights):
        nn.Module.__init__(self)
        self.strides = tuple(strides)
        self.ranges = tuple(zip((0, *edges), (*edges, float("inf")), strict=True))
        self.loss_weights = loss_weights
        self.num_classes = classes

        def tower():
            return nn.Sequential(*(layer for _ in range(depth) for layer in
                (nn.Conv2d(width,width,3,padding=1),nn.GroupNorm(8,width),nn.SiLU())))

        self.cls_tower = tower()
        self.box_tower = tower()
        self.classifier = nn.Conv2d(width,classes,3,padding=1)
        self.regressor = nn.Conv2d(width,4,3,padding=1)
        self.centerness = nn.Conv2d(width,1,3,padding=1)
        for module in self.modules():
            if isinstance(module,nn.Conv2d):
                nn.init.normal_(module.weight,std=.01)
                nn.init.zeros_(module.bias)
        nn.init.constant_(self.classifier.bias, -math.log(99.))
        with torch.no_grad():
            self.regressor.bias[2:].fill_(math.log(math.expm1(2.)))

    def forward(self, features):
        out=[]
        for feature,stride in zip(features,self.strides,strict=True):
            box = self.box_tower(feature)
            offset, size = self.regressor(box).float().split(2,dim=1)
            half_size = F.softplus(size)*stride
            delta = offset*stride
            out.append(dict(cls=self.classifier(self.cls_tower(feature)),
                            box=torch.cat((half_size-delta,half_size+delta),dim=1),
                            centerness=self.centerness(box)))
        return out

    def decode_candidates(self, raw, geometries):
        if self.num_classes==10:
            return super().decode_candidates(raw,geometries)
        from .coco_bbox import decode_candidates
        return decode_candidates(self,raw,geometries)

    def postprocess_candidates(self, candidates, geometries):
        if self.num_classes==10:
            return super().postprocess_candidates(candidates,geometries)
        from .coco_bbox import postprocess_candidates
        return postprocess_candidates(candidates,geometries)

    @torch.no_grad()
    def assign_all(self, raw, target, rectangle, points, strides):
        matched, usable = self.assign(raw,target,rectangle)
        boxes = target["boxes"].float()
        fallback = torch.zeros_like(usable)
        counts = torch.bincount(matched[matched>=0],minlength=len(boxes))
        missing = torch.where(counts==0)[0].tolist()
        available = self._inside(points,rectangle)
        if missing and int(available.sum())<len(boxes):
            raise ValueError("A full-image canvas has fewer valid prediction points than its targets")
        for index in missing:
            box = boxes[index]
            center = (box[:2]+box[2:])*.5
            longest_half = float((box[2:]-box[:2]).max())*.5
            preferred = next(i for i,(_,high) in enumerate(self.ranges) if longest_half<=high)
            occupied = matched.clamp_min(0)
            spare = available & ((matched<0) | (counts[occupied]>1))
            # Prefer the usual FCOS scale where it has a spare point. No GT is
            # passed to the feature path, including the replacement case.
            on_level = spare & (strides==self.strides[preferred])
            spare = torch.where(on_level.any(),on_level,spare)
            chosen = (points-center).square().sum(-1).masked_fill(~spare,torch.inf).argmin().view(1)
            displaced = matched[chosen]
            counts.index_add_(0,displaced.clamp_min(0),-(displaced>=0).long())
            counts[index] += 1
            matched[chosen] = index
            usable[chosen] = True
            fallback[chosen] = True
        return matched,usable,fallback

    def loss_batch(self, raw, targets, rects, centers, *, include_center_aux=True, return_assignments=False,
                   return_records=True, return_matched=False):
        cls, dist, quality = (torch.cat([flat(level[key]).float() for level in raw],dim=1)
                              for key in ("cls","box","centerness"))
        grids=[self._points(level,stride) for level,stride in zip(raw,self.strides,strict=True)]
        points=torch.cat(grids)
        strides=torch.cat([p.new_full((len(p),),stride) for p,stride in zip(grids,self.strides,strict=True)])
        row_losses, records, assignments = [], [], []
        for index,target in enumerate(targets):
            matched, usable, fallback = self.assign_all(raw,target,rects[index],points,strides)
            positive = matched>=0
            reuse = getattr(self,'loss_index_reuse',False)
            if reuse:
                # Fixed call count per image: retain the original ordered 1-D
                # boolean-selection semantics without repeating nonzero work.
                positive_index = torch.nonzero(positive,as_tuple=True)[0]
                usable_index = torch.nonzero(usable,as_tuple=True)[0]
                ids = matched[positive_index]
            else:
                positive_index,usable_index = positive,usable
                ids = matched[positive]
            weight = positive.sum().clamp_min(1).float()
            boxes = target["boxes"][ids].float()
            if return_assignments:
                outside = fallback.clone()
                outside[positive_index] &= ~self._inside(points[positive_index],boxes)
                assignment = dict(fallback=fallback,outside_fallback=outside,positive=positive,usable=usable)
                if return_matched:
                    assignment["assigned_gt"] = matched
                assignments.append(assignment)
            gt_centers = (boxes[:,:2]+boxes[:,2:])*.5
            predicted = self._decode(points[positive_index],dist[index,positive_index])
            labels = torch.zeros_like(cls[index])
            if self.num_classes==10:
                labels[positive_index,target["labels"][ids]-1] = 1
            else:
                labels[positive_index] = F.one_hot(target["labels"][ids],self.num_classes).to(labels.dtype)
            classification = sigmoid_focal_loss(cls[index,usable_index],labels[usable_index],alpha=.25,gamma=2,reduction="sum")/weight
            giou = generalized_box_iou_loss(predicted,boxes,reduction="sum")/weight
            detached = predicted.detach()
            overlap=(torch.minimum(detached[:,2:],boxes[:,2:])-torch.maximum(detached[:,:2],boxes[:,:2])).clamp_min(0).prod(-1)
            union=(detached[:,2:]-detached[:,:2]).prod(-1)+(boxes[:,2:]-boxes[:,:2]).prod(-1)-overlap
            iou=overlap/union.clamp_min(1e-7)
            confidence=F.binary_cross_entropy_with_logits(quality[index,positive_index,0],iou,reduction="sum")/weight
            parts = dict(focal_cls=classification,giou=giou,iou_quality_bce=confidence,
                         )
            if include_center_aux:
                parts["center_aux_stride_normalized_smooth_l1"] = torch.stack([
                    F.smooth_l1_loss((round_center[index,positive_index].float()-gt_centers)/strides[positive_index,None],
                                     torch.zeros_like(gt_centers),reduction="sum")
                    for round_center in centers]).mean()/(2*weight)
            row_losses.append(sum(value*self.loss_weights[key] for key,value in parts.items()))
            if return_records:
                records.append(dict(targets=len(target["boxes"]),represented_targets=ids.unique().numel(),
                                    fallback_assignments=int(fallback.sum()),positive_points=int(positive.sum()),
                                    supervised_background=int((usable & ~positive).sum()),
                                    losses={key:float(val.detach()) for key,val in parts.items()}))
        result = torch.stack(row_losses).mean(),records
        if return_assignments:
            shaped = {stride:{} for stride in self.strides}
            for key in assignments[0]:
                values = torch.stack([row[key] for row in assignments])
                for stride,level,chunk in zip(self.strides,raw,values.split([len(grid) for grid in grids],dim=1),strict=True):
                    shaped[stride][key] = chunk.reshape(len(targets),1,*level["cls"].shape[-2:])
            return (*result,shaped)
        return result


class StaticDetector(nn.Module):
    def __init__(self, config):
        super().__init__()
        levels = config["levels"]
        self.strides = tuple(levels["strides"])
        self.rounds = config["rounds"]
        widths = levels["channels"]
        if self.strides != (4,8,16,32) or len(set(widths))!=1 or len(widths)!=4:
            raise ValueError("The CMAP static configuration uses four equal-width pyramid levels")
        self.backbone = resnet34(weights=None)
        del self.backbone.fc
        self.laterals = nn.ModuleList(nn.Conv2d(source,dest,1) for source,dest in zip(
                                  config["backbone"]["output_channels"],widths,strict=True))
        self.layers = nn.ModuleList(DynamicLayer(width,epsilon=config["mass_epsilon"]) for width in widths)
        head = config["head"]
        self.head = StaticHead(widths[0],self.strides,config["assignment"]["fcos_max_edge_ranges_px"],
                               head["tower_depth"],head["classes"],config["loss"])

    def evidence(self, images, rects):
        b=self.backbone
        hidden=b.maxpool(b.relu(b.bn1(b.conv1(images))))
        features=[]
        masks=[]
        for block,lateral,stride in zip((b.layer1,b.layer2,b.layer3,b.layer4),self.laterals,self.strides,strict=True):
            hidden=block(hidden)
            projected=lateral(hidden)
            grid=self.head._points({"cls":projected},stride)
            valid=self.head._inside(grid[None],rects[:,None]).reshape(len(images),1,*projected.shape[-2:])
            features.append(projected.masked_fill(~valid,0))
            masks.append(valid)
        return features,masks

    @staticmethod
    def semantics(evidence, masks):
        contexts=[]
        for feature,mask in reversed(list(zip(evidence,masks,strict=True))):
            context=(F.interpolate(contexts[-1]+higher,size=feature.shape[-2:],mode="nearest").masked_fill(~mask,0)
                     if contexts else torch.zeros_like(feature))
            contexts.append(context)
            higher=feature
        return contexts[::-1]

    def forward(self, images, rects, *, use_mass, supervision=False):
        inputs,valid=self.evidence(images,rects)
        semantic=self.semantics(inputs,valid)
        states=[]
        centers=[]
        for layer,feature,context,mask,stride in zip(self.layers,inputs,semantic,valid,self.strides,strict=True):
            state,_,history=layer(feature,context,mask,stride,use_mass=use_mass,rounds=self.rounds,return_details=supervision)
            states.append(state)
            if supervision:
                centers.append([flat(row["centers"]) for row in history])
        raw=self.head(states)
        if not supervision:
            return raw
        return raw,[torch.cat(values,dim=1) for values in zip(*centers,strict=True)]
