"""Shared FCOS detection head for the locked Stage 1 experiment.

Targets are in resized input coordinates; boxes are half-open xyxy. B=1.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.ops import batched_nms, generalized_box_iou_loss, sigmoid_focal_loss


class DetectionHead(nn.Module):
    strides = (8, 16, 32)
    ranges = ((0, 64), (64, 128), (128, float('inf')))

    def __init__(self):
        super().__init__()
        self.adapters = nn.ModuleList(nn.Conv2d(c, 64, 1) for c in (64, 128, 192))
        def tower():
            return nn.Sequential(*[layer for _ in range(4) for layer in
                (nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.ReLU())])
        self.cls_tower = tower()
        self.box_tower = tower()
        self.classifier = nn.Conv2d(64, 10, 3, padding=1)
        self.regressor = nn.Conv2d(64, 4, 3, padding=1)
        self.centerness = nn.Conv2d(64, 1, 3, padding=1)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, std=.01)
                nn.init.zeros_(module.bias)
        nn.init.constant_(self.classifier.bias, -math.log(99))

    def forward(self, pyramid):
        if len(pyramid) != 3:
            raise ValueError('expected P3/P4/P5')
        outputs = []
        for feature, adapter, stride in zip(pyramid, self.adapters, self.strides):
            if feature.ndim != 4 or feature.shape[0] != 1:
                raise ValueError('expected batch size one')
            x = adapter(feature)
            cls = self.cls_tower(x)
            box = self.box_tower(x)
            outputs.append({'cls': self.classifier(cls),
                            'box': F.relu(self.regressor(box)) * stride,
                            'centerness': self.centerness(box)})
        return outputs

    @staticmethod
    def _flatten(raw, image_hw):
        classes, boxes, ctr, points, strides, ranges = [], [], [], [], [], []
        for level, stride, bounds in zip(raw, DetectionHead.strides, DetectionHead.ranges):
            h, w = level['cls'].shape[-2:]
            dev = level['cls'].device
            y = (torch.arange(h, device=dev, dtype=torch.float32) + .5) * stride
            x = (torch.arange(w, device=dev, dtype=torch.float32) + .5) * stride
            yy, xx = torch.meshgrid(y, x, indexing='ij')
            points.append(torch.stack((xx, yy), -1).reshape(-1, 2))
            strides.append(torch.full((h * w,), stride, device=dev))
            ranges.append(torch.tensor(bounds, device=dev).expand(h * w, 2))
            classes.append(level['cls'][0].permute(1, 2, 0).reshape(-1, 10).float())
            boxes.append(level['box'][0].permute(1, 2, 0).reshape(-1, 4).float())
            ctr.append(level['centerness'][0].permute(1, 2, 0).reshape(-1).float())
        return tuple(torch.cat(v) for v in (classes, boxes, ctr, points, strides, ranges))

    @staticmethod
    def _decode(points, distances):
        return torch.cat((points - distances[:, :2], points + distances[:, 2:]), dim=1)

    def loss(self, raw, target, image_hw=(1080, 1920)):
        cls, distances, ctr, points, strides, ranges = self._flatten(raw, image_hw)
        device = points.device
        gt = target['boxes'].to(device=device, dtype=torch.float32)
        labels = target['labels'].to(device=device, dtype=torch.long)
        ignore = target['ignore_boxes'].to(device=device, dtype=torch.float32)
        small = target['small'].to(device=device, dtype=torch.bool)
        if gt.shape != (labels.numel(), 4) or small.shape != labels.shape or ignore.ndim != 2 or ignore.shape[1] != 4:
            raise ValueError('invalid target shapes')
        if labels.numel() and not bool(((labels >= 1) & (labels <= 10)).all()):
            raise ValueError('labels must be in 1..10')
        n = len(points)
        matched = torch.full((n,), -1, dtype=torch.long, device=device)
        if len(gt):
            ltrb = torch.cat((points[:, None] - gt[None, :, :2], gt[None, :, 2:] - points[:, None]), -1)
            center = (gt[:, :2] + gt[:, 2:]) / 2
            radius = 1.5 * strides[:, None, None]
            center_lo = torch.maximum(gt[None, :, :2], center[None] - radius)
            center_hi = torch.minimum(gt[None, :, 2:], center[None] + radius)
            inside = ((points[:, None] > center_lo) & (points[:, None] < center_hi)).all(-1)
            maxdist = ltrb.max(-1).values
            inside &= (maxdist >= ranges[:, :1]) & (maxdist <= ranges[:, 1:])
            area = ((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])).expand(n, -1)
            area = area.masked_fill(~inside, float('inf'))
            best, idx = area.min(dim=1)
            matched = torch.where(torch.isfinite(best), idx, matched)
        positive = matched >= 0
        valid = (points[:, 0] < image_hw[1]) & (points[:, 1] < image_hw[0])
        if len(ignore):
            in_ignore = ((points[:, None] >= ignore[None, :, :2]) &
                         (points[:, None] < ignore[None, :, 2:])).all(-1).any(-1)
            valid &= ~in_ignore | positive
        valid |= positive
        num_pos = positive.sum()
        denom = num_pos.clamp(min=1).float()
        onehot = torch.zeros_like(cls)
        if positive.any():
            onehot[positive, labels[matched[positive]] - 1] = 1
        cls_loss = sigmoid_focal_loss(cls[valid], onehot[valid], alpha=.25, gamma=2, reduction='sum') / denom
        if positive.any():
            ix = matched[positive]
            p = points[positive]
            truth = gt[ix]
            target_dist = torch.cat((p - truth[:, :2], truth[:, 2:] - p), -1)
            lr = target_dist[:, [0, 2]]
            tb = target_dist[:, [1, 3]]
            centertarget = ((lr.min(-1).values / lr.max(-1).values) *
                            (tb.min(-1).values / tb.max(-1).values)).sqrt()
            pred = self._decode(p, distances[positive])
            box_loss = generalized_box_iou_loss(pred, truth, reduction='sum') / denom
            ctr_loss = F.binary_cross_entropy_with_logits(ctr[positive], centertarget, reduction='sum') / denom
            unique = torch.unique(ix)
            matched_count = unique.numel()
            small_count = int(small[unique].sum().item())
        else:
            box_loss = distances.sum() * 0
            ctr_loss = ctr.sum() * 0
            matched_count = small_count = 0
        total = cls_loss + box_loss + ctr_loss
        metrics = {'positive_points': int(num_pos.item()), 'matched_GT_count': matched_count,
                   'matched_small_GT_count': small_count, 'cls_loss': float(cls_loss.detach()),
                   'box_loss': float(box_loss.detach()), 'ctr_loss': float(ctr_loss.detach())}
        return total, metrics

    @torch.no_grad()
    def predict(self, raw, original_hw, image_hw=(1080, 1920)):
        all_boxes, all_scores, all_labels = [], [], []
        for level, stride in zip(raw, self.strides):
            h, w = level['cls'].shape[-2:]
            device = level['cls'].device
            y = (torch.arange(h, device=device, dtype=torch.float32) + .5) * stride
            x = (torch.arange(w, device=device, dtype=torch.float32) + .5) * stride
            yy, xx = torch.meshgrid(y, x, indexing='ij')
            pts = torch.stack((xx, yy), -1).reshape(-1, 2)
            cls = level['cls'][0].permute(1, 2, 0).reshape(-1, 10).float().sigmoid()
            ctr = level['centerness'][0].reshape(-1).float().sigmoid()
            scores = (cls * ctr[:, None]).sqrt()
            scores[(pts[:, 0] >= image_hw[1]) | (pts[:, 1] >= image_hw[0])] = 0
            flat = scores.flatten()
            count = min(1000, flat.numel())
            values, indices = flat.topk(count)
            keep = values > .01
            values, indices = values[keep], indices[keep]
            point_idx, categories = torch.div(indices, 10, rounding_mode='floor'), indices % 10
            dist = level['box'][0].permute(1, 2, 0).reshape(-1, 4).float()[point_idx]
            decoded = self._decode(pts[point_idx], dist)
            decoded[:, 0::2].clamp_(0, image_hw[1])
            decoded[:, 1::2].clamp_(0, image_hw[0])
            all_boxes.append(decoded)
            all_scores.append(values)
            all_labels.append(categories + 1)
        boxes, scores, labels = map(torch.cat, (all_boxes, all_scores, all_labels))
        keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        keep = batched_nms(boxes, scores, labels, .6)[:500]
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        boxes = boxes * boxes.new_tensor([original_hw[1] / image_hw[1], original_hw[0] / image_hw[0],
                                          original_hw[1] / image_hw[1], original_hw[0] / image_hw[0]])
        return {'boxes': boxes.cpu(), 'scores': scores.cpu(), 'labels': labels.cpu()}
