"""Shared native-resolution FCOS readout for all four V3 backbones."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import batched_nms, generalized_box_iou_loss, sigmoid_focal_loss

from .backbone import Backbone
from .data import invert_boxes


class DetectionHead(nn.Module):
    strides = (8, 16, 32)
    ranges = ((0, 64), (64, 128), (128, float("inf")))

    def __init__(self, width):
        super().__init__()

        def tower():
            layers = []
            for _ in range(4):
                layers.extend(
                    (
                        nn.Conv2d(width, width, 3, padding=1),
                        nn.GroupNorm(8, width),
                        nn.ReLU(),
                    )
                )
            return nn.Sequential(*layers)

        self.cls_tower = tower()
        self.box_tower = tower()
        self.classifier = nn.Conv2d(width, 10, 3, padding=1)
        self.regressor = nn.Conv2d(width, 4, 3, padding=1)
        self.centerness = nn.Conv2d(width, 1, 3, padding=1)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, std=0.01)
                nn.init.zeros_(module.bias)
        nn.init.constant_(self.classifier.bias, -math.log(99))
        nn.init.constant_(self.regressor.bias, math.log(math.expm1(2)))

    def forward(self, pyramid):
        if len(pyramid) != len(self.strides):
            raise ValueError("expected P3, P4 and P5")
        raw = []
        for feature, stride in zip(pyramid, self.strides):
            cls = self.cls_tower(feature)
            box = self.box_tower(feature)
            raw.append(
                {
                    "cls": self.classifier(cls),
                    "box": F.softplus(self.regressor(box).float()) * stride,
                    "centerness": self.centerness(box),
                }
            )
        return raw

    @staticmethod
    def _points(level, stride):
        h, w = level["cls"].shape[-2:]
        device = level["cls"].device
        ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * stride
        xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * stride
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack((xx, yy), dim=-1).reshape(-1, 2)

    @staticmethod
    def _inside(points, rectangles):
        return ((points >= rectangles[..., :2]) & (points < rectangles[..., 2:])).all(
            dim=-1
        )

    @staticmethod
    def _decode(points, distances):
        return torch.cat((points - distances[:, :2], points + distances[:, 2:]), dim=-1)

    @torch.no_grad()
    def assign(self, raw, target, valid_rect):
        """Return each point's matched GT index and classification eligibility."""
        device = raw[0]["cls"].device
        gt = target["boxes"].to(device=device, dtype=torch.float32)
        ignores = target["ignore_boxes"].to(device=device, dtype=torch.float32)
        centers = target.get("centers", (gt[:, :2] + gt[:, 2:]) / 2).to(device)
        area = (gt[:, 2:] - gt[:, :2]).prod(dim=-1)
        matched_chunks, usable_chunks = [], []
        for level, stride, bounds in zip(raw, self.strides, self.ranges):
            points = self._points(level, stride)
            radius = 1.5 * stride
            center_lo = torch.maximum(gt[:, :2], centers - radius)
            center_hi = torch.minimum(gt[:, 2:], centers + radius)
            for point in points.split(2048):
                valid = self._inside(point, valid_rect)
                matched = torch.full((len(point),), -1, dtype=torch.long, device=device)
                if len(gt):
                    p = point[:, None]
                    inside = ((p > center_lo) & (p < center_hi)).all(dim=-1)
                    distance = torch.maximum(p - gt[:, :2], gt[:, 2:] - p).amax(dim=-1)
                    inside &= (distance >= bounds[0]) & (distance <= bounds[1])
                    inside &= valid[:, None]
                    best, index = (
                        area.expand_as(inside)
                        .masked_fill(~inside, torch.inf)
                        .min(dim=1)
                    )
                    matched = torch.where(best.isfinite(), index, matched)
                if len(ignores):
                    ignored = self._inside(point[:, None], ignores).any(dim=1)
                    valid &= ~ignored | (matched >= 0)
                matched_chunks.append(matched)
                usable_chunks.append(valid)
        return torch.cat(matched_chunks), torch.cat(usable_chunks)

    def loss_batch(self, raw, targets, valid_rects):
        batch_size = raw[0]["cls"].shape[0]
        if len(targets) != batch_size or valid_rects.shape != (batch_size, 4):
            raise ValueError(
                "batch, targets and valid rectangles must have matching lengths"
            )
        cls, distance, ctr = (
            torch.cat(
                [level[key].flatten(2).transpose(1, 2).float() for level in raw], dim=1
            )
            for key in ("cls", "box", "centerness")
        )
        points = torch.cat(
            [self._points(level, stride) for level, stride in zip(raw, self.strides)]
        )
        losses, records = [], []
        for i, target in enumerate(targets):
            matched, usable = self.assign(raw, target, valid_rects[i])
            positive = matched >= 0
            selected = matched[positive]
            ground_truth = target["boxes"].to(device=points.device, dtype=torch.float32)
            classes = target["labels"].to(device=points.device, dtype=torch.long)
            small = target["small"].to(device=points.device, dtype=torch.bool)
            num_pos = positive.sum()
            denom = num_pos.clamp_min(1).float()
            onehot = torch.zeros_like(cls[i])
            onehot[positive, classes[selected] - 1] = 1
            classification = (
                sigmoid_focal_loss(
                    cls[i, usable], onehot[usable], alpha=0.25, gamma=2, reduction="sum"
                )
                / denom
            )
            true_boxes = ground_truth[selected]
            p = points[positive]
            ltrb = torch.cat((p - true_boxes[:, :2], true_boxes[:, 2:] - p), dim=-1)
            lr, tb = ltrb[:, ::2], ltrb[:, 1::2]
            center_target = (
                (lr.amin(1) / lr.amax(1)) * (tb.amin(1) / tb.amax(1))
            ).sqrt()
            regression = (
                generalized_box_iou_loss(
                    self._decode(p, distance[i, positive]), true_boxes, reduction="sum"
                )
                / denom
            )
            centerness = (
                F.binary_cross_entropy_with_logits(
                    ctr[i, positive, 0], center_target, reduction="sum"
                )
                / denom
            )
            unique = selected.unique()
            losses.append(classification + regression + centerness)
            records.append(
                torch.stack(
                    (
                        num_pos,
                        num_pos.new_tensor(unique.numel()),
                        small[unique].sum(),
                        classification.detach(),
                        regression.detach(),
                        centerness.detach(),
                    )
                )
            )
        keys = (
            "positive_points",
            "matched_GT_count",
            "matched_small_GT_count",
            "cls_loss",
            "box_loss",
            "ctr_loss",
        )
        metrics = [
            dict(zip(keys, [*map(int, values[:3]), *values[3:]]))
            for values in torch.stack(records).cpu().tolist()
        ]
        return torch.stack(losses).mean(), metrics

    @torch.no_grad()
    def decode_candidates(self, raw, geometries):
        """Return per-image candidates in canvas coordinates on the model device."""
        if len(geometries) != raw[0]["cls"].shape[0]:
            raise ValueError("one geometry required per image")
        grid = [self._points(level, stride) for level, stride in zip(raw, self.strides)]
        result = []
        for i, geom in enumerate(geometries):
            boxes, scores, labels = [], [], []
            for level, points in zip(raw, grid):
                rect = points.new_tensor(geom.valid_rect)
                cls = level["cls"][i].flatten(1).T.float().sigmoid()
                ctr = level["centerness"][i].flatten().float().sigmoid()
                score = (cls * ctr[:, None]).sqrt()
                score = score.masked_fill(~self._inside(points, rect)[:, None], 0)
                values, indices = score.flatten().topk(min(1000, score.numel()))
                keep = values > 0.01
                values, indices = values[keep], indices[keep]
                point_idx = torch.div(indices, 10, rounding_mode="floor")
                distance = level["box"][i].flatten(1).T[point_idx]
                decoded = self._decode(points[point_idx], distance)
                decoded = torch.minimum(
                    torch.maximum(decoded, rect[:2].repeat(2)), rect[2:].repeat(2)
                )
                keep = (decoded[:, 2:] > decoded[:, :2]).all(dim=1)
                boxes.append(decoded[keep])
                scores.append(values[keep])
                labels.append(indices[keep] % 10 + 1)
            result.append(
                dict(
                    boxes=torch.cat(boxes),
                    scores=torch.cat(scores),
                    labels=torch.cat(labels),
                )
            )
        return result

    @torch.no_grad()
    def postprocess_candidates(self, candidates, geometries):
        """Apply class-aware NMS and return original-image CPU predictions."""
        result = []
        for candidate, geom in zip(candidates, geometries, strict=True):
            boxes, scores, labels = (
                candidate[key] for key in ("boxes", "scores", "labels")
            )
            keep = batched_nms(boxes, scores, labels, 0.6)[:500]
            result.append(
                dict(
                    boxes=invert_boxes(boxes[keep], geom).cpu(),
                    scores=scores[keep].cpu(),
                    labels=labels[keep].cpu(),
                )
            )
        return result

    @torch.no_grad()
    def predict(self, raw, geometries):
        return self.postprocess_candidates(
            self.decode_candidates(raw, geometries), geometries
        )


class Detector(nn.Module):
    def __init__(self, arm, fpn_width, k, weights_path, seed=215):
        super().__init__()
        self.arm = arm
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.backbone = Backbone(
                arm, fpn_width=fpn_width, k=k, weights_path=weights_path
            )
            torch.random.default_generator.manual_seed(seed)
            self.head = DetectionHead(fpn_width)

    def forward(self, images, valid_rects):
        pyramid, info = self.backbone(images, valid_rects)
        return self.head(pyramid), info
