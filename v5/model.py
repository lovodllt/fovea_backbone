"""V5 event detectors and device-resident per-image FCOS losses."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import generalized_box_iou_loss, sigmoid_focal_loss
from v4b.backbone import Backbone as D2Backbone
from v4.detector import DetectionHead as V4Head, PointGroupNorm
from v3.backbone import support

VARIANTS = ("v5_native_deep", "v5_rich_p3")
STAT_KEYS = (
    "positive_points",
    "matched_GT_count",
    "matched_small_GT_count",
    "p3_positive_points",
    "p3_negative_points",
    "p4_positive_points",
    "p4_negative_points",
    "p5_positive_points",
    "p5_negative_points",
    "p3_full_positive_points",
    "cls_loss",
    "box_loss",
    "ctr_loss",
)


class NativeBackbone(D2Backbone):
    def semantic(self, c3, valid_rects, weight8=None, weight16=None):
        c4 = self.features[5](self.features[4](c3))
        w4 = support(valid_rects, *c4.shape[-2:], 16, torch.float32, c3.device)
        c4 = c4 * (w4 > 0).to(c4.dtype)
        c5 = self.features[7](self.features[6](c4))
        w5 = support(valid_rects, *c5.shape[-2:], 32, torch.float32, c3.device)
        c5 = c5 * (w5 > 0).to(c5.dtype)
        return c4, c5, w4, w5

    def deep(self, shallow, valid_rects, state=None, return_state=False):
        c3 = shallow[1]
        weight8 = support(valid_rects, *c3.shape[-2:], 8, torch.float32, c3.device)
        weight16 = F.avg_pool2d(weight8, 2, 2)
        focal, info, next_state = self.focus(
            c3, valid_rects, weight8, weight16, state, return_state
        )
        c4, c5, mask4, mask5 = self.semantic(c3, valid_rects, weight8, weight16)
        if c4.shape[-2:] != focal.shape[-2:]:
            raise ValueError("native C4/focus geometry differs")
        c4 = (c4 + self.residual_c4(focal)) * (mask4 > 0).to(c4.dtype)
        c5 = c5 * (mask5 > 0).to(c5.dtype)
        info.update(
            semantic_c4_hw=tuple(c4.shape[-2:]), semantic_c5_hw=tuple(c5.shape[-2:])
        )
        result = (c3, c4, c5, info)
        return (*result, next_state) if return_state else result


class RichTower(nn.Sequential):
    def __init__(self, width):
        super().__init__(
            *[
                layer
                for i in range(4)
                for layer in (
                    nn.Conv2d(width, width, 3 if i < 2 else 1),
                    PointGroupNorm(width),
                    nn.ReLU(),
                )
            ]
        )

    def forward(self, x, dense=False, first_mask=None):
        for i in range(4):
            conv, norm, relu = self[i * 3], self[i * 3 + 1], self[i * 3 + 2]
            x = (
                F.conv2d(x, conv.weight, conv.bias, padding=1)
                if dense and i < 2
                else conv(x)
            )
            x = relu(norm(x))
            if i == 0 and first_mask is not None:
                x = x * first_mask.to(x.dtype)
        return x


class RichP3(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.cls_tower = RichTower(width)
        self.box_tower = RichTower(width)
        self.classifier = nn.Conv2d(width, 10, 1)
        self.regressor = nn.Conv2d(width, 4, 1)
        self.centerness = nn.Conv2d(width, 1, 1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)
        nn.init.constant_(self.classifier.bias, -math.log(99))
        nn.init.constant_(self.regressor.bias, math.log(math.expm1(2)))

    def forward(self, x, dense=False, first_mask=None):
        cls = self.cls_tower(x, dense, first_mask)
        box = self.box_tower(x, dense, first_mask)
        reg = self.regressor(box)
        return {
            "cls": self.classifier(cls),
            "box": F.softplus(reg if reg.dtype == torch.float64 else reg.float()) * 8,
            "centerness": self.centerness(box),
        }


class DetectionHead(V4Head):
    def __init__(self, width, rich=False):
        super().__init__(width, sparse=True)
        if rich:
            self.local_p3 = RichP3(width)
        self.rich = rich

    def _rich_offsets(self, w, device):
        key = ("rich", w, device)
        if key not in self._offsets:
            with torch.inference_mode(False):
                six = torch.arange(6, device=device)
                halo = (six[:, None] * (w + 4) + six[None, :]).flatten()
                four = torch.arange(4, device=device)
                centers = torch.stack((four[0], four[1], four[0] + w, four[1] + w))
                self._offsets[key] = halo, four, centers
        return self._offsets[key]

    def sparse_p3(self, feature, indices, valid, valid_rects):
        if not self.rich:
            return super().sparse_p3(feature, indices, valid, valid_rects)
        b, c, h, w = feature.shape
        if h % 2 or w % 2 or indices.shape != valid.shape or indices.shape[0] != b:
            raise ValueError("invalid geometry")
        safe = torch.where(valid, indices, 0)
        row = (safe // (w // 2)) * 2
        col = (safe % (w // 2)) * 2
        halo, z, centers = self._rich_offsets(w, feature.device)
        neighbors = ((row * (w + 4) + col)[..., None] + halo).flatten(1)
        padded = F.pad(self._mask_p3(feature, valid_rects), (2, 2, 2, 2)).flatten(2)
        patches = (
            padded.gather(2, neighbors[:, None].expand(-1, c, -1))
            .reshape(b, c, -1, 6, 6)
            .transpose(1, 2)
            .reshape(-1, c, 6, 6)
        )
        ry = row[..., None, None] + z[None, None, :, None] - 1
        cx = col[..., None, None] + z[None, None, None, :] - 1
        mask = ((ry >= 0) & (ry < h) & (cx >= 0) & (cx < w)).reshape(-1, 1, 4, 4)
        raw = self.local_p3(patches, first_mask=mask)
        maps = {
            key: v.reshape(b, -1, v.shape[1], 4).transpose(1, 2)
            for key, v in raw.items()
        }
        ids = ((row * w + col)[..., None] + centers).flatten(1)
        return self._level(
            maps,
            (h, w),
            8,
            valid_rects,
            ids=ids,
            active=valid.repeat_interleave(4, dim=1),
        )

    def loss_batch_device(self, raw, targets, valid_rects):
        b = raw[0]["cls"].shape[0]
        if len(targets) != b or valid_rects.shape != (b, 4):
            raise ValueError("mismatched batch")
        sizes = [math.prod(level["grid_hw"]) for level in raw]
        geom = [
            {"cls": level["cls"].new_zeros(()).expand(1, 1, *level["grid_hw"])}
            for level in raw
        ]
        cls, boxes, ctr = (
            torch.cat([level[key].float() for level in raw], dim=1)
            for key in ("cls", "box", "ctr")
        )
        points = torch.cat([level["points"] for level in raw], dim=1)
        losses = []
        counters = []
        for i, target in enumerate(targets):
            all_match, all_usable = self.assign(geom, target, valid_rects[i])
            selected_match = []
            selected_usable = []
            layer_counts = []
            for level, match, usable in zip(
                raw, all_match.split(sizes), all_usable.split(sizes), strict=True
            ):
                selected = level["canonical_ids"][i]
                live = level["valid"][i]
                cm = torch.where(live, match[selected], -1)
                cu = usable[selected] & live
                selected_match.append(cm)
                selected_usable.append(cu)
                layer_counts.extend(((cm >= 0).sum(), (cu & (cm < 0)).sum()))
            matched = torch.cat(selected_match)
            usable = torch.cat(selected_usable)
            positive = matched >= 0
            safe = matched.clamp_min(0)
            denom = positive.sum().clamp_min(1).float()
            device = cls.device
            labels = target["labels"].to(device=device, dtype=torch.long)
            gt = target["boxes"].to(device=device, dtype=torch.float32)
            small = target["small"].to(device=device, dtype=torch.bool)
            # A fixed dummy entry makes empty-GT indexing safe without GPU-derived branches.
            labels_pad = torch.cat((labels, labels.new_ones(1)))
            gt_pad = torch.cat((gt, gt.new_zeros((1, 4))))
            small_pad = torch.cat((small, small.new_zeros(1)))
            safe = torch.where(positive, safe, torch.full_like(safe, len(gt)))
            truth = gt_pad[safe]
            onehot = (
                F.one_hot((labels_pad[safe] - 1).clamp(0, 9), num_classes=10).to(
                    cls.dtype
                )
                * positive[:, None]
            )
            classification = (
                sigmoid_focal_loss(
                    cls[i], onehot, alpha=0.25, gamma=2, reduction="none"
                )
                * usable[:, None]
            ).sum() / denom
            p = points[i]
            neutral = torch.cat((p - 1, p + 1), dim=-1)
            truth = torch.where(positive[:, None], truth, neutral)
            ltrb = torch.cat((p - truth[:, :2], truth[:, 2:] - p), dim=-1)
            lr, tb = ltrb[:, ::2], ltrb[:, 1::2]
            centertarget = (
                (
                    (lr.amin(1) / lr.amax(1).clamp_min(1e-12))
                    * (tb.amin(1) / tb.amax(1).clamp_min(1e-12))
                )
                .clamp_min(0)
                .sqrt()
            )
            regression = (
                generalized_box_iou_loss(
                    self._decode(p, boxes[i]), truth, reduction="none"
                )
                * positive
            ).sum() / denom
            centerness = (
                F.binary_cross_entropy_with_logits(
                    ctr[i], centertarget, reduction="none"
                )
                * positive
            ).sum() / denom
            seen = (
                torch.zeros(len(gt) + 1, device=device, dtype=torch.int64).scatter_add_(
                    0, safe, positive.to(torch.int64)
                )
                > 0
            )
            unique = seen[:-1]
            losses.append(classification + regression + centerness)
            counters.append(
                torch.stack(
                    (
                        positive.sum(),
                        unique.sum(),
                        (small_pad[:-1] & unique).sum(),
                        *layer_counts,
                        (all_match[: sizes[0]] >= 0).sum(),
                        classification.detach(),
                        regression.detach(),
                        centerness.detach(),
                    )
                )
            )
        return torch.stack(losses).mean(), torch.stack(counters)

    def loss_batch(self, raw, targets, valid_rects):
        loss, stats = self.loss_batch_device(raw, targets, valid_rects)
        return loss, [
            dict(zip(STAT_KEYS, [*map(int, row[:10]), *row[10:]], strict=True))
            for row in stats.detach().cpu().tolist()
        ]


class Detector(nn.Module):
    def __init__(self, variant, fpn_width=128, k=512, weights_path=None, seed=215):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError("invalid V5 variant")
        self.arm = "event"
        self.variant = variant
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.backbone = (
                NativeBackbone if variant == "v5_native_deep" else D2Backbone
            )("event", fpn_width, k, weights_path)
            torch.random.default_generator.manual_seed(seed)
            self.head = DetectionHead(fpn_width, rich=variant == "v5_rich_p3")

    def forward(self, images, valid_rects):
        pyramid, info = self.backbone(images, valid_rects)
        return self.head(pyramid, valid_rects, info), info
