"""V4 FCOS detector with an independently verifiable sparse P3 readout."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import generalized_box_iou_loss, sigmoid_focal_loss

from v3.detector import DetectionHead as DenseHead
from .backbone import Backbone, support


class PointGroupNorm(nn.Module):
    """Eight channel groups per spatial point, with no spatial reduction."""

    def __init__(self, channels):
        super().__init__()
        if channels % 8:
            raise ValueError("PointGroupNorm needs channels divisible by eight")
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        pixels = x.permute(0, 2, 3, 1)
        grouped = (pixels if pixels.dtype == torch.float64 else pixels.float()).reshape(
            *pixels.shape[:-1], 8, pixels.shape[-1] // 8
        )
        variance, mean = torch.var_mean(grouped, dim=-1, correction=0, keepdim=True)
        norm = ((grouped - mean) * torch.rsqrt(variance + 1e-5)).reshape_as(pixels)
        return (norm * self.weight + self.bias).to(x.dtype).permute(0, 3, 1, 2)


class PointTower(nn.Sequential):
    def __init__(self, width):
        layers = []
        for index in range(4):
            layers.extend(
                (
                    nn.Conv2d(width, width, 3 if index == 0 else 1),
                    PointGroupNorm(width),
                    nn.ReLU(),
                )
            )
        super().__init__(*layers)

    def forward(self, x, dense=False):
        conv = self[0]
        if dense:
            x = F.conv2d(x, conv.weight, conv.bias, padding=1)
        else:
            x = conv(x)
        for layer in list(self)[1:]:
            x = layer(x)
        return x


class LocalP3(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.cls_tower = PointTower(width)
        self.box_tower = PointTower(width)
        self.classifier = nn.Conv2d(width, 10, 1)
        self.regressor = nn.Conv2d(width, 4, 1)
        self.centerness = nn.Conv2d(width, 1, 1)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, std=0.01)
                nn.init.zeros_(module.bias)
        nn.init.constant_(self.classifier.bias, -math.log(99))
        nn.init.constant_(self.regressor.bias, math.log(math.expm1(2)))

    def forward(self, feature, dense=False):
        cls = self.cls_tower(feature, dense=dense)
        box = self.box_tower(feature, dense=dense)
        return {
            "cls": self.classifier(cls),
            "box": F.softplus(
                (lambda z: z if z.dtype == torch.float64 else z.float())(
                    self.regressor(box)
                )
            )
            * 8,
            "centerness": self.centerness(box),
        }


class DetectionHead(DenseHead):
    def __init__(self, width, sparse=False):
        super().__init__(width)
        self.local_p3 = LocalP3(width) if sparse else None
        # Geometry tensors are immutable per shape/device. They do not enter checkpoints.
        self._grids = {}
        self._offsets = {}

    def regressor_parameters(self):
        parameters = tuple(self.regressor.parameters())
        return parameters + (
            tuple(self.local_p3.regressor.parameters()) if self.local_p3 else ()
        )

    def _grid(self, hw, stride, device):
        key = (*hw, stride, device)
        if key not in self._grids:
            with torch.inference_mode(False):
                ids = torch.arange(hw[0] * hw[1], device=device)
                xy = torch.stack((ids % hw[1], ids // hw[1]), dim=-1)
                self._grids[key] = ids, (xy.float() + 0.5) * stride
        return self._grids[key]

    def _tile_offsets(self, w, device):
        key = (w, device)
        if key not in self._offsets:
            with torch.inference_mode(False):
                rows = torch.arange(4, device=device)
                halo = (rows[:, None] * (w + 2) + rows[None, :]).flatten()
                centers = torch.stack((rows[0], rows[1], rows[0] + w, rows[1] + w))
                self._offsets[key] = halo, centers
        return self._offsets[key]

    def _level(self, maps, hw, stride, rects, ids=None, active=None):
        batch = len(rects)
        dense_ids, dense_points = self._grid(hw, stride, maps["cls"].device)
        if ids is None:
            ids = dense_ids.expand(batch, -1)
            points = dense_points.expand(batch, -1, -1)
        else:
            points = dense_points[ids]
        valid = self._inside(points, rects[:, None])
        if active is not None:
            valid = valid & active
        return {
            "cls": maps["cls"].reshape(batch, 10, -1).transpose(1, 2).contiguous(),
            "box": maps["box"].reshape(batch, 4, -1).transpose(1, 2).contiguous(),
            "ctr": maps["centerness"].reshape(batch, -1),
            "canonical_ids": ids,
            "points": points,
            "valid": valid,
            "grid_hw": tuple(hw),
        }

    @staticmethod
    def _mask_p3(feature, rects):
        # A partially covered cell still supplies context. Only pure padding is zero.
        fractional = support(
            rects, *feature.shape[-2:], 8, torch.float32, feature.device
        )
        return torch.where(fractional > 0, feature, 0.0)

    def local_dense_reference(self, feature, valid_rects):
        masked = self._mask_p3(feature, valid_rects)
        return self._level(
            self.local_p3(masked, dense=True), feature.shape[-2:], 8, valid_rects
        )

    def sparse_p3(self, feature, indices, valid, valid_rects):
        b, c, h, w = feature.shape
        if h % 2 or w % 2 or indices.shape != valid.shape or indices.shape[0] != b:
            raise ValueError("Invalid P3 tile geometry or routing shape")
        safe = torch.where(valid, indices, 0)
        row = (safe // (w // 2)) * 2
        col = (safe % (w // 2)) * 2
        halo, centers = self._tile_offsets(w, feature.device)
        neighbor_ids = ((row * (w + 2) + col)[..., None] + halo).flatten(1)
        padded = F.pad(self._mask_p3(feature, valid_rects), (1, 1, 1, 1)).flatten(2)
        patches = padded.gather(2, neighbor_ids[:, None].expand(-1, c, -1))
        patches = patches.reshape(b, c, -1, 4, 4).transpose(1, 2).reshape(-1, c, 4, 4)
        raw = self.local_p3(patches)
        maps = {
            key: v.reshape(b, -1, v.shape[1], 4).transpose(1, 2)
            for key, v in raw.items()
        }
        ids = ((row * w + col)[..., None] + centers).flatten(1)
        active = valid.repeat_interleave(4, dim=1)
        return self._level(maps, (h, w), 8, valid_rects, ids=ids, active=active)

    def _dense_maps(self, feature, stride):
        cls = self.cls_tower(feature)
        box = self.box_tower(feature)
        return {
            "cls": self.classifier(cls),
            "box": F.softplus(self.regressor(box).float()) * stride,
            "centerness": self.centerness(box),
        }

    def forward(self, pyramid, valid_rects, info=None):
        if self.local_p3 is None:
            return [
                self._level(raw, feature.shape[-2:], stride, valid_rects)
                for raw, feature, stride in zip(
                    super().forward(pyramid), pyramid, self.strides, strict=True
                )
            ]
        p3, *deep = pyramid
        sparse = self.sparse_p3(p3, info["indices"], info["valid"], valid_rects)
        return [
            sparse,
            *[
                self._level(
                    self._dense_maps(feature, stride),
                    feature.shape[-2:],
                    stride,
                    valid_rects,
                )
                for feature, stride in zip(deep, self.strides[1:], strict=True)
            ],
        ]

    def loss_batch(self, raw, targets, valid_rects):
        b = raw[0]["cls"].shape[0]
        if len(targets) != b or valid_rects.shape != (b, 4):
            raise ValueError("Mismatched batches")
        sizes = [math.prod(level["grid_hw"]) for level in raw]
        # Reuse the exact V3 full-map assignment, including center/range/area ties.
        # Expanded placeholders provide only shape/device to its geometry routine.
        geom = [
            {"cls": level["cls"].new_zeros(()).expand(1, 1, *level["grid_hw"])}
            for level in raw
        ]
        cls, boxes, ctr = (
            torch.cat([level[key].float() for level in raw], dim=1)
            for key in ("cls", "box", "ctr")
        )
        points = torch.cat([level["points"] for level in raw], dim=1)
        losses, counters = [], []
        for i, target in enumerate(targets):
            all_match, all_usable = self.assign(geom, target, valid_rects[i])
            selected_match, selected_usable = [], []
            layer_counts = []
            for level, match, usable in zip(
                raw, all_match.split(sizes), all_usable.split(sizes), strict=True
            ):
                selected = level["canonical_ids"][i]
                live = level["valid"][i]
                current_match = torch.where(live, match[selected], -1)
                current_usable = usable[selected] & live
                selected_match.append(current_match)
                selected_usable.append(current_usable)
                layer_counts.extend(
                    (
                        (current_match >= 0).sum(),
                        (current_usable & (current_match < 0)).sum(),
                    )
                )
            matched, usable = torch.cat(selected_match), torch.cat(selected_usable)
            positive = matched >= 0
            chosen = matched[positive]
            denom = positive.sum().clamp_min(1).float()
            device = cls.device
            labels = target["labels"].to(device=device, dtype=torch.long)
            truth = target["boxes"].to(device=device, dtype=torch.float32)[chosen]
            small = target["small"].to(device=device, dtype=torch.bool)
            onehot = torch.zeros_like(cls[i])
            onehot[positive, labels[chosen] - 1] = 1
            classification = (
                sigmoid_focal_loss(
                    cls[i, usable], onehot[usable], alpha=0.25, gamma=2, reduction="sum"
                )
                / denom
            )
            p = points[i, positive]
            ltrb = torch.cat((p - truth[:, :2], truth[:, 2:] - p), dim=-1)
            lr, tb = ltrb[:, ::2], ltrb[:, 1::2]
            centers = ((lr.amin(1) / lr.amax(1)) * (tb.amin(1) / tb.amax(1))).sqrt()
            regression = (
                generalized_box_iou_loss(
                    self._decode(p, boxes[i, positive]), truth, reduction="sum"
                )
                / denom
            )
            centerness = (
                F.binary_cross_entropy_with_logits(
                    ctr[i, positive], centers, reduction="sum"
                )
                / denom
            )
            unique = chosen.unique()
            losses.append(classification + regression + centerness)
            counters.append(
                torch.stack(
                    (
                        positive.sum(),
                        matched.new_tensor(unique.numel()),
                        small[unique].sum(),
                        *layer_counts,
                        (all_match[: sizes[0]] >= 0).sum(),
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
        metrics = [
            dict(zip(keys, [*map(int, row[:10]), *row[10:]], strict=True))
            for row in torch.stack(counters).cpu().tolist()
        ]
        return torch.stack(losses).mean(), metrics

    @torch.no_grad()
    def decode_candidates(self, raw, valid_rects):
        from .decode import decode_candidates

        return decode_candidates(raw, valid_rects)

    @torch.no_grad()
    def postprocess_candidates(self, candidates, geometries):
        from .decode import postprocess_candidates

        return postprocess_candidates(candidates, geometries)

    @torch.no_grad()
    def predict(self, raw, geometries):
        rects = raw[0]["points"].new_tensor([g.valid_rect for g in geometries])
        return self.postprocess_candidates(
            self.decode_candidates(raw, rects), geometries
        )


class Detector(nn.Module):
    def __init__(self, arm, fpn_width=128, k=512, weights_path=None, seed=215):
        super().__init__()
        self.arm = arm
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.backbone = Backbone(
                arm, fpn_width=fpn_width, k=k, weights_path=weights_path
            )
            torch.random.default_generator.manual_seed(seed)
            self.head = DetectionHead(fpn_width, sparse=arm in ("continuous", "event"))

    def forward(self, images, valid_rects):
        pyramid, info = self.backbone(images, valid_rects)
        return self.head(pyramid, valid_rects, info), info
