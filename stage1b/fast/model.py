"""Native batches of independent cold images; B=1 uses the original detector."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..model import Detector as SingleDetector, FullDataBackbone, DetectionHead


class BatchBackbone(FullDataBackbone):
    def _batch_local(self, image):
        h, w = image.shape[-2:]
        local8 = self.stem(F.pad(image, (0, (-w) % 16, 0, (-h) % 16)))
        grids = self.tile(local8)
        gh, gw = grids.shape[-2:]
        locals_ = []
        # Slice before normalization/pooling so each VJP sees the original
        # singleton shape and the original index strides.
        for feature, grid in zip(local8.split(1), grids.split(1), strict=True):
            tokens = self.token_norm(grid.flatten(2).transpose(1, 2))
            coarse = (
                F.avg_pool2d(
                    tokens.transpose(1, 2).reshape(1, self.width, gh, gw), 3, 1, 1
                )
                .flatten(2)
                .transpose(1, 2)
            )
            locals_.append(
                {
                    "local8": feature,
                    "coarse": coarse,
                    "detail": tokens - coarse,
                    "grid_hw": (gh, gw),
                    "image_hw": (h, w),
                }
            )
        return local8, locals_

    def _batch_pyramid(self, local8, locals_, caches):
        h, w = locals_[0]["image_hw"]
        gh, gw = locals_[0]["grid_hw"]
        grids = [
            (cache + local["coarse"] + local["detail"])
            .transpose(1, 2)
            .reshape(1, self.width, gh, gw)
            for local, cache in zip(locals_, caches, strict=True)
        ]
        grid = torch.cat(grids)
        fused = self.p3_fusion(grid)
        fine = torch.cat(
            [
                F.interpolate(
                    value, size=local8.shape[-2:], mode="bilinear", align_corners=False
                )
                for value in fused.split(1)
            ]
        )
        p3 = (local8 + fine)[..., : math.ceil(h / 8), : math.ceil(w / 8)]
        p4 = self.p4_fusion(grid)[..., : math.ceil(h / 16), : math.ceil(w / 16)]
        p5 = self.p5(p4)[..., : math.ceil(h / 32), : math.ceil(w / 32)]
        return p3, p4, p5

    def _build_slots(self, local, mode):
        events = self.integrate(local["coarse"], local["detail"], None)
        return (
            events,
            self.select_tokens(local, events, 256, mode),
            self.make_overview(local),
        )

    def _refine_write(
        self, local, selected, updated, overview, current_overview, feedback
    ):
        base = local["coarse"] + local["detail"]
        gh, gw = local["grid_hw"]
        state = {
            "cache": torch.zeros_like(base),
            "feedback": torch.zeros_like(base),
            "overview": current_overview,
            "prev_sub": local["local8"].new_zeros((1, gh * gw, 4, 64)),
            "residual3": base.new_zeros((1, gh * gw, 4, self.width)),
        }
        refined, _, _, detail = self.detail_refine(
            local, state, selected, updated, feedback
        )
        cache, _, _ = self.writeback(state, selected, refined, overview, feedback)
        return cache, detail

    def image_pyramid(self, image, state=None, override=None, return_state=False):
        if image.shape[0] == 1:
            return super().image_pyramid(
                image, state=state, override=override, return_state=return_state
            )
        if state is not None or override is not None or return_state:
            raise ValueError("The batch training path takes independent cold images")
        local8, locals_ = self._batch_local(image)
        if self.arm == "warm":
            caches = [torch.zeros_like(local["coarse"]) for local in locals_]
            return self._batch_pyramid(local8, locals_, caches), {}

        mode = "event" if self.arm == "continuous" else self.arm
        events, selected, overview = zip(
            *(self._build_slots(local, mode) for local in locals_)
        )
        valid = torch.cat([row["valid"] for row in selected])
        context, updated = self._global_batch(selected, overview, valid)
        feedback = self.feedback_head(updated)
        caches, details = zip(
            *[
                self._refine_write(local, slots, tokens, ctx, initial, fb)
                for local, slots, tokens, ctx, initial, fb in zip(
                    locals_,
                    selected,
                    updated.split(1),
                    context.split(1),
                    overview,
                    feedback.split(1),
                    strict=True,
                )
            ]
        )
        pyramid = self._batch_pyramid(local8, locals_, caches)
        theta = details[0]["theta_step3"]
        info = {
            "indices": torch.cat([row["indices"] for row in selected]),
            "valid": valid,
            "grid_hw": locals_[0]["grid_hw"],
            "updated_tokens": updated,
            "events_step1": torch.cat([row["events_step1"] for row in events]),
            "events_step2": torch.cat([row["events_step2"] for row in events]),
            "events_step3": torch.cat([row["events_step3"] for row in details]),
            "theta_step3": (
                torch.cat([row["theta_step3"] for row in details])
                if theta is not None
                else None
            ),
            "subcell_innovation": torch.cat(
                [row["subcell_innovation"] for row in details]
            ),
            "feedback": feedback if self.arm in ("event", "continuous") else None,
            "focus_rank_score": torch.cat([row["energy"] for row in selected]),
        }
        return pyramid, info

    def _global_batch(self, selected, overview, valid):
        whole = torch.cat(
            (torch.cat(overview), torch.cat([row["tokens"] for row in selected])), dim=1
        )
        key_valid = torch.cat((valid.new_ones((len(selected), 16)), valid), dim=1)
        for block in self.blocks:
            whole = block(whole, key_valid)
        return whole[:, :16], whole[:, 16:]


class BatchHead(DetectionHead):
    def forward(self, pyramid):
        if pyramid[0].shape[0] == 1:
            return super().forward(pyramid)
        outputs = []
        for feature, adapter, stride in zip(
            pyramid, self.adapters, self.strides, strict=True
        ):
            x = adapter(feature)
            cls = self.cls_tower(x)
            box = self.box_tower(x)
            outputs.append(
                {
                    "cls": self.classifier(cls),
                    "box": F.relu(self.regressor(box)) * stride,
                    "centerness": self.centerness(box),
                }
            )
        return outputs


class Detector(SingleDetector):
    def __init__(self, arm):
        nn.Module.__init__(self)
        if arm not in ("cnn_only", "dense", "static", "continuous", "event"):
            raise ValueError(arm)
        self.arm = arm
        self.backbone = BatchBackbone("warm" if arm == "cnn_only" else arm)
        self.head = BatchHead()

    def forward(self, images):
        if images.ndim != 4 or images.shape[0] < 1 or images.shape[1] != 3:
            raise ValueError("Expected nonempty images [B, 3, H, W]")
        return super().forward(images)


def slice_raw(raw, index):
    """Return one image's original FCOS structure with a singleton batch axis."""
    return [
        {key: value[index : index + 1] for key, value in level.items()} for level in raw
    ]


def loss_per_batch(model, raw, targets, image_hw=(1080, 1920)):
    """Apply original FCOS normalization to each image, then average images."""
    if not targets or raw[0]["cls"].shape[0] != len(targets):
        raise ValueError("Targets and detector batch size differ")
    results = [
        model.head.loss(slice_raw(raw, i), target, image_hw=image_hw)
        for i, target in enumerate(targets)
    ]
    losses, telemetry = zip(*results)
    return torch.stack(losses).mean(), list(telemetry)
