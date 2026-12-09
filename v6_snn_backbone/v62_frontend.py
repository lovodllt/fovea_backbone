"""Inference-only, reference-anchored RGB routing for the frozen V6.2 E48 detector."""
import torch
from torch.nn import functional as F

from v4.detector import PointGroupNorm

from .v62_model import Model as E48, TILES

CHECKPOINT_SHA = "010a947eb744e569a53a339ce54b3527c5350ba72da3fc1ed88056cd07ad9cd7"
THETA_BG = 0.26


def tile_foreground(preds, h, w):
    """A threshold on the maximum logit is equivalent to thresholding its sigmoid."""
    masks = []
    for level, size in enumerate(TILES):
        logits = preds[str(level)]["cls"]
        peaks = logits.amax(-1).reshape(-1, 1, h * size, w * size)
        masks.append(F.max_pool2d(peaks, size).flatten(1).float().sigmoid() > 0.15)
    return masks[0] | masks[1] | masks[2]


def committed_reference(previous, preview, spikes):
    current = preview["cur8"]
    h, w = current.shape[-2:]
    written = spikes.ne(0).reshape(-1, 1, h // 4, w // 4)
    return torch.where(written.repeat_interleave(4, 2).repeat_interleave(4, 3),
                       current, previous)


class Model(E48):
    overflow_limits = (640, 768, 896, 1024, 1280, 1536, 1792)

    def __init__(self, theta=THETA_BG):
        super().__init__(theta=theta)

    def enable_inference_kernels(self):
        super().enable_inference_kernels()
        # E48 detection logits require PyTorch's native affine and rsqrt rounding.
        for module in self.head.modules():
            if type(module) is PointGroupNorm:
                del module.forward

    def route_preview(self, image, state=None, fast=None):
        current = F.avg_pool2d(image.float(), 8)
        if state is None:
            return dict(super().route_preview(image, None, fast), cur8=current)
        motion = self.fast_step(image, state) if fast is None else fast
        diff = (current - state["backbone"]["ref_low8"]).abs().amax(1, keepdim=True)
        drive = F.max_pool2d(diff, 4).flatten(1)
        foreground = tile_foreground(state["preds"], image.shape[2] // 32, image.shape[3] // 32)
        threshold = self.theta * (1.0 - 0.5 * foreground.float())
        active = drive > threshold
        return dict(motion, cur8=current, active=active, active_count=active.sum(1),
                    threshold=threshold, membrane=drive)

    def step(self, image, state=None, bucket=512, preview=None, *, return_features=False,
             host_capacity=None, valid_rects=None):
        if state is not None and image.shape[0] > 1:
            # E48 dispatches each stream independently and calls this method again.
            return super().step(image, state, bucket, preview, return_features=return_features,
                                host_capacity=host_capacity, valid_rects=valid_rects)
        route = self.route_preview(image, state) if preview is None else preview
        output, new, info = super().step(image, state, bucket, route, return_features=return_features,
                                         host_capacity=host_capacity, valid_rects=valid_rects)
        back = new if return_features else new["backbone"]
        back["ref_low8"] = (route["cur8"] if state is None else
                            committed_reference(state["backbone"]["ref_low8"], route, info["spikes"]))
        return output, new, info

    def deep_from_committed(self, image, back, preview, ids, valid, bucket, *, position_table=None):
        features, new, info = super().deep_from_committed(
            image, back, preview, ids, valid, bucket, position_table=position_table)
        new["ref_low8"] = committed_reference(back["ref_low8"], preview, info["spikes"])
        return features, new, info
