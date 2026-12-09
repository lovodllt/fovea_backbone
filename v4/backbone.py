"""V4 ConvNeXt semantic branch combined with V3 causal foveation."""

from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import convnext_tiny
from torchvision.ops import StochasticDepth
from v3.backbone import (
    Backbone as V3Backbone,
    DEFAULT_WEIGHTS,
    WEIGHT_SHA,
    sha,
    support,
    interpolate_masked,
)


class Backbone(V3Backbone):
    """Full arms are exactly V3; focal arms additionally retain official deep stages."""

    def __init__(self, arm, fpn_width=128, k=512, weights_path=None):
        super().__init__(arm, fpn_width=fpn_width, k=k, weights_path=weights_path)
        if arm.startswith("full_"):
            return
        path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS
        if sha(path) != WEIGHT_SHA:
            raise ValueError("official ConvNeXt weight SHA mismatch")
        official = convnext_tiny(weights=None)
        weights = torch.load(path, map_location="cpu", weights_only=True)
        official.load_state_dict(weights, strict=True)
        for module in official.modules():
            if isinstance(module, StochasticDepth):
                module.p = 0.0
        self.features = official.features
        self.residual_c4 = nn.Conv2d(384, 384, 1)
        self.residual_c5 = nn.Conv2d(768, 768, 1)
        for layer in (self.residual_c4, self.residual_c5):
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)
        self.pretrained_info = {
            **self.pretrained_info,
            "reused_feature_keys": len(self.features.state_dict()),
            "scope": "strict official shallow and deep features; semantic branch downsamples C3 before stage 3",
        }

    def semantic(self, c3, valid_rects):
        """Returns native low-semantic C4/C5 and their fractional support masks."""
        b, _, h, w = c3.shape
        if h % 2 or w % 2 or valid_rects.shape != (b, 4):
            raise ValueError("invalid C3 geometry")
        weight = support(valid_rects, h, w, 8, torch.float32, c3.device)
        den = F.avg_pool2d(weight, 2, 2)
        pooled = F.avg_pool2d(c3.float() * weight, 2, 2) / den.clamp_min(1e-6)
        pooled = torch.where(den > 0, pooled, torch.zeros_like(pooled)).to(c3.dtype)
        c4 = self.features[5](self.features[4](pooled))
        w4 = support(
            valid_rects, c4.shape[-2], c4.shape[-1], 32, torch.float32, c3.device
        )
        c4 = c4 * (w4 > 0).to(c4.dtype)
        c5 = self.features[7](self.features[6](c4))
        w5 = support(
            valid_rects, c5.shape[-2], c5.shape[-1], 64, torch.float32, c3.device
        )
        c5 = c5 * (w5 > 0).to(c5.dtype)
        return c4, c5, w4, w5

    def deep(self, shallow, valid_rects, state=None, return_state=False):
        if self.arm.startswith("full_"):
            return super().deep(shallow, valid_rects, state, return_state)
        result = super().deep(shallow, valid_rects, state, return_state)
        c3, focus4, focus5, info = result[:4]
        semantic4, semantic5, mask4, mask5 = self.semantic(c3, valid_rects)
        high4 = interpolate_masked(semantic4, mask4 > 0, focus4.shape[-2:])
        high5 = interpolate_masked(semantic5, mask5 > 0, focus5.shape[-2:])
        target4 = (
            support(valid_rects, *focus4.shape[-2:], 16, torch.float32, c3.device) > 0
        )
        target5 = (
            support(valid_rects, *focus5.shape[-2:], 32, torch.float32, c3.device) > 0
        )
        c4 = (high4 + self.residual_c4(focus4)) * target4.to(high4.dtype)
        c5 = (high5 + self.residual_c5(focus5)) * target5.to(high5.dtype)
        info.update(
            semantic_c4_hw=tuple(semantic4.shape[-2:]),
            semantic_c5_hw=tuple(semantic5.shape[-2:]),
        )
        combined = (c3, c4, c5, info)
        return (*combined, result[4]) if return_state else combined
