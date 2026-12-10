"""T1 full-Read P5 adapter around a frozen V7 detector."""

from dataclasses import fields, replace
from typing import NamedTuple

import torch
from torch import nn

from v6_snn_backbone.prod_model import _decode_stream_tree
from v6_snn_backbone.v7_model import Model

from .read_relax import GridSolver


class Visual(NamedTuple):
    features: tuple
    back: dict
    p3: torch.Tensor
    p4: torch.Tensor
    p5: torch.Tensor
    phase: torch.Tensor


class FullReadP5(nn.Module):
    """Recompute frozen V7 visual evidence each frame; carry only solver state."""

    def __init__(self, detector: Model, canvas_hw, *, relax_steps, hidden_channels=32):
        super().__init__()
        height, width = canvas_hw
        if min(height, width, relax_steps) < 1 or height % 32 or width % 32:
            raise ValueError("Canvas must have positive dimensions divisible by 32")
        self.canvas_hw = tuple(canvas_hw)
        self.relax_steps = relax_steps
        self.detector = detector.eval().requires_grad_(False)
        self.solver = GridSolver(height // 32, width // 32, hidden_channels)
        self.evidence = nn.Linear(384, hidden_channels)
        self.readout = nn.Linear(hidden_channels, 128, bias=False)
        nn.init.normal_(self.readout.weight, std=0.01)

    def train(self, mode=True):
        super().train(mode)
        self.detector.eval()
        return self

    def _check_images(self, image, rects):
        if image.ndim != 4 or image.shape[1] != 3 or image.shape[-2:] != self.canvas_hw:
            raise ValueError("Expected a batch of RGB images with the frozen padded canvas")
        if image.shape[0] < 1 or rects.shape != (image.shape[0], 4) or rects.device != image.device:
            raise ValueError("Expected a nonempty batch and one same-device valid rectangle per image")

    @torch.no_grad()
    def encode_visual(self, image, rects):
        self._check_images(image, rects)
        features, back, _ = self.detector.step(image, return_features=True, valid_rects=rects)
        c2 = _decode_stream_tree(back["shallow"])["c2"]
        p3, p4, p5 = self.detector.fpn(c2, features)
        return Visual(features, back, p3, p4, p5, self.detector.phase_offset(c2))

    def forward(self, image, rects, state=None, *, reset=None, enabled=True, read=True, audit=None):
        if not enabled:
            self._check_images(image, rects)
            if state is not None or reset is not None or not read or audit is not None:
                raise ValueError("Use the disabled branch independently of state, no-Read and audit")
            with torch.no_grad():
                raw, _, _ = self.detector.step(image, valid_rects=rects)
            return raw, None
        if not read and (state is None or reset is not None):
            raise ValueError("No-Read requires legal history and does not allow resets")
        return self.from_visual(self.encode_visual(image, rects), rects, state,
                                reset=reset, read=read, audit=audit)

    def from_visual(self, visual, rects, state=None, *, reset=None, read=True, audit=None):
        batch = visual.p5.shape[0]
        device = visual.p5.device
        if rects.shape != (batch, 4) or rects.device != device:
            raise ValueError("Visual evidence requires matching same-device rectangles")
        if not read and (state is None or reset is not None):
            raise ValueError("No-Read requires legal history and does not allow resets")
        nodes = self.solver.nodes
        expected = (batch, nodes, self.solver.channels)
        if state is not None and (state.b.shape != expected or state.b.device != device):
            raise ValueError("Reset the state when batch size, canvas or device changes")
        if reset is not None:
            if reset.shape != (batch,) or reset.dtype != torch.bool or reset.device != device:
                raise ValueError("Reset must be a same-device bool vector with one value per lane")
        b, n = torch.meshgrid(torch.arange(batch, device=device),
                              torch.arange(nodes, device=device), indexing="ij")
        actions = torch.stack((b, n), dim=-1).reshape(-1, 2)
        if read:
            evidence = self.evidence(visual.features[-1].flatten(2).transpose(1, 2)).float()
            if state is None:
                state = self.solver.cold(evidence)
            else:
                state = self.solver.read(state, actions, evidence.flatten(0, 1))
                if reset is not None:
                    cold = self.solver.cold(evidence)
                    resets = {}
                    for field in fields(state):
                        old = getattr(state, field.name)
                        if isinstance(old, torch.Tensor):
                            mask = reset.reshape(batch, *([1] * (old.ndim - 1)))
                            resets[field.name] = torch.where(mask, getattr(cold, field.name), old)
                    resets["consumed_graph_version"] = torch.where(
                        reset[:, None], torch.full_like(state.consumed_graph_version, state.graph_version),
                        state.consumed_graph_version)
                    state = replace(state, **resets)
        if audit is not None:
            audit("relax", dict(iteration=0, residual_bound=self.solver.residual_bound(state)))
        for step in range(self.relax_steps):
            state = self.solver.relax(state, actions)
            if audit is not None:
                audit("relax", dict(iteration=step + 1, residual_bound=self.solver.residual_bound(state)))

        correction = self.readout(state.h).transpose(1, 2).reshape_as(visual.p5)
        preds = self.detector.head.dense((visual.p3, visual.p4, visual.p5 + correction), visual.phase)
        if audit is not None:
            audit("readout", dict(correction=correction, p5=visual.p5, read_nodes=nodes if read else 0,
                                  relax_nodes=nodes * self.relax_steps, reset=reset))
        return self.detector.readout(preds, visual.features, rects, visual.back), state
