"""T1 full-Read P5 adapter around a frozen V7 detector."""

from dataclasses import fields, replace

import torch
from torch import nn

from v6_snn_backbone.prod_model import _decode_stream_tree
from v6_snn_backbone.v7_model import Model

from .read_relax import GridSolver


class FullReadP5(nn.Module):
    """Recompute frozen V7 visual evidence each frame; carry only solver state."""

    def __init__(self, detector: Model, canvas_hw, hidden_channels=32, relax_steps=4):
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

    def forward(self, image, rects, state=None, *, reset=None, enabled=True):
        if image.ndim != 4 or image.shape[1] != 3 or image.shape[-2:] != self.canvas_hw:
            raise ValueError("Expected a batch of RGB images with the frozen padded canvas")
        batch = image.shape[0]
        if batch < 1 or rects.shape != (batch, 4):
            raise ValueError("Expected a nonempty batch and one valid rectangle per image")
        if not enabled:
            if state is not None or reset is not None:
                raise ValueError("Use the disabled branch independently of the solver state")
            with torch.no_grad():
                raw, _, _ = self.detector.step(image, valid_rects=rects)
            return raw, None
        with torch.no_grad():
            features, back, _ = self.detector.step(image, return_features=True, valid_rects=rects)
            c2 = _decode_stream_tree(back["shallow"])["c2"]
            p3, p4, p5 = self.detector.fpn(c2, features)
            phase = self.detector.phase_offset(c2)
        evidence = self.evidence(features[-1].flatten(2).transpose(1, 2)).float()
        nodes = self.solver.nodes
        b, n = torch.meshgrid(torch.arange(batch, device=image.device),
                              torch.arange(nodes, device=image.device), indexing="ij")
        actions = torch.stack((b, n), dim=-1).reshape(-1, 2)
        if reset is not None:
            if reset.shape != (batch,) or reset.dtype != torch.bool or reset.device != image.device:
                raise ValueError("Reset must be a same-device bool vector with one value per lane")
        if state is None:
            state = self.solver.cold(evidence)
        else:
            if state.b.shape != evidence.shape or state.b.device != evidence.device:
                raise ValueError("Reset the state when batch size or device changes")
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
        for _ in range(self.relax_steps):
            state = self.solver.relax(state, actions)

        correction = self.readout(state.h).transpose(1, 2).reshape_as(p5)
        preds = self.detector.head.dense((p3, p4, p5 + correction), phase)
        return self.detector.readout(preds, features, rects, back), state
