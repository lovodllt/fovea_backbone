"""T2-only recurrent and stateless adapters with correction before FPN top-down."""

from dataclasses import fields, replace
from typing import NamedTuple

import torch
from torch import nn

from .prod_model import _decode_stream_tree
from .read_relax_model import FullReadP5
from .v62_model import up
from .v7_model import Model

RELAX_STEPS = 4


class T2Visual(NamedTuple):
    features: tuple
    back: dict
    p3_lateral: torch.Tensor
    p4_lateral: torch.Tensor
    p5_lateral: torch.Tensor
    phase: torch.Tensor


class T2ReadRelax(FullReadP5):
    """Keep frozen visual projections, then feed the P5 correction to all scales."""

    def __init__(self, detector: Model, canvas_hw, *, stateful: bool, hidden_channels=32):
        super().__init__(detector, canvas_hw, relax_steps=RELAX_STEPS, hidden_channels=hidden_channels)
        self.stateful = stateful
        if not stateful:
            del self.solver
        nn.init.zeros_(self.readout.weight)

    @torch.no_grad()
    def encode_visual(self, image, rects):
        self._check_images(image, rects)
        features, back, _ = self.detector.step(image, return_features=True, valid_rects=rects)
        c2 = _decode_stream_tree(back["shallow"])["c2"]
        c3, c4, c5 = features
        return T2Visual(features, back, self.detector.lateral3(c3) + self.detector.c2_to_p3(c2),
                        self.detector._project_p4(c4), self.detector.lateral5(c5),
                        self.detector.phase_offset(c2))

    def _spatial_state(self, evidence, state, reset, audit):
        batch, nodes, _ = evidence.shape
        device = evidence.device
        b = torch.arange(batch, device=device).repeat_interleave(nodes)
        n = torch.arange(nodes, device=device).repeat(batch)
        actions = torch.stack((b, n), -1)
        if state is None:
            state = self.solver.cold(evidence)
        else:
            if state.b.shape != evidence.shape or state.b.device != device:
                raise ValueError("Reset the state when the batch or device changes")
            state = self.solver.read(state, actions, evidence.flatten(0, 1))
            if reset is not None:
                cold = self.solver.cold(evidence)
                changed = {}
                for field in fields(state):
                    value = getattr(state, field.name)
                    if isinstance(value, torch.Tensor):
                        mask = reset.reshape(batch, *([1] * (value.ndim-1)))
                        changed[field.name] = torch.where(mask, getattr(cold, field.name), value)
                state = replace(state, **changed)
        if audit is not None:
            audit("residual", self.solver.residual_bound(state))
        for _ in range(RELAX_STEPS):
            state = self.solver.relax(state, actions)
            if audit is not None:
                audit("residual", self.solver.residual_bound(state))
        return state.h, state

    def from_visual(self, visual, rects, state=None, *, reset=None, read=True, audit=None):
        batch = visual.p5_lateral.shape[0]
        device = visual.p5_lateral.device
        if rects.shape != (batch, 4) or rects.device != device:
            raise ValueError("Visual input requires matching same-device rectangles")
        if not read:
            raise ValueError("Use a separate Gate 3 local Read interface")
        if reset is not None and (reset.shape != (batch,) or reset.dtype != torch.bool
                                  or reset.device != device):
            raise ValueError("Reset must be a same-device bool vector with one value per lane")
        if not self.stateful and (state is not None or reset is not None):
            raise ValueError("Stateless T2 does not accept temporal state or reset masks")
        evidence = self.evidence(visual.features[-1].flatten(2).transpose(1, 2)).float()
        if self.stateful:
            hidden, state = self._spatial_state(evidence, state, reset, audit)
        else:
            hidden = evidence.tanh()

        # Frozen lateral projections were computed without gradients. This
        # top-down composition must remain differentiable to the correction.
        correction = self.readout(hidden).transpose(1, 2).reshape_as(visual.p5_lateral)
        if audit is not None:
            audit("correction", (correction, visual.p5_lateral))
        p5 = visual.p5_lateral + correction
        p4 = visual.p4_lateral + up(p5)
        p3 = visual.p3_lateral + up(p4)
        preds = self.detector.head.dense((p3, p4, p5), visual.phase)
        return self.detector.readout(preds, visual.features, rects, visual.back), state
