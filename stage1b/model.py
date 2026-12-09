"""Cold image training and frozen stream/address interventions for Stage 1B."""

import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage1"))
sys.path.insert(0, str(ROOT))
from stage1.model import SingleImageBackbone, smooth_message
from detector import DetectionHead


class FullDataBackbone(SingleImageBackbone):
    def _stream_events(self, local, state):
        coarse, detail = local["coarse"], local["detail"]
        if self.arm != "continuous":
            return self.integrate(coarse, detail, state)
        if state is None:
            events = self.integrate(coarse, detail, None)
            theta = events["theta"]
            retained = coarse * (theta / (coarse.abs() + theta))
            u2 = self.leak * retained + detail
            events["residual"] = u2 - events["events_step2"]
            return events
        feedback = state["feedback"]
        theta = (self.theta_base + 0.04 * torch.tanh(feedback)).clamp(
            self.theta_min, self.theta_max
        )
        u1 = self.leak * state["residual"] + (coarse - state["prev_coarse"])
        first = smooth_message(u1, theta)
        retained = u1 * (theta / (u1.abs() + theta))
        u2 = self.leak * retained + (detail - state["prev_detail"])
        second = smooth_message(u2, theta)
        return dict(
            events_step1=first,
            events_step2=second,
            residual=u2 - second,
            theta=theta,
            previous_feedback=feedback,
        )

    def _replay(self, local, events, addresses):
        # Only addresses and validity come from the provider. All features use recipient weights.
        ids, valid = addresses
        if (
            ids.shape != (1, 256)
            or valid.shape != ids.shape
            or ids.dtype != torch.long
            or valid.dtype != torch.bool
        ):
            raise ValueError("expected 256 addresses and their boolean validity")
        take = ids[..., None].expand(-1, -1, self.width)
        c = local["coarse"].gather(1, take)
        d = local["detail"].gather(1, take)
        y1, y2 = events["events_step1"], events["events_step2"]
        sel1, sel2 = y1.gather(1, take), y2.gather(1, take)
        pos = self._position(*local["grid_hw"], y1.device, y1.dtype).gather(1, take)
        tokens = c + d + pos + self.event1(sel1) + self.event2(sel2)
        energy = y1.abs().sum(-1) + y2.abs().sum(-1)
        return dict(
            indices=ids,
            valid=valid,
            active=energy > 0,
            energy=energy,
            tokens=torch.where(valid[..., None], tokens, 0.0),
            selected_events=(sel1, sel2),
        )

    def _smooth_detail(self, local, state, selected, updated, feedback, cold_start):
        h, w = local["grid_hw"]
        sub = (
            local["local8"]
            .reshape(1, 64, h, 2, w, 2)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(1, h * w, 4, 64)
        )
        loc = selected["indices"][:, :, None, None]
        take, take_r = loc.expand(-1, -1, 4, 64), loc.expand(-1, -1, 4, self.width)
        current, old = sub.gather(1, take), state["prev_sub"].gather(1, take)
        old_r = state["residual3"].gather(1, take_r)
        contrast = self.sub_projection(current - current.mean(2, keepdim=True))
        if cold_start:
            # Match the image encoder's BF16 contrast before the first state write.
            innovation = u = contrast
        else:
            innovation = contrast - self.sub_projection(old - old.mean(2, keepdim=True))
            u = self.leak * old_r + innovation
        theta = (
            (self.theta_base + 0.04 * torch.tanh(feedback))
            .clamp(self.theta_min, self.theta_max)
            .unsqueeze(2)
        )
        valid = selected["valid"][:, :, None, None]
        y = torch.where(valid, smooth_message(u, theta), 0.0)
        next_sub = state["prev_sub"].scatter(1, take, torch.where(valid, current, old))
        next_r = state["residual3"].scatter(1, take_r, torch.where(valid, u - y, old_r))
        return (
            updated + self.sub_mix(y.flatten(2)),
            next_sub,
            next_r,
            dict(events_step3=y, theta_step3=theta, subcell_innovation=innovation),
        )

    def image_pyramid(self, image, state=None, override=None, return_state=False):
        if state is None and override is None and not return_state:
            return super().image_pyramid(image)
        if self.arm not in ("event", "continuous"):
            raise ValueError(
                "frozen state/address diagnostics require event or continuous"
            )
        local = self.encode_local(image)
        ev = self._stream_events(local, state)
        selected = (
            self.select_tokens(local, ev, 256, "event")
            if override is None
            else self._replay(local, ev, override)
        )
        base = local["coarse"] + local["detail"]
        overview = self.make_overview(local)
        cold_start = state is None
        if cold_start:
            n = base.shape[1]
            state = dict(
                cache=torch.zeros_like(base),
                feedback=torch.zeros_like(base),
                overview=overview,
                prev_sub=local["local8"].new_zeros((1, n, 4, 64)),
                residual3=base.new_zeros((1, n, 4, self.width)),
            )
        context, tokens = self.global_stack(
            selected["tokens"], selected["valid"], overview
        )
        feedback = self.feedback_head(tokens)
        if self.arm == "event":
            refined, sub, residual, detail = self.detail_refine(
                local, state, selected, tokens, feedback
            )
        else:
            refined, sub, residual, detail = self._smooth_detail(
                local, state, selected, tokens, feedback, cold_start
            )
        cache, fb, context = self.writeback(state, selected, refined, context, feedback)
        next_state = dict(
            cache=cache,
            feedback=fb,
            overview=context,
            prev_sub=sub,
            residual3=residual,
            prev_coarse=local["coarse"],
            prev_detail=local["detail"],
            residual=ev["residual"],
        )
        info = dict(
            indices=selected["indices"],
            valid=selected["valid"],
            grid_hw=local["grid_hw"],
            events_step1=ev["events_step1"],
            events_step2=ev["events_step2"],
            updated_tokens=tokens,
            feedback=feedback,
            focus_rank_score=selected["energy"],
            **detail
        )
        result = self.make_pyramid(local, cache), info
        return (*result, next_state) if return_state else result


class Detector(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ("cnn_only", "dense", "static", "continuous", "event"):
            raise ValueError(arm)
        self.arm = arm
        self.backbone = FullDataBackbone("warm" if arm == "cnn_only" else arm)
        self.head = DetectionHead()

    def forward(self, image):
        pyramid, info = self.backbone.image_pyramid(image)
        return self.head(pyramid), info
