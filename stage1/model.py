"""Matched single-image branches for the VisDrone accuracy screen."""
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backbone import FoveaBackbone
from detector import DetectionHead

ARMS = ('dense', 'static', 'continuous', 'event')


def smooth_message(u, theta):
    magnitude = u.abs()
    return u * (magnitude / (magnitude + theta))


class SingleImageBackbone(FoveaBackbone):
    """Keep the measured event path and share its visual primitives in every arm."""
    def __init__(self, arm):
        super().__init__(depth=8, width=192, heads=3)
        self.arm = arm

    def integrate(self, coarse, detail, state):
        if self.arm == 'event':
            return super().integrate(coarse, detail, state)
        if state is not None:
            raise ValueError('Stage 1 evaluates independent images')
        theta = torch.full_like(coarse, self.theta_base)
        if self.arm == 'continuous':
            y1 = smooth_message(coarse, theta)
            retained = coarse * (theta / (coarse.abs() + theta))
            u2 = self.leak * retained + detail
            y2 = smooth_message(u2, theta)
        else:
            y1, y2 = coarse, detail
        return dict(events_step1=y1, events_step2=y2, theta=theta,
                    residual=torch.zeros_like(coarse), previous_feedback=torch.zeros_like(coarse))

    def detail_refine(self, local, state, selected, updated, proposed_feedback, enabled=True):
        if self.arm == 'event':
            return super().detail_refine(local, state, selected, updated, proposed_feedback, enabled)
        h, w = local['grid_hw']
        features = local['local8'].reshape(1, 64, h, 2, w, 2)
        features = features.permute(0, 2, 4, 3, 5, 1).reshape(1, h*w, 4, 64)
        ids = selected['indices']
        gathered = features.gather(1, ids[:,:,None,None].expand(-1,-1,4,64))
        contrast = self.sub_projection(gathered - gathered.mean(2, keepdim=True))
        theta = None
        if self.arm == 'continuous':
            theta = (self.theta_base + .04 * torch.tanh(proposed_feedback)).clamp(
                self.theta_min, self.theta_max).unsqueeze(2)
            message = smooth_message(contrast, theta)
        else:
            message = contrast
        message = torch.where(selected['valid'][:,:,None,None], message, 0.)
        correction = self.sub_mix(message.flatten(2))
        return updated+correction, state['prev_sub'], state['residual3'], {
            'events_step3': message, 'theta_step3': theta, 'subcell_innovation': contrast}

    def image_pyramid(self, image):
        if self.arm == 'warm':
            local = self.encode_local(image)
            zeros = torch.zeros_like(local['coarse'])
            return self.make_pyramid(local, zeros), {}
        route = 'event' if self.arm == 'continuous' else self.arm
        pyramid, _, diag = super().forward(image, state=None, k=256, mode=route)
        info = {name: diag[name] for name in (
            'indices', 'valid', 'grid_hw', 'events_step1', 'events_step2', 'events_step3',
            'theta_step3', 'subcell_innovation', 'updated_tokens')}
        info['feedback'] = diag['proposed_feedback'] if self.arm in ('event','continuous') else None
        info['focus_rank_score'] = diag['energy']
        return pyramid, info


class Detector(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in (*ARMS, 'warm'):
            raise ValueError(f'Unknown detection arm {arm}')
        self.arm = arm
        self.backbone = SingleImageBackbone(arm)
        self.head = DetectionHead()

    def forward(self, image):
        pyramid, info = self.backbone.image_pyramid(image)
        return self.head(pyramid), info
