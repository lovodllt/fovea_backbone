"""Native adaptive-average forward with fixed-order exact-bin adjoint."""
import torch
from torch.nn import functional as F


class DeterministicAdaptiveAvg4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        if value.ndim!=4 or value.shape[-2]<1 or value.shape[-1]<1:
            raise ValueError('expected nonempty NCHW input')
        ctx.input_hw=value.shape[-2:]
        # Do not approximate the production forward or change its operation.
        return F.adaptive_avg_pool2d(value,(4,4))

    @staticmethod
    def backward(ctx, grad_output):
        h,w=ctx.input_hw
        grad=grad_output.new_zeros((*grad_output.shape[:-2],h,w))
        # PyTorch adaptive bins: floor(i*size/4), ceil((i+1)*size/4).
        # Ordered 16 slices avoid atomics, including overlapping/small bins.
        for iy in range(4):
            y0=iy*h//4
            y1=((iy+1)*h+3)//4
            for ix in range(4):
                x0=ix*w//4
                x1=((ix+1)*w+3)//4
                contribution=grad_output[...,iy,ix,None,None]/((y1-y0)*(x1-x0))
                grad[...,y0:y1,x0:x1]+=contribution
        return grad


def pool4(value):
    return DeterministicAdaptiveAvg4.apply(value)
