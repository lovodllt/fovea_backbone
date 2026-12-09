"""Optional V6.2 BF16 deployment kernels, installed only on an inference model."""

from types import MethodType

import torch
from v4.detector import PointGroupNorm

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


_WIDTHS = (96, 128, 192, 256, 384)
_EPS = 1e-5


if triton is not None:
    @triton.jit
    def _point_group_norm(
        X, WEIGHT, BIAS, Y, VARIANCE, MEAN,
        POINTS: tl.constexpr, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
        SN: tl.constexpr, SC: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr,
        SG: tl.constexpr, SB: tl.constexpr, EPS: tl.constexpr,
        ROWS: tl.constexpr, LANES: tl.constexpr, RELU: tl.constexpr,
        NATIVE_MOMENTS: tl.constexpr, VS: tl.constexpr, MS: tl.constexpr,
    ):
        # Each row is one of the eight independent groups at a spatial point.
        group_row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        point = group_row // 8
        group = group_row % 8
        lane = tl.arange(0, LANES)
        width: tl.constexpr = C // 8
        channel = group[:, None] * width + lane[None, :]
        active = point[:, None] < POINTS
        valid = active & (lane[None, :] < width)
        base = (point // (H * W)) * SN + (point // W % H) * SH + (point % W) * SW
        value = tl.load(X + base[:, None] + channel * SC, valid, 0).to(tl.float32)
        if NATIVE_MOMENTS:
            b = point // (H * W)
            h = point // W % H
            w = point % W
            var_offset = b * VS[0] + h * VS[1] + w * VS[2] + group * VS[3]
            mean_offset = b * MS[0] + h * MS[1] + w * MS[2] + group * MS[3]
            var = tl.load(VARIANCE + var_offset, point < POINTS, 0.)
            mean = tl.load(MEAN + mean_offset, point < POINTS, 0.)
            centered = value - mean[:, None]
        else:
            mean = tl.div_rn(tl.sum(value, 1), width)
            centered = value - mean[:, None]
            squared = tl.where(lane[None, :] < width, centered * centered, 0.)
            var = tl.div_rn(tl.sum(squared, 1), width)
        norm = centered * tl.rsqrt(var[:, None] + EPS)
        weight = tl.load(WEIGHT + channel * SG, valid, 0).to(tl.float32)
        bias = tl.load(BIAS + channel * SB, valid, 0).to(tl.float32)
        # Preserve the FP32 multiply/add split and cast before optional activation.
        result = (norm * weight + bias).to(tl.bfloat16)
        if RELU:
            bf16_value = result.to(tl.float32)
            result = tl.where(bf16_value <= 0., 0., bf16_value).to(tl.bfloat16)
        tl.store(Y + point[:, None] * C + channel, result, valid)


def point_group_norm(x, weight, bias, *, eps=_EPS, relu=False, native_moments=False):
    """Normalize a strided BF16 NCHW view with FP32 statistics and affine math.

    Native moments preserve PyTorch's reduction order. The full Triton path
    uses a two-pass variance and can round differently at BF16 midpoints.
    """
    n, c, h, w = x.shape
    if triton is None or not x.is_cuda or x.dtype != torch.bfloat16 or c not in _WIDTHS:
        raise ValueError("PointGroupNorm kernel requires CUDA BF16 and a supported channel width")
    if weight.dtype != torch.float32 or bias.dtype != torch.float32:
        raise ValueError("PointGroupNorm kernel requires FP32 affine parameters")
    result = torch.empty_like(x, memory_format=torch.channels_last)
    if x.numel():
        if native_moments:
            grouped = x.permute(0, 2, 3, 1).float().reshape(n, h, w, 8, c // 8)
            variance, mean = (
                t.squeeze(-1) for t in torch.var_mean(grouped, dim=-1, correction=0, keepdim=True)
            )
        else:
            variance = mean = None
        rows = 32 if c <= 128 else 16
        _point_group_norm[(triton.cdiv(n * h * w * 8, rows),)](
            x, weight, bias, result, variance, mean, n * h * w, c, h, w, *x.stride(),
            weight.stride(0), bias.stride(0), eps, rows, triton.next_power_of_2(c // 8),
            relu, native_moments, variance.stride() if native_moments else (),
            mean.stride() if native_moments else (), num_warps=4, enable_fp_fusion=False,
        )
    return result


def _supported(module, x):
    return (
        not module.training and not torch.is_grad_enabled()
        and x.ndim == 4 and x.is_cuda and x.dtype == torch.bfloat16
        and x.shape[1] in _WIDTHS
        and module.weight.dtype == module.bias.dtype == torch.float32
    )


def _deployment_norm(self, x):
    if _supported(self, x):
        return point_group_norm(x, self.weight, self.bias, native_moments=self._v62_native_moments)
    return PointGroupNorm.forward(self, x)


def install_point_norm(model, *, native_moments=False):
    """Install the inference dispatch on PointGroupNorm instances in this model."""
    if triton is None:
        raise RuntimeError("Triton is required for V6.2 PointGroupNorm deployment")
    count = 0
    for module in model.modules():
        if type(module) is PointGroupNorm:
            module._v62_native_moments = native_moments
            module.forward = MethodType(_deployment_norm, module)
            count += 1
    return count
