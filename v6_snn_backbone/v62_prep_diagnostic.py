"""Candidate for common V6.2 VID preprocessing and the paired CUDA microbenchmark."""
import argparse
from dataclasses import dataclass
import io
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
import triton
import triton.language as tl
from v3.data import MEAN, STD, eval_geometry, prepare_rgb
from project_config import DET_HW


@triton.jit
def scale_rgb(src, dst, length: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    raw = tl.load(src + i, i < length, other=0).to(tl.float32)
    tl.store(dst + i, raw * (1.0 / 255.0), i < length)


@triton.jit
def normalize_pad(src, dst, ph: tl.constexpr, pw: tl.constexpr,
                  sh: tl.constexpr, sw: tl.constexpr, sc: tl.constexpr,
                  left: tl.constexpr, top: tl.constexpr, right: tl.constexpr, bottom: tl.constexpr,
                  ox: tl.constexpr, oy: tl.constexpr,
                  m0: tl.constexpr, m1: tl.constexpr, m2: tl.constexpr,
                  r0: tl.constexpr, r1: tl.constexpr, r2: tl.constexpr,
                  block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    y, x, c = i // (pw * 3), i // 3 % pw, i % 3
    valid = (y >= top) & (y < bottom) & (x >= left) & (x < right)
    pos = (y - oy) * sh + (x - ox) * sw + c * sc
    value = tl.load(src + pos, valid, other=0)
    mean = tl.where(c == 0, m0, tl.where(c == 1, m1, m2))
    inv_std = tl.where(c == 0, r0, tl.where(c == 1, r1, r2))
    result = (value - mean) * inv_std
    tl.store(dst + i, tl.where(valid, result, 0.), i < ph * pw * 3)


@dataclass
class Buffers:
    host: torch.Tensor | None
    device: torch.Tensor
    pixels: torch.Tensor
    resize: torch.Tensor


class RGBPreprocessor:
    """Call within service timing. One stream and one frame in flight per instance."""

    def __init__(self, output, *, pinned=True):
        if output.dtype != torch.float32 or not output.is_cuda or output.shape[:2] != (1, 3):
            raise ValueError("Expected float32 CUDA NCHW output")
        if not output.is_contiguous(memory_format=torch.channels_last):
            raise ValueError("Expected channels-last output")
        self.output = output
        self.pinned = pinned
        self.buffers = {}
        self.recip = tuple(float(x) for x in torch.tensor(STD, dtype=torch.float64).reciprocal().float())

    def register(self, geometry):
        """Allocate static buffers by geometry before warm-up. Reads zero frame pixels."""
        if geometry in self.buffers:
            return
        h, w = geometry.original_hw
        if (geometry.crop_xyxy != (0, 0, w, h) or geometry.flip
            or (geometry.brightness, geometry.contrast, geometry.saturation) != (1., 1., 1.)
            or self.output.shape[-2:] != geometry.padded_hw):
            raise ValueError("Expected fixed VID evaluation geometry")
        dev = self.output.device
        shape = (h, w, 3)
        self.buffers[geometry] = Buffers(
            torch.empty(shape, dtype=torch.uint8, pin_memory=True) if self.pinned else None,
            torch.empty(shape, dtype=torch.uint8, device=dev),
            torch.empty((1, 3, h, w), device=dev, memory_format=torch.channels_last),
            torch.empty((1, 3, *geometry.resized_hw), device=dev, memory_format=torch.channels_last),
        )

    def __call__(self, rgb, geometry):
        buf = self.buffers[geometry]
        cpu = torch.from_numpy(rgb) if isinstance(rgb, np.ndarray) else rgb
        if cpu.device.type != 'cpu' or cpu.dtype != torch.uint8 or cpu.shape != buf.device.shape:
            raise ValueError("Expected decoded host RGB uint8 HWC")
        if buf.host is not None:
            # The host memcpy and H2D enqueue both happen in the measured call.
            buf.host.copy_(cpu)
            cpu = buf.host
        buf.device.copy_(cpu, non_blocking=buf.host is not None)
        n = buf.device.numel()
        scale_rgb[(triton.cdiv(n, 256),)](buf.device, buf.pixels, n, 256, enable_fp_fusion=False)
        torch.ops.aten._upsample_bilinear2d_aa.out(
            buf.pixels, list(geometry.resized_hw), False, out=buf.resize
        )
        ph, pw = geometry.padded_hw
        normalize_pad[(triton.cdiv(ph * pw * 3, 256),)](
            buf.resize, self.output, ph, pw,
            buf.resize.stride(2), buf.resize.stride(3), buf.resize.stride(1),
            *geometry.valid_rect, *geometry.offset_xy, *MEAN, *self.recip, 256,
            enable_fp_fusion=False,
        )
        return self.output


def ulps(a, b):
    def order(x):
        bits = x.contiguous().view(torch.int32).to(torch.int64)
        return torch.where(bits < 0, -2147483648 - bits, bits)
    return (order(a) - order(b)).abs().max().item()


def frames(source, per_sequence):
    for sequence, paths in source.paths().items():
        steps = np.linspace(0, len(paths) - 1, min(len(paths), per_sequence), dtype=int)
        for index in steps:
            with Image.open(io.BytesIO(source.read(paths[index]))) as frame:
                yield sequence, Path(paths[index]).name, np.array(frame.convert("RGB"), copy=True)


class VideoSource:
    def __init__(self, path):
        self.path = path
        self.archive = ZipFile(path) if path.is_file() else None

    def paths(self):
        by_sequence = {}
        names = self.archive.namelist() if self.archive else [
            str(p.relative_to(self.path)) for p in self.path.glob("sequences/*/*.jpg")
        ]
        for name in sorted(names):
            parts = name.split('/')
            if 'sequences' in parts and name.endswith('.jpg'):
                by_sequence.setdefault(parts[-2], []).append(name)
        if not by_sequence:
            raise ValueError("VID sequence frames missing")
        return by_sequence

    def read(self, name):
        return self.archive.read(name) if self.archive else (self.path / name).read_bytes()


def measured(operation):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    operation()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - start) / 1e6


@torch.inference_mode()
def benchmark(args):
    torch.set_num_threads(1)
    samples = list(frames(VideoSource(args.vid), args.frames_per_sequence))
    base = torch.empty((1, 3, 1088, 1920), device='cuda', memory_format=torch.channels_last)
    methods = {
        'pageable_fused': RGBPreprocessor(torch.empty_like(base), pinned=False),
        'pinned_fused': RGBPreprocessor(torch.empty_like(base), pinned=True),
    }
    report = {'gpu': torch.cuda.get_device_name(), 'rows': []}
    mismatches = False
    for seq, name, rgb in samples:
        g = eval_geometry(rgb.shape[:2], DET_HW)

        def reference():
            base.copy_(prepare_rgb(torch.from_numpy(rgb).to(base.device), g))
            return base

        operations = {'current': reference}
        row = {'sequence': seq, 'frame': name, 'source_hw': g.original_hw,
               'resized_hw': g.resized_hw, 'valid_rect': g.valid_rect}
        reference()
        for label, method in methods.items():
            method.register(g)
            result = method(rgb, g)
            error = (result - base).abs()
            row[label] = {
                'different_values': torch.count_nonzero(
                    result.contiguous().view(torch.int32) != base.contiguous().view(torch.int32)
                ).item(),
                'max_abs': error.max().item(),
                'max_ulp': ulps(base, result),
            }
            mismatches |= row[label]['different_values'] != 0
            operations[label] = lambda method=method: method(rgb, g)
        timings = {name: [] for name in operations}
        for i in range(args.repeats):
            order = list(operations)
            order = order[i % len(order):] + order[:i % len(order)]
            for label in order:
                timings[label].append(measured(operations[label]))
        row['p50_p95_ms'] = {key: [float(x) for x in np.percentile(t, [50, 95])] for key, t in timings.items()}
        report['rows'].append(row)
    report['exact'] = not mismatches
    print(json.dumps(report, indent=2))
    if args.require_exact and mismatches:
        raise SystemExit(2)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('vid', type=Path)
    p.add_argument('--frames-per-sequence', type=int, default=3)
    p.add_argument('--repeats', type=int, default=30)
    p.add_argument('--require-exact', action='store_true')
    benchmark(p.parse_args())
