"""Triton inference-only kernels for V7 motion and snapshot registration."""
import torch
import triton
import triton.language as tl


@triton.jit
def motion_cost(previous, current, shifts, costs, H: tl.constexpr, W: tl.constexpr,
                SW: tl.constexpr, SAMPLES: tl.constexpr, BLOCK: tl.constexpr):
    shift, batch = tl.program_id(0), tl.program_id(1)
    dy = tl.load(shifts + 2 * shift).to(tl.int32)
    dx = tl.load(shifts + 2 * shift + 1).to(tl.int32)
    i = tl.arange(0, BLOCK)
    y, x = (i // SW) * 2, (i % SW) * 2
    oy, ox = y - dy, x - dx
    valid = (i < SAMPLES) & (oy >= 0) & (oy < H) & (ox >= 0) & (ox < W)
    base = batch * H * W
    observed = tl.load(current + base + y * W + x, valid, other=0)
    cached = tl.load(previous + base + oy * W + ox, valid, other=0)
    count = tl.sum(valid.to(tl.int32), 0)
    cost = tl.sum(tl.abs(observed - cached), 0) / tl.maximum(count, 1)
    tl.store(costs + batch * 81 + shift, tl.where(count * 4 < SAMPLES, float('inf'), cost))


@triton.jit
def select_motion(costs, shifts, displacement, indices, confidence):
    batch = tl.program_id(0)
    i = tl.arange(0, 128)
    cost = tl.load(costs + batch * 81 + i, i < 81, other=float('inf'))
    index = tl.argmin(cost, axis=0, tie_break_left=True)
    first = tl.min(cost, axis=0)
    second = tl.min(tl.where(i != index, cost, float('inf')), axis=0)
    confidence_value = tl.where(second < float('inf'), (second - first) / tl.maximum(second, 1e-8), 0.)
    tl.store(indices + batch, index)
    tl.store(displacement + 2 * batch, tl.load(shifts + 2 * index))
    tl.store(displacement + 2 * batch + 1, tl.load(shifts + 2 * index + 1))
    tl.store(confidence + batch, confidence_value)


def estimate_motion(previous, current, shifts):
    batch, _, h, w = current.shape
    sampled_w = (w + 1) // 2
    samples = ((h + 1) // 2) * sampled_w
    costs = current.new_empty((batch, 81))
    indices = torch.empty(batch, dtype=torch.long, device=current.device)
    displacement = torch.empty((batch, 2), dtype=torch.long, device=current.device)
    confidence = current.new_empty(batch)
    motion_cost[(81, batch)](
        previous.mean(1), current.mean(1), shifts, costs, h, w, sampled_w, samples,
        triton.next_power_of_2(samples), num_warps=8,
    )
    select_motion[(batch,)](costs, shifts, displacement, indices, confidence, enable_fp_fusion=False)
    return displacement, indices, confidence


@triton.jit
def register_priority(origins, stamps, cameras, priority, H: tl.constexpr, W: tl.constexpr,
                      TILES: tl.constexpr, BLOCK: tl.constexpr):
    batch = tl.program_id(1)
    size: tl.constexpr = H * W
    pixel = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    y, x = pixel // W, pixel % W
    tile = batch * TILES + (y // 4) * (W // 4) + x // 4
    dy = (tl.load(cameras + 2 * batch) - tl.load(origins + 2 * tile, pixel < size, other=0)).to(tl.int64)
    dx = (tl.load(cameras + 2 * batch + 1) - tl.load(origins + 2 * tile + 1, pixel < size, other=0)).to(tl.int64)
    oy, ox = y + dy, x + dx
    stamp = tl.load(stamps + tile, pixel < size, other=0)
    allowed = (pixel < size) & (oy >= 0) & (oy < H) & (ox >= 0) & (ox < W)
    tl.atomic_max(priority + batch * size + oy * W + ox, stamp * size + pixel + 1,
                  allowed, sem='relaxed')


@triton.jit
def classify_tiles(reference, current, origins, cameras, priority, foreground, active, thresholds,
                   membrane, H: tl.constexpr, W: tl.constexpr, TILES: tl.constexpr,
                   THETA: tl.constexpr, BLOCK: tl.constexpr):
    batch = tl.program_id(1)
    size: tl.constexpr = H * W
    tile = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    j = tl.arange(0, 16)
    y = (tile // (W // 4))[:, None] * 4 + j[None, :] // 4
    x = (tile % (W // 4))[:, None] * 4 + j[None, :] % 4
    pixel = y * W + x
    valid = tile < TILES
    selected = tl.load(priority + batch * size + pixel, valid[:, None], other=0)
    source = tl.where(selected == 0, size - 1, (selected - 1) % size)
    base = batch * 3 * size
    error = tl.full((BLOCK, 16), 0., tl.float32)
    for channel in tl.static_range(3):
        observed = tl.load(current + base + channel * size + pixel, valid[:, None], other=0)
        cached = tl.load(reference + base + channel * size + source, valid[:, None], other=0)
        error = tl.maximum(error, tl.abs(observed - cached))
    missing = tl.sum((selected == 0).to(tl.int32), axis=1) > 0
    tile_id = batch * TILES + tile
    dy = tl.abs(tl.load(cameras + batch * 2) - tl.load(origins + tile_id * 2, valid, other=0))
    dx = tl.abs(tl.load(cameras + batch * 2 + 1) - tl.load(origins + tile_id * 2 + 1, valid, other=0))
    stale = tl.maximum(dy, dx) > 2
    fg = tl.load(foreground + tile_id, valid, other=0).to(tl.float32)
    threshold = THETA * (1. - .5 * fg)
    drive = tl.max(error, axis=1)
    drive = tl.where(missing | stale, tl.maximum(drive, threshold + 1.), drive)
    tl.store(thresholds + tile_id, threshold, valid)
    tl.store(membrane + tile_id, drive, valid)
    tl.store(active + tile_id, drive > threshold, valid)


def route(reference, current, origins, stamps, cameras, foreground, theta):
    batch, channels, h, w = current.shape
    assert channels == 3 and h % 4 == 0 and w % 4 == 0
    tiles = h * w // 16
    priority = torch.zeros((batch, h * w), device=current.device, dtype=torch.long)
    active = torch.empty((batch, tiles), device=current.device, dtype=torch.bool)
    thresholds = current.new_empty((batch, tiles))
    membrane = torch.empty_like(thresholds)
    origins = origins.contiguous()
    cameras = cameras.contiguous()
    register_priority[(triton.cdiv(h * w, 256), batch)](
        origins, stamps.contiguous(), cameras, priority, h, w, tiles, 256,
    )
    classify_tiles[(triton.cdiv(tiles, 16), batch)](
        reference.contiguous(), current.contiguous(), origins, cameras, priority,
        foreground.contiguous(), active, thresholds, membrane, h, w, tiles, theta, 16,
        enable_fp_fusion=False,
    )
    return active, thresholds, membrane
