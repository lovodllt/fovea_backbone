"""Tile-local P5 reads and observation writes for captured V6.2 inference."""
import torch
import triton
import triton.language as tl


@triton.jit
def _history_kernel(OBS, OLD, IDS, SHIFT, CONF, POS, PRIOR, NEIGHBOR_POS, INSIDE, TRUST,
                    H: tl.constexpr, W: tl.constexpr, C: tl.constexpr, MIN_CONF: tl.constexpr,
                    ON: tl.constexpr, OC: tl.constexpr, MN: tl.constexpr, MC: tl.constexpr,
                    IS: tl.constexpr, BLOCK: tl.constexpr):
    slot = tl.program_id(0)
    neighbor = tl.program_id(1)
    channel = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    tile = tl.load(IDS + slot * IS).to(tl.int32)
    y, x = tile // W, tile % W
    sy, sx = tl.load(SHIFT), tl.load(SHIFT + 1)
    trusted = ((tl.load(CONF) >= MIN_CONF) & (y + sy >= 0) & (y + sy <= H-1)
               & (x + sx >= 0) & (x + sx <= W-1))
    ny, nx = y + neighbor // 3 - 1, x + neighbor % 3 - 1
    inside = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
    current_id = tl.minimum(tl.maximum(ny, 0), H-1) * W + tl.minimum(tl.maximum(nx, 0), W-1)
    base = (slot * 9 + neighbor) * C + channel
    mask = channel < C
    pos = tl.load(POS + current_id * C + channel, mask, 0)
    tl.store(NEIGHBOR_POS + base, pos, mask)
    if tl.program_id(2) == 0:
        tl.store(INSIDE + slot * 9 + neighbor, inside)
        if neighbor == 4:
            tl.store(TRUST + slot, trusted)

    py, px = ny + sy, nx + sx
    use_old = trusted & (py >= 0) & (py <= H-1) & (px >= 0) & (px <= W-1)
    if use_old:
        y0, x0 = tl.floor(py).to(tl.int32), tl.floor(px).to(tl.int32)
        y1, x1 = tl.minimum(y0+1, H-1), tl.minimum(x0+1, W-1)
        a = tl.load(OLD + (y0*W+x0)*MN + channel*MC, mask, 0).to(tl.float32)
        b = tl.load(OLD + (y0*W+x1)*MN + channel*MC, mask, 0).to(tl.float32)
        c = tl.load(OLD + (y1*W+x0)*MN + channel*MC, mask, 0).to(tl.float32)
        d = tl.load(OLD + (y1*W+x1)*MN + channel*MC, mask, 0).to(tl.float32)
        # PyTorch lerp rounds once after each axis. V7 also uses quarter cells.
        wx, wy = px - x0, py - y0
        u = tl.where(wx < .5, tl.fma(wx, b-a, a), tl.fma(wx-1., b-a, b)).to(OLD.dtype.element_ty).to(tl.float32)
        v = tl.where(wx < .5, tl.fma(wx, d-c, c), tl.fma(wx-1., d-c, d)).to(OLD.dtype.element_ty).to(tl.float32)
        value = tl.where(wy < .5, tl.fma(wy, v-u, u), tl.fma(wy-1., v-u, v))
    else:
        value = tl.load(OBS + current_id * ON + channel * OC, mask, 0).to(tl.float32)
    tl.store(PRIOR + base, value, mask)


def aligned_history(obs, old, ids, height, width, motion, table, threshold):
    _, k = ids.shape
    channels = obs.shape[-1]
    prior = obs.new_empty((1, k, 9, channels))
    positions = torch.empty_like(prior)
    inside = torch.empty((1, k, 9), device=obs.device, dtype=torch.bool)
    trusted = torch.empty_like(ids, dtype=torch.bool)
    _history_kernel[(k, 9, triton.cdiv(channels, 128))](
        obs, old, ids, motion["p5_shift"], motion["shift_confidence"], table,
        prior, positions, inside, trusted, height, width, channels, threshold,
        obs.stride(1), obs.stride(2), old.stride(1), old.stride(2), ids.stride(1), 128, enable_fp_fusion=False,
    )
    return prior, positions, inside, trusted


@triton.jit
def _update_kernel(MEM, OBS, PRIOR, IDS, VALID, TRUST, C: tl.constexpr,
                   MN: tl.constexpr, MC: tl.constexpr, ON: tl.constexpr, OC: tl.constexpr,
                   PN: tl.constexpr, PC: tl.constexpr, IS: tl.constexpr, VS: tl.constexpr,
                   BLOCK: tl.constexpr):
    slot = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    if tl.load(VALID + slot*VS):
        tile = tl.load(IDS + slot*IS)
        sample = tl.load(OBS + slot*ON + c*OC, c<C, 0).to(tl.float32)
        previous = tl.load(PRIOR + slot*PN + c*PC, c<C, 0).to(tl.float32)
        left = sample / tl.maximum(tl.sqrt(tl.sum(sample*sample, 0)), 1.e-8)
        right = previous / tl.maximum(tl.sqrt(tl.sum(previous*previous, 0)), 1.e-8)
        cosine = tl.sum(left*right, 0)
        alpha = tl.minimum(tl.maximum(.4+.6*(1.-cosine), .4), 1.)
        alpha = tl.where(tl.load(TRUST+slot), alpha, 1.).to(OBS.dtype.element_ty).to(tl.float32)
        delta = sample-previous
        value = tl.where(alpha<.5, tl.fma(alpha,delta,previous), tl.fma(-(1.-alpha),delta,sample))
        tl.store(MEM+tile*MN+c*MC, value, c<C)


def update_memory(memory, sample, previous, ids, valid, trusted):
    _update_kernel[(ids.shape[1],)](
        memory, sample, previous, ids, valid, trusted, sample.shape[-1], *memory.stride()[1:],
        *sample.stride()[1:], *previous.stride()[1:], ids.stride(1), valid.stride(1),
        triton.next_power_of_2(sample.shape[-1]), enable_fp_fusion=False,
    )
