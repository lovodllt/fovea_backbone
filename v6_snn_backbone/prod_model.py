"""Production-capacity V6 candidate; no pretrained or accuracy claim.

Inputs are normalized Bx3xHxW float tensors, padded to multiples of 32. RGB
normalization must remain the same across a stream. Raw boxes use input-pixel
coordinates via the shared FCOS head. B>1 cold is native; warm batches are
processed per stream to preserve independent active counts and state.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .model import Model as RoutePrimitives
from .prod_shallow import ProdShallow
from v4.detector import DetectionHead


class TransformerBlock(nn.Module):
    """Pre-LN self, cross and four-times-width GELU feed-forward residuals."""
    def __init__(self, width, heads):
        super().__init__()
        self.norm_self = nn.LayerNorm(width)
        self.self_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm_cross = nn.LayerNorm(width)
        self.cross_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm_ff = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, prior, key_padding=None):
        q = self.norm_self(x)
        if key_padding is None:
            source = q
            mask = None
        else:
            # Sentinel is valid only when no physical slots are active.
            source = torch.cat((q, q.new_zeros(q.shape[0], 1, q.shape[-1])), 1)
            mask = torch.cat((~key_padding, key_padding.any(1, keepdim=True)), 1)
        x = x + self.self_attn(q, source, source, key_padding_mask=mask, need_weights=False)[0]
        q = self.norm_cross(x)
        x = x + self.cross_attn(q, prior, prior, need_weights=False)[0]
        return x + self.ff(self.norm_ff(x))


def _encode_stream_tree(value):
    # Existing graph runner clones dictionaries/tensors, not Python tuples.
    if isinstance(value, tuple):
        return {f'__tuple_{i}': _encode_stream_tree(v) for i, v in enumerate(value)}
    if isinstance(value, dict):
        return {k: _encode_stream_tree(v) for k, v in value.items()}
    return value


def _decode_stream_tree(value):
    if isinstance(value, dict):
        if value and all(k.startswith('__tuple_') for k in value):
            return tuple(_decode_stream_tree(value[f'__tuple_{i}']) for i in range(len(value)))
        return {k: _decode_stream_tree(v) for k, v in value.items()}
    return value


def _slice_tree(value, index, batch):
    if isinstance(value, dict):
        return {key: _slice_tree(v, index, batch) for key, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_slice_tree(v, index, batch) for v in value)
    if torch.is_tensor(value) and value.ndim and value.shape[0] == batch:
        return value[index:index+1]
    return value


def _merge_tree(values):
    first = values[0]
    if isinstance(first, dict):
        return {key: _merge_tree([v[key] for v in values]) for key in first}
    if isinstance(first, tuple):
        return tuple(_merge_tree([v[i] for v in values]) for i in range(len(first)))
    if torch.is_tensor(first):
        return torch.cat(values, 0) if first.ndim and first.shape[0] == 1 else first
    return first


class Model(RoutePrimitives):
    BUCKETS = (0, 64, 128, 256, 512)

    def __init__(self, theta=.05, classes=10):
        # Deliberately do not instantiate the smaller prototype's modules.
        nn.Module.__init__(self)
        if classes != 10:
            raise ValueError('the shared VisDrone FCOS head has 10 classes')
        self.theta = theta
        self.shallow = ProdShallow(widths=(96, 192), theta=theta)
        self.in16 = nn.Linear(192, 256)
        self.stage16 = nn.ModuleList([TransformerBlock(256, 8) for _ in range(2)])
        self.in32 = nn.Linear(256, 384)
        self.stage32 = nn.ModuleList([TransformerBlock(384, 8) for _ in range(2)])
        self.lateral3 = nn.Conv2d(192, 128, 1)
        self.lateral4 = nn.Conv2d(256, 128, 1)
        self.lateral5 = nn.Conv2d(384, 128, 1)
        self.smooth3 = nn.Conv2d(128, 128, 3, padding=1)
        self.smooth4 = nn.Conv2d(128, 128, 3, padding=1)
        self.smooth5 = nn.Conv2d(128, 128, 3, padding=1)
        self.head = DetectionHead(128, sparse=False)
        self.register_buffer('neighbor_dy', torch.tensor((-1,-1,-1,0,0,0,1,1,1)), persistent=False)
        self.register_buffer('neighbor_dx', torch.tensor((-1,0,1,-1,0,1,-1,0,1)), persistent=False)
        self.register_buffer('tile_xy', torch.arange(4), persistent=False)

    def route_preview(self, image, state=None, fast=None):
        if state is None or image.shape[0] == 1:
            return super().route_preview(image, state, fast)
        if fast is not None:
            raise ValueError('precomputed fast input for batched warm routing is unsupported')
        batch = image.shape[0]
        rows = [super(Model, self).route_preview(image[i:i+1], _slice_tree(state, i, batch))
                for i in range(batch)]
        return _merge_tree(rows)

    def _features_one(self, image, state=None, bucket=512, preview=None, host_capacity=None):
        if bucket is not None and bucket not in self.BUCKETS:
            raise ValueError('unsupported static bucket')
        preview = self.route_preview(image, state) if preview is None else preview
        b, _, h, w = image.shape
        cold = state is None
        shstate = None if cold else _decode_stream_tree(state['shallow'])
        if not cold:
            shstate['threshold'] = preview['threshold']
        _, c3, shstate, info = self.shallow(image, shstate, k=bucket,
            threshold=None if cold else preview['threshold'],
            route_precomputed=None if cold else preview, host_capacity=host_capacity)
        th, tw = h // 32, w // 32
        h16, w16 = h // 16, w // 16
        if cold:
            mem16 = c3.new_zeros((b, h16*w16, 256))
            mem32 = c3.new_zeros((b, th*tw, 384))
        else:
            mem16, mem32 = state['memory16'], state['memory32']
        ids, valid = info['indices'], info['valid']
        k = ids.shape[1]
        if k:
            y, x = ids // tw, ids % tw
            base = y * 2 * w16 + x * 2
            offsets = torch.stack((self.tile_xy[0], self.tile_xy[1],
                                   self.tile_xy[0] + w16, self.tile_xy[1] + w16))
            ids16 = (base[..., None] + offsets).reshape(b, k * 4)
            valid16 = valid[..., None].expand(-1, -1, 4).reshape(b, k * 4)
            yy = y[..., None, None] * 4 + self.tile_xy[None, None, :, None]
            xx = x[..., None, None] * 4 + self.tile_xy[None, None, None, :]
            ids3 = (yy * (w // 8) + xx).reshape(b, k * 16)
            patch = self._gather(c3.flatten(2).transpose(1, 2), ids3)
            patch = patch.reshape(b*k, 4, 4, 192).permute(0, 3, 1, 2)
            current16 = self.in16(F.avg_pool2d(patch, 2).flatten(2).transpose(1, 2))
            prev16 = self._gather(mem16, ids16).reshape(b*k, 4, 256)
            for block in self.stage16:
                current16 = block(current16, prev16)
            mem16 = self._write(mem16, ids16, current16.reshape(b, k*4, 256), valid16)
            current32 = self.in32(current16.mean(1)).reshape(b, k, 384)
            # Global current-frame sparse self-attention; per-tile prior scene
            # neighborhoods provide cross-frame attention without a dense CNN.
            old32 = self._neighbors(mem32, ids, th, tw).reshape(b*k, 9, 384)
            for block in self.stage32:
                q = block.norm_self(current32)
                keys = torch.cat((q, q.new_zeros((b,1,384))), 1)
                mask = torch.cat((~valid, valid.any(1, keepdim=True)), 1)
                current32 = current32 + block.self_attn(q, keys, keys, key_padding_mask=mask, need_weights=False)[0]
                q = block.norm_cross(current32).reshape(b*k, 1, 384)
                current32 = current32 + block.cross_attn(q, old32, old32, need_weights=False)[0].reshape(b,k,384)
                current32 = current32 + block.ff(block.norm_ff(current32))
            mem32 = self._write(mem32, ids, current32, valid)
        c4 = mem16.transpose(1,2).reshape(b,256,h16,w16)
        c5 = mem32.transpose(1,2).reshape(b,384,th,tw)
        next_state = {'shallow':_encode_stream_tree(shstate), 'low':preview['low'],
                      'heat':mem32.float().square().mean(-1).sqrt().clamp(0,1),
                      'memory16':mem16, 'memory32':mem32}
        diag = {'active':info['active'], 'active_count':info['active'].sum(1),
                'indices':ids, 'valid':valid, 'spikes':info['spikes'],
                'dropped':info['dropped'], 'overflow':info['dropped']>0,
                'executed_slots':info['executed_slots'], 'bucket':bucket, 'cold':cold,
                'shift_index':preview['shift_index'], 'threshold_used':preview.get('threshold')}
        return (c3,c4,c5), next_state, diag

    def forward_features(self, image, state=None, bucket=512, preview=None, host_capacity=None):
        if image.ndim != 4 or image.shape[1] != 3 or image.shape[0] < 1:
            raise ValueError('expected nonempty Bx3xHxW')
        b = image.shape[0]
        if state is None or b == 1:
            return self._features_one(image, state, bucket, preview, host_capacity)
        if preview is not None or host_capacity is not None:
            raise ValueError('supply per-image route for warm B>1')
        rows = [self._features_one(image[i:i+1], _slice_tree(state, i, b), bucket)
                for i in range(b)]
        features = tuple(torch.cat([r[0][level] for r in rows], 0) for level in range(3))
        return features, _merge_tree([r[1] for r in rows]), [r[2] for r in rows]

    def pyramid(self, features):
        c3,c4,c5 = features
        p5 = self.lateral5(c5)
        p4 = self.lateral4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode='nearest')
        p3 = self.lateral3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode='nearest')
        return self.smooth3(p3), self.smooth4(p4), self.smooth5(p5)

    def step(self, image, state=None, bucket=512, preview=None, *, return_features=False,
             host_capacity=None, valid_rects=None):
        features, next_state, info = self.forward_features(image, state, bucket, preview, host_capacity)
        if return_features:
            return features, next_state, info
        if valid_rects is None:
            h,w = image.shape[-2:]
            # Allocate/fill directly on the input device: no host tensor copy
            # or scalar read during CUDA Graph capture.
            valid_rects = torch.empty((image.shape[0], 4), device=image.device, dtype=torch.float32)
            valid_rects[:, :2].zero_()
            valid_rects[:, 2].fill_(w)
            valid_rects[:, 3].fill_(h)
        return self.head(self.pyramid(features), valid_rects), next_state, info

    def forward(self, image, valid_rects=None, state=None, bucket=512, return_state=False):
        raw, next_state, info = self.step(image, state, bucket, valid_rects=valid_rects)
        return (raw, next_state, info) if return_state else (raw, info)


ProdModel = Model
