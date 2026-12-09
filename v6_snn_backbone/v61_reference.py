"""Independent full-grid oracle for the gated V6.1 transition on a real frame pair."""
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from v3.data import eval_geometry, prepare_rgb
from .modern_check import dense_gold, inactive_cache, norm, shallow_dense_reference
from .prod_model import _decode_stream_tree
from .smoke import clone_tree


def _point_norm(x, layer):
    return norm(x.permute(0, 2, 3, 1), layer).permute(0, 3, 1, 2)


def _commit(field, prior, active, tile_size):
    if prior is None:
        return field
    live = active.repeat_interleave(tile_size, -2).repeat_interleave(tile_size, -1)
    return torch.where(live, field, prior)


def _residual_reference(x, layer):
    z = F.conv2d(x, layer.dw.weight, layer.dw.bias, padding=1, groups=x.shape[1])
    z = _point_norm(z, layer.norm)
    z = F.gelu(F.conv2d(z, layer.expand.weight, layer.expand.bias))
    return x + layer.gamma * F.conv2d(z, layer.shrink.weight, layer.shrink.bias)


def _position_grid(h, w, like):
    frequency = torch.exp(torch.arange(96, device=like.device, dtype=torch.float32)
                          * (-math.log(10000.) / 96))
    def axis(n):
        phase = (torch.arange(n, device=like.device, dtype=torch.float32) + .5)[:, None] * frequency
        return torch.cat((phase.sin(), phase.cos()), dim=-1)
    y = axis(h)[:, None, :].expand(h, w, -1)
    x = axis(w)[None, :, :].expand(h, w, -1)
    return torch.cat((y, x), dim=-1).to(like.dtype)


def _attention_reference(model, dense, previous, active):
    # Each stream in the oracle has its own compact live set. The key/value
    # neighborhoods come from sliding a window over the previous full grid.
    b, channels, h, w = dense.shape
    assert b == 1
    live = active.reshape(-1)
    if not live.any():
        return previous
    coordinates = _position_grid(h, w, dense)
    old = previous.reshape(h, w, channels)
    keys = torch.cat((old + coordinates, old), dim=-1)
    def neighborhoods(field):
        patches = F.pad(field.permute(2, 0, 1)[None], (1, 1, 1, 1))
        return patches.unfold(2, 3, 1).unfold(3, 3, 1).permute(
            0, 2, 3, 4, 5, 1).reshape(h*w, 9, field.shape[-1])[live]
    key, value = neighborhoods(keys).chunk(2, dim=-1)
    inside = neighborhoods(dense.new_ones(h, w, 1)).squeeze(-1).bool()
    position = coordinates.reshape(1, -1, channels)[:, live]
    x = dense.flatten(2).transpose(1, 2)[:, live]
    for block in model.stage32:
        normalized = block.norm_self(x)
        qk = normalized + position
        x = x + block.self_attn(qk, qk, normalized, need_weights=False)[0]
        query = (block.norm_cross(x) + position).transpose(0, 1)
        cross = block.cross_attn(query, key, value, key_padding_mask=~inside,
                                 need_weights=False)[0]
        x = x + cross.transpose(0, 1)
        x = x + block.ff(block.norm_ff(x))
    result = previous.clone()
    result[:, live] = x
    return result


def deep_reference(model, c3, old, active):
    """Full-field conv with layer-by-layer masked commits, including halo inputs."""
    b, _, h, w = c3.shape
    active = active.reshape(b, 1, h//4, w//4)
    field = c3
    caches = {}
    for stage, side in [('c4', 2), ('c5', 1)]:
        dn, bn = stage + '_down', stage + '_blocks'
        conv = getattr(model, dn)
        weight = conv.weight
        if field.is_cuda and field.dtype==torch.float32:
            field,weight=field.contiguous(),weight.contiguous()
        value = F.conv2d(field, weight, conv.bias, stride=2)
        field = _commit(_point_norm(value, getattr(model, stage+'_norm')),
                        None if old is None else old[dn], active, side)
        caches[dn] = field
        caches[bn] = {}
        for i, block in enumerate(getattr(model, bn)):
            field = _commit(_residual_reference(field, block),
                            None if old is None else old[bn][str(i)], active, side)
            caches[bn][str(i)] = field
    prior = field.flatten(2).transpose(1,2) if old is None else old['memory32']
    memory = _attention_reference(model, field, prior, active)
    caches['memory32'] = memory
    return (c3, caches['c4_blocks']['3'], memory.transpose(1,2).reshape_as(field)), caches


def _differences(actual, expected):
    return {name: float((actual[name]-value).abs().max()) for name,value in expected.items()}


def _deep_fields(cache):
    rows = {key: cache[key] for key in ('c4_down', 'c5_down', 'memory32')}
    for group in ('c4_blocks', 'c5_blocks'):
        rows.update({group+'.'+i: value for i, value in cache[group].items()})
    return rows


@torch.no_grad()
def fullframe_crosscheck(device, first, second, dtype=torch.float32, target_hw=(1080,1920)):
    from .v61_model import Model, enable_deployment
    device = torch.device(device)
    if dtype not in (torch.float64, torch.float32):
        raise ValueError('Expected FP64 or IEEE FP32')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(215)
    m = Model().to(device=device,dtype=dtype).eval()
    if dtype==torch.float32 and device.type=='cuda':
        m.to(memory_format=torch.channels_last)
        enable_deployment(m)
    def read(path):
        with Image.open(path) as im:
            rgb = np.array(im.convert('RGB'), copy=True)
        g = eval_geometry(rgb.shape[:2], target_hw)
        return prepare_rgb(torch.from_numpy(rgb).to(device), g).to(dtype), g.valid_rect
    x,r0 = read(first)
    y,r1 = read(second)
    if x.shape!=y.shape or r0!=r1:
        raise ValueError('Frame-pair geometry differs')
    _,cold,_ = m.step(x)
    old = cold['backbone']
    th,tw = y.shape[-2]//32, y.shape[-1]//32
    all_live = torch.ones(1,th*tw,device=device,dtype=torch.bool)
    contiguous_down = dtype==torch.float32 and device.type=='cuda'
    first_gold = shallow_dense_reference(m.shallow,x,None,all_live,contiguous_down=contiguous_down)
    _,first_deep = deep_reference(m,first_gold['c3'],None,all_live)
    errors = {'cold_deep': _differences(_deep_fields(old),_deep_fields(first_deep))}
    preview = m.route_preview(y,cold)
    active = preview['active']
    ids = torch.nonzero(active[0],as_tuple=True)[0][None]
    if not ids.numel():
        raise ValueError('Pair has no active tile')
    back = clone_tree(old)
    staged = _decode_stream_tree(back['shallow'])
    for i in range(8):
        m.shallow.update_stage_masked(i,y,staged,ids,torch.ones_like(ids,dtype=torch.bool))
    features,new,info = m.deep_from_committed(y,back,preview,ids,torch.ones_like(ids,dtype=torch.bool),None)
    shallow = shallow_dense_reference(m.shallow,y,first_gold,active,contiguous_down=contiguous_down)
    local = _decode_stream_tree(new['shallow'])
    errors['warm_shallow'] = _differences(local,{k:shallow[k] for k in ('stem','down','c2','c3')})
    for group in ('blocks2','blocks3'):
        errors['warm_shallow'].update({f'{group}.{i}':float((a-b).abs().max())
                                      for i,(a,b) in enumerate(zip(local[group],shallow[group],strict=True))})
    reference_fields, expected = deep_reference(m,shallow['c3'],first_deep,active)
    errors['warm_deep'] = _differences(_deep_fields(new),_deep_fields(expected))
    gold = dense_gold(m,reference_fields)
    preds = m.native_update(features,clone_tree(cold['preds']),ids,mutable_cache=False)
    head = {}
    decoded_box = {}
    for level, side in enumerate((4,2,1)):
        live = active.reshape(1,th,tw).repeat_interleave(side,1).repeat_interleave(side,2).flatten(1)
        for key in ('cls','ctr','box_logits','box'):
            a,b = preds[str(level)][key][live],gold[str(level)][key][live]
            if key=='box' and dtype==torch.float32:
                # Round the independent reference decoder once to the output dtype.
                logits = gold[str(level)]['box_logits'][live]
                b = (F.softplus(logits.double())*(8<<level)).float()
            (decoded_box if key=='box' else head)[f'p{level+3}.{key}']=float((a-b).abs().max())
    errors['active_head'] = head
    errors['decoded_box'] = decoded_box
    silent = inactive_cache(cold,{'preds':preds},active,th,tw)
    tol = 1e-12 if dtype==torch.float64 else 1e-5
    passed = (all(v<tol for section in errors.values() for v in section.values())
              and all(row['exact'] for row in silent) and int(info['dropped'].sum())==0)
    return dict(passed=passed,dtype=str(dtype),tolerance=tol,active_tiles=ids.numel(),
                image_sha256=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (first,second)],
                frame_shape=list(y.shape),errors=errors,inactive_cache=silent,dropped=int(info['dropped'].sum()))
