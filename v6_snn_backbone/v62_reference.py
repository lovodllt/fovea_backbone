"""Dense full-grid reference for the V6.2 masked update."""

import torch
from torch.nn import functional as F

from .modern_check import shallow_dense_reference
from .prod_model import _decode_stream_tree
from .smoke import clone_tree
from .v61_model import V61Downsample
from .v61_reference import _commit, _deep_fields, _point_norm, _position_grid, _residual_reference
from .v62_check import STABILITY_SEQUENCE, image_frame, input_bytes


def _attention_reference(model, dense, previous, active, preview):
    _, channels, h, w = dense.shape
    live = active.flatten()
    if not live.any():
        return None, None
    positions = _position_grid(h, w, dense)
    observation = dense.flatten(2).transpose(1, 2)
    padded = F.pad(observation.reshape(h, w, channels).permute(2, 0, 1), (1, 1, 1, 1))
    current = padded.unfold(1, 3, 1).unfold(2, 3, 1).permute(1, 2, 3, 4, 0)
    current = current.reshape(-1, 9, channels)[live]
    y, column = torch.where(active.reshape(h, w))
    offsets = torch.arange(-1, 2, device=dense.device)
    dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")
    ny = y[:, None] + dy.flatten()
    nx = column[:, None] + dx.flatten()
    inside = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
    position = positions[y, column][None]
    neighbor_pos = positions[ny.clamp(0, h-1), nx.clamp(0, w-1)]
    value = current
    updated = None
    x = observation[:, live]
    if previous is not None:
        from project_config import V62_CONF_MIN

        sy, sx = preview["p5_shift"][0]
        old_y, old_x = y + sy, column + sx
        trusted = ((old_y >= 0) & (old_y <= h-1) & (old_x >= 0) & (old_x <= w-1)
                   & (preview["shift_confidence"].flatten()[0] >= V62_CONF_MIN))
        py, px = ny + sy, nx + sx
        valid = trusted[:, None] & (py >= 0) & (py <= h-1) & (px >= 0) & (px <= w-1)
        low_y, low_x = py.floor().long(), px.floor().long()
        ay, ax = (py - low_y).to(previous.dtype), (px - low_x).to(previous.dtype)
        old = previous.reshape(h, w, channels)
        def sample(dy, dx):
            return old[(low_y + dy).clamp(0, h-1), (low_x + dx).clamp(0, w-1)]

        def lerp(start, end, fraction):
            return torch.lerp(start, end, fraction[..., None])

        prior = lerp(lerp(sample(0, 0), sample(0, 1), ax),
                     lerp(sample(1, 0), sample(1, 1), ax), ay)
        value = torch.where(valid[..., None], prior, current)
        center = value[:, 4][None]
        cosine = F.cosine_similarity(x, center, dim=-1)
        alpha = torch.where(trusted[None], (.4 + .6 * (1 - cosine)).clamp(.4, 1), 1.)
        updated = lerp(center, x, alpha.to(x.dtype))
    for block in model.stage32:
        normal = block.norm_self(x)
        qk = normal + position
        x = x + block.self_attn(qk, qk, normal, need_weights=False)[0]
        query = (block.norm_cross(x) + position).transpose(0, 1)
        memory = block.norm_mem(value)
        cross = block.cross_attn(query, neighbor_pos + memory, memory,
                                 key_padding_mask=~inside, need_weights=False)[0]
        x = x + cross.transpose(0, 1)
        x = x + block.ff(block.norm_ff(x))
    return model.c5_out_norm(x).to(observation.dtype), updated


def deep_reference(model, c3, old, active, *, preview=None):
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
    observation = field.flatten(2).transpose(1, 2)
    prior = None if old is None else old["memory32"]
    live = active.flatten()
    cache = observation.clone() if old is None else old["c5_det"].flatten(2).transpose(1, 2).clone()
    readout, updated = _attention_reference(model, field, prior, active, preview)
    if readout is not None:
        cache[:, live] = readout
    memory = observation.clone() if prior is None else prior.clone()
    if updated is not None:
        memory[:, live] = updated
    detector = cache.transpose(1, 2).reshape_as(field)
    caches.update(memory32=memory, c5_det=detector)
    return (c3, caches["c4_blocks"]["3"], detector), caches


def spatial_cache(state, th, tw):
    back = state["backbone"]
    shallow = _decode_stream_tree(back["shallow"])
    result = {name: shallow[name] for name in ("stem", "down")}
    for group in ("blocks2", "blocks3"):
        result.update({f"{group}.{i}": value for i, value in enumerate(shallow[group])})
    result.update(_deep_fields(back))
    result["memory32"] = back["memory32"].transpose(1, 2).reshape(1, 384, th, tw)
    if "c5_det" in back:
        result["c5_det"] = back["c5_det"]
    return dict(result, **state["fpn"])


def features_from_state(state):
    back = state["backbone"]
    return (_decode_stream_tree(back["shallow"])["c3"], back["c4_blocks"]["3"], back["c5_det"])


def prediction_reference(model, c2, features, active, old=None, *, trace=None, committed_pyramid=None):
    c3, c4, c5 = features
    th, tw = c5.shape[-2:]
    active = active.reshape(1, 1, th, tw)

    def conv(x, layer, **kwargs):
        weight = layer.weight
        if isinstance(layer, V61Downsample) and x.is_cuda and x.dtype == torch.float32:
            if not torch.is_autocast_enabled("cuda"):
                x, weight = x.contiguous(), weight.contiguous()
        return F.conv2d(x, weight, layer.bias, **kwargs)

    def commit(x, i):
        key = f"fpn_p{i+3}"
        return _commit(x, None if old is None else old["fpn"][key], active, (4, 2, 1)[i])

    if committed_pyramid is None:
        p5 = commit(conv(c5, model.lateral5), 2)
        if (c4.is_cuda and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") == torch.bfloat16):
            layer = model.lateral4
            with torch.autocast("cuda", enabled=False):
                rows = c4.permute(0, 2, 3, 1).float()
                lateral4 = F.linear(rows, layer.weight[..., 0, 0].float(), layer.bias.float())
            lateral4 = lateral4.permute(0, 3, 1, 2).to(torch.bfloat16)
        else:
            lateral4 = conv(c4, model.lateral4)
        p4 = commit(lateral4 + F.interpolate(p5, size=c4.shape[-2:], mode="nearest"), 1)
        p3 = commit(conv(c3, model.lateral3) + conv(c2, model.c2_to_p3, stride=2)
                    + F.interpolate(p4, size=c3.shape[-2:], mode="nearest"), 0)
        pyramid = {f"fpn_p{i+3}": p for i, p in enumerate((p3, p4, p5))}
    else:
        pyramid = committed_pyramid
    head = model.head
    preds = {}
    for level, (p, stride, tile) in enumerate(zip(pyramid.values(), (8, 16, 32), (4, 2, 1), strict=True)):
        fields = {} if trace is not None else None

        def record(name, value):
            if fields is not None:
                fields[name] = value.flatten(2).transpose(1, 2)
            return value

        pre = record("context.conv", conv(p, head.context, groups=p.shape[1], padding=1))
        context = record("context.output", F.gelu(_point_norm(pre, head.context_norm)))

        def tower(name, layers):
            x = context
            for i in range(0, len(layers), 3):
                x = record(f"{name}.{i}", conv(x, layers[i]))
                x = record(f"{name}.{i+2}", F.relu(_point_norm(x, layers[i+1])))
            return x

        box_features = tower("box", head.box_tower)
        cls = conv(tower("cls", head.cls_tower), head.classifier).flatten(2).transpose(1, 2)
        logits = conv(box_features, head.regressor).flatten(2).transpose(1, 2)
        if trace is not None:
            trace[level] = dict(fields, cls=cls, box_logits=logits)
        groups = logits.unflatten(-1, (4, 16))
        output_dtype = torch.float64 if groups.dtype == torch.float64 else torch.float32
        groups = groups.double()
        weights = groups.softmax(-1)
        bins = torch.arange(16, device=groups.device, dtype=groups.dtype)
        box = ((weights * bins).sum(-1) * stride).to(output_dtype)
        pred = {"cls": cls, "box_logits": logits, "box": box}
        if level == 0:
            scores = conv(c2, model.phase)
            quad = torch.cat([scores[..., y::2, x::2] for y in range(2) for x in range(2)], 1)
            prob = (quad if quad.dtype == torch.float64 else quad.float()).softmax(1)
            tl, tr, bl, br = prob.unbind(1)
            phase = 2 * torch.stack(((tr + br) - (tl + bl), (bl + br) - (tl + tr)), -1).flatten(1, 2)
            pred["phase"] = phase
            pred["box"] = box + torch.cat((-phase, phase), -1)
        if old is not None:
            live = active.repeat_interleave(tile, -2).repeat_interleave(tile, -1).flatten(1)
            pred = {k: torch.where(live[..., None], v, old["preds"][str(level)][k])
                    for k, v in pred.items()}
        preds[str(level)] = pred
    return {"fpn": pyramid, "preds": preds}


def video_gold(model, state, active, previous):
    # Full-canvas head, independent of the captured sparse FPN and head dispatch.
    # FPN halo reads include the preceding reference FPN commit.
    back = state["backbone"]
    c2 = _decode_stream_tree(back["shallow"])["c2"]
    gold = prediction_reference(model, c2, features_from_state(state), active, previous)
    return gold


@torch.no_grad()
def fullframe_crosscheck(model, source, target_hw, device, dtype, *, fp32_scaled=False):
    """Two real frames with independent masked spatial, attention and head math."""
    import hashlib

    if fp32_scaled and dtype != torch.float32:
        raise ValueError("Scaled full-frame comparison requires FP32")
    contents = [input_bytes(source, f"sequences/{STABILITY_SEQUENCE}/{frame:07}.jpg")
                for frame in (233, 234)]
    old = None
    reference = None
    errors = {}
    scaled = {}
    relative_tolerance = 1.3e-6
    decoded_box_cap_px = 0.001
    tolerance = 1e-12 if dtype == torch.float64 else 1e-5
    stage_names = ("cold", "warm")
    active_counts, drop_counts = [], []
    silent_changes = {}
    for stage, content in zip(stage_names, contents, strict=True):
        image, rect = image_frame(content, target_hw, device, dtype)
        th, tw = image.shape[-2] // 32, image.shape[-1] // 32
        prior_preds = None if old is None else clone_tree(old["preds"])
        preview = model.route_preview(image, old)
        capacity = None if old is None else int(preview["active"].sum())
        _, actual, info = model.step(image, old, None, preview=preview,
                                     host_capacity=capacity, valid_rects=rect)
        active = info["active"]
        active_counts.append(int(active.sum()))
        drop_counts.append(int(info["dropped"].sum()))
        shallow = shallow_dense_reference(
            model.shallow, image, None if reference is None else reference["shallow"],
            active, contiguous_down=dtype == torch.float32 and image.is_cuda)
        features, back = deep_reference(model, shallow["c3"],
                                        None if reference is None else reference["backbone"],
                                        active, preview=preview)
        gold = prediction_reference(model, shallow["c2"], features, active, reference)
        reference = dict(gold, shallow=shallow, backbone=back)
        check = errors[stage] = {}
        if fp32_scaled:
            scaled[stage] = {}
        actual_sh = _decode_stream_tree(actual["backbone"]["shallow"])

        def difference(key, a, b):
            absolute = (a - b).abs()
            delta = float(absolute.max())
            check[key] = delta if torch.isfinite(torch.tensor(delta)) else None
            if fp32_scaled:
                # Compute the diagnostic bound without rounding it to the model dtype.
                bound = tolerance + relative_tolerance * b.double().abs()
                if key.endswith(".box"):
                    bound = bound.clamp_max(decoded_box_cap_px)
                normalized = (a.double() - b.double()).abs() / bound
                finite = torch.isfinite(normalized)
                worst = float(normalized.masked_fill(~finite, torch.inf).max())
                scaled[stage][key] = dict(
                    failures=int(((normalized > 1) | ~finite).sum()),
                    max_normalized_ratio=worst if torch.isfinite(torch.tensor(worst)) else None,
                )

        for name in ("stem", "down", "c2", "c3"):
            difference(f"shallow.{name}", actual_sh[name], shallow[name])
        for group in ("blocks2", "blocks3"):
            for i, (a, b) in enumerate(zip(actual_sh[group], shallow[group], strict=True)):
                difference(f"shallow.{group}.{i}", a, b)
        found = dict(_deep_fields(actual["backbone"]), c5_det=actual["backbone"]["c5_det"])
        for key, value in dict(_deep_fields(back), c5_det=back["c5_det"]).items():
            difference(key, found[key], value)
        for name, value in gold["fpn"].items():
            difference(name, actual["fpn"][name], value)
        for level, fields in gold["preds"].items():
            tile = (4, 2, 1)[int(level)]
            live = active.reshape(1, th, tw).repeat_interleave(tile, 1).repeat_interleave(tile, 2).flatten(1)
            for name, expected in fields.items():
                pred = actual["preds"][level][name]
                difference(f"p{int(level)+3}.{name}", pred, expected)
                if old is not None:
                    before = prior_preds[level][name]
                    silent_changes[f"p{int(level)+3}.{name}"] = int(
                        (pred[~live].contiguous().view(torch.uint8) !=
                         before[~live].contiguous().view(torch.uint8)).sum())
        old = actual
    absolute_passed = all(value is not None and value < tolerance
                          for group in errors.values() for value in group.values())
    integrity_passed = min(active_counts) > 0 and not any(drop_counts) and not any(silent_changes.values())
    result = dict(passed=absolute_passed and integrity_passed, dtype=str(dtype), tolerance=tolerance,
                  image_sha256=[hashlib.sha256(content).hexdigest() for content in contents],
                  active_tiles=active_counts, dropped_tiles=drop_counts, errors=errors,
                  silent_prediction_bytes=silent_changes)
    if fp32_scaled:
        scaled_passed = all(not value["failures"] for group in scaled.values() for value in group.values())
        result.update(absolute_legacy_passed=result["passed"], passed=scaled_passed and integrity_passed,
                      relative_tolerance=relative_tolerance, decoded_box_cap_px=decoded_box_cap_px,
                      scaled_errors=scaled)
    return result
