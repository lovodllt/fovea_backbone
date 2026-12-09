"""Untimed full-canvas VID replay against the independent dense readout."""

import time

import torch

from v3.data import eval_geometry, prepare_rgb
from .smoke import copy_tree
from .wide_route import overflow_capacity
from .modern_check import dense_gold


RAW_KEYS = ("cls", "box_logits", "ctr")


def features_from_state(state, th, tw):
    back = state["backbone"]
    return (
        back["shallow"]["c3"],
        back["memory16"].transpose(1, 2).reshape(1, 256, th * 2, tw * 2),
        back["memory32"].transpose(1, 2).reshape(1, 384, th, tw),
    )


def ulp_order(tensor):
    bits = tensor.to(torch.bfloat16).contiguous().view(torch.int16).int() & 65535
    return torch.where(bits >= 32768, 32768 - (bits & 32767), 32768 + bits)


def bf16_step_at_magnitude(a,b):
    # BF16 spacing at the exact (unrounded) maximum magnitude. A float64
    # exponent calculation preserves subnormal spacing 2**-133 on CUDA too.
    mag=torch.maximum(a.double().abs(),b.double().abs())
    _,exponent=torch.frexp(mag)
    exponent=(exponent-8).clamp(min=-133,max=120)
    exponent=torch.where(mag==0,torch.full_like(exponent,-133),exponent)
    return torch.ldexp(torch.ones_like(mag),exponent)


def bytes_at_points(tensor):
    return tensor.contiguous().view(torch.uint8).reshape(*tensor.shape[:2], -1)


def peak(values):
    maximum, index = values.reshape(-1).max(dim=0)
    return maximum, index


def compare_frame(preds, gold, previous, active, th, tw, raw_keys=RAW_KEYS, probability_key="ctr"):
    """Return one small device vector per level, with flattened peak indices."""
    rows = []
    for level, side in enumerate((4, 2, 1)):
        mask = (
            active.reshape(th, tw).repeat_interleave(side, 0).repeat_interleave(side, 1)
        )
        silent = ~mask.reshape(1, -1, 1)
        if preds[str(level)].keys() != gold[str(level)].keys():
            raise ValueError(f"Prediction fields differ at P{level + 3}")
        for key in (*raw_keys, "box"):
            if key not in gold[str(level)]:
                continue
            actual = preds[str(level)][key]
            expected = gold[str(level)][key]
            if actual.shape != expected.shape:
                raise ValueError(f"readout shape mismatch for {level}/{key}")
            finite = torch.isfinite(actual).all() & torch.isfinite(expected).all()
            absolute, abs_at = peak((actual.float() - expected.float()).abs())
            live = mask.reshape(1,-1,1).expand_as(actual)
            diff=(actual.float()-expected.float()).abs()
            if key == "box":
                maximum = ulp_at = actual.new_zeros((), dtype=torch.long)
                bad = probability_ulp = probability_bad = probability_abs_bad = actual.new_zeros((), dtype=torch.long)
                probability_abs = probability_abs_at = actual.new_zeros((),dtype=torch.float)
            else:
                maximum, ulp_at = peak((ulp_order(actual) - ulp_order(expected)).abs().masked_fill(~live,0))
                threshold=torch.maximum(bf16_step_at_magnitude(actual,expected),torch.full_like(diff,2.**-7))
                bad=((diff>threshold)&live).sum()
                if key == probability_key:
                    # FP32 sigmoid, then quantize to BF16 before counting the
                    # monotonic BF16 representable-step distance.
                    pa=torch.sigmoid(actual.float());pb=torch.sigmoid(expected.float())
                    qa=pa.to(torch.bfloat16);qb=pb.to(torch.bfloat16)
                    pd=(ulp_order(qa)-ulp_order(qb)).abs().masked_fill(~live,0)
                    probability_ulp=pd.max(); probability_bad=((pd>1)&live).sum()
                    pdiff=(pa-pb).abs(); pbound=bf16_step_at_magnitude(pa,pb)
                    probability_abs,probability_abs_at=peak(pdiff.masked_fill(~live,0))
                    probability_abs_bad=((pdiff>pbound)&live).sum()
                else:
                    probability_ulp=probability_bad=probability_abs_bad=actual.new_zeros((),dtype=torch.long)
                    probability_abs=probability_abs_at=actual.new_zeros((),dtype=torch.float)
            if previous is None:
                changed = silent_abs = silent_at = actual.new_zeros(
                    (), dtype=torch.long
                )
            else:
                before = previous[str(level)][key]
                changed = (
                    (bytes_at_points(actual) != bytes_at_points(before)).any(-1)
                    & silent[..., 0]
                ).sum()
                silent_abs, silent_at = peak(
                    (actual.float() - before.float()).abs().masked_fill(~silent, 0)
                )
            rows.append(
                torch.stack(
                    (
                        finite,
                        absolute,
                        abs_at,
                        maximum,
                        ulp_at,
                        changed,
                        silent_abs,
                        silent_at,
                        bad,
                        probability_ulp,
                        probability_bad,
                        probability_abs,
                        probability_abs_at,
                        probability_abs_bad,
                    )
                ).float()
            )
    return torch.stack(rows)


def add_peaks(result, rows, frame, tw, gold, raw_keys=RAW_KEYS, probability_key="ctr"):
    layout = [(level, key) for level in range(3) for key in (*raw_keys, "box")
              if key in gold[str(level)]]
    for i, row in enumerate(rows):
        level, key = layout[i]
        finite, absolute, abs_at, ulp, ulp_at, changed, silent, silent_at, bad, prob_ulp, prob_bad, prob_abs, prob_abs_at, prob_abs_bad = row
        channels = gold[str(level)][key].shape[-1]
        width = tw * (4, 2, 1)[level]
        field = result.setdefault(
            f"p{level + 3}.{key}",
            {"finite": True, "silent_changed_points": 0},
        )
        field["finite"] &= bool(finite)
        field["silent_changed_points"] += int(changed)
        field["raw_tolerance_failures"] = field.get("raw_tolerance_failures",0) + int(bad)
        field["sigmoid_probability_ulp_failures"] = field.get("sigmoid_probability_ulp_failures",0) + int(prob_bad)
        field['sigmoid_probability_abs_ulp_failures']=field.get('sigmoid_probability_abs_ulp_failures',0)+int(prob_abs_bad)
        if key == probability_key and ('max_sigmoid_probability_abs' not in field or prob_abs>field['max_sigmoid_probability_abs']):
            field['max_sigmoid_probability_abs']=prob_abs
            field['max_sigmoid_probability_abs_at']=int(prob_abs_at)
        field["max_sigmoid_probability_ulp"] = max(field.get("max_sigmoid_probability_ulp",0),int(prob_ulp))
        peaks = [("max_abs", absolute, abs_at), ("max_silent_abs", silent, silent_at)]
        if key != "box":
            peaks.append(("max_raw_ulp", int(ulp), ulp_at))
        for label, value, index in peaks:
            if finite and (label not in field or value > field[label]):
                pos, channel = divmod(int(index), channels)
                y, x = divmod(pos, width)
                field[label] = value
                field[f"{label}_at"] = {
                    "frame": frame,
                    "y": y,
                    "x": x,
                    "channel": channel,
                }



def shallow_cache(shallow):
    from .prod_model import _decode_stream_tree
    shallow=_decode_stream_tree(shallow)
    result={'stem':shallow['stem'],'down':shallow['down']}
    for group in ('blocks2','blocks3'):
        values=shallow[group]
        for i in range(3):result[f'{group}.{i}']=values[i]
    return result


def silent_shallow_counts(current,previous,active,th,tw):
    result={}
    for name,value in current.items():
        height, width = value.shape[-2:]
        if height % th or width % tw:
            raise ValueError(f"Invalid cache grid for {name}")
        mask=active.reshape(1,1,th,tw).repeat_interleave(height // th,2).repeat_interleave(width // tw,3)
        a=value.contiguous().view(torch.uint8).reshape(*value.shape,-1)
        b=previous[name].contiguous().view(torch.uint8).reshape(*value.shape,-1)
        changed=(a!=b).any(-1).any(1,keepdim=True)&~mask
        result[name]=int(changed.sum())
    return result

def verify_stream(
    *, model, seqs, image, rect, state, route_graph, route, buckets, device,
    read_features=features_from_state, read_spatial_cache=None, whole_frame=None,
    read_gold=None, raw_keys=RAW_KEYS, probability_key="ctr"
):
    """Replay all seven contiguous 64-frame windows after service timing ends."""
    from .stream_smoke import load_rgb
    from .zero_runtime import replay_bucket

    if (
        len(seqs) != 7
        or len({name for name, _ in seqs}) != 7
        or any(len(frames) != 64 for _, frames in seqs)
    ):
        raise ValueError("video parity requires seven distinct 64-frame windows")
    if not torch.is_inference_mode_enabled() or not torch.is_autocast_enabled("cuda"):
        raise RuntimeError(
            "video parity requires the production inference autocast context"
        )
    if torch.get_autocast_dtype("cuda") != torch.bfloat16 or not image.is_cuda:
        raise RuntimeError("video parity requires CUDA BF16 autocast")
    th, tw = image.shape[-2] // 32, image.shape[-1] // 32
    started = time.monotonic()
    sequences = {}
    for name, frames in seqs:
        ids = [frame for frame, _ in frames]
        if ids != list(range(ids[0], ids[0] + 64)):
            raise ValueError(f"nonconsecutive frame IDs in {name}")
        totals = {}
        previous = None
        previous_gold = None
        previous_shallow=None
        shallow_changes={}
        dropped = 0
        for ordinal, (frame, path) in enumerate(frames):
            rgb = load_rgb(path)
            geom = eval_geometry(rgb.shape[:2], (1080, 1920))
            rect.copy_(torch.tensor([geom.valid_rect], device=device, dtype=rect.dtype))
            image.copy_(prepare_rgb(torch.from_numpy(rgb).to(device), geom))
            if ordinal == 0:
                _, cold, info = model.step(image, None, 512, valid_rects=rect)
                copy_tree(state, cold)
                del cold
            elif whole_frame is not None:
                graph, _, info = whole_frame
                graph.replay()
            else:
                route_graph.replay()
                count = int(route["active_count"].item())
                bucket = next((k for k in (0, 64, 128, 256, 512) if count <= k), None)
                if bucket is None:
                    capacity = overflow_capacity(count, th * tw)
                    if capacity in buckets:
                        bucket = capacity
                if bucket is None:
                    _, next_state, info = model.step(
                        image,
                        state,
                        None,
                        preview=route,
                        host_capacity=count,
                        valid_rects=rect,
                    )
                    copy_tree(state, next_state)
                else:
                    graph, _, info = buckets[bucket]
                    replay_bucket(graph, count)
            preds = state["preds"]
            if read_gold is None:
                gold = dense_gold(model, read_features(state, th, tw))
            else:
                previous_gold = read_gold(model, state, info["active"], previous_gold)
                gold = previous_gold["preds"]
            rows = compare_frame(preds, gold, previous, info["active"], th, tw, raw_keys, probability_key)
            numbers = torch.cat((rows.flatten(), info["dropped"].float().reshape(-1)))
            values = numbers.tolist()
            add_peaks(
                totals,
                [values[i : i + 14] for i in range(0, len(values) - 1, 14)],
                frame,
                tw, gold, raw_keys, probability_key,
            )
            dropped += int(values[-1])
            shallow = (shallow_cache(state['backbone']['shallow'])
                       if read_spatial_cache is None else read_spatial_cache(state, th, tw))
            if previous_shallow is not None:
                for key,num in silent_shallow_counts(shallow,previous_shallow,info['active'],th,tw).items():
                    shallow_changes[key]=shallow_changes.get(key,0)+num
            previous_shallow={key:value.clone() for key,value in shallow.items()}
            previous = {
                level: {key: val.clone() for key, val in fields.items()}
                for level, fields in preds.items()
            }
        sequences[name] = {
            "first_frame": ids[0],
            "last_frame": ids[-1],
            "dropped_tiles": dropped,
            "silent_shallow_changed_points":shallow_changes,
            "fields": totals,
        }

    records = [row for seq in sequences.values() for row in seq["fields"].values()]
    finite = all(row["finite"] for row in records)
    raw = max(row.get("max_raw_ulp") or 0 for row in records)
    silent = max(row.get("max_silent_abs", 0) for row in records)
    pixels = max(
        row.get("max_abs", 0)
        for seq in sequences.values()
        for key, row in seq["fields"].items()
        if key.endswith(".box")
    )
    changed = sum(row["silent_changed_points"] for row in records)
    drops = sum(seq["dropped_tiles"] for seq in sequences.values())
    shallow_changed=sum(sum(seq["silent_shallow_changed_points"].values()) for seq in sequences.values())
    raw_failures=sum(row["raw_tolerance_failures"] for row in records)
    probability_failures=sum(row["sigmoid_probability_ulp_failures"] for row in records)
    probability_abs_failures=sum(row['sigmoid_probability_abs_ulp_failures'] for row in records)
    return {
        "passed": finite and probability_abs_failures == 0 and raw_failures == 0 and probability_failures == 0 and changed == 0 and shallow_changed == 0 and drops == 0,
        "raw_tolerance_failures":raw_failures,
        "sigmoid_probability_ulp_failures":probability_failures,
        "sigmoid_probability_abs_ulp_failures":probability_abs_failures,
        "probability_absolute_rule":f"FP32 sigmoid absolute difference <= upward BF16 ULP at max probability, active {probability_key} points",
        "raw_rule":"abs(a-b) <= max(1 BF16 upward ULP at max(abs(a),abs(b)), 2^-7), active points",
        "probability_rule":f"sigmoid in FP32, then BF16 quantization, at most 1 BF16 representable step, active {probability_key} points",
        "frames": 448,
        "cold_frames": 7,
        "warm_frames": 441,
        "max_raw_ulp": raw if finite else None,
        "max_silent_abs": silent if finite else None,
        "max_decoded_box_abs_px": pixels if finite else None,
        "legacy_008_px_pass": finite and pixels <= 0.08,
        "silent_changed_cache_points": changed,
        "silent_shallow_changed_points":shallow_changed,
        "dropped_tiles": drops,
        "finite": finite,
        "elapsed_seconds_untimed": time.monotonic() - started,
        "sequences": sequences,
    }
