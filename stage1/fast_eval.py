"""Compiled VisDrone bootstrap, same semantics as eval.py; AP values in [0,1]."""

import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
from numba import njit
from PIL import Image
from eval import remove_regions, THRESHOLDS


@njit
def match_compiled(gt, det, thr, small):
    valid = np.empty(len(gt), np.bool_)
    for i in range(len(gt)):
        valid[i] = gt[i, 4] != 0 and (not small or gt[i, 2] * gt[i, 3] < 1024)
    order = np.empty(len(gt), np.int64)
    n = 0
    for i in range(len(gt)):
        if valid[i]:
            order[n] = i
            n += 1
    count = n
    for i in range(len(gt)):
        if not valid[i]:
            order[n] = i
            n += 1
    used = np.zeros(len(gt), np.bool_)
    out = np.zeros(len(det), np.int8)
    for i in range(len(det)):
        d = det[i]
        best = thr
        idx = -1
        kind = 0
        for j0 in range(len(gt)):
            j = order[j0]
            g = gt[j]
            if used[j] and valid[j]:
                continue
            if kind != 0 and not valid[j]:
                break
            iw = max(0.0, min(d[0] + d[2], g[0] + g[2]) - max(d[0], g[0]))
            ih = max(0.0, min(d[1] + d[3], g[1] + g[3]) - max(d[1], g[1]))
            inter = iw * ih
            da = d[2] * d[3]
            ga = g[2] * g[3]
            den = da if not valid[j] else da + ga - inter
            oa = inter / den if den > 0 else 0.0
            if oa < best:
                continue
            best = oa
            idx = j
            kind = 1 if valid[j] else -1
        if idx >= 0:
            out[i] = kind
            if kind == 1:
                used[idx] = True
        elif small and d[2] * d[3] >= 1024:
            out[i] = -1
    return out, count if small else len(gt)


@njit
def weighted_ap(tp_source, fp_source, fp_counts, fp_offsets, counts, den):
    if den <= 0:
        return 0.0
    n = len(tp_source)
    precision = np.empty(n, np.float64)
    increments = np.empty(n, np.float64)
    tp = 0.0
    fp = 0.0
    m = 0
    for i in range(n):
        for j in range(fp_offsets[i], fp_offsets[i + 1]):
            fp += counts[fp_source[j]] * fp_counts[j]
        weight = counts[tp_source[i]]
        if weight:
            tp += weight
            precision[m] = tp / (tp + fp)
            increments[m] = weight / den
            m += 1
    best = 0.0
    ap = 0.0
    for i in range(m - 1, -1, -1):
        if precision[i] > best:
            best = precision[i]
        ap += increments[i] * best
    return ap


def make_segments(flags, source):
    # Stable score order. For each TP cache the preceding run of FP counts by image.
    positions = np.flatnonzero(flags == 1)
    fps = []
    freq = []
    offsets = [0]
    before = 0
    for position in positions:
        section = source[before:position][flags[before:position] == 0]
        ids, counts = np.unique(section, return_counts=True)
        fps.extend(ids.tolist())
        freq.extend(counts.tolist())
        offsets.append(len(fps))
        before = position + 1
    return (
        np.ascontiguousarray(source[positions]),
        np.asarray(fps, dtype=np.int32),
        np.asarray(freq, dtype=np.int32),
        np.asarray(offsets, dtype=np.int64),
    )


def read_annotation(path):
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        parts = line.strip().rstrip(",").split(",")
        if len(parts) != 8:
            raise ValueError(f"{path}:{number}: expected 8 fields")
        row = [float(x) for x in parts]
        if not np.isfinite(row).all():
            raise ValueError("nonfinite GT")
        # Ignore malformed nonpositive geometry, matching stage1/data.py.
        if row[2] <= 0 or row[3] <= 0:
            continue
        rows.append(row)
    return np.asarray(rows, dtype=np.float64).reshape(-1, 8)


def prepare_image(gt, det, h, w):
    gt, det = remove_regions(gt, det, h, w)
    det = det[np.argsort(-det[:, 4], kind="stable")][:500]
    result = {}
    for c in range(1, 11):
        gg = gt[gt[:, 5] == c, :5].copy()
        dd = det[det[:, 5] == c, :5].copy()
        flags = np.empty((2, 10, len(dd)), np.int8)
        den = np.empty(2, np.int32)
        for typ in range(2):
            for i, t in enumerate(THRESHOLDS):
                flags[typ, i], den[typ] = match_compiled(gg, dd, t, bool(typ))
        result[c] = {
            "presence": int(len(gg) > 0),
            "valid_gt": int((gg[:, 4] != 0).sum()),
            "scores": dd[:, 4],
            "flags": flags,
            "den": den,
        }
    return result


def compile_arm(images):
    result = {}
    for c in range(1, 11):
        rows = [x[c] for x in images]
        scores = np.concatenate([r["scores"] for r in rows])
        source = np.concatenate(
            [np.full(len(r["scores"]), i, np.int32) for i, r in enumerate(rows)]
        )
        order = np.argsort(-scores, kind="stable")
        flags = np.concatenate([r["flags"] for r in rows], axis=2)[:, :, order]
        result[c] = {
            "source": np.ascontiguousarray(source[order]),
            "segments": [
                [make_segments(flags[typ, t], source[order]) for t in range(10)]
                for typ in range(2)
            ],
            "den": np.stack([r["den"] for r in rows]),
            "presence": np.array([r["presence"] for r in rows], np.int64),
            "valid_gt": np.array([r["valid_gt"] for r in rows], np.int64),
        }
    return result


def evaluate(compiled, counts, include_classes=False):
    per = {}
    aggregate = np.zeros(4)
    total = 0
    for c, row in compiled.items():
        weight = int(counts @ row["presence"])
        if not weight:
            if include_classes:
                per[str(c)] = {
                    "author_evalClass_weight": 0,
                    "valid_gt": int(counts @ row["valid_gt"]),
                }
            continue
        d = counts @ row["den"]
        vals = np.empty((2, 10), np.float64)
        for typ in range(2):
            for t in range(10):
                vals[typ, t] = weighted_ap(
                    *row["segments"][typ][t], counts, int(d[typ])
                )
        m = np.array([vals[0].mean(), vals[0, 0], vals[1].mean(), vals[1, 0]])
        aggregate += weight * m
        total += weight
        if include_classes:
            per[str(c)] = {
                "AP": float(m[0]),
                "AP50": float(m[1]),
                "AP_small": float(m[2]),
                "AP50_small": float(m[3]),
                "author_evalClass_weight": weight,
                "valid_gt": int(counts @ row["valid_gt"]),
            }
    result = aggregate / total if total else np.full(4, np.nan)
    return result, per


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--predictions", type=Path, action="append", required=True)
    p.add_argument("--coverage", type=Path, action="append")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261207)
    a = p.parse_args()
    start = time.perf_counter()
    files = sorted(a.annotations.glob("*.txt"))
    ids = [f.stem for f in files]
    if not files or len(ids) != len(set(ids)):
        raise ValueError("invalid image IDs")
    preds = [json.loads(p.read_text()) for p in a.predictions]
    if any(set(x) != set(ids) for x in preds):
        raise ValueError("prediction ID mismatch; include empty arrays")
    cover = None
    if a.coverage:
        if len(a.coverage) != len(preds):
            raise ValueError("coverage count mismatch")
        cover = []
        for path in a.coverage:
            x = json.loads(path.read_text())
            if set(x) != set(ids):
                raise ValueError("coverage ID mismatch")
            rows = np.array([[x[i]["hit"], x[i]["total"]] for i in ids], np.int64)
            if (rows < 0).any() or (rows[:, 0] > rows[:, 1]).any():
                raise ValueError("invalid coverage")
            cover.append(rows)
        if any(not np.array_equal(cover[0][:, 1], x[:, 1]) for x in cover[1:]):
            raise ValueError("coverage denominator mismatch")
    raw = [[] for _ in preds]
    validrows = 0
    empty = 0
    for file in files:
        gt = read_annotation(file)
        validrows += len(gt)
        empty += not len(gt)
        with Image.open(a.images / (file.stem + ".jpg")) as im:
            w, h = im.size
        for j, pred in enumerate(preds):
            det = np.asarray(pred[file.stem], dtype=np.float64).reshape(-1, 6)
            if not np.isfinite(det).all() or np.any(det[:, 2:4] <= 0):
                raise ValueError("invalid prediction " + file.stem)
            raw[j].append(prepare_image(gt, det, h, w))
    arms = [compile_arm(x) for x in raw]
    del raw
    point = []
    names = ["AP", "AP50", "AP_small", "AP50_small"]
    ones = np.ones(len(ids), np.int64)
    for j, arm in enumerate(arms):
        v, per = evaluate(arm, ones, True)
        r = dict(zip(names, v.tolist()))
        r["per_class"] = per
        if cover is not None:
            hit, total = ones @ cover[j]
            r["coverage"] = float(hit / total) if total else None
        point.append(r)
    rng = np.random.default_rng(a.seed)
    rep = np.empty((a.bootstrap, len(arms), 5), np.float64)
    rep[:] = np.nan
    for b in range(a.bootstrap):
        counts = np.bincount(
            rng.integers(0, len(ids), len(ids)), minlength=len(ids)
        ).astype(np.int64)
        for j, arm in enumerate(arms):
            rep[b, j, :4] = evaluate(arm, counts)[0]
            if cover is not None:
                hit, total = counts @ cover[j]
                if total:
                    rep[b, j, 4] = hit / total
    ci = {}
    for j in range(1, len(arms)):
        for i in range(j):
            diff = rep[:, j, :] - rep[:, i, :]
            ci[f"{j}-{i}"] = {
                name: (
                    np.percentile(
                        diff[np.isfinite(diff[:, k]), k], [2.5, 97.5]
                    ).tolist()
                    if np.isfinite(diff[:, k]).any()
                    else None
                )
                for k, name in enumerate(
                    names + (["coverage"] if cover is not None else [])
                )
            }
    out = {
        "scope": "author evalClass image-occurrence weighted AP; local original-area AP_small diagnostic; AP ratio 0..1",
        "small_definition": "GT original area <1024; other-sized or score-zero GT absorb detections using IoF; unmatched detections area >=1024 ignored",
        "images": len(ids),
        "empty_annotations": empty,
        "nonzero_extent_gt_rows": validrows,
        "prediction_sha256": [
            hashlib.sha256(p.read_bytes()).hexdigest() for p in a.predictions
        ],
        "bootstrap_seed": a.seed,
        "bootstrap_replicates": a.bootstrap,
        "point": point,
        "paired_ci": ci,
        "elapsed_seconds": time.perf_counter() - start,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "matching_dependency_sha256": hashlib.sha256(
            Path(__file__).with_name("eval.py").read_bytes()
        ).hexdigest(),
    }
    a.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
