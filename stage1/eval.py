"""VisDrone DET author-compatible cached per-image evaluator.

Predictions JSON: {image_stem: [[x,y,w,h,score,class_id], ...]} in original
pixels, score-descending order. No validation ground truth is used for routing.
AP_small is a separately documented area-filtered diagnostic, not official AP.
"""

import argparse, hashlib, json
from pathlib import Path
import numpy as np
from PIL import Image

THRESHOLDS = np.arange(10, dtype=np.float64) * 0.05 + 0.5


def load_txt(path):
    if not path.read_text().strip():
        return np.empty((0, 8), dtype=np.float64)
    x = np.loadtxt(path, delimiter=",", ndmin=2)
    return x


def matlab_round(x):
    return np.floor(np.asarray(x) + 0.5).astype(np.int64)


def remove_regions(gt, det, h, w):
    # Exact author integral-image coordinates: 1-based inclusive regions and
    # rectangle differences without an extra padded integral border.
    regions = gt[gt[:, 5] == 0, :4]
    positives = gt[gt[:, 5] != 0]
    if not len(regions):
        return positives, det
    image = np.zeros((h, w), dtype=np.uint8)
    for x, y, rw, rh in np.maximum(1, regions).astype(int):
        image[y - 1 : min(h, y + rh), x - 1 : min(w, x + rw)] = 1
    integ = image.cumsum(0, dtype=np.int64).cumsum(1, dtype=np.int64)

    def keep(rows):
        out = []
        for row in rows:
            x, y, rw, rh = np.maximum(1, matlab_round(row[:4]))
            x = min(w, x)
            y = min(h, y)
            x2 = min(w, x + rw)
            y2 = min(h, y + rh)
            area = (
                integ[y - 1, x - 1]
                + integ[y2 - 1, x2 - 1]
                - integ[y - 1, x2 - 1]
                - integ[y2 - 1, x - 1]
            )
            out.append(area / (rw * rh) < 0.5)
        return rows[np.asarray(out, dtype=bool)]

    return keep(positives), keep(det)


def overlap(d, g, ignore):
    x = max(d[0], g[0])
    y = max(d[1], g[1])
    r = min(d[0] + d[2], g[0] + g[2])
    b = min(d[1] + d[3], g[1] + g[3])
    inter = max(0.0, r - x) * max(0.0, b - y)
    da = d[2] * d[3]
    ga = g[2] * g[3]
    den = da if ignore else da + ga - inter
    return inter / den if den > 0 else 0.0


def match(gt, det, threshold, small=False):
    # gt = xywh, source score; det = xywh, confidence. Author score=0 means ignore.
    valid = gt[:, 4] != 0
    if small:
        valid &= gt[:, 2] * gt[:, 3] < 1024
    order = np.argsort(~valid, kind="stable")
    gt = gt[order]
    valid = valid[order]
    used = np.zeros(len(gt), bool)
    flags = np.zeros(len(det), np.int8)
    for i, d in enumerate(det):
        best = threshold
        idx = -1
        kind = 0
        for j, g in enumerate(gt):
            if used[j] and valid[j]:
                continue
            if kind and not valid[j]:
                break
            oa = overlap(d, g, not valid[j])
            if oa < best:
                continue
            best = oa
            idx = j
            kind = 1 if valid[j] else -1
        if idx >= 0:
            flags[i] = kind
            if kind == 1:
                used[idx] = True
        elif small and d[2] * d[3] >= 1024:
            flags[i] = -1
    # Official calcAccuracy denominator includes ignored same-class rows.
    return flags, int(len(gt) if not small else valid.sum())


def cache_image(gt, det, h, w):
    gt, det = remove_regions(gt, det, h, w)
    # Input must be globally confidence ordered before the author's per-image top500.
    det = det[np.argsort(-det[:, 4], kind="stable")][:500]
    result = {}
    for cl in range(1, 11):
        gg = gt[gt[:, 5] == cl]
        dd = det[det[:, 5] == cl]
        row = {
            "presence": int(len(gg) > 0),
            "valid_gt": int((gg[:, 4] != 0).sum()),
            "scores": dd[:, 4].tolist(),
            "all": [],
            "small": [],
        }
        for t in THRESHOLDS:
            flag, n = match(gg[:, :5], dd[:, :5], t)
            sm, ns = match(gg[:, :5], dd[:, :5], t, True)
            row["all"].append({"flags": flag.tolist(), "denominator": n})
            row["small"].append({"flags": sm.tolist(), "denominator": ns})
        result[str(cl)] = row
    return result


def voc_ap(scores, flags, weights, denominator):
    if not len(scores) or denominator <= 0:
        return 0.0
    order = np.argsort(-np.asarray(scores), kind="stable")
    f = np.asarray(flags)[order]
    w = np.asarray(weights)[order]
    tp = np.cumsum(w * (f == 1))
    fp = np.cumsum(w * (f == 0))
    rec = tp / denominator
    prec = tp / np.maximum(1, tp + fp)
    mr = np.r_[0.0, rec, 1.0]
    mp = np.r_[0.0, prec, 0.0]
    mp = np.maximum.accumulate(mp[::-1])[::-1]
    return float(np.sum(np.diff(mr) * mp[1:]))


def compile_cache(cache):
    compiled = {}
    for cl in map(str, range(1, 11)):
        rows = [x[cl] for x in cache]
        scores = np.concatenate([np.asarray(r["scores"], dtype=float) for r in rows])
        source = np.concatenate(
            [np.full(len(r["scores"]), i, dtype=np.int32) for i, r in enumerate(rows)]
        )
        order = np.argsort(-scores, kind="stable")
        compiled[cl] = {
            "presence": np.asarray([r["presence"] for r in rows]),
            "source": source[order],
            "all_flags": np.asarray(
                [
                    np.concatenate(
                        [np.asarray(r["all"][t]["flags"], dtype=np.int8) for r in rows]
                    )[order]
                    for t in range(10)
                ]
            ),
            "small_flags": np.asarray(
                [
                    np.concatenate(
                        [
                            np.asarray(r["small"][t]["flags"], dtype=np.int8)
                            for r in rows
                        ]
                    )[order]
                    for t in range(10)
                ]
            ),
            "all_den": np.asarray([r["all"][0]["denominator"] for r in rows]),
            "valid_gt": np.asarray([r["valid_gt"] for r in rows]),
            "small_den": np.asarray([r["small"][0]["denominator"] for r in rows]),
        }
    return compiled


def evaluate(compiled, counts):
    per = {}
    weights = []
    all_ap = []
    small_ap = []
    for cl, row in compiled.items():
        presence = int(counts @ row["presence"])
        multiplicity = counts[row["source"]]
        aps = []
        smaps = []
        for typ, dest in (("all", aps), ("small", smaps)):
            denominator = int(counts @ row[typ + "_den"])
            for flags in row[typ + "_flags"]:
                tp = np.cumsum(multiplicity * (flags == 1))
                fp = np.cumsum(multiplicity * (flags == 0))
                if not len(tp) or denominator <= 0:
                    dest.append(0.0)
                    continue
                rec = tp / denominator
                prec = tp / np.maximum(1, tp + fp)
                mr = np.r_[0.0, rec, 1.0]
                mp = np.maximum.accumulate(np.r_[0.0, prec, 0.0][::-1])[::-1]
                dest.append(float(np.sum(np.diff(mr) * mp[1:])))
        per[cl] = {
            "AP": float(np.mean(aps)),
            "AP50": aps[0],
            "AP_small": float(np.mean(smaps)),
            "AP50_small": smaps[0],
            "author_evalClass_weight": presence,
            "valid_gt": int(counts @ row["valid_gt"]),
        }
        if presence:
            weights.append(presence)
            all_ap.append(aps)
            small_ap.append(smaps)
    if not weights:
        raise ValueError("no evaluated classes")
    weights = np.asarray(weights, dtype=float)
    aa = np.asarray(all_ap)
    ss = np.asarray(small_ap)
    return {
        "AP": float(np.average(aa.mean(1), weights=weights)),
        "AP50": float(np.average(aa[:, 0], weights=weights)),
        "AP_small": float(np.average(ss.mean(1), weights=weights)),
        "AP50_small": float(np.average(ss[:, 0], weights=weights)),
        "per_class": per,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--predictions", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--coverage",
        type=Path,
        action="append",
        help="one JSON per arm: stem -> {hit,total}",
    )
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261207)
    a = p.parse_args()
    files = sorted(a.annotations.glob("*.txt"))
    ids = [x.stem for x in files]
    assert len(ids) == len(set(ids)) and files
    predictions = [json.loads(x.read_text()) for x in a.predictions]
    if any(set(pred) != set(ids) for pred in predictions):
        raise ValueError(
            "prediction image IDs must exactly match annotations; represent no detections by []"
        )

    if a.coverage and len(a.coverage) != len(a.predictions):
        raise ValueError("one coverage file is required per prediction arm")
    coverage = None
    if a.coverage:
        coverage = []
        for path in a.coverage:
            item = json.loads(path.read_text())
            if set(item) != set(ids):
                raise ValueError("coverage IDs differ from annotation files")
            rows = np.asarray(
                [[item[i]["hit"], item[i]["total"]] for i in ids], dtype=np.int64
            )
            if (rows < 0).any() or (rows[:, 0] > rows[:, 1]).any():
                raise ValueError("invalid coverage counts")
            coverage.append(rows)
        if any(not np.array_equal(coverage[0][:, 1], x[:, 1]) for x in coverage[1:]):
            raise ValueError("coverage denominators differ across arms")

    def cover(rows, counts):
        hit, total = counts @ rows
        return float(hit / total) if total else None

    caches = [[] for _ in predictions]
    for file in files:
        gt = load_txt(file)
        with Image.open(a.images / (file.stem + ".jpg")) as im:
            w, h = im.size
        for j, pred in enumerate(predictions):
            det = np.asarray(pred.get(file.stem, []), dtype=np.float64).reshape(-1, 6)
            if not np.isfinite(det).all() or np.any(det[:, 2:4] <= 0):
                raise ValueError("invalid prediction " + file.stem)
            caches[j].append(cache_image(gt, det, h, w))
    caches = [compile_cache(c) for c in caches]
    ones = np.ones(len(files), dtype=int)
    point = [evaluate(c, ones) for c in caches]
    if coverage:
        for item, rows in zip(point, coverage):
            item["coverage"] = cover(rows, ones)
    rng = np.random.default_rng(a.seed)
    boot = []
    for _ in range(a.bootstrap):
        counts = np.bincount(
            rng.integers(0, len(files), len(files)), minlength=len(files)
        )
        replicate = [evaluate(c, counts) for c in caches]
        if coverage:
            for item, rows in zip(replicate, coverage):
                item["coverage"] = cover(rows, counts)
        boot.append(replicate)
    ci = {}
    for j in range(1, len(caches)):
        for i in range(j):
            key = str(j) + "-" + str(i)
            ci[key] = {
                k: np.percentile(
                    [b[j][k] - b[i][k] for b in boot], [2.5, 97.5]
                ).tolist()
                for k in ("AP", "AP50", "AP_small", "AP50_small")
            }
            if coverage:
                values = [
                    b[j]["coverage"] - b[i]["coverage"]
                    for b in boot
                    if b[j]["coverage"] is not None and b[i]["coverage"] is not None
                ]
                ci[key]["coverage"] = (
                    np.percentile(values, [2.5, 97.5]).tolist() if values else None
                )
    out = {
        "scope": "author calcAccuracy weighted by number of images containing each class; local AP_small diagnostic",
        "small_definition": "valid original-area <1024; larger/ignored GT absorb overlapping detections by intersection/detection area; unmatched predicted boxes >=1024 ignored; denominator only valid small GT",
        "images": len(files),
        "empty_annotation_images": sum(not x.read_text().strip() for x in files),
        "ground_truth_rows": sum(len(load_txt(x)) for x in files),
        "prediction_files": [str(x) for x in a.predictions],
        "prediction_sha256": [
            hashlib.sha256(x.read_bytes()).hexdigest() for x in a.predictions
        ],
        "coverage_sha256": (
            [hashlib.sha256(x.read_bytes()).hexdigest() for x in a.coverage]
            if a.coverage
            else None
        ),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "bootstrap_seed": a.seed,
        "bootstrap_replicates": a.bootstrap,
        "point": point,
        "paired_ci": ci,
    }
    a.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
