"""Score frozen V3 VisDrone predictions with the author toolkit and paired bootstrap."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
import torch

from stage1.data import parse_annotations
from stage1b.data import file_sha256
from .data import NativeData, eval_geometry

# The existing compiled evaluator imports its adjacent eval.py as a top-level module.
STAGE1 = Path(__file__).resolve().parents[1] / "stage1"
sys.path.insert(0, str(STAGE1))
from stage1.fast_eval import compile_arm, evaluate, prepare_image, read_annotation
from stage1.train import state_sha

AUTHOR_COMMIT = "005445782213e20cb91bc50a597db3dd949e749a"
ARMS = ("full_high", "full_low", "continuous", "event")
FOCAL = ("continuous", "event")
PAIRS = (
    ("event", "full_low"),
    ("continuous", "full_low"),
    ("event", "continuous"),
    ("event", "full_high"),
    ("continuous", "full_high"),
)
METRICS = ("AP", "AP50", "AP_small", "AP50_small")


def load_json(path):
    def strict_object(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key} in {path}")
            result[key] = value
        return result

    return json.loads(path.read_bytes(), object_pairs_hook=strict_object)


def locked_path(root, entry, kind):
    path = root / entry[kind]
    if file_sha256(path) != entry[f"{kind}_sha256"]:
        raise ValueError(f"Frozen {kind} SHA-256 mismatch for {path}")
    return path


def load_frozen(lock_path, data):
    lock = load_json(lock_path)
    epoch = lock["epoch"]
    if epoch not in (12, 18) or set(lock["arms"]) != set(ARMS):
        raise ValueError("Expected four arms at a locked V3 final epoch (12 or 18)")
    if file_sha256(data / "val_manifest.json") != lock["val_manifest_sha256"]:
        raise ValueError("Frozen validation manifest SHA-256 mismatch")
    val = NativeData(data, "val")
    ids = {r["id"] for r in val.rows}
    predictions, coverage, identities = {}, {}, {}
    for arm in ARMS:
        entry = lock["arms"][arm]
        root = lock_path.parent
        ckpt_file = locked_path(root, entry, "checkpoint")
        pred_file = locked_path(root, entry, "predictions")
        metric = load_json(locked_path(root, entry, "metrics"))
        ckpt = torch.load(ckpt_file, weights_only=True, map_location="cpu")
        actual_state = state_sha(ckpt["model"])
        identity = ckpt["identity"]
        if (
            ckpt["epoch"] != epoch
            or metric["epoch"] != epoch
            or metric["updates"] != 405 * epoch
            or metric["images"] != len(ids)
            or metric["identity"] != identity
            or identity["arm"] != arm
            or identity["epochs"] != epoch
            or identity["seed"] != 215
            or identity["manifests"]["val"] != lock["val_manifest_sha256"]
            or actual_state != entry["state_sha256"]
            or metric["state_sha256"] != actual_state
            or metric["prediction_sha256"] != entry["predictions_sha256"]
        ):
            raise ValueError(
                f"{arm} checkpoint, scoring identity, or prediction does not match lock"
            )
        del ckpt
        predictions[arm] = load_json(pred_file)
        if set(predictions[arm]) != ids:
            raise ValueError(f"{arm} prediction IDs differ from official validation")
        if arm in FOCAL:
            coverage[arm] = load_json(locked_path(root, entry, "coverage"))
            if set(coverage[arm]) != ids or metric["coverage"] != {
                k: sum(r[k] for r in coverage[arm].values()) for k in ("hit", "total")
            }:
                raise ValueError(
                    f"{arm} coverage IDs or totals differ from frozen metrics"
                )
        identities[arm] = identity
    cross_keys = (
        "official_sha256",
        "sources_sha256",
        "manifests",
        "width",
        "k",
        "effective_batch",
    )
    if any(
        identities[a][key] != identities[ARMS[0]][key]
        for a in ARMS
        for key in cross_keys
    ):
        raise ValueError("Experiment identity drift across arms")
    if any(identities[a]["visible_hw"] != [1080, 1920] for a in ("full_high", *FOCAL)):
        raise ValueError("Expected native 1080p on full_high and focal arms")
    if identities["event"]["k"] not in (256, 512):
        raise ValueError("Unexpected final focal slot budget")
    return lock, val, predictions, coverage, identities


def capacity(payload, original_hw, visible_hw=(1080, 1920)):
    h, w = original_hw
    geom = eval_geometry(original_hw, visible_hw)
    sx, sy = map(np.float32, geom.scale_xy)
    ox, oy = map(np.float32, geom.offset_xy)
    # Frame border clips are explicit in parse_annotations, matching NativeData.
    cells = Counter()
    for a in parse_annotations(payload, w, h):
        x0, y0, x1, y1 = a.xyxy
        if not a.ignore and (x1 - x0) * (y1 - y0) < 32**2:
            cells[
                (
                    int((np.float32((x0 + x1) * 0.5) * sx + ox) // 16),
                    int((np.float32((y0 + y1) * 0.5) * sy + oy) // 16),
                )
            ] += 1
    ordered = sorted(cells.values(), reverse=True)
    return {
        "total": sum(ordered),
        "occupied": len(ordered),
        "K256": sum(ordered[:256]),
        "K512": sum(ordered[:512]),
    }


def validate_detection(rows, h, w):
    det = np.asarray(rows, dtype=np.float64)
    if det.size == 0 and rows == []:
        return np.empty((0, 6), dtype=np.float64)
    if (
        det.ndim != 2
        or det.shape[1] != 6
        or len(det) > 500
        or not np.isfinite(det).all()
        or (det[:, :2] < 0).any()
        or (det[:, 2:4] <= 0).any()
        or (det[:, 0] + det[:, 2] > w + 0.001).any()
        or (det[:, 1] + det[:, 3] > h + 0.001).any()
        or (det[:, 4] <= 0.01).any()
        or (det[:, 4] > 1).any()
        or (np.diff(det[:, 4]) > 0).any()
        or not np.isin(det[:, 5], np.arange(1, 11)).all()
    ):
        raise ValueError("Invalid frozen prediction rows, coordinates or NMS ordering")
    return det


def author_checkout(path):
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(path), *args], text=True
        ).strip()

    if git("rev-parse", "HEAD") != AUTHOR_COMMIT or git(
        "status", "--porcelain", "--untracked-files=all"
    ):
        raise ValueError("Author checkout must match the exact clean VisDrone commit")
    files = (
        "calcAccuracy",
        "dropObjectsInIgr",
        "createIntImg",
        "evalRes",
        "compOas",
        "VOCap",
    )
    for name in files:
        rel = f"utils/{name}.m"
        # Also detects modifications concealed from ordinary Git status by index flags.
        if (path / rel).read_bytes() != subprocess.check_output(
            ["git", "-C", str(path), "show", f"{AUTHOR_COMMIT}:{rel}"]
        ):
            raise ValueError(f"Author source changed: {rel}")


def author_scores(author, octave, work, original_hw, prepared_gt, prepared_predictions):
    """Call the unmodified author scoring functions with validated text/geometry."""
    author_checkout(author)
    ids = list(original_hw)
    np.savetxt(work / "hw.txt", [original_hw[i] for i in ids], fmt="%d")
    for position, id_ in enumerate(ids, 1):
        np.savetxt(
            work / f"gt{position}.txt", prepared_gt[id_], fmt="%.17g", delimiter=","
        )
        for arm, predictions in prepared_predictions.items():
            np.savetxt(
                work / f"{arm}{position}.txt",
                predictions[id_],
                fmt="%.17g",
                delimiter=",",
            )
    (work / "mean2.m").write_text("function y=mean2(x); y=mean(x(:)); end\n")
    (work / "readrows.m").write_text(
        """function x=readrows(p,n)
        f=dir(p);
        if f.bytes == 0; x=zeros(0,n); else; x=load(p); end
        end
        """
    )
    arm_list = "{" + ",".join(f"'{arm}'" for arm in prepared_predictions) + "}"
    script = f"""
    addpath(getenv('VISDRONE_AUTHOR_UTILS'));
    % Prevent current-directory functions from replacing routines from the author tree.
    addpath(pwd, '-end');
    hw = load('hw.txt'); n = size(hw,1);
    arms={arm_list}; allgt=cell(1,n); allarms=cell(length(arms),n);
    for i=1:n
      gt=readrows(sprintf('gt%d.txt',i),8);
      merged=zeros(0,7);
      for a=1:length(arms)
        det=readrows(sprintf('%s%d.txt',arms{{a}},i),6);
        merged=[merged; det, a*ones(rows(det),1)];
      end
      % Region filtering is row-local. Reuse the same author integral image
      % for all arms, then drop the tag before author scoring.
      [gt,filtered]=dropObjectsInIgr(gt, merged, hw(i,1), hw(i,2));
      flipped=gt;
      flipped(gt(:,5)==0,5)=1;
      flipped(gt(:,5)==1,5)=0;
      allgt{{i}}=flipped;
      for a=1:length(arms)
        allarms{{a,i}}=filtered(filtered(:,7)==a,1:6);
      end
    end
    for a=1:length(arms)
      [ap,ap50,ap75,ar1,ar10,ar100,ar500]=calcAccuracy(n,allgt,allarms(a,:));
      printf('V3_METRICS %s %.17g %.17g %.17g %.17g\\n',arms{{a}},ap,ap50,ap75,ar500);
    end
    """
    (work / "run_author.m").write_text(script)
    process = subprocess.run(
        [octave, "--quiet", "--no-init-file", "--no-site-file", "run_author.m"],
        cwd=work,
        env={
            **os.environ,
            "VISDRONE_AUTHOR_UTILS": str(author / "utils"),
            "OCTAVE_PATH": "",
            "OMP_NUM_THREADS": "1",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if process.returncode:
        raise RuntimeError(f"Author Octave scoring failed:\n{process.stdout[-6000:]}")
    found = {}
    for line in process.stdout.splitlines():
        match = re.fullmatch(r"V3_METRICS (\w+) (\S+) (\S+) (\S+) (\S+)", line)
        if match:
            arm, *values = match.groups()
            points = list(map(float, values))
            if not all(0 <= x <= 100 for x in points) or arm in found:
                raise ValueError("Invalid author metric output")
            found[arm] = dict(zip(("AP", "AP50", "AP75", "AR500"), points, strict=True))
    if set(found) != set(prepared_predictions):
        raise ValueError("Missing author metrics from Octave")
    author_checkout(author)
    return found


def paired_bootstrap(gt, predictions, original_hw, coverage, draws=2000):
    ids = list(original_hw)
    compiled = {
        arm: compile_arm(
            [prepare_image(gt[i], predictions[arm][i], *original_hw[i]) for i in ids]
        )
        for arm in predictions
    }
    ones = np.ones(len(ids), dtype=np.int64)
    point, replicates, cover_arrays = {}, {}, {}
    for arm, comp in compiled.items():
        ap, classes = evaluate(comp, ones, include_classes=True)
        point[arm] = {
            **dict(zip(METRICS, (ap * 100).tolist())),
            "per_class_fraction": classes,
        }
        if arm in coverage:
            cover_arrays[arm] = np.array(
                [(coverage[arm][i]["hit"], coverage[arm][i]["total"]) for i in ids],
                dtype=np.int64,
            )
        replicates[arm] = np.empty((draws, len(METRICS) + 1))
    rng = np.random.default_rng(215)
    for iteration in range(draws):
        counts = np.bincount(
            rng.integers(len(ids), size=len(ids)), minlength=len(ids)
        ).astype(np.int64)
        for arm, comp in compiled.items():
            row = replicates[arm][iteration]
            row[: len(METRICS)] = evaluate(comp, counts)[0] * 100
            row[-1] = np.nan
            if arm in cover_arrays:
                hit, total = counts @ cover_arrays[arm]
                if total:
                    row[-1] = 100 * hit / total
    intervals = {}
    for left, right in PAIRS:
        if left not in compiled or right not in compiled:
            continue
        differences = replicates[left] - replicates[right]
        result = {}
        for i, key in enumerate((*METRICS, "coverage_pp")):
            valid = differences[:, i][np.isfinite(differences[:, i])]
            if len(valid):
                result[key] = np.percentile(valid, [2.5, 97.5]).tolist()
        intervals[f"{left}-{right}"] = result
    return point, intervals


def read_speed(path, freeze_sha, entries):
    if path is None:
        return None
    speed = load_json(path)
    if speed["freeze_sha256"] != freeze_sha or set(speed["arms"]) != set(ARMS):
        raise ValueError("Speed evidence must cover all four frozen checkpoints")
    for arm, row in speed["arms"].items():
        if row["checkpoint_sha256"] != entries[arm]["checkpoint_sha256"]:
            raise ValueError(f"Speed checkpoint mismatch for {arm}")
        for r in (row, *row["repeats"]):
            p50, p95 = (r[f"{key}_ms"] for key in ("p50", "p95"))
            if not (math.isfinite(p50) and math.isfinite(p95) and 0 < p50 <= p95):
                raise ValueError(f"Invalid speed percentiles for {arm}")
        if len(row["repeats"]) < 2:
            raise ValueError("At least two timing repeats per arm required")
    if len({len(r["repeats"]) for r in speed["arms"].values()}) != 1:
        raise ValueError("Unequal number of timing repeats across arms")
    return speed


def adjudicate(author, intervals, speed):
    def passes_baseline(arm):
        return author[arm]["AP"] >= 25 and author[arm]["AP50"] >= 45

    def paired_ap(left, right, minimum):
        key = f"{left}-{right}"
        point = author[left]["AP"] - author[right]["AP"]
        low = intervals[key]["AP"][0]
        return point, point >= minimum and low > 0

    result = {
        "full_high_detection_floor": passes_baseline("full_high"),
        "focal_detection_floor": {arm: passes_baseline(arm) for arm in FOCAL},
        "comparisons": {},
    }
    for left, right in (
        ("event", "full_low"),
        ("continuous", "full_low"),
        ("event", "continuous"),
    ):
        pulse = right == "continuous"
        point, precision = paired_ap(left, right, 0 if pulse else 1)
        row = {
            "AP_delta_pp": point,
            "paired_AP_ci_pp": intervals[f"{left}-{right}"]["AP"],
            "passes_AP_criterion": precision,
            "speed_status": "pending",
            "same_time_precision_gain": False,
        }
        result["comparisons"][f"{left}-{right}"] = row
        # A valid lock can still describe a shared card. It is evidence of measured
        # coordinates, without admitting a formal same-time or dominance claim.
        if speed is None:
            continue
        a, b = (speed["arms"][arm] for arm in (left, right))
        keys = ("p50_ms", "p95_ms")
        ratios = {key: a[key] / b[key] for key in keys}
        repeat_ratios = [
            {key: ar[key] / br[key] for key in keys}
            for ar, br in zip(a["repeats"], b["repeats"], strict=True)
        ]
        limits = (
            ((1 / 1.10, 1.10),) * 2
            if pulse
            else ((1 / 1.05, 1 / 0.95), (1 / 1.10, 1 / 0.90))
        )
        within = lambda ratios_: all(
            lo <= ratios_[key] <= hi for key, (lo, hi) in zip(keys, limits)
        )
        pooled_within = within(ratios)
        repeats_within = all(within(r) for r in repeat_ratios)
        no_slower = all(r <= 1 for r in ratios.values())
        repeats_no_slower = all(
            all(r < 1 for r in repeat.values()) for repeat in repeat_ratios
        )
        formally_matched = (
            speed.get("exclusive_gpu_verified") is True
            and pooled_within
            and repeats_within
            and (pulse or (no_slower and repeats_no_slower))
        )
        row.update(
            timing_ratio_left_over_right=ratios,
            repeat_ratios=repeat_ratios,
            pooled_in_band=pooled_within,
            repeats_in_band=repeats_within,
            pooled_left_no_slower=no_slower,
            repeat_directions_left_faster=repeats_no_slower,
            speed_status=(
                "matched"
                if formally_matched
                else ("out_of_band" if not pooled_within else "pending")
            ),
            same_time_precision_gain=formally_matched
            and precision
            and result["full_high_detection_floor"],
        )
        if not pulse:
            row["strictly_dominates_measured_full_low"] = row[
                "same_time_precision_gain"
            ]
    result["pulse_contribution_supported"] = result["comparisons"]["event-continuous"][
        "same_time_precision_gain"
    ]
    result["video_progression"] = (
        "requires an independently verified exact-silence result"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "freeze", "author", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--octave", default="octave")
    parser.add_argument("--speed", type=Path)
    args = parser.parse_args()
    freeze_sha = file_sha256(args.freeze)
    lock, val, records, coverage, identities = load_frozen(args.freeze, args.data)
    speed = read_speed(args.speed, freeze_sha, lock["arms"])
    author = args.author.resolve()
    author_checkout(author)

    hw, gt, caps = {}, {}, {}
    predictions = {arm: {} for arm in ARMS}
    k = identities["event"]["k"]
    for row in val.rows:
        i = row["id"]
        h, w = row["height"], row["width"]
        ann_path = val.split_root / row["annotation"]
        if (
            file_sha256(ann_path) != row["annotation_sha256"]
            or file_sha256(val.split_root / row["image"]) != row["image_sha256"]
        ):
            raise ValueError(f"Official extracted validation member changed: {i}")
        payload = ann_path.read_bytes()
        hw[i] = (h, w)
        gt[i] = read_annotation(ann_path)
        caps[i] = capacity(payload, hw[i])
        for arm in ARMS:
            predictions[arm][i] = validate_detection(records[arm][i], h, w)
        for arm in FOCAL:
            cov = coverage[arm][i]
            if (
                any(
                    type(cov[key]) is not int
                    for key in ("hit", "total", "written", "valid_slots")
                )
                or cov["total"] != caps[i]["total"]
                or not (0 <= cov["hit"] <= caps[i][f"K{k}"])
                or not (0 <= cov["written"] <= cov["valid_slots"] <= k)
            ):
                raise ValueError(f"Invalid frozen coverage row {arm}/{i}")

    counts = {
        key: sum(row[key] for row in caps.values()) for key in ("total", "K256", "K512")
    }
    if counts["total"] != 26575:
        raise ValueError(f"Unexpected locked small-GT denominator {counts['total']}")
    with tempfile.TemporaryDirectory(prefix="fovea-v3-octave-") as temp:
        official = author_scores(author, args.octave, Path(temp), hw, gt, predictions)
    numba_points, ci = paired_bootstrap(gt, predictions, hw, coverage)
    for arm in ARMS:
        for metric in ("AP", "AP50"):
            if abs(official[arm][metric] - numba_points[arm][metric]) > 1e-7:
                raise ValueError(
                    f"Author and paired evaluator disagree for {arm}/{metric}"
                )
    coverage_summary = {}
    for arm, rows in coverage.items():
        hit = sum(r["hit"] for r in rows.values())
        valid = sum(r["valid_slots"] for r in rows.values())
        written = sum(r["written"] for r in rows.values())
        coverage_summary[arm] = {
            "hit": hit,
            "total": counts["total"],
            "coverage_pct": 100 * hit / counts["total"],
            "passes_70_pct": hit >= 18603,
            "passes_85_pct": hit >= 22589,
            "empty_slot_rate": 1 - valid / (len(hw) * k),
            "nonzero_write_rate_among_valid_slots": written / valid if valid else None,
        }
    if file_sha256(args.freeze) != freeze_sha:
        raise ValueError("Freeze changed during scoring")
    result = {
        "freeze_sha256": freeze_sha,
        "epoch": lock["epoch"],
        "images": len(hw),
        "val_manifest_sha256": lock["val_manifest_sha256"],
        "checkpoint_sha256": {a: lock["arms"][a]["checkpoint_sha256"] for a in ARMS},
        "state_sha256": {a: lock["arms"][a]["state_sha256"] for a in ARMS},
        "prediction_sha256": {a: lock["arms"][a]["predictions_sha256"] for a in ARMS},
        "coverage_sha256": {a: lock["arms"][a]["coverage_sha256"] for a in FOCAL},
        "author_metrics_pct": official,
        "author_commit": AUTHOR_COMMIT,
        "numba_metrics_pct": numba_points,
        "image_paired_ci_95_pp": ci,
        "bootstrap": {
            "draws": 2000,
            "seed": 215,
            "unit": "image",
            "scope": "one seed, this validation set. Image-level intervals do not estimate between-run or between-sequence uncertainty.",
        },
        "coverage": coverage_summary,
        "letterbox_gt_capacity": {
            **counts,
            "per_image": caps,
            "definition": "Original image clipped positive GT smaller than 32x32 pixels. Assign affine-transformed centers to stride-16 cells. Highest-count K cells independently per image; GT oracle, not a learned selector.",
            "images_over_K": {
                str(m): sum(r["occupied"] > m for r in caps.values())
                for m in (256, 512)
            },
        },
        "speed_sha256": file_sha256(args.speed) if args.speed else None,
        "speed": speed,
        "decision": adjudicate(official, ci, speed),
        "source_sha256": {
            "evaluate.py": file_sha256(Path(__file__)),
            "stage1/fast_eval.py": file_sha256(STAGE1 / "fast_eval.py"),
            "stage1/eval.py": file_sha256(STAGE1 / "eval.py"),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=args.output.parent, delete=False) as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    os.replace(out.name, args.output)


if __name__ == "__main__":
    main()
