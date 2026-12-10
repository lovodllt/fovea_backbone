#!/usr/bin/env python3
"""Standalone diagnostics for exported logs; this is not a model runner.

Dependencies: Python 3.10+ and NumPy.

latency JSONL (one measured frame per line):
  run_id, sequence_id, frame_id: nonempty string or integer identifiers
  checkpoint, mode: nonempty strings
  fallback, startup: booleans
  total_ms: finite nonnegative number
  stages_ms: {stage_name: finite nonnegative number}

funnel JSONL (one frame per line):
  sequence_id, frame_id: nonempty string or integer identifiers
  run_id, checkpoint, mode: optional grouping metadata
  gt: [{id, class_id, box: [x1,y1,x2,y2], small: bool, ignore: bool}]
  stages: {raw, score, topk, nms, final}, each containing a list of
          {id, class_id, box: [x1,y1,x2,y2], score: finite number}

Boxes use continuous xyxy coordinates, with positive width and height (no +1).
Later candidate stages must be subsets of their immediate predecessor by ID.
An ID's class and box must stay unchanged; score changes are allowed and counted.
GT ignore=True is excluded from recall denominators. Official ignored-region
candidate filtering and all dataset-specific preprocessing MUST happen upstream.
The program does not infer those rules, small-object definitions, or AP.

Frame uniqueness is within (run_id, checkpoint, mode, sequence_id, frame_id).
Metadata absent from a funnel record is represented as null in output grouping.
Small-object recall is an independent maximum matching restricted to small GT,
not a partition of a particular, possibly non-unique all-GT matching.
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Iterable

import numpy as np


STAGES = ("raw", "score", "topk", "nms", "final")
IOU_THRESHOLD = 0.75
SCHEMA_VERSION = "0.1.0"
DEFAULT_DEADLINE_MS = 1000.0 / 30.0


class ValidationError(ValueError):
    """Input does not satisfy the exported-log contract."""


def _require(record: dict[str, Any], name: str, context: str) -> Any:
    if name not in record:
        raise ValidationError(f"{context}: missing required field {name!r}")
    return record[name]


def _identifier(value: Any, context: str) -> str | int:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValidationError(f"{context}: expected a string or integer identifier")
    if isinstance(value, str) and not value.strip():
        raise ValidationError(f"{context}: identifier must not be empty")
    return value


def _id_key(value: str | int | None) -> tuple[str, Any]:
    # JSON integer 1 and string "1" deliberately remain different identifiers.
    return (type(value).__name__, value)


def _string(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{context}: expected a nonempty string")
    return value


def _boolean(value: Any, context: str) -> bool:
    if not isinstance(value, bool):
        raise ValidationError(f"{context}: expected a JSON boolean")
    return value


def _number(value: Any, context: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{context}: expected a finite number")
    try:
        value = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValidationError(f"{context}: expected a finite number") from exc
    if not math.isfinite(value) or (nonnegative and value < 0):
        qualifier = "finite nonnegative" if nonnegative else "finite"
        raise ValidationError(f"{context}: expected a {qualifier} number")
    return value


def _object(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValidationError(f"{context}: expected a JSON object")
    return value


def _list(value: Any, context: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValidationError(f"{context}: expected a JSON array")
    return value


def _box(value: Any, context: str) -> tuple[float, float, float, float]:
    values = _list(value, context)
    if len(values) != 4:
        raise ValidationError(f"{context}: expected four continuous xyxy coordinates")
    result = tuple(_number(v, f"{context}[{i}]") for i, v in enumerate(values))
    if result[2] <= result[0] or result[3] <= result[1]:
        raise ValidationError(f"{context}: box width and height must be positive")
    width, height = result[2] - result[0], result[3] - result[1]
    if not math.isfinite(width * height):
        raise ValidationError(f"{context}: box area is not finite")
    return result  # type: ignore[return-value]


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValidationError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValidationError(f"non-finite JSON constant {value!r} is not allowed")


def _records(path: Path, digest: Any) -> Iterable[tuple[int, dict[str, Any]]]:
    count = 0
    with path.open("rb") as handle:
        for line_number, raw in enumerate(handle, 1):
            digest.update(raw)
            if not raw.strip():
                continue
            try:
                record = json.loads(
                    raw.decode("utf-8"),
                    object_pairs_hook=_unique_json_object,
                    parse_constant=_reject_json_constant,
                )
                record = _object(record, "record")
            except (UnicodeError, json.JSONDecodeError, ValidationError) as exc:
                raise ValidationError(f"{path}:{line_number}: {exc}") from exc
            count += 1
            yield line_number, record
    if not count:
        raise ValidationError(f"{path}: no nonblank JSONL records")


def _metadata(record: dict[str, Any], *, required: bool) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in ("run_id", "checkpoint", "mode"):
        if name not in record:
            if required:
                raise ValidationError(f"record: missing required field {name!r}")
            result[name] = None
        elif name == "run_id":
            result[name] = _identifier(record[name], name)
        else:
            result[name] = _string(record[name], name)
    return result


def _identity(record: dict[str, Any], metadata: dict[str, Any]) -> tuple[Any, ...]:
    values = [metadata[name] for name in ("run_id", "checkpoint", "mode")]
    for name in ("sequence_id", "frame_id"):
        values.append(_identifier(_require(record, name, "record"), name))
    return tuple(_id_key(v) for v in values)


def _group_key(metadata: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(_id_key(metadata[name]) for name in ("run_id", "checkpoint", "mode"))


def _timing_stats(values: list[float], deadline_ms: float | None = None) -> dict[str, Any]:
    if values:
        data = np.asarray(values, dtype=np.float64)
        p50, p95, p99 = np.quantile(data, [0.5, 0.95, 0.99], method="linear")
        result: dict[str, Any] = {
            "count": len(values),
            "mean_ms": float(data.mean()),
            "min_ms": float(data.min()),
            "max_ms": float(data.max()),
            "p50_ms": float(p50),
            "p95_ms": float(p95),
            "p99_ms": float(p99),
        }
    else:
        result = {
            "count": 0,
            "mean_ms": None,
            "min_ms": None,
            "max_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "p99_ms": None,
        }
    if deadline_ms is not None:
        over = sum(value > deadline_ms for value in values)
        result.update(
            deadline_ms=deadline_ms,
            over_deadline_count=over,
            over_deadline_fraction=over / len(values) if values else None,
        )
    return result


def _latency_slice(rows: list[dict[str, Any]], deadline_ms: float) -> dict[str, Any]:
    stage_names = sorted({name for row in rows for name in row["stages_ms"]})
    stages: dict[str, Any] = {}
    for name in stage_names:
        values = [row["stages_ms"][name] for row in rows if name in row["stages_ms"]]
        stages[name] = _timing_stats(values)
        stages[name]["missing_frames"] = len(rows) - len(values)
    return {
        "total_ms": _timing_stats([row["total_ms"] for row in rows], deadline_ms),
        "stages_ms": stages,
    }


def _latency_strata(rows: list[dict[str, Any]], deadline_ms: float) -> dict[str, Any]:
    strata = {
        "all": rows,
        "startup": [r for r in rows if r["startup"]],
        "steady": [r for r in rows if not r["startup"]],
        "fallback": [r for r in rows if r["fallback"]],
        "non_fallback": [r for r in rows if not r["fallback"]],
    }
    for startup, prefix in ((True, "startup"), (False, "steady")):
        for fallback, suffix in ((True, "fallback"), (False, "non_fallback")):
            strata[f"{prefix}_{suffix}"] = [
                r for r in rows if r["startup"] == startup and r["fallback"] == fallback
            ]
    return {name: _latency_slice(part, deadline_ms) for name, part in strata.items()}


def analyze_latency(path: Path, deadline_ms: float) -> dict[str, Any]:
    digest = hashlib.sha256()
    all_rows: list[dict[str, Any]] = []
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    group_meta: dict[tuple[Any, ...], dict[str, Any]] = {}
    seen_frames: set[tuple[Any, ...]] = set()
    for line_number, record in _records(path, digest):
        try:
            meta = _metadata(record, required=True)
            identity = _identity(record, meta)
            if identity in seen_frames:
                raise ValidationError("duplicate frame identity within run/checkpoint/mode")
            seen_frames.add(identity)
            row = {
                "fallback": _boolean(_require(record, "fallback", "record"), "fallback"),
                "startup": _boolean(_require(record, "startup", "record"), "startup"),
                "total_ms": _number(
                    _require(record, "total_ms", "record"), "total_ms", nonnegative=True
                ),
            }
            stage_object = _object(_require(record, "stages_ms", "record"), "stages_ms")
            row["stages_ms"] = {
                _string(name, "stage name"): _number(value, f"stages_ms.{name}", nonnegative=True)
                for name, value in stage_object.items()
            }
            key = _group_key(meta)
            group_meta[key] = meta
            groups[key].append(row)
            all_rows.append(row)
        except ValidationError as exc:
            raise ValidationError(f"{path}:{line_number}: {exc}") from exc
    return {
        "schema_version": SCHEMA_VERSION,
        "analysis": "latency",
        "input_path": str(path.resolve()),
        "input_sha256": digest.hexdigest(),
        "records": len(all_rows),
        "deadline_ms": deadline_ms,
        "notes": [
            "Startup frames are never dropped: all, startup, steady, fallback, and cross strata are reported.",
            "Quantiles use numpy.quantile(method='linear') on measured frame totals; stage quantiles are not added.",
            "Stage timings may overlap; no stage-sum equality with total_ms is assumed.",
            "Missing stage timings are reported as missing, never imputed as zero.",
            "Deadline misses use total_ms > deadline_ms; the threshold is not an inferred input frame rate.",
            "Pooled results mix groups; compare run/checkpoint/mode groups for model or mode comparisons.",
        ],
        "pooled": _latency_strata(all_rows, deadline_ms),
        "groups": [
            {"group": group_meta[key], "strata": _latency_strata(rows, deadline_ms)}
            for key, rows in groups.items()
        ],
    }


def _entity(value: Any, context: str, *, ground_truth: bool) -> dict[str, Any]:
    value = _object(value, context)
    result = {
        "id": _identifier(_require(value, "id", context), f"{context}.id"),
        "class_id": _identifier(_require(value, "class_id", context), f"{context}.class_id"),
        "box": _box(_require(value, "box", context), f"{context}.box"),
    }
    if ground_truth:
        for name in ("small", "ignore"):
            result[name] = _boolean(_require(value, name, context), f"{context}.{name}")
    else:
        result["score"] = _number(_require(value, "score", context), f"{context}.score")
    return result


def _entity_list(value: Any, context: str, *, ground_truth: bool) -> list[dict[str, Any]]:
    result = []
    seen: set[tuple[str, Any]] = set()
    for index, item in enumerate(_list(value, context)):
        item = _entity(item, f"{context}[{index}]", ground_truth=ground_truth)
        key = _id_key(item["id"])
        if key in seen:
            raise ValidationError(f"{context}: duplicate ID {item['id']!r}")
        seen.add(key)
        result.append(item)
    return result


def maximum_cardinality_matching(adjacency: list[list[int]], n_right: int) -> list[int]:
    """Return left->right matches via iterative BFS augmenting paths, not greedy.

    A candidate may match at most one GT. BFS avoids Python recursion limits for
    long alternating paths. The result is maximum-cardinality, not maximum-IoU.
    """
    match_left = [-1] * len(adjacency)
    match_right = [-1] * n_right
    for root in range(len(adjacency)):
        if match_left[root] != -1:
            continue
        queue = deque([root])
        visited_left = {root}
        predecessor_right: dict[int, int] = {}
        endpoint = -1
        while queue and endpoint == -1:
            left = queue.popleft()
            for right in adjacency[left]:
                if right in predecessor_right:
                    continue
                predecessor_right[right] = left
                owner = match_right[right]
                if owner == -1:
                    endpoint = right
                    break
                if owner not in visited_left:
                    visited_left.add(owner)
                    queue.append(owner)
        while endpoint != -1:
            left = predecessor_right[endpoint]
            previous_right = match_left[left]
            match_left[left] = endpoint
            match_right[endpoint] = left
            endpoint = previous_right
    return match_left


def _matched_count(gt: list[dict[str, Any]], candidates: list[dict[str, Any]]) -> int:
    """Class-consistent IoU>=0.75 maximum-cardinality matching.

    Compute one GT-to-class-candidates IoU row at a time, avoiding allocation of
    a potentially huge dense GT-by-raw-candidates matrix.
    """
    if not gt or not candidates:
        return 0
    candidates_by_class: dict[tuple[str, Any], list[dict[str, Any]]] = defaultdict(list)
    gt_by_class: dict[tuple[str, Any], list[dict[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        candidates_by_class[_id_key(candidate["class_id"])].append(candidate)
    for target in gt:
        gt_by_class[_id_key(target["class_id"])].append(target)
    matched = 0
    for class_key, targets in gt_by_class.items():
        class_candidates = candidates_by_class.get(class_key, [])
        if not class_candidates:
            continue
        boxes = np.asarray([c["box"] for c in class_candidates], dtype=np.float64)
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        adjacency: list[list[int]] = []
        for target in targets:
            box = np.asarray(target["box"], dtype=np.float64)
            intersection_wh = np.maximum(
                0.0, np.minimum(boxes[:, 2:], box[2:]) - np.maximum(boxes[:, :2], box[:2])
            )
            intersection = intersection_wh[:, 0] * intersection_wh[:, 1]
            area = (box[2] - box[0]) * (box[3] - box[1])
            union = areas + area - intersection
            iou = intersection / union
            adjacency.append(np.flatnonzero(iou >= IOU_THRESHOLD).tolist())
        matched += sum(index >= 0 for index in maximum_cardinality_matching(adjacency, len(boxes)))
    return matched


def _empty_funnel_totals() -> dict[str, Any]:
    return {
        "frames": 0,
        "gt_input": 0,
        "gt_ignored": 0,
        "gt_evaluated": 0,
        "gt_small_evaluated": 0,
        "stages": {
            stage: {"candidates": 0, "matched_all": 0, "matched_small": 0, "score_changes": 0}
            for stage in STAGES
        },
    }


def _add_funnel_totals(totals: dict[str, Any], frame: dict[str, Any]) -> None:
    for name in ("frames", "gt_input", "gt_ignored", "gt_evaluated", "gt_small_evaluated"):
        totals[name] += frame[name]
    for stage in STAGES:
        for name, value in frame["stages"][stage].items():
            totals["stages"][stage][name] += value


def _coverage(matched: int, denominator: int, previous: int | None, raw: int) -> dict[str, Any]:
    lost = None if previous is None else previous - matched
    return {
        "matched_gt": matched,
        "gt_count": denominator,
        "recall": matched / denominator if denominator else None,
        "lost_matches_from_previous": lost,
        "recall_drop_pp_from_previous": 100.0 * lost / denominator
        if lost is not None and denominator else None,
        "fraction_of_previous_matches_lost": lost / previous if previous else None,
        "lost_matches_from_raw": raw - matched,
        "fraction_of_raw_matches_lost": (raw - matched) / raw if raw else None,
    }


def _render_funnel(totals: dict[str, Any]) -> dict[str, Any]:
    result = {name: value for name, value in totals.items() if name != "stages"}
    result["stages"] = {}
    previous_all = previous_small = None
    raw = totals["stages"]["raw"]
    for name in STAGES:
        stage = totals["stages"][name]
        result["stages"][name] = {
            "candidate_count": stage["candidates"],
            "score_changes_from_previous": stage["score_changes"],
            "all": _coverage(stage["matched_all"], totals["gt_evaluated"], previous_all, raw["matched_all"]),
            "small": _coverage(stage["matched_small"], totals["gt_small_evaluated"], previous_small, raw["matched_small"]),
        }
        previous_all, previous_small = stage["matched_all"], stage["matched_small"]
    return result


def _funnel_frame(record: dict[str, Any]) -> dict[str, Any]:
    gt = _entity_list(_require(record, "gt", "record"), "gt", ground_truth=True)
    stages = _object(_require(record, "stages", "record"), "stages")
    if set(stages) != set(STAGES):
        raise ValidationError(f"stages must contain exactly {list(STAGES)!r}")
    evaluated = [target for target in gt if not target["ignore"]]
    small = [target for target in evaluated if target["small"]]
    result = _empty_funnel_totals()
    result.update(
        frames=1,
        gt_input=len(gt),
        gt_ignored=len(gt) - len(evaluated),
        gt_evaluated=len(evaluated),
        gt_small_evaluated=len(small),
    )
    previous: dict[tuple[str, Any], dict[str, Any]] | None = None
    previous_all = previous_small = None
    for stage_name in STAGES:
        candidates = _entity_list(stages[stage_name], f"stages.{stage_name}", ground_truth=False)
        current = {_id_key(candidate["id"]): candidate for candidate in candidates}
        score_changes = 0
        if previous is not None:
            for key, candidate in current.items():
                if key not in previous:
                    raise ValidationError(f"stages.{stage_name}: ID {candidate['id']!r} is not in the preceding stage")
                old = previous[key]
                if _id_key(old["class_id"]) != _id_key(candidate["class_id"]) or old["box"] != candidate["box"]:
                    raise ValidationError(f"stages.{stage_name}: ID {candidate['id']!r} changed class_id or box")
                score_changes += old["score"] != candidate["score"]
        matched_all = _matched_count(evaluated, candidates)
        matched_small = _matched_count(small, candidates)
        if (previous_all is not None and matched_all > previous_all) or (
            previous_small is not None and matched_small > previous_small
        ):
            raise RuntimeError("maximum matching increased after a validated subset filter")
        result["stages"][stage_name] = {
            "candidates": len(candidates),
            "matched_all": matched_all,
            "matched_small": matched_small,
            "score_changes": score_changes,
        }
        previous, previous_all, previous_small = current, matched_all, matched_small
    return result


def analyze_funnel(path: Path, include_frames: bool = False) -> dict[str, Any]:
    digest = hashlib.sha256()
    pooled = _empty_funnel_totals()
    groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    group_meta: dict[tuple[Any, ...], dict[str, Any]] = {}
    seen_frames: set[tuple[Any, ...]] = set()
    frames: list[dict[str, Any]] = []
    for line_number, record in _records(path, digest):
        try:
            meta = _metadata(record, required=False)
            identity = _identity(record, meta)
            if identity in seen_frames:
                raise ValidationError("duplicate frame identity within run/checkpoint/mode")
            seen_frames.add(identity)
            frame = _funnel_frame(record)
            key = _group_key(meta)
            if key not in groups:
                groups[key], group_meta[key] = _empty_funnel_totals(), meta
            _add_funnel_totals(groups[key], frame)
            _add_funnel_totals(pooled, frame)
            if include_frames:
                frames.append({
                    "group": meta,
                    "sequence_id": record["sequence_id"],
                    "frame_id": record["frame_id"],
                    "summary": _render_funnel(frame),
                })
        except ValidationError as exc:
            raise ValidationError(f"{path}:{line_number}: {exc}") from exc
    result = {
        "schema_version": SCHEMA_VERSION,
        "analysis": "funnel",
        "input_path": str(path.resolve()),
        "input_sha256": digest.hexdigest(),
        "records": pooled["frames"],
        "iou_threshold": IOU_THRESHOLD,
        "stage_order": list(STAGES),
        "notes": [
            "This is class-consistent maximum-cardinality one-to-one recall at IoU>=0.75, NOT AP or official evaluation.",
            "Each stage is matched independently; scores are not used for matching and may change between stages.",
            "Recall is micro-averaged over GT counts, not averaged over frame recalls; empty denominators are null.",
            "Small-GT recall uses independent matching restricted to nonignored GT marked small upstream.",
            "ignore=true GT is excluded from denominators; official ignored-region candidate filtering must already be done upstream.",
            "Boxes are continuous xyxy, without +1; geometry and class must remain identical for retained candidate IDs.",
            "Stage losses are cardinality differences, not attribution to particular GT identities in non-unique matchings.",
            "Pooled results mix groups; use run/checkpoint/mode groups for comparisons.",
        ],
        "pooled": _render_funnel(pooled),
        "groups": [{"group": group_meta[key], "summary": _render_funnel(value)} for key, value in groups.items()],
    }
    if include_frames:
        result["frames"] = frames
    return result


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temporary = handle.name
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("latency", "funnel"):
        subparser = commands.add_parser(command)
        subparser.add_argument("--input", type=Path, required=True, help="Exported JSONL; no model is run")
        subparser.add_argument("--output", type=Path, required=True, help="JSON analysis destination")
        if command == "latency":
            subparser.add_argument("--deadline-ms", type=float, default=DEFAULT_DEADLINE_MS, help="Explicit analysis threshold; default 1000/30 ms (not inferred FPS)")
        else:
            subparser.add_argument("--include-frames", action="store_true", help="Include per-frame summaries in addition to grouped totals")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.input.resolve() == args.output.resolve():
            raise ValidationError("--input and --output must be different files")
        if args.command == "latency":
            if not math.isfinite(args.deadline_ms) or args.deadline_ms <= 0:
                raise ValidationError("--deadline-ms must be finite and strictly positive")
            result = analyze_latency(args.input, args.deadline_ms)
        else:
            result = analyze_funnel(args.input, args.include_frames)
        _write_json(args.output, result)
    except (OSError, ValidationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"analysis": args.command, "records": result["records"], "output": str(args.output.resolve())}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
