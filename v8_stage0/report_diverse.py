"""Compare the Stage 0.5a checkpoints on the original development queries."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .data import index
from .report import aligned_iou, csv_rows, fraction, paired, read, sha, statistic, write_csv, write_json, xyxy
from . import train as stage0_train


BASE_ARMS = ("M320", "M640", "C640")
ARMS = tuple(f"{name}-D" for name in BASE_ARMS)
STEPS = 2000
EXPOSURES = 128000
THRESHOLD = 0.5


def prediction_arrays(path, rows, truth, positives):
    predicted = csv_rows(path)
    if [r["query_id"] for r in predicted] != [r["query_id"] for r in rows]:
        raise ValueError(f"Prediction query order differs: {path}")
    p = np.array([float(r["presence"]) for r in predicted])
    cls = np.array([int(r["pred_class"]) for r in predicted])
    boxes = np.array([xyxy(r, "p") for r in predicted])
    if (not np.isfinite(boxes).all() or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
            or not ((cls >= 1) & (cls <= 10)).all() or not (boxes[:, 2:] > boxes[:, :2]).all()):
        raise ValueError(f"Invalid model prediction: {path}")
    iou = aligned_iou(boxes, truth)
    logged = np.array([float(r["IoU"]) for r, valid in zip(predicted, positives, strict=True) if valid])
    if not np.allclose(iou[positives], logged, atol=2e-6, rtol=1e-5):
        raise ValueError(f"Logged IoU differs from the exported native boxes: {path}")
    return {"rows": predicted, "score": p, "class": cls, "boxes": boxes, "iou": iou}


def center(box):
    return (box[:, :2] + box[:, 2:]) / 2


def evaluate(pred, select, positives, labels, truth, b0, initial):
    pos, neg = select & positives, select & ~positives
    before, reached = initial >= .75, pred["iou"] >= .75
    passed = pred["score"] >= THRESHOLD
    class_and_iou = reached & (pred["class"] == labels)
    error = np.abs(pred["boxes"][pos] - truth[pos])
    return {
        "queries": int(select.sum()),
        "positive_queries": int(pos.sum()),
        "background_queries": int(neg.sum()),
        "B0_IoU50": fraction(pos, initial >= .5),
        "B0_IoU75": fraction(pos, before),
        "IoU50": fraction(pos, pred["iou"] >= .5),
        "IoU75": fraction(pos, reached),
        "positive_class_accuracy": fraction(pos, pred["class"] == labels),
        "class_and_IoU75": fraction(pos, class_and_iou),
        "class_and_IoU75_and_presence": fraction(pos, class_and_iou & passed),
        "TPR": fraction(pos, passed),
        "FPR": fraction(neg, passed),
        "repair": fraction(pos & ~before, reached),
        "preserve": fraction(pos & before, reached),
        "damage": fraction(pos & before, ~reached),
        "IoU_change_vs_B0": statistic((pred["iou"] - initial)[pos]),
        "B0_center_error_px": statistic(np.linalg.norm(center(b0[pos])-center(truth[pos]), axis=1)),
        "center_error_px": statistic(np.linalg.norm(center(pred["boxes"][pos])-center(truth[pos]), axis=1)),
        "B0_boundary_mae_px": statistic(np.abs(b0[pos]-truth[pos]).mean(axis=1)),
        "boundary_mae_px": statistic(error.mean(axis=1)),
        "boundary_by_side_px": {side:statistic(error[:, i])
                                for i,side in enumerate(("left", "top", "right", "bottom"))},
    }


def check_exposures(path, allowed_families):
    """Stream the locked recipe so the audit does not retain 128,000 CSV dictionaries."""
    blocks = Counter()
    labels, frames, tracks, families = set(), set(), set(), set()
    positive_frames = set()
    flips = size = 0
    with path.open(newline="") as stream:
        for size, row in enumerate(csv.DictReader(stream), 1):
            key = row["presence"], row["jitter"]
            blocks[key] += 1
            if row["video_family"] not in allowed_families:
                raise ValueError(f"Invalid training family: {row['video_family']}")
            families.add(row["video_family"])
            frame = row["video"], row["frame"]
            frames.add(frame)
            if row["presence"] == "1":
                labels.add((row["video"], row["annotation_row"]))
                positive_frames.add(frame)
                if row["track_id"] and int(row["track_id"]) >= 0:
                    tracks.add((row["video"],row["track_id"]))
            flips += int(row["flip"])
            if size % 64 == 0:
                if blocks != {("1","J4"):24, ("1","J8"):24, ("0","J4"):8, ("0","J8"):8}:
                    raise ValueError(f"Training query mix differs at exposure {size}")
                blocks.clear()
    if size != EXPOSURES or families != allowed_families:
        raise ValueError("Training exposure count or family coverage differs")
    return dict(exposures=size, positive_exposures=96000, background_exposures=32000,
                distinct_assigned_positive_rows=len(labels), distinct_source_frames=len(frames),
                distinct_positive_frames=len(positive_frames), distinct_positive_tracks=len(tracks),
                observed_train_families=sorted(families), flipped_exposures=flips, flip_rate=flips/size)


def size_inventory(source, reference, usage, validation, data):
    """Inventory native annotations in each original family and size bin."""
    bins = ("6-10", "11-15", "16-20")
    lookup = {family: split for split, receipt in reference["splits"].items() for family in receipt["families"]}
    with ZipFile(source) as archive:
        videos, source_totals = index(archive)
    if dict(source_totals) != reference["annotated_eligible_by_family"]:
        raise ValueError("Native annotation inventory differs from the original family split")
    totals = defaultdict(list)
    for video, (family, frames) in videos.items():
        for frame, (_, rows) in frames.items():
            for target in rows[rows[:, 11] != 0]:
                extent = max(target[4:6])
                which = "6-10" if extent <= 10 else "11-15" if extent <= 15 else "16-20"
                totals[lookup[family], family, which].append((video, frame, int(target[1])))
    result = []
    for split in ("train", "val"):
        for size in bins:
            combined = []
            for family in sorted(f for f,s in lookup.items() if s == split):
                selected = totals[split,family,size]
                combined.extend(selected)
                result.append(inventory_row("native", split, family, size, "", selected))
            result.append(inventory_row("native", split, "all", size, "", combined))
    for size in bins:
        selected = [(row["video"], int(row["frame"]), int(row["track_id"]))
                    for row in validation if row["presence"] == "1" and row["size_bin"] == size]
        result.append(inventory_row("locked_validation_positive", "val", "all", size, len(selected), selected))
    for jitter in ("J4","J8"):
        for size in bins:
            count = data["exposure_inventory"][jitter]["size"].get(size,0)
            result.append({"cohort":"training_positive_exposures","split":"train","family":"all",
                           "size_bin":size,"jitter":jitter,"annotation_rows":"","frames":"",
                           "tracks":"","query_exposures":count})
    result.append({"cohort":"training_all_exposures","split":"train","family":"all",
                   "size_bin":"all","jitter":"all","annotation_rows":usage["distinct_assigned_positive_rows"],
                   "frames":usage["distinct_source_frames"],"tracks":usage["distinct_positive_tracks"],
                   "query_exposures":usage["exposures"]})
    return result


def inventory_row(cohort,split,family,size,exposures, rows):
    return {"cohort":cohort,"split":split,"family":family,"size_bin":size,"jitter":"all",
            "annotation_rows":len(rows) if cohort=="native" else "",
            "frames":len({(v,f) for v,f,_ in rows}),
            "tracks":len({(v,t) for v,_,t in rows if t>=0}),"query_exposures":exposures}


def pct(item):
    return "—" if item["rate"] is None else f'{item["rate"]:.2%}'


def diff(item, old):
    return f'{100 * (item["rate"] - old["rate"]):+.2f}'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("stage0","stage0-data","data","train","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--revision",required=True)
    p.add_argument("--train-audit",type=Path,required=True,help="Forward-only metrics from saved final checkpoints")
    args = p.parse_args()
    old = read(args.stage0/"manifest.json")
    old_train = old["training"]
    reference = read(args.stage0_data/"data_manifest.json")
    data = read(args.data/"data_manifest.json")
    train = read(args.train/"manifest.json")
    queries = args.stage0_data/"queries.csv"
    pixels = args.stage0_data/"pixels.npz"
    query_sha = sha(queries)
    pixel_sha = sha(pixels)
    if (query_sha != old_train["queries_sha256"] or pixel_sha != old_train["pixels_sha256"]
            or query_sha != reference["files"]["queries.csv"]["sha256"]
            or pixel_sha != reference["files"]["pixels.npz"]["sha256"]
            or query_sha != data["validation_files"]["queries.csv"]["sha256"]
            or pixel_sha != data["validation_files"]["pixels.npz"]["sha256"]):
        raise ValueError("The original validation queries or RGB input bytes changed")
    rows = [r for r in csv_rows(queries) if r["split"] == "val"]
    positives = np.array([r["presence"] == "1" for r in rows])
    truth = np.array([xyxy(r, "g") if keep else [0]*4 for r, keep in zip(rows, positives, strict=True)])
    labels = np.array([int(r["class_id"]) for r in rows])
    b0 = np.array([xyxy(r,"b") for r in rows])
    initial = aligned_iou(b0, truth)
    if len(rows) != 2048 or positives.sum() != 1536:
        raise ValueError("Unrecognized original validation cohort")
    train_families = set(reference["splits"]["train"]["families"])
    val_families = set(reference["splits"]["val"]["families"])
    actual_val = {r["video_family"] for r in rows}
    if train_families & val_families or not actual_val <= val_families:
        raise ValueError("Training/validation family separation failed")
    usage = check_exposures(args.data/"exposures.csv",train_families)
    recipe_sha = sha(args.data/"exposures.csv")
    if recipe_sha != data["files"]["exposures.csv"]["sha256"]:
        raise ValueError("Frozen training recipe differs")
    old_path = args.stage0/"predictions.csv"
    if sha(old_path) != old["files"]["predictions.csv"]:
        raise ValueError("The Stage 0 result archive differs")
    versions = {}
    old_rows = csv_rows(old_path)
    for name in BASE_ARMS:
        versions[name] = filtered_previous(old_rows, name, rows, truth)
    if set(train["arms"]) != set(ARMS):
        raise ValueError("Expected the three locked Stage 0.5a receipts")
    audit = read(args.train_audit)
    if (set(audit["arms"]) != set(ARMS) or audit["checkpoint_step"] != STEPS
            or audit["exposures_sha256"] != recipe_sha
            or audit["training_manifest_sha256"] != sha(args.train/"manifest.json")
            or audit["data_manifest_sha256"] != sha(args.data/"data_manifest.json")):
        raise ValueError("Expected all three checkpoint evaluations")
    curves, exported, train_eval = [], [], {}
    for name in ARMS:
        root = args.train/name
        receipt = train["arms"][name]
        identity = receipt["identity"]
        target_path = root/"predictions.csv"
        curve_path = root/"training_curves.csv"
        replay_path = root/"train_side.json"
        expected = dict(seed=215,batch_size=64,optimizer="AdamW",lr=stage0_train.LR,
                        weight_decay=stage0_train.WD,gradient_clip_norm=stage0_train.CLIP,
                        loss_weights=stage0_train.LOSS_WEIGHTS, validation_queries_sha256=query_sha,
                        validation_pixels_sha256=pixel_sha, exposures_sha256=recipe_sha)
        if (receipt["updates"]!=STEPS or any(identity[k]!=v for k,v in expected.items())
                or sha(target_path)!=receipt["predictions_sha256"]
                or sha(curve_path)!=receipt["training_curves_sha256"]
                or sha(replay_path)!=receipt["train_side_sha256"]
                or sha(root/"step_2000.pt")!=receipt["checkpoint_sha256"]):
            raise ValueError(f"Invalid matched endpoint receipt: {name}")
        version = prediction_arrays(target_path, rows, truth, positives)
        versions[name] = version
        matched = zip(rows, version["rows"], version["iou"], version["boxes"], truth,
                      versions[name.removesuffix("-D")]["iou"], strict=True)
        for row_index, (vrow, predicted, changed, box, row, old_iou) in enumerate(matched):
            has_gt = vrow["presence"] == "1"
            exported.append({"mode":name, **predicted, "gt_class": vrow["class_id"],
                             "is_positive": vrow["presence"], "video_family": vrow["video_family"],
                             "jitter": vrow["jitter"], "size_bin": vrow["size_bin"], "multiflag": vrow["multiflag"],
                             "B0_IoU":float(initial[row_index]) if has_gt else "",
                             "stage0_IoU":float(old_iou) if has_gt else "",
                             "IoU":float(changed) if has_gt else "",
                             "center_error_px":float(np.linalg.norm(center(box[None])[0]-center(row[None])[0])) if has_gt else "",
                             "boundary_mae_px":float(np.abs(box-row).mean()) if has_gt else ""})
        curves.extend({"mode":name, **row} for row in csv_rows(curve_path))
        train_eval[name] = read(replay_path)
        if (train_eval[name]["rows"] != EXPOSURES
                or audit["arms"][name]["checkpoint_sha256"] != receipt["checkpoint_sha256"]
                or audit["arms"][name]["original_train_side_sha256"] != receipt["train_side_sha256"]):
            raise ValueError(f"Incomplete training-side endpoint replay: {name}")
        train_eval[name]["checkpoint_audit"] = audit["arms"][name]

    attrs = {key:np.array([r[key] for r in rows]) for key in
             ("jitter","size_bin","video_family","multiflag","near_tie","truncated","coverage_bin")}
    all_rows = np.ones(len(rows),dtype=bool)
    slices = {"all":all_rows,"J4":attrs["jitter"]=="J4","J8":attrs["jitter"]=="J8"}
    for key in ("size_bin","video_family","multiflag","near_tie","truncated","coverage_bin"):
        bins = set(attrs[key])
        if key == "size_bin":
            bins.update(("6-10","11-15","16-20"))
        for val in sorted(bins):
            slices[f"{key}={val}"] = attrs[key] == val
    metrics = {segment:{name:evaluate(pred, select, positives, labels, truth, b0, initial)
                        for name,pred in versions.items()} for segment,select in slices.items()}
    comparisons = [(name, name.removesuffix("-D")) for name in ARMS]
    comparisons += [("M640-D","M320-D"), ("M640-D","C640-D")]
    pairs = {}
    for segment in ("all", "J4", "J8"):
        select = slices[segment]
        pairs[segment] = {}
        for a,b in comparisons:
            before, after = versions[b], versions[a]
            pairs[segment][f"{a}−{b}"] = {
                "IoU75": paired(after["iou"]>=.75,before["iou"]>=.75,attrs["video_family"],select&positives),
                "preserve":paired(after["iou"]>=.75,before["iou"]>=.75,attrs["video_family"],select&positives&(initial>=.75)),
                "class_and_IoU75":paired((after["class"]==labels)&(after["iou"]>=.75),
                                         (before["class"]==labels)&(before["iou"]>=.75),
                                         attrs["video_family"],select&positives),
            }

    args.output.mkdir(parents=True,exist_ok=False)
    write_csv(args.output/"predictions.csv",exported)
    write_csv(args.output/"training_curves.csv",curves)
    inventory = args.output/"data_inventory.csv"
    source_counts=size_inventory(Path(data["source_zip"]), reference, usage, rows, data)
    write_csv(inventory,source_counts)
    native_small_val=next(row["annotation_rows"] for row in source_counts if
                          (row["cohort"],row["split"],row["family"],row["size_bin"])==("native","val","all","6-10"))
    write_json(args.output/"metrics.json",dict(
        validated_queries=len(rows), presence_threshold=THRESHOLD, validation=metrics,
        paired_family_differences=pairs, training_exposures=usage,
        final_train_exposure_evaluation=train_eval))
    write_json(args.output/"manifest.json",dict(
        stage="v8_stage0_5a",revision=args.revision,
        comparison="Stage 0 fixed exposure and updates; broader source frames and perturbations, exactly balanced batches, native horizontal flip draws",
        validation_role="Fixed development validation already used in Stage 0",
        locked_validation=dict(queries_sha256=query_sha,pixels_sha256=pixel_sha,
                               stage0_predictions_sha256=sha(args.stage0/"predictions.csv"),
                               assigned_families=sorted(val_families), observed_families=sorted(actual_val)),
        data={k:v for k,v in data.items() if k!="sampled_jpeg_sha256"}, exposure_audit=usage, training=train,
        source_artifacts={"data_inventory.csv":sha(inventory),"exposures.csv":recipe_sha,
                          "data_manifest.json":sha(args.data/"data_manifest.json"),
                          "train_side_audit.json":sha(args.train_audit),
                          "report_source":sha(Path(__file__))}))
    summary = [
        "# V8 Stage 0.5a · 等曝光多样性对照",
        "",
        f"三组各完成 2,000 次更新，消费同一顺序的 {usage['exposures']:,} 次查询曝光。"
        f"正查询覆盖 {usage['distinct_assigned_positive_rows']:,} 条不同标注行、"
        f"{usage['distinct_positive_frames']:,} 帧及 {usage['distinct_positive_tracks']:,} 条有 ID 的视频轨迹。",
        "验证沿用 Stage 0 中同一批 2,048 条开发查询及对应的采样张量。",
        "",
        "| 组别 | J4 IoU50 / IoU75 | J8 IoU50 / IoU75 | 全部好框保持 | TPR / FPR |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for base in BASE_ARMS:
        for name in (base,f"{base}-D"):
            j4,j8,a=(metrics[s][name] for s in ("J4","J8","all"))
            rates=lambda v:f'{pct(v["IoU50"])} / {pct(v["IoU75"])}'
            summary.append(f"| {name} | {rates(j4)} | {rates(j8)} | {pct(a['preserve'])} | {pct(a['TPR'])} / {pct(a['FPR'])} |")
    summary += ["","## 同查询配对变化","",
                "| 组别 | J4 IoU75 | J8 IoU75 | 好框保持 | 正确类别且 IoU75 | 再需 presence≥0.5 |",
                "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for base in BASE_ARMS:
        new=base+"-D"
        j4,j8,a=(metrics[s] for s in ("J4","J8","all"))
        summary.append(f"| {new} − {base} | {diff(j4[new]['IoU75'],j4[base]['IoU75'])} |"
                       f" {diff(j8[new]['IoU75'],j8[base]['IoU75'])} |"
                       f" {diff(a[new]['preserve'],a[base]['preserve'])} |"
                       f" {diff(a[new]['class_and_IoU75'],a[base]['class_and_IoU75'])} |"
                       f" {diff(a[new]['class_and_IoU75_and_presence'],a[base]['class_and_IoU75_and_presence'])} |")
    summary += ["","| 组别 | IoU75：修复数 | 好框保持数 | 好框损伤数 |",
                "| --- | ---: | ---: | ---: |"]
    for name in versions:
        m=metrics["all"][name]
        summary.append(f"| {name} | "+" | ".join(f'{m[key]["count"]}/{m[key]["denominator"]}'
                                                 for key in ("repair","preserve","damage"))+" |")
    gap=[]
    for segment in ("J4","J8"):
        delta=pairs[segment]["M640-D−M320-D"]["IoU75"]
        span=delta.get("family_bootstrap_95_pp")
        interval=f"，按家族重采样的描述性区间 {span[0]:+.2f} 至 {span[1]:+.2f}" if span else ""
        gap.append(f"{segment} {delta['delta_pp']:+.2f} 点{interval}")
    small=metrics["size_bin=6-10"]["M320-D"]["positive_queries"]
    overall = pairs["all"]["M640-D−M320-D"]["IoU75"]
    span = overall["family_bootstrap_95_pp"]
    summary += ["","表中差值以百分点表示。M640-D 相对 M320-D 的 IoU75 差值为 "+"；".join(gap)+"。"
                f"合计 {overall['delta_pp']:+.2f} 点，按验证视频家族重采样的描述性区间为 {span[0]:+.2f} 至 {span[1]:+.2f} 点。",
                "", "固定正查询的类别准确率变化为 "
                     + "，".join(f"{name} {pct(metrics['all'][name]['positive_class_accuracy'])}"
                                 f" → {pct(metrics['all'][name+'-D']['positive_class_accuracy'])}" for name in BASE_ARMS)+"。",
                "", f"锁定验证查询中有 {small} 条原生 6–10 px 正例，验证家族在这一尺寸档的原生标注库存为 "
                    f"{native_small_val} 条。库存与已采样查询各自见数据清单。",
                "", "## 最终检查点的训练曝光回放", "",
                "| 组别 | IoU50 | 类别正确、IoU75 且判前景 | 中心平均误差 | TPR / FPR |",
                "| --- | ---: | ---: | ---: | ---: |"]
    for name in ARMS:
        a=audit["arms"][name]["by_jitter"]["all"]
        summary.append(f"| {name} | {a['ciou50']:.2%} | {a['class_iou75_presence_hits']/a['positive']:.2%} | "
                       f"{a['center_error_px_mean']:.2f} px | {a['presence_tpr']:.2%} / {a['presence_fpr']:.2%} |")
    summary += ["",
                "", "[分层及训练侧指标](metrics.json) · [预测](predictions.csv) · [训练曲线](training_curves.csv) · "
                "[数据库存](data_inventory.csv) · [运行清单](manifest.json)"]
    (args.output/"summary.md").write_text("\n".join(summary)+"\n")
    files=("summary.md","metrics.json","predictions.csv","training_curves.csv","data_inventory.csv","manifest.json")
    bundle=args.output.parent/"v8_stage0_5a_review.zip"
    with ZipFile(bundle,"x",ZIP_DEFLATED,compresslevel=6) as f:
        for name in files:
            f.write(args.output/name,name)
    with ZipFile(bundle) as f:
        if f.testzip() is not None or set(f.namelist())!=set(files):
            raise ValueError("Review bundle integrity failed")
    print(bundle,bundle.stat().st_size,sha(bundle),flush=True)


def filtered_previous(rows, name, truth_rows, truth):
    selected=[r for r in rows if r["mode"]==name]
    if [r["query_id"] for r in selected] != [r["query_id"] for r in truth_rows]:
        raise ValueError(f"Original validation predictions differ for {name}")
    boxes=np.asarray([xyxy(r,"p") for r in selected])
    return {"score":np.array([float(r["presence"]) for r in selected]),
            "class":np.array([int(r["pred_class"]) for r in selected]),
            "boxes":boxes,"iou":aligned_iou(boxes,truth)}


if __name__ == "__main__":
    main()
