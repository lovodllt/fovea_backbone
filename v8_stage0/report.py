"""Verify locked Stage 0 training receipts and build the conditional-localization report."""

import argparse
from collections import Counter
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ARMS = ("M320", "M640", "C320", "C640")
SEED = 215


def read(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def xyxy(row, prefix):
    return [float(row[prefix+column]) for column in ("x1", "y1", "x2", "y2")]


def aligned_iou(a, b):
    intersection = np.maximum(np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]), 0).prod(-1)
    union = np.maximum(a[:, 2:] - a[:, :2], 0).prod(-1) + np.maximum(b[:, 2:] - b[:, :2], 0).prod(-1) - intersection
    return intersection / np.maximum(union, 1e-12)


def statistic(values):
    if not len(values):
        return None
    return {"mean": float(np.mean(values)), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95))}


def fraction(valid, hit):
    n = int(valid.sum())
    k = int((valid & hit).sum())
    return dict(count=k, denominator=n, rate=k / n if n else None)


def metrics(selection, positive, gt_class, gt, b0_iou, boxes=None, overlaps=None, classes=None, present=None):
    foreground = selection & positive
    background = selection & ~positive
    result = dict(queries=int(selection.sum()), positives=int(foreground.sum()),
                  backgrounds=int(background.sum()),
                  b0_cIoU75=fraction(foreground, b0_iou >= .75))
    if overlaps is not None:
        passed = overlaps >= .75
        error = np.abs(boxes[foreground] - gt[foreground])
        result.update(cIoU75=fraction(foreground, passed),
                      correct_class_and_IoU75=fraction(foreground, passed & (classes == gt_class)),
                      correction_rate=fraction(foreground & (b0_iou < .75), passed),
                      preservation_rate=fraction(foreground & (b0_iou >= .75), passed),
                      background_false_positive=fraction(background, present >= .5),
                      iou_delta=statistic((overlaps-b0_iou)[foreground]),
                      boundary_mae_px=statistic(error.mean(1)),
                      boundary_abs_px={name:statistic(error[:, i])
                                       for i,name in enumerate(("left", "top", "right", "bottom"))})
    return result


def paired(left, right, family, selected):
    by_family = {}
    for name in sorted(set(family[selected])):
        mask = selected & (family == name)
        by_family[str(name)] = [int(mask.sum()), int((left & mask).sum()), int((right & mask).sum())]
    if not by_family:
        return {"queries":0,"groups":0,"delta_pp":None,"per_family":{}}
    stats = np.asarray(list(by_family.values()))
    n, a, b = stats.sum(0)
    result = {"queries":int(n),"groups":len(stats),"delta_pp":float((a-b)*100/n),
              "per_family":{name:{"queries":v[0],"left_hits":v[1],"right_hits":v[2]}
                            for name,v in by_family.items()}}
    if len(stats) > 1:
        sample = np.random.default_rng(SEED).integers(0,len(stats),(2000,len(stats)))
        size, x, y = stats[sample].sum(1).T
        result["family_bootstrap_95_pp"] = np.quantile((x-y)*100/size,[.025,.975]).tolist()
        loo = 100*((a-b)-(stats[:,1]-stats[:,2]))/(n-stats[:,0])
        result["leave_one_family_out_pp"] = [float(loo.min()),float(loo.max())]
    return result


def decision(hits, selected):
    rates = {name:100 * value[selected].mean() for name,value in hits.items()}
    gain = {name:rates[name]-rates["B0"] for name in ARMS}
    if (gain["M320"] >= 10 and rates["C320"]-rates["M320"] <= 5
            and rates["M640"]-rates["M320"] <= 5):
        return "RETAIN_320"
    if gain["C640"] >= 10 and rates["C640"]-rates["M640"] >= 10:
        return "REWORK_MLP"
    if gain["M640"] >= 10 and rates["C640"]-rates["M640"] <= 5 and (
            rates["M640"]-rates["M320"] > 5 or gain["M320"] < 10):
        return "RETAIN_640"
    if max(gain.values()) < 10:
        return "OBSERVATION_OR_SUPERVISION_UNESTABLISHED"
    return "INCONCLUSIVE"


def choose_examples(rows, positive, b0, iou):
    choices, used = [], set()

    def add(label, left, right, mask, rank):
        available = np.flatnonzero(positive & mask)
        if not len(available):
            available = np.flatnonzero(positive)
        for index in available[np.argsort(-rank[available], kind="stable")]:
            if index not in used:
                used.add(index)
                choices.append((label,left,right,int(index)))
                return

    all_pos = positive
    fine = np.asarray([float(r["fine_coverage"] or 0) for r in rows])
    add("Successful correction • J4", "B0", "M320",
        (b0 < .75)&(iou["M320"] >= .75)&np.asarray([r["jitter"]=="J4" for r in rows]), iou["M320"]-b0)
    add("Successful correction • J8", "B0", "M320",
        (b0 < .75)&(iou["M320"] >= .75)&np.asarray([r["jitter"]=="J8" for r in rows]), iou["M320"]-b0)
    add("Localization regression", "B0", "M320", (b0 >= .75)&(iou["M320"] < .75), b0-iou["M320"])
    add("Encoder disagreement", "M320", "C320", (iou["M320"]>=.75)!=(iou["C320"]>=.75),
        np.abs(iou["M320"]-iou["C320"]))
    add("Sampling density disagreement", "M320", "M640", (iou["M320"]>=.75)!=(iou["M640"]>=.75),
        np.abs(iou["M320"]-iou["M640"]))
    add("Lowest available fine coverage", "B0", "M320", all_pos, -fine)
    return choices


def draw_examples(path, source, rows, choices, boxes, gt, ious):
    font = ImageFont.truetype("DejaVuSans.ttf", 15)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 31)
    panel_w, panel_h = 431, 279
    page = Image.new("RGB",(2*panel_w+36,3*panel_h+119),"#edf2f5")
    d = ImageDraw.Draw(page)
    d.text((26,16),"V8 Stage 0 | Conditional localization",font=title,fill="#102235")
    d.text((28,57),"Green = target GT   •   Orange = shown box   •   Blue = fine field",font=font,fill="#465864")
    with ZipFile(source) as archive:
        for ordinal,(label,left,right,i) in enumerate(choices):
            row=rows[i]
            x0=(ordinal%2)*panel_w+18
            y0=(ordinal//2)*panel_h+88
            d.rounded_rectangle((x0,y0,x0+panel_w-12,y0+panel_h-12),radius=8,fill="white")
            d.text((x0+12,y0+9),label,font=bold,fill="#122b3c")
            d.text((x0+12,y0+34),f"{row['query_id']} · {row['video_family']} #{row['frame']} · {row['jitter']}",
                   font=font,fill="#416171")
            with Image.open(BytesIO(archive.read(row["image_member"]))) as im:
                crop=tuple(int(row[f"crop_{c}"]) for c in ("x1","y1","x2","y2"))
                image=im.convert("RGB").crop(crop)
                image.thumbnail((196,167),Image.Resampling.NEAREST)
                scale=min(196/(crop[2]-crop[0]),167/(crop[3]-crop[1]))
                iw,ih=round((crop[2]-crop[0])*scale),round((crop[3]-crop[1])*scale)
                image=image.resize((max(iw,1),max(ih,1)),Image.Resampling.NEAREST)
            for j,mode in enumerate((left,right)):
                canvas=Image.new("RGB",(196,167),"#edf2f5")
                off=((196-iw)//2,(167-ih)//2)
                canvas.paste(image,off)
                c=ImageDraw.Draw(canvas)
                def rect(v,color):
                    coords=((v[0]-crop[0])*scale+off[0],(v[1]-crop[1])*scale+off[1],
                            (v[2]-crop[0])*scale+off[0],(v[3]-crop[1])*scale+off[1])
                    c.rectangle(coords,outline=color,width=1 if color=="#58b7ff" else 2)
                rect(xyxy(row,"f"),"#58b7ff")
                rect(gt[i],"#69ff83")
                rect(boxes[mode][i],"#ffa44f")
                x=x0+12+200*j
                page.paste(canvas,(x,y0+58))
                d.text((x+3,y0+229),f"{mode}    IoU {ious[mode][i]:.3f}",font=font,fill="#173747")
            d.text((x0+12,y0+249),f"Fine GT coverage {float(row['fine_coverage']):.0%}",font=font,fill="#56717e")
    page.save(path,quality=87,optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data","train","source-zip","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--train-revision",required=True)
    args=parser.parse_args()
    queries=args.data/"queries.csv"
    data=read(args.data/"data_manifest.json")
    train=read(args.train/"manifest.json")
    if args.source_zip.resolve() != Path(data["source_zip"]).resolve():
        raise ValueError("Use the native RGB source from the frozen query manifest")
    if sha(queries)!=train["queries_sha256"] or set(train["arms"])!=set(ARMS):
        raise ValueError("Expected the frozen queries and all four trained arms")
    if len({r["train_order_sha256"] for r in train["arms"].values()})!=1:
        raise ValueError("Sample order differs across arms")
    whole=csv_rows(queries)
    rows=[row for row in whole if row["split"]=="val"]
    wanted=[row["query_id"] for row in rows]
    if len(whole)!=6144 or len(wanted)!=2048 or len(set(wanted))!=len(wanted):
        raise ValueError("Expected the fixed 4096/2048 cohort")
    families={s:sorted({r["video_family"] for r in whole if r["split"]==s}) for s in ("train","val")}
    if set(families["train"]) & set(families["val"]):
        raise ValueError("Training/validation family overlap")
    positive=np.array([r["presence"]=="1" for r in rows])
    if positive.sum()!=1536:
        raise ValueError("Fixed validation foreground quota differs")
    gt=np.array([xyxy(r,"g") if keep else [0]*4 for r,keep in zip(rows,positive,strict=True)])
    b0=np.array([xyxy(r,"b") for r in rows])
    gt_class=np.array([int(r["class_id"]) for r in rows])
    iou={"B0":aligned_iou(b0,gt)}
    boxes={"B0":b0}
    by_mode={}
    combined_predictions, combined_curves=[],[]
    queries_sha=sha(queries)
    for mode in ARMS:
        report=train["arms"][mode]
        p=args.train/mode/"predictions.csv"
        curve=args.train/mode/"training_curves.csv"
        run=csv_rows(p)
        if (report["updates"]!=2000 or sha(p)!=report["predictions_sha256"]
                or sha(curve)!=report["training_curves_sha256"] or [r["query_id"] for r in run]!=wanted):
            raise ValueError(f"Invalid 2000-step receipt or query order for {mode}")
        boxes[mode]=np.array([xyxy(r,"p") for r in run])
        if not np.isfinite(boxes[mode]).all() or not (boxes[mode][:,2:] > boxes[mode][:,:2]).all():
            raise ValueError(f"Invalid predicted boxes for {mode}")
        overlap=aligned_iou(boxes[mode],gt)
        logged=np.array([float(r["IoU"]) for r,present in zip(run,positive,strict=True) if present])
        if not np.allclose(logged,overlap[positive],atol=1e-6,rtol=1e-5):
            raise ValueError(f"Reported IoU differs from native xyxy for {mode}")
        iou[mode]=overlap
        classes=np.array([int(r["pred_class"]) for r in run])
        present=np.array([float(r["presence"]) for r in run])
        if not np.isfinite(present).all() or ((present<0)|(present>1)).any():
            raise ValueError(f"Invalid presence scores for {mode}")
        by_mode[mode]=(classes,present)
        for j,r in enumerate(run):
            err=np.abs(boxes[mode][j]-gt[j])
            combined_predictions.append(dict(mode=mode,**r,
                b0_iou=float(iou["B0"][j]) if positive[j] else "",
                iou_delta=float(overlap[j]-iou["B0"][j]) if positive[j] else "",
                **{f"abs_{side}_px": float(x) if positive[j] else ""
                   for side,x in zip(("left","top","right","bottom"),err,strict=True)},
                boundary_mae_px=float(err.mean()) if positive[j] else ""))
        combined_curves.extend(dict(mode=mode,**r) for r in csv_rows(curve))
    attributes = {key:np.array([row[key] for row in rows])
                  for key in ("jitter","size_bin","coverage_bin","multiflag","near_tie","truncated","class_id","video_family")}
    all_rows=np.ones(len(rows),dtype=bool)
    slices={"all":all_rows}
    for key in attributes:
        values=set(attributes[key])
        if key=="coverage_bin":
            values.update(("full", "partial", "context_only", "none"))
        for value in sorted(values):
            slices[f"{key}={value}"]=attributes[key]==value
    clean=slices["jitter=J4"] & (attributes["multiflag"]=="0") & (
        attributes["near_tie"]=="0") & (attributes["truncated"]=="0")
    slices["J4_unambiguous"]=clean
    sections={}
    for name,select in slices.items():
        sections[name]={"B0":metrics(select,positive,gt_class,gt,iou["B0"])}
        for mode,(classes,present) in by_mode.items():
            sections[name][mode]=metrics(select,positive,gt_class,gt,iou["B0"],boxes[mode],iou[mode],classes,present)
    hits={name:v>=.75 for name,v in iou.items()}
    family=attributes["video_family"]
    contrasts=(("M320","B0"),("M640","B0"),("C320","B0"),("C640","B0"),
               ("M640","M320"),("C640","C320"),("C320","M320"),("C640","M640"))
    comparisons={name:{f"{a}-{b}":paired(hits[a],hits[b],family,positive&select) for a,b in contrasts}
                 for name,select in slices.items() if name in ("all","jitter=J4","jitter=J8")}
    j4=positive & slices["jitter=J4"]
    initial=decision(hits,j4)
    leave_out={str(id):decision(hits,j4&(family!=id)) for id in sorted(set(family[j4]))}
    clean_positive=clean&positive
    clean_decision=decision(hits,clean_positive) if clean_positive.any() else None
    status=initial
    if (len(leave_out)<2 or len(set(leave_out.values())|{initial})!=1 or
            clean_decision is None or clean_decision!=initial):
        status="INCONCLUSIVE"
    result=dict(status=status,main_slice="jitter=J4",decision_on_all_j4=initial,
                without_multi_near_tie_or_truncation=dict(queries=int(clean_positive.sum()),status=clean_decision),
                leave_one_family_out=leave_out,paired_family_differences=comparisons,slices=sections,
                metric="cIoU75 conditions on every locked positive; presence used only for background FPR",
                presence_threshold=.5)
    examples=choose_examples(rows,positive,iou["B0"],iou)
    result["examples"]=[dict(title=reason,left=a,right=b,query_id=rows[i]["query_id"],
                              fine_coverage=float(rows[i]["fine_coverage"])) for reason,a,b,i in examples]
    args.output.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(queries,args.output/"queries.csv")
    write_csv(args.output/"predictions.csv",combined_predictions)
    write_csv(args.output/"training_curves.csv",combined_curves)
    draw_examples(args.output/"examples.jpg",args.source_zip,rows,examples,boxes,gt,iou)
    write_json(args.output/"metrics.json",result)
    interpretations={
        "RETAIN_320":"保留 320 点，进入下一阶段的候选规格。",
        "RETAIN_640":"当前局部观察值得继续，下一阶段按 640 点的实际成本推进。",
        "REWORK_MLP":"调整当前薄 MLP 局部编码器，再继续后续模块。",
        "OBSERVATION_OR_SUPERVISION_UNESTABLISHED":"当前观察或监督合同未建立可用的定位修正能力。",
        "INCONCLUSIVE":"边界或分组敏感，回传本轮固定预算结果。",
    }
    summary=["# V8 Stage 0 · 局部观察与表示预检","",
        f"**{status}**。{interpretations[status]}",
        "",
        "四组各训练 2,000 步。原生 RGB 采样的物理视野固定，320 和 640 只改变精细视图的采样密度。",
        "", "| 组 | J4 cIoU75 | J8 cIoU75 | 全部正查询 | J4 相对 B0 | 背景误报率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    def fmt(x):
        return f"{x['rate']:.2%}（{x['count']}/{x['denominator']}）"
    base=sections["jitter=J4"]["B0"]["b0_cIoU75"]["rate"]
    for name in ("B0",*ARMS):
        key="b0_cIoU75" if name=="B0" else "cIoU75"
        v=[sections[s][name][key] for s in ("jitter=J4","jitter=J8","all")]
        bg="—" if name=="B0" else fmt(sections["all"][name]["background_false_positive"])
        summary.append(f"| {name} | "+" | ".join(fmt(x) for x in v)+f" | {(v[0]['rate']-base)*100:+.2f} 点 | {bg} |")
    J=comparisons["jitter=J4"]
    j4_clean=sections["J4_unambiguous"]
    lower, upper = J["M640-B0"]["leave_one_family_out_pp"]
    summary += [
        "", f"J4 中，M640 相对 M320 为 {J['M640-M320']['delta_pp']:+.2f} 点，"
        f"C320 相对 M320 为 {J['C320-M320']['delta_pp']:+.2f} 点，"
        f"C640 相对 M640 为 {J['C640-M640']['delta_pp']:+.2f} 点。",
        f"配对差异按 {len(families['val'])} 个源视频家族汇总。排除预标记的多目标、近等距与截断样本后，"
        f"J4 的 B0 为 {fmt(j4_clean['B0']['b0_cIoU75'])}，M640 为 {fmt(j4_clean['M640']['cIoU75'])}，"
        f"分组判定倾向保留 640 点。逐个留出源视频家族时，M640 的 J4 增益为 {lower:+.2f} 至 {upper:+.2f} 点。"
        "主组增益紧邻 +10 点建议线，因此保留 INCONCLUSIVE。",
        "", "## 参数与计算", "",
        "| 组 | 参数 | MAC／查询 | 本机训练＋验证（秒） |","| --- | ---: | ---: | ---: |"]
    for name,row in train["arms"].items():
        summary.append(f"| {name} | {row['parameters']:,} | {row['macs_per_query']['total']:,} | {row['elapsed_sec']:.1f} |")
    summary += [
        "", "MAC 计入线性层和卷积。本轮测的是固定查询上的条件定位，后续发现、竞争与状态演化的性能留待实测。",
        "", "[分层指标](metrics.json) · [查询清单](queries.csv) · [预测和逐框边界误差](predictions.csv) · "
        "[训练曲线](training_curves.csv) · [固定案例图](examples.jpg)",
    ]
    (args.output/"summary.md").write_text("\n".join(summary)+"\n")
    files=("summary.md","queries.csv","metrics.json","predictions.csv","training_curves.csv","examples.jpg")
    write_json(args.output/"manifest.json",dict(
        stage="v8_stage0",training_revision=args.train_revision,report_source_sha256=sha(Path(__file__)),
        locked_queries_sha256=queries_sha,observed_video_families=families,data=data,training=train,
        downstream_interface=dict(scope="Frozen downstream interfaces; outside Stage 0 execution",
            appearance_template=dict(rgb_hw=[8,8],update="One batched template per entity per state snapshot",
                edge_comparison="FP32 geometry, bilinear RGB MAE, invalid mask outside template; original RGB retained for updates"),
            discoverer=dict(rgb_hw=[16,16],stride=8,projection=[768,32],padding="same",valid_area_mask=True)),
        evaluation=dict(condition_threshold=.75,presence_threshold=.5,bootstrap_unit="video_family",
                        criterion_main="J4; +10 pp baseline improvement and specified 5/10 pp gaps",
                        sensitivity="leave-one-family-out and exclusion of pre-marked ambiguous/truncated rows",
                        sampling_reference="https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.grid_sample.html"),
        files={name:sha(args.output/name) for name in files}))
    bundle=args.output.with_suffix(".zip")
    with ZipFile(bundle,"x",ZIP_DEFLATED,compresslevel=6) as z:
        for name in (*files,"manifest.json"):
            z.write(args.output/name,name)
    with ZipFile(bundle) as z:
        if z.testzip() is not None or set(z.namelist())!=set((*files,"manifest.json")):
            raise ValueError("Stage 0 package integrity failure")
    print(status,bundle,bundle.stat().st_size,sha(bundle),flush=True)


if __name__=="__main__":
    main()
