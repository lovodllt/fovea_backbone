"""Plot committed V6 COCO distillation and DET validation receipts."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def read_receipts(run):
    sources = {}

    def read(path, default=None):
        if not path.exists():
            return default
        raw = path.read_bytes()
        sources[str(path.relative_to(run))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    pre = run / "pretrain"
    ft = run / "finetune"
    coco = read(pre / "curves.json", [])
    if [r["epoch"] for r in coco] != list(range(1, len(coco) + 1)):
        raise ValueError("COCO curve must be a contiguous history")
    for row in coco:
        epoch = row["epoch"]
        if ("val_layers" in row) != (epoch % 2 == 0):
            raise ValueError(f"Unexpected COCO validation interval at E{epoch}")
        for split in ("train", "val") if epoch % 2 == 0 else ("train",):
            layers = row[f"{split}_layers"]
            if len(layers) != 3 or any(len(pair) != 2 for pair in layers):
                raise ValueError(f"Expected three COCO feature layers at E{epoch}")
            loss = sum(sum(pair) for pair in layers) / 3
            cosine = sum(1 - pair[1] for pair in layers) / 3
            if not (
                math.isclose(loss, row[f"{split}_loss"], abs_tol=1e-8)
                and math.isclose(
                    cosine, row[f"{split}_cosine_similarity"], abs_tol=1e-8
                )
            ):
                raise ValueError(f"COCO layer totals disagree at E{epoch}")

    det = []
    for path in sorted(ft.glob("metrics_e[0-9][0-9][0-9].json")):
        row = read(path)
        epoch = int(path.stem[-3:])
        if (
            epoch not in range(3, 25, 3)
            or row["epoch"] != epoch
            or row["updates"] != 405 * epoch
            or row["images"] != 548
            or not all(0 <= row[key] <= 100 for key in ("AP", "AP50"))
            or (det and row["identity"] != det[0]["identity"])
        ):
            raise ValueError(f"Mismatched DET metric receipt: {path}")
        det.append(row)
    best_det = read(ft / "best_ema.json")
    if best_det is not None and any(r["epoch"] == best_det["epoch"] for r in det):
        observed = next(r for r in det if r["epoch"] == best_det["epoch"])
        if any(observed[k] != best_det[k] for k in ("AP", "AP50", "state_sha256")):
            raise ValueError("Published best EMA differs from its DET metric receipt")
    complete_det = read(ft / "COMPLETE.json")
    if complete_det is not None and (
        complete_det["epoch"] != 24
        or complete_det["updates"] != 9720
        or complete_det["best"] != best_det
        or complete_det["final_metrics_sha256"]
        != sources.get("finetune/metrics_e024.json")
    ):
        raise ValueError(
            "DET completion does not match the E24 metrics and published best"
        )
    return coco, det, best_det, complete_det is not None, sources


def write_layers(path, coco):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "epoch",
                "updates",
                "split",
                "level",
                "normalized_mse",
                "cosine_loss",
                "cosine_similarity",
            )
        )
        for row in coco:
            for split in ("train", "val"):
                for level, (mse, cosine_loss) in enumerate(
                    row.get(f"{split}_layers", []), 3
                ):
                    writer.writerow(
                        (
                            row["epoch"],
                            row["step"],
                            split,
                            f"C{level}",
                            mse,
                            cosine_loss,
                            1 - cosine_loss,
                        )
                    )


def plot(png, data):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    coco, det, best_det, det_complete, sources = data
    val = [row for row in coco if "val_loss" in row]
    best_pre = min(val, key=lambda row: row["val_score"], default=None)
    last = coco[-1] if coco else {}
    decisions = [
        f"E{row['epoch']} {row['decision']}" for row in coco if "decision" in row
    ]
    if last.get("epoch") == 36:
        decisions.append("E36 reached")
    pre_status = " · ".join(decisions) or (
        f"E{last['epoch']} committed" if last else "No committed COCO epoch"
    )
    if best_pre:
        pre_status += f" · Best validation EMA E{best_pre['epoch']}"
    det_status = (
        "E24 complete"
        if det_complete
        else (
            f"Latest validation E{det[-1]['epoch']}"
            if det
            else "No committed DET validation"
        )
    )
    if best_det:
        det_status += f" · Published best EMA E{best_det['epoch']}"

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    for ax, key, title, ylabel in (
        (axes[0], "loss", "COCO distillation loss", "Normalized MSE + cosine loss"),
        (axes[1], "cosine_similarity", "COCO cosine similarity", "Cosine similarity"),
    ):
        for rows, split, label, color in (
            (coco, "train", "Train · every epoch", "C0"),
            (val, "val", "EMA validation · every 2 epochs", "C1"),
        ):
            if rows:
                ax.scatter(
                    [r["epoch"] for r in rows],
                    [r[f"{split}_{key}"] for r in rows],
                    label=label,
                    color=color,
                    s=23,
                )
        if best_pre:
            ax.axvline(best_pre["epoch"], color="C1", alpha=0.45, linestyle="--")
        ax.set(title=title, ylabel=ylabel)
    for key, color in (("AP", "C0"), ("AP50", "C2")):
        if det:
            axes[2].scatter(
                [r["epoch"] for r in det],
                [r[key] for r in det],
                label=key,
                color=color,
                s=30,
            )
    if best_det and any(r["epoch"] == best_det["epoch"] for r in det):
        axes[2].axvline(best_det["epoch"], color="0.4", alpha=0.55, linestyle="--")
    axes[2].set(
        title=f"DET · EMA validation every 3 epochs\n{det_status}", ylabel="Score (%)"
    )
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=9)
    fig.suptitle(f"V6 convergence\nCOCO · {pre_status}", fontsize=12)
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        png, dpi=150, metadata={"Description": json.dumps(sources, sort_keys=True)}
    )
    plt.close(fig)
    return {
        "coco_epochs": len(coco),
        "coco_val_epochs": [r["epoch"] for r in val],
        "det_val_epochs": [r["epoch"] for r in det],
        "coco_status": pre_status,
        "det_status": det_status,
        "sources_sha256": sources,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run", type=Path, required=True, help="Directory with pretrain/ and finetune/"
    )
    p.add_argument("--png", type=Path, required=True)
    p.add_argument("--layers-csv", type=Path)
    args = p.parse_args()
    if args.png.suffix.lower() != ".png":
        p.error("--png must name a PNG output")
    data = read_receipts(args.run)
    print(json.dumps(plot(args.png, data), ensure_ascii=False, indent=2))
    if args.layers_csv is not None:
        write_layers(args.layers_csv, data[0])
