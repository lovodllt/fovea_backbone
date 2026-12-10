"""Forward-only supplemental metrics on the exact Stage 0.5a training exposures."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import train as original
from .train_diverse import ARMS, COUNT, load_exposures, report, train_batch


def load_json(path):
    return json.loads(path.read_bytes())


@torch.inference_mode()
def replay(arm_dir, pixels, targets, jitter, data_sha, pixels_sha, expected):
    checkpoint = arm_dir / "step_2000.pt"
    recorded = load_json(arm_dir / "manifest.json")
    previous = arm_dir / "train_side.json"
    if (recorded != expected or original.sha(checkpoint) != recorded["checkpoint_sha256"]
            or original.sha(previous) != recorded["train_side_sha256"]
            or recorded["updates"] != original.STEPS):
        raise ValueError(f"Checkpoint or training replay identity mismatch in {arm_dir}")
    # The trainer stores torch.__version__ as TorchVersion in checkpoint metadata.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        blob = torch.load(checkpoint, map_location="cpu", weights_only=True)
    identity = recorded["identity"]
    if (blob["identity"] != identity or blob["updates"] != original.STEPS
            or identity["data_manifest_sha256"] != data_sha
            or identity["pixels_sha256"] != pixels_sha or identity["arm"] != arm_dir.name):
        raise ValueError(f"Frozen checkpoint configuration differs in {arm_dir}")
    model = original.Encoder(arm_dir.name[:-2]).to(memory_format=torch.channels_last).eval()
    model.load_state_dict(blob["state_dict"], strict=True)
    counts = {key:dict(rows=0,positive=0,background=0,presence_tp=0,presence_fp=0,
                       iou50_hits=0,iou75_hits=0,class_iou75_hits=0,
                       class_iou75_presence_hits=0,center_error_px_sum=0.)
              for key in ("all","J4","J8")}
    begun = time.monotonic()
    for start in range(0,COUNT,original.BATCH):
        x, (base,positive,labels,gt) = train_batch(pixels,targets,start,"cpu")
        present, classes, residual = model(x)
        boxes = original.decode_box(base,residual)
        predicted_positive = present.sigmoid() >= original.PRESENCE_THRESHOLD
        correct_class = classes.argmax(1) == labels
        overlaps = torch.zeros_like(present)
        overlaps[positive] = original.iou(boxes[positive],gt[positive])
        center_delta = (boxes[positive,2:] + boxes[positive,:2]
                        - gt[positive,2:] - gt[positive,:2]) * .5
        errors = torch.zeros_like(present)
        errors[positive] = center_delta.norm(dim=1)
        flags = torch.from_numpy(jitter[start:start+len(x)])
        for name,keep in (("all",torch.ones_like(positive)),("J4",~flags),("J8",flags)):
            fg, bg = keep & positive, keep & ~positive
            at75 = fg & (overlaps >= .75)
            values = counts[name]
            values["rows"] += int(keep.sum())
            values["positive"] += int(fg.sum())
            values["background"] += int(bg.sum())
            values["presence_tp"] += int((fg & predicted_positive).sum())
            values["presence_fp"] += int((bg & predicted_positive).sum())
            values["iou50_hits"] += int((fg & (overlaps >= .50)).sum())
            values["iou75_hits"] += int(at75.sum())
            values["class_iou75_hits"] += int((at75 & correct_class).sum())
            values["class_iou75_presence_hits"] += int((at75 & correct_class & predicted_positive).sum())
            values["center_error_px_sum"] += float(errors[fg].double().sum())

    reference = load_json(previous)
    for key,values in counts.items():
        positive = values["positive"]
        background = values["background"]
        old = reference["by_jitter"][key]
        if (values["iou75_hits"] != old["ciou75_hits"]
                or values["class_iou75_hits"] != old["class_ciou75_hits"]
                or positive != old["positive"] or background != old["background"]
                or values["iou75_hits"]/positive != old["ciou75"]
                or values["presence_fp"]/background != old["background_false_positive"]):
            raise ValueError(f"Forward replay differs from original {arm_dir.name}/{key} counts")
        values.update(
            presence_tpr=values["presence_tp"]/positive,
            presence_fpr=values["presence_fp"]/background,
            ciou50=values["iou50_hits"]/positive,
            ciou75=values["iou75_hits"]/positive,
            class_iou75_presence=values["class_iou75_presence_hits"]/positive,
            center_error_px_mean=values.pop("center_error_px_sum")/positive,
            original_replay_exact=True,
        )
    if counts["all"]["rows"] != COUNT:
        raise ValueError("Incomplete replay")
    return dict(checkpoint_sha256=recorded["checkpoint_sha256"],
                original_train_side_sha256=recorded["train_side_sha256"],
                elapsed_sec=time.monotonic()-begun, by_jitter=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--train",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    manifest_path = args.data/"data_manifest.json"
    data_sha = original.sha(manifest_path)
    data = load_json(manifest_path)
    training = load_json(args.train/"manifest.json")
    exposures = args.data/"exposures.csv"
    exposure_sha = original.sha(exposures)
    if (exposure_sha != data["files"]["exposures.csv"]["sha256"]
            or data["exposure_rows"] != COUNT or set(training["arms"]) != set(ARMS)):
        raise ValueError("Stage 0.5a dataset or endpoint set differs")
    targets,jitter,_ = load_exposures(exposures,set(data["validation_families"]))
    results, pixel_hashes = {}, {}
    for arm in ARMS:
        expected = training["arms"][arm]
        if expected["identity"]["exposures_sha256"] != exposure_sha:
            raise ValueError("Exposures differ from the checkpoint identity")
        size = int(arm[1:4])
        filename = f"x{size}.npy"
        path = args.data/filename
        if size not in pixel_hashes:
            pixel_hashes[size] = original.sha(path)
        pixel_sha = pixel_hashes[size]
        if pixel_sha != data["files"][filename]["sha256"]:
            raise ValueError("Sample storage differs from frozen manifest")
        pixels = np.load(path,mmap_mode="r",allow_pickle=False)
        if pixels.dtype != np.float32 or pixels.shape != (COUNT,size,6):
            raise ValueError("Sample storage type or shape differs")
        results[arm] = replay(args.train/arm,pixels,targets,jitter,data_sha,pixel_sha,expected)
        print(arm,results[arm]["by_jitter"]["all"],flush=True)
    report(args.output,dict(scope="forward-only FP32 CPU replay of 128000 training exposures, not held-out",
          checkpoint_step=original.STEPS,threads=4,exposures_sha256=exposure_sha,
          data_manifest_sha256=data_sha,training_manifest_sha256=original.sha(args.train/"manifest.json"),
          presence_threshold=original.PRESENCE_THRESHOLD,
          center_error="Euclidean distance between decoded and GT native-pixel box centers, all positive exposures",
          units="Fractions use exact listed denominators; localization independent of presence except class_iou75_presence",
          arms=results))


if __name__ == "__main__":
    main()
