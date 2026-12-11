"""Render three actual S4 support refreshes from fixed CMAP V3.0 checkpoints."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from project_config import CMAP_COCO_HW, CMAP_V3_DATA, CMAP_V3_MANIFEST_SHA256, CMAP_V3_PROBE_SHA256, COCO
from stage1b.data import file_sha256
from .coco20k import CocoRows, decode
from .runtime_switch import configure_runtime
from .static_data import make_static_batch
from .v3_model import V3Model
from .v3_regions import SLOTS, TILE_SIZE, _tile_accumulate, _tiles


STRIDE = 4
DEFAULT_IMAGE = 95034
METRICS = (
    ("p", "Foreground p"), ("q", "Selected slot q"),
    ("w", "Slot support p × q"), ("U", "Unresolved U"),
)
PALETTE = np.array(((11, 18, 38), (48, 44, 103), (34, 111, 144),
                    (84, 187, 159), (253, 231, 127)), dtype=np.float32)
COLOR_EXPONENTS = {"p": 1., "q": .5, "w": .5, "U": 1.}


def load_sample(data, manifest, probe, image_id):
    if file_sha256(manifest) != CMAP_V3_MANIFEST_SHA256 or file_sha256(probe) != CMAP_V3_PROBE_SHA256:
        raise ValueError("Growth recorder requires the frozen train20k and probe manifests")
    rows = CocoRows(data, manifest, "train20k")
    probe_rows = json.loads(probe.read_bytes())["splits"]["train20k"]
    chosen = next((row for row in probe_rows if row["image_id"] == image_id), None)
    if chosen is None:
        raise ValueError(f"Image {image_id} is outside the frozen train diagnostic cohort")
    row = next(row for row in rows.rows if row["image_id"] == image_id)
    native = rows.store.bytes(row["file_name"])
    digest = sha256(native).hexdigest()
    if digest != chosen["image_sha256"]:
        raise ValueError(f"Frozen sample JPEG differs at image {image_id}")
    return decode(row, native), digest


def load_checkpoint(path, model, device):
    digest = file_sha256(path)
    index = path.parent.parent / "checkpoints.json"
    verified = False
    if index.is_file():
        listed = [entry for entry in json.loads(index.read_bytes()) if Path(entry["path"]).name == path.name]
        if len(listed) != 1 or listed[0]["sha256"] != digest:
            raise ValueError(f"Checkpoint file differs from the frozen trainer index: {path.name}")
        verified = True
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    arm, step = checkpoint["arm"], checkpoint["step"]
    if arm not in ("OFF", "ON") or step not in (500, 1000):
        raise ValueError(f"Expected a formal V3 endpoint, got {arm} step {step}")
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    return dict(arm=arm, step=step, checkpoint_filename=path.name, checkpoint_sha256=digest,
                checkpoint_sha256_verified_against_index=verified,
                initialization_sha256=checkpoint["initialization_sha256"], weights="current_raw")


@torch.inference_mode()
def capture(model, images, rect, use_mass):
    with torch.autocast(images.device.type, dtype=torch.bfloat16):
        _, all_levels = model(images, rect, use_mass=use_mass, return_details=True)
    row = all_levels[STRIDE]
    valid = row["valid"]
    tiled_valid = _tiles(valid.float()).sum(-2)
    th, tw = tiled_valid.shape[1:3]
    packed = (1, th, tw, 9, SLOTS, 1)
    eligible = _tile_accumulate(tiled_valid.expand(-1, -1, -1, 9 * SLOTS).reshape(packed)) > 0
    phases = []
    for index, step in enumerate(row["rounds"], start=1):
        if not step["refresh"]:
            continue
        p, q, unknown = step["p"].float(), step["q"].float(), step["unknown"].float()
        area = _tile_accumulate(_tiles(p * q).sum(-2).reshape(packed))
        if not bool(torch.stack([v.isfinite().all() for v in (p, q, unknown, area)]).all()):
            raise FloatingPointError("Nonfinite S4 probability or support")
        phases.append(dict(feature_step=index, p=p[0, 0].cpu().numpy(), q_all=q[0].cpu().numpy(),
                           U=unknown[0, 0].cpu().numpy(), active_slots=int(((area > 1e-12) & eligible).sum()),
                           eligible_slots=int(eligible.sum())))
    if [phase["feature_step"] for phase in phases] != [1, 3, 5]:
        raise RuntimeError("Frozen S4 refresh schedule changed")
    return valid[0, 0].cpu().numpy(), phases


def slot_field(q, tile_y, tile_x, slot):
    rows, cols = np.indices(q.shape[1:])
    dy, dx = tile_y - rows // TILE_SIZE, tile_x - cols // TILE_SIZE
    in_window = (abs(dy) <= 1) & (abs(dx) <= 1)
    channel = (((dy + 1) * 3 + (dx + 1)) * SLOTS + slot).clip(0, q.shape[0] - 1)
    return np.where(in_window, q[channel, rows, cols], 0)


def choose_view(target, valid_rect, valid, slot):
    """Locate the same fixed viewing slot at every checkpoint."""
    boxes = target["boxes"].cpu().numpy()
    gt_index = int(np.argmax(np.prod(boxes[:, 2:] - boxes[:, :2], axis=1))) if len(boxes) else None
    focus = boxes[gt_index] if gt_index is not None else np.asarray(valid_rect)
    x, y = (focus[:2] + focus[2:]) / 2
    tile_px = STRIDE * TILE_SIZE
    tile_y, tile_x = int(y // tile_px), int(x // tile_px)
    window = [(tile_x - 1) * tile_px, (tile_y - 1) * tile_px, (tile_x + 2) * tile_px, (tile_y + 2) * tile_px]
    view = [max(0, (tile_x - 2) * tile_px), max(0, (tile_y - 2) * tile_px),
            min(valid.shape[1] * STRIDE, (tile_x + 3) * tile_px),
            min(valid.shape[0] * STRIDE, (tile_y + 3) * tile_px)]
    return dict(stride=STRIDE, tile_y=tile_y, tile_x=tile_x, slot=slot, support_window_xyxy=window,
                view_xyxy=view, selected_gt_index=gt_index,
                selected_gt_xyxy=focus.tolist() if gt_index is not None else None)


def summarize(captures, valid, view):
    summaries = {}
    for arm, phases in captures.items():
        summaries[arm] = []
        for phase in phases:
            phase["q"] = slot_field(phase.pop("q_all"), view["tile_y"], view["tile_x"], view["slot"])
            phase["w"] = phase["p"] * phase["q"]
            summaries[arm].append(dict(
                before_s4_feature_step=phase["feature_step"], foreground_p_mean=float(phase["p"][valid].mean()),
                unresolved_U_mean=float(phase["U"][valid].mean()), eligible_slots=phase["eligible_slots"],
                active_slots=phase["active_slots"], active_slot_fraction=phase["active_slots"] / phase["eligible_slots"],
                selected_slot_support_sum=float(phase["w"][valid].sum()),
                selected_slot_support_max=float(phase["w"][valid].max()),
                selected_slot_positive_cells=int((phase["w"][valid] > 0).sum()),
            ))
    return summaries


def color(values, exponent):
    unit = np.clip(values, 0, 1) ** exponent
    stops = np.linspace(0, 1, len(PALETTE))
    channels = [np.interp(unit, stops, PALETTE[:, k]) for k in range(3)]
    return np.stack(channels, axis=-1).round().astype(np.uint8)


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()


def box_on_image(image, box, frame, *, color, width):
    if box is None:
        return
    l, t, r, b = frame
    sx, sy = image.width / (r - l), image.height / (b - t)
    x0, y0, x1, y1 = box
    ImageDraw.Draw(image).rectangle(((x0 - l) * sx, (y0 - t) * sy, (x1 - l) * sx, (y1 - t) * sy),
                                    outline=color, width=width)


def heatmap(values, valid, exponent, view, size):
    pixels = color(values, exponent)
    pixels[~valid] = (70, 76, 86)
    nearest = Image.Resampling.NEAREST
    image = Image.fromarray(pixels).resize((values.shape[1] * STRIDE, values.shape[0] * STRIDE), nearest)
    image = image.crop(view["view_xyxy"]).resize(size, nearest)
    box_on_image(image, view["support_window_xyxy"], view["view_xyxy"], color="#eaf3f3", width=1)
    return image


def render(captures, original, valid, geometry, view, info, path):
    width, pad, left, column, row_h = 900, 26, 188, 226, 165
    header_h, arm_h = 278, 44 + row_h * len(METRICS)
    canvas = Image.new("RGB", (width, header_h + arm_h * len(captures) + 32), "#eff3f4")
    draw = ImageDraw.Draw(canvas)
    title, body, small, bold = font(28, True), font(15), font(12), font(15, True)
    draw.text((pad, 19), "CMAP V3.0  /  S4 support across refreshes", font=title, fill="#142433")
    draw.text((pad, 59), f"COCO image {info['image_id']}   ·   step {info['step']:,}   ·   current weights", font=body, fill="#425867")
    l, t, r, b = geometry.valid_rect
    ph, pw = geometry.padded_hw
    rgb = Image.fromarray(original)
    registered = Image.new("RGB", (pw, ph), "#464c56")
    registered.paste(rgb.resize((r - l, b - t), Image.Resampling.BILINEAR), (l, t))
    thumb = registered.crop((l, t, r, b))
    thumb.thumbnail((270, 148), Image.Resampling.LANCZOS)
    box_on_image(thumb, view["selected_gt_xyxy"], (l, t, r, b), color="#ffcf6c", width=2)
    box_on_image(thumb, view["view_xyxy"], (l, t, r, b), color="#ddfff6", width=2)
    canvas.paste(thumb, (pad, 96))
    draw.text((pad, 250), "Original RGB with view area", font=small, fill="#425867")
    inset = registered.crop(view["view_xyxy"])
    inset.thumbnail((132, 132), Image.Resampling.NEAREST)
    inset = inset.resize((132, 132), Image.Resampling.NEAREST)
    box_on_image(inset, view["selected_gt_xyxy"], view["view_xyxy"], color="#ffcf6c", width=2)
    box_on_image(inset, view["support_window_xyxy"], view["view_xyxy"], color="#ddfff6", width=2)
    canvas.paste(inset, (310, 96))
    draw.text((310, 237), "Aligned view", font=small, fill="#425867")
    context_x = 465
    for i, line in enumerate((f"Viewing slot ({view['tile_y']}, {view['tile_x']}, {view['slot']})",
                               "White outline   fixed 12 × 12 S4 support window",
                               "Amber outline   reference box for viewing only",
                               "Gray cells   outside valid image",
                               "Each refresh is reused for two feature updates",
                               "Maps show the detector's internal soft support")):
        draw.text((context_x, 100 + i * 23), line, font=body, fill="#294350")

    for arm_index, (arm, phases) in enumerate(captures.items()):
        top = header_h + arm_index * arm_h
        draw.rectangle((pad, top, width - pad, top + arm_h - 7), fill="#ffffff")
        draw.text((pad + 11, top + 9), f"Mass {arm}", font=bold, fill="#142433")
        for col, phase in enumerate(phases):
            x = left + col * column
            draw.text((x + 13, top + 9), f"Refresh {col + 1}  /  before step {phase['feature_step']}",
                      font=body, fill="#142433")
        for row, (name, label) in enumerate(METRICS):
            y = top + 36 + row * row_h
            exponent = COLOR_EXPONENTS[name]
            draw.text((pad + 11, y + 9), label, font=bold, fill="#142433")
            ramp = color(np.tile(np.linspace(0, 1, 117), (9, 1)), exponent)
            canvas.paste(Image.fromarray(ramp), (pad + 11, y + 36))
            draw.text((pad + 11, y + 50), "0", font=small, fill="#425867")
            draw.text((pad + 127, y + 50), "1", font=small, fill="#425867", anchor="rt")
            if exponent != 1.:
                draw.text((pad + 11, y + 68), "Square-root color scale", font=small, fill="#425867")
            for col, phase in enumerate(phases):
                x = left + col * column + 31
                panel = heatmap(phase[name], valid, exponent, view, (152, 152))
                canvas.paste(panel, (x, y))
    canvas.save(path, optimize=True)


def run(args):
    device = torch.device(args.device)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.utils.deterministic.fill_uninitialized_memory = False
    runtime = configure_runtime(True)
    sample, jpeg_sha = load_sample(args.data, args.dataset_manifest, args.probe_manifest, args.image_id)
    original, _ = sample
    images, rect, targets, geometries = make_static_batch([sample], CMAP_COCO_HW, device, augment=False)
    model = V3Model()
    checkpoints, captures = {}, {}
    valid = None
    for path in args.checkpoint:
        metadata = load_checkpoint(path, model, device)
        arm = metadata["arm"]
        if arm in checkpoints:
            raise ValueError(f"More than one checkpoint supplied for arm {arm}")
        if checkpoints:
            first = next(iter(checkpoints.values()))
            if metadata["step"] != first["step"] or metadata["initialization_sha256"] != first["initialization_sha256"]:
                raise ValueError("Paired growth images require the same step and initialization")
        mask, phases = capture(model, images, rect, use_mass=arm == "ON")
        if valid is not None and not np.array_equal(valid, mask):
            raise ValueError("The two arms used different valid S4 geometry")
        valid, checkpoints[arm], captures[arm] = mask, metadata, phases
    captures = dict(sorted(captures.items()))
    geometry = geometries[0]
    view = choose_view(targets[0], geometry.valid_rect, valid, args.slot)
    summaries = summarize(captures, valid, view)
    report = dict(
        status="complete", image_id=args.image_id, input_jpeg_sha256=jpeg_sha,
        model_input_float32_sha256=sha256(images.cpu().contiguous().numpy().tobytes()).hexdigest(),
        input_canvas_hw=list(geometry.padded_hw), input_valid_rect=list(geometry.valid_rect), valid_s4_cells=int(valid.sum()),
        checkpoints=checkpoints, step=next(iter(checkpoints.values()))["step"], device=str(device),
        precision="BF16 autocast; FP32 state capture", runtime=runtime, slot_view=view, refreshes=summaries,
        display_color_range=[0, 1], display_color_exponents=COLOR_EXPONENTS,
        definitions=dict(
            p="Foreground probability", q="Conditional ownership probability for the displayed fixed slot",
            w="Slot support p*q", U="Conditional unresolved support probability",
            active="Area=sum(p*q)>1e-12; eligible slot has at least one valid cell in its fixed support window",
            slot_choice="After forward, use the largest legal reference box center to locate the display tile (valid-image center if absent), with a fixed slot index. The reference box is used only for display.",
            schedule="Three S4 refreshes directly from the backbone, before feature steps 1, 3, and 5. Refresh 3 uses the top-down context.",
            display="Nearest-neighbor S4 cells with a fixed 0–1 scale across arms, refreshes and checkpoints. The q and p*q colors follow a square-root transform to resolve small values.",
        ),
    )
    args.out.mkdir(parents=True, exist_ok=False)
    render(captures, original, valid, geometry, view, report, args.out / "growth.png")
    (args.out / "growth.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, action="append")
    parser.add_argument("--data", type=Path, default=COCO)
    parser.add_argument("--dataset-manifest", type=Path, default=CMAP_V3_DATA / "dataset_manifest.json")
    parser.add_argument("--probe-manifest", type=Path, default=CMAP_V3_DATA / "probe_images.json")
    parser.add_argument("--image-id", type=int, default=DEFAULT_IMAGE)
    parser.add_argument("--slot", type=int, choices=range(SLOTS), default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(args.checkpoint) > 2:
        parser.error("Pass one checkpoint or a paired ON/OFF endpoint")
    run(args)


if __name__ == "__main__":
    main()
