"""Prepare clean reference poses for the repaint round-trip.

Runs under the system Python (Painter's interpreter has no numpy/PIL). Takes the
three raw viewport captures plus the pose metadata that `substance_projector.py`
recorded, and produces:

* `mask_<pose>.png`  - 1024x1024 grayscale silhouette, exactly in the camera frame
* `clean_<pose>.png` - 1024x1024 on neutral dark grey, exploded pieces erased
* `session.json`     - scene/model bounds, camera specs, per-pose subject boxes
* `turnaround_<stamp>.png` on the Desktop - Front | Left | Back contact sheet

The exploded duplicate (`body_low`, `Cube.002`) and any detached fragment are
removed here, so the image the user sends for the repaint shows only the assembled dog.

    python pose_prep.py <param.json>
"""

import json
import os
import sys
import time

import numpy as np
from PIL import Image

BG_GREY = (36, 36, 36)
DIVIDER_GREY = (110, 115, 125)
FG_THRESHOLD = 22
DOWNSAMPLE = 4
DILATE_ITERS = 2
CENTRE = (512, 512)
MIN_BORDER = 24
# Poses that get their own reference. Only the ones actually CAPTURED end up in clean_by_pose,
# and build_sheet packs whatever it finds - so this list is a preference order, not a demand.
# It used to name the two pitched poses unconditionally, which is why the contact sheet came
# out with five panels even after capture was reduced to three.
ORDER = ("view000", "view090", "view180", "view000up", "view000down")
# The side view gives the cleanest height measurement for self-calibration.
CALIBRATION_POSE = "view090"


def border_background(rgb):
    """Background colour from the image border only.

    The median over the *whole* image classifies the model as background once the
    model fills more than half the frame, which punches holes in the body.
    """
    edges = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]], axis=0)
    return np.median(edges, axis=0)


def foreground_mask(rgb, bg):
    diff = np.abs(rgb.astype(np.int16) - bg.astype(np.int16)).sum(axis=2)
    return diff > FG_THRESHOLD


def _dilate(mask, iterations):
    out = mask.copy()
    for _ in range(iterations):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


def _components(mask):
    """Label connected blobs on a downsampled grid, largest-first."""
    h, w = mask.shape
    sh, sw = h // DOWNSAMPLE, w // DOWNSAMPLE
    small = mask[: sh * DOWNSAMPLE, : sw * DOWNSAMPLE]
    small = small.reshape(sh, DOWNSAMPLE, sw, DOWNSAMPLE).any(axis=(1, 3))
    small = _dilate(small, DILATE_ITERS)

    labels = np.zeros((sh, sw), dtype=np.int32)
    blobs = []
    for sy in range(sh):
        row = small[sy]
        for sx in range(sw):
            if not row[sx] or labels[sy, sx]:
                continue
            bid = len(blobs) + 1
            stack = [(sy, sx)]
            labels[sy, sx] = bid
            area = 0
            x0 = y0 = 10 ** 9
            x1 = y1 = -1
            while stack:
                cy, cx = stack.pop()
                area += 1
                x0 = min(x0, cx)
                x1 = max(x1, cx)
                y0 = min(y0, cy)
                y1 = max(y1, cy)
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < sh and 0 <= nx < sw:
                        if small[ny, nx] and not labels[ny, nx]:
                            labels[ny, nx] = bid
                            stack.append((ny, nx))
            blobs.append({
                "id": bid, "area": area,
                "box": (x0, y0, x1, y1),
                "cx": (x0 + x1) / 2.0, "cy": (y0 + y1) / 2.0,
            })

    blobs.sort(key=lambda b: -b["area"])
    return labels, blobs, (sh, sw)


def pick_model_blob(mask):
    """Choose the blob that is the assembled model.

    `Body_Body` is centred in the frame because the camera aims at the model centre,
    so the right blob is the large one covering the image centre - not simply the
    largest, which can be a detached fragment cluster.

    The centre must be derived from the mask's own size: captures may be 512 px or
    1024 px, and a hard-coded 512 assumed the larger frame and picked a fragment.
    """
    labels, blobs, (sh, sw) = _components(mask)
    if not blobs:
        return None, labels, (sh, sw)

    cxs, cys = sw / 2.0, sh / 2.0
    centre_hit = [b for b in blobs
                  if b["box"][0] <= cxs <= b["box"][2] and b["box"][1] <= cys <= b["box"][3]]
    if centre_hit:
        return max(centre_hit, key=lambda b: b["area"]), labels, (sh, sw)

    # Nothing covers the exact centre: fall back to the largest blob rather than the
    # nearest one, because a fragment can sit closer to the middle than the body does.
    return blobs[0], labels, (sh, sw)


def math_hypot(a, b):
    return (a * a + b * b) ** 0.5


def isolate(rgb):
    """Return (full-res subject mask, clean RGB on BG_GREY, ref_box)."""
    bg = border_background(rgb)
    fg = foreground_mask(rgb, bg)

    blob, labels, (sh, sw) = pick_model_blob(fg)
    if blob is None:
        return fg, rgb.copy(), [0, 0, rgb.shape[1], rgb.shape[0]]

    keep_small = labels == blob["id"]
    up = np.repeat(np.repeat(keep_small, DOWNSAMPLE, axis=0), DOWNSAMPLE, axis=1)
    h, w = fg.shape
    subject = np.zeros((h, w), dtype=bool)
    subject[: up.shape[0], : up.shape[1]] = up & fg[: up.shape[0], : up.shape[1]]

    ys, xs = np.nonzero(subject)
    if not len(xs):
        return subject, rgb.copy(), [0, 0, w, h]
    ref_box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]

    clean = rgb.copy()
    clean[~subject] = BG_GREY
    return subject, clean, ref_box


SHEET_W = 2560
SHEET_H = 1440
SHEET_SIDE_MARGIN = 80
SHEET_GUTTER = 96
SHEET_MAX_H_FRAC = 0.84


def _build_turnaround_sheet(poses, clean_by_pose, ref_boxes, out_path):
    """Three views, all scaled to one height, packed into 2560x1440 with clean gutters.

    The subjects are cropped to their ref_box (dead air removed) and resized so every one is
    exactly `target_h` tall. Equal heights are the point: it puts the same features on the
    same scanlines, which is what keeps a marking or a collar at a consistent position when a
    generator repaints all three panels.

    Crops come from clean_by_pose, which is already background-subtracted, so pasting onto the
    flat grey sheet needs no matting.
    """
    crops = []
    aspect_sum = 0.0
    for pose in poses:
        x0, y0, x1, y1 = ref_boxes[pose]
        img = clean_by_pose[pose]
        x0 = max(0, min(int(x0), img.shape[1] - 1))
        x1 = max(x0 + 1, min(int(x1), img.shape[1]))
        y0 = max(0, min(int(y0), img.shape[0] - 1))
        y1 = max(y0 + 1, min(int(y1), img.shape[0]))
        crop = img[y0:y1, x0:x1]
        aspect_sum += crop.shape[1] / float(max(crop.shape[0], 1))
        crops.append(crop)

    usable_w = SHEET_W - 2 * SHEET_SIDE_MARGIN - SHEET_GUTTER * (len(crops) - 1)
    max_h = int(round(SHEET_H * SHEET_MAX_H_FRAC))
    target_h = min(max_h, int(round(usable_w / max(aspect_sum, 1e-6))))
    target_h = max(1, target_h)

    sized = []
    for crop in crops:
        w = max(1, int(round(crop.shape[1] * (target_h / float(max(crop.shape[0], 1))))))
        sized.append(np.asarray(Image.fromarray(crop, "RGB").resize(
            (w, target_h), Image.LANCZOS)))

    block_w = sum(s.shape[1] for s in sized) + SHEET_GUTTER * (len(sized) - 1)
    x = (SHEET_W - block_w) // 2
    y = (SHEET_H - target_h) // 2

    sheet = Image.new("RGB", (SHEET_W, SHEET_H), BG_GREY)
    for s in sized:
        sheet.paste(Image.fromarray(s, "RGB"), (x, y))
        x += s.shape[1] + SHEET_GUTTER

    sheet.save(out_path, "PNG")
    return sheet.size


def build_sheet(clean_by_pose, out_path, ref_boxes=None):
    """Pack the poses into one contact sheet.

    Three poses get a dedicated 16:9 turnaround sheet: every subject is scaled to the SAME
    pixel height and packed tightly, so ear tips, eyes and paws sit on identical horizontal
    scanlines across Front | Left | Back. That matters because uneven panel heights are
    exactly what makes a generator put a collar at different rows in each view.

    Two measured reasons for the shape:
      * 16:9 is a native ratio for image models; 3:1 is not, so a 3:1 sheet invites a silent
        ratio fallback.
      * Three square 1024 cells waste most of the frame. Packing tight raises the front view
        from 578 px to ~852 px tall on this model, so the face gets ~2.2x the pixels.

    No full-height divider bars: a tail that comes within a few pixels of one fuses with it in
    artwork_box(). The gutters alone separate the figures. Older sheets that DO carry dividers
    are still handled, by the divider guard in align_views._figure_bands.

    Other pose counts keep the original grid, which the divider guard also covers.
    """
    poses = [p for p in ORDER if p in clean_by_pose] + \
            [p for p in clean_by_pose if p not in ORDER]
    count = len(poses)

    if count == 3 and ref_boxes:
        return _build_turnaround_sheet(poses, clean_by_pose, ref_boxes, out_path)

    # Every pose in ONE row. A 4x2 grid for five poses leaves three empty black cells,
    # and an image model fills empty cells with invented content - which the panel
    # splitter then reads as a real view. A single row has no spare cells.
    if count <= 5:
        cell_w = 1024 if count <= 3 else 512
        cell_h = 1024
        cols, rows = max(1, count), 1
    else:
        cell_w = cell_h = 512
        cols, rows = 4, 2

    sheet = Image.new("RGB", (cell_w * cols, cell_h * rows), BG_GREY)

    for index, pose in enumerate(poses):
        panel = Image.fromarray(clean_by_pose[pose], "RGB").resize(
            (cell_w, cell_h), Image.LANCZOS)
        col = index % cols
        row = index // cols
        sheet.paste(panel, (col * cell_w, row * cell_h))

    draw = ImageDraw(sheet)
    # Divider bars between columns and between rows, so the repaint keeps the panels apart.
    for col in range(1, cols):
        x = col * cell_w - 3
        draw.rectangle([x, 0, x + 5, sheet.height - 1], fill=DIVIDER_GREY)
    for row in range(1, rows):
        y = row * cell_h - 3
        draw.rectangle([0, y, sheet.width - 1, y + 5], fill=DIVIDER_GREY)

    sheet.save(out_path, "PNG")
    return sheet.size


def ImageDraw(image):
    from PIL import ImageDraw as _ID
    return _ID.Draw(image)


def main():
    param_path = sys.argv[1]
    with open(param_path, "r", encoding="utf-8") as fh:
        param = json.load(fh)

    out_dir = param["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    session = {
        "project_uuid": param.get("project_uuid"),
        "scene_center": param["scene_center"],
        "scene_radius": param["scene_radius"],
        "model_center": param["model_center"],
        "model_size": param["model_size"],
        "baked_group": param.get("baked_group"),
        "sheet_mode": True,
        # Only the poses that were actually CAPTURED. Writing all of ORDER here made the
        # session claim five panels no matter how many views were shot, so align_views tried
        # split_sheet(rgb, 5) on a 3-panel sheet - which fails, degrades to single_view, and
        # leaves the other poses unaligned.
        "panel_order": [p for p in ORDER if p in param["raw"]],
        "poses": {},
    }

    clean_by_pose = {}
    margins_ok = True
    # Trust the session's own pose list, so the plugin can change the angle set
    # without this file going stale.
    for pose in [p for p in ORDER if p in param["raw"]] or list(param["raw"]):
        raw = np.asarray(Image.open(param["raw"][pose]).convert("RGB"))
        subject, clean, ref_box = isolate(raw)

        mask_path = os.path.join(out_dir, "mask_%s.png" % pose)
        Image.fromarray((subject * 255).astype(np.uint8), "L").save(mask_path)

        clean_path = os.path.join(out_dir, "clean_%s.png" % pose)
        Image.fromarray(clean, "RGB").save(clean_path)

        rx0, ry0, rx1, ry1 = ref_box
        if rx0 < MIN_BORDER or rx1 > 1024 - MIN_BORDER:
            margins_ok = False

        entry = dict(param["poses"][pose])
        entry["ref_box"] = ref_box
        entry["mask"] = mask_path
        entry["clean"] = clean_path
        session["poses"][pose] = entry
        clean_by_pose[pose] = clean

    # Calibrate the projected span PER POSE from that pose's own rendered height.
    #
    # An earlier version measured one pose and wrote that span into every pose. That is only
    # valid if all poses frame the subject identically, and they do not: the three raw
    # captures measured subject heights of 577, 651 and 667 px, implying spans of 230.31,
    # 204.13 and 199.24. Sharing one value made view000 project 12.9% too small, which put
    # the painted eyes on the cheeks and pushed grey shards out to the temples.
    model_h = float(param["model_size"][1])
    spans = {}
    for pose in list(session["poses"]):
        box = session["poses"][pose]["ref_box"]
        px_h = float(max(1, box[3] - box[1]))
        span = model_h * 1024.0 / px_h
        session["poses"][pose]["W_world"] = span
        session["poses"][pose]["H_world"] = span
        spans[pose] = span

    # Keep a single value for backwards compatibility and reporting, but it is no longer what
    # the projection uses.
    ref_pose = CALIBRATION_POSE if CALIBRATION_POSE in session["poses"] \
        else sorted(session["poses"])[0]
    session["actual_span"] = spans[ref_pose]
    session["calibration_pose"] = ref_pose
    session["per_pose_span"] = spans

    session["panel_margin_ok"] = margins_ok

    stamp = time.strftime("%Y%m%d_%H%M%S")
    desktop = param["desktop_dir"]
    os.makedirs(desktop, exist_ok=True)
    sheet_path = os.path.join(desktop, "turnaround_%s.png" % stamp)
    build_sheet(clean_by_pose, sheet_path,
                ref_boxes={p: session["poses"][p]["ref_box"] for p in clean_by_pose})

    session["contact_sheet"] = sheet_path
    session_path = os.path.join(out_dir, "session.json")
    with open(session_path, "w", encoding="utf-8") as fh:
        json.dump(session, fh, indent=2)

    print(json.dumps({
        "session": session_path,
        "contact_sheet": sheet_path,
        "panel_margin_ok": margins_ok,
        # Only the poses that were actually captured. Iterating ORDER blindly raised
        # KeyError('view000up') as soon as capture was reduced to the three level views.
        "ref_boxes": {p: session["poses"][p]["ref_box"] for p in ORDER
                      if p in session["poses"]},
    }, indent=2))


if __name__ == "__main__":
    main()
