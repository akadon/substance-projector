"""Align a returned image onto the reference silhouettes.

Runs under the system Python. Takes the dropped file(s) plus the `session.json`
that `pose_prep.py` wrote, and produces one RGBA image per view on a 3072x3072
full-camera-frame canvas:

* `aligned_front.png` / `aligned_left.png` / `aligned_back.png`
* `aligned_right.png` - mirror of left, so the right flank needs no extra capture

Handles three input shapes: a Front|Left|Back contact sheet, several single files,
or one single view. The artwork's subject is warped onto the reference subject box,
background halos are filled by edge bleed, and the alpha is the reference silhouette
so the projection is bounded by the 3D mesh rather than by the artwork's contour.

    python align_views.py <param.json>
"""

import json
import os
import sys

import numpy as np
from PIL import Image, ImageOps

import pose_prep as pp
# Share the exact rotation convention the shape renderer used, so a panel frame can be mapped
# into the session's projection without the two drifting apart.
from per_set_render import rotation

# Resolution multiplier over the 1024 reference render.
#
# 3 was chosen when the worry was downsampling the artwork; measurement says the opposite
# is true. The artwork's front-panel subject is only ~406x681 px, so DETAIL=3 blows it up
# to 1182x2004 - nearly 3x, which invents no detail and costs ~7 s per align in
# LANCZOS resizes, edge bleeding and alpha dilation over a 3072-square canvas.
# DETAIL=2 still upsamples 1.9x and halves the work; the 2048 atlas cannot use more.
DETAIL = 2
CANVAS = 1024 * DETAIL

# Maximum allowed differential stretch between the two axes when fitting an artwork view onto
# the reference silhouette. Kept only for the legacy bbox path; the shipped path is now the
# isotropic IoU solver below, which locks sx == sy by construction.
ASPECT_TOLERANCE = 0.08
BG_MATCH_THRESHOLD = 32
ALPHA_DILATE = 4

# Refuse to trust an IoU fit below this; an extremely stylised crop falls back to a plain
# height match centred on ref_box.
MIN_TRUSTED_IOU = 0.45


# --------------------------------------------------------------- sheet split
def _figure_bands(rgb, expect):
    """Column bands that each hold one figure, found from empty gutters.

    The image model returns a 3:1 sheet but does not space the figures at exact thirds - on a
    measured example the three dogs sat at x 403-806, 1268-2341 and 2751-3213. Cutting
    at w/3 sliced through two of them. So locate real content bands and split at the
    midpoint of the empty gutter between them.
    """
    h, w, _ = rgb.shape
    bg = pp.border_background(rgb)
    fg = np.abs(rgb.astype(np.int16) - bg.astype(np.int16)).sum(axis=2) > 28
    col_occ = fg.mean(axis=0)

    present = col_occ > 0.012

    # Suppress full-height vertical divider bars before splitting.
    #
    # Older sheets drew a 6 px divider between panels. A tail that comes within ~17 px of one
    # then fuses the bar with the character, because the bar is background-coloured only along
    # its own column - the merged band spans both and the split lands in the wrong place. A
    # real figure is never almost entirely foreground in a run only a few pixels wide, so any
    # narrow run that is >90% occupied is a bar, not a subject.
    bar_max_w = max(16, w // 150)
    x = 0
    while x < w:
        if not present[x]:
            x += 1
            continue
        run_end = x
        while run_end + 1 < w and present[run_end + 1]:
            run_end += 1
        run_w = run_end - x + 1
        if run_w <= bar_max_w and col_occ[x:run_end + 1].mean() > 0.90:
            present[x:run_end + 1] = False
        x = run_end + 1

    runs = []
    start = None
    for x in range(w):
        if present[x] and start is None:
            start = x
        elif not present[x] and start is not None:
            runs.append([start, x - 1])
            start = None
    if start is not None:
        runs.append([start, w - 1])

    if not runs:
        return None

    # Join bands separated by only a hairline gap (a thin divider bar inside a figure).
    #
    # The gap has to be smaller than any real gutter, or two neighbouring figures get fused
    # and the count drops below `expect` - at which point this returns None and EVERY pose
    # silently receives the whole sheet instead of its panel. Measured on a real 5-panel
    # sheet: the gutters were 31, 61, 149 and 257 px wide. A 40 px threshold swallowed the
    # 31 px one, merged panels 1+2, and produced 4 bands for 5 figures.
    gap_limit = max(12, min(40, w // 120))
    merged = []
    for run in runs:
        if merged and run[0] - merged[-1][1] < gap_limit:
            merged[-1][1] = run[1]
        else:
            merged.append(run)

    if len(merged) < expect:
        # Not separable by content - fall back to equal cells.
        return None

    # Keep the widest `expect` bands and put them back in left-to-right order.
    widest = sorted(merged, key=lambda r: r[1] - r[0], reverse=True)[:expect]
    widest.sort(key=lambda r: r[0])
    return widest


def split_sheet(rgb, expect):
    """Split a contact sheet into `expect` panels, or None if it is not a sheet.

    Handles a single row of panels (the three-view turnaround) and a 4x2 grid (the
    eight-view turnaround). Panels come from the figures' actual column bands, not
    from equal divisions, because the model's spacing is uneven.
    """
    h, w, _ = rgb.shape
    aspect = w / float(max(h, 1))

    # A wide sheet is always ONE row, however many panels it holds. The old rule forced two
    # rows whenever expect > 4 and the aspect was under 3.0, so a 5-panel single-row sheet
    # (2560x1024, aspect 2.5) was cut into 4x2 cells that matched nothing - the split
    # returned no panels at all and every pose silently kept its previous artwork.
    rows = 2 if (expect > 5 and aspect < 3.0) else 1

    if rows == 1 and aspect < 1.45:
        return None
    if rows == 2 and aspect < 1.5:
        return None

    panels = []

    if rows == 1:
        bands = _figure_bands(rgb, expect)
        if bands is not None:
            # Split at the midpoint of each gutter, so no figure is cut.
            splits = [0]
            for i in range(len(bands) - 1):
                splits.append((bands[i][1] + bands[i + 1][0]) // 2)
            splits.append(w)
            for i in range(len(bands)):
                x0, x1 = splits[i], splits[i + 1]
                if x1 - x0 < 8:
                    return None
                panels.append(rgb[:, x0:x1])
        else:
            # NO GUTTERS -> EQUAL CELLS, never "give up".
            #
            # Returning None here used to fall through to single_view, which handed the WHOLE
            # 3-panel sheet to every pose. Measured on a real sheet: each panel was drawn on its
            # own lighter rectangle with no empty gutter between them, so band detection found
            # nothing, and the result was 58% of the front view's alpha being dark background
            # baked straight onto the model.
            #
            # A model that draws panel boxes still lays them out evenly, so equal cells are the
            # correct fallback. Worse framing is recoverable; projecting three dogs into one
            # pose is not.
            cell_w = w // expect
            if cell_w < 8:
                return None
            for i in range(expect):
                # Inset a little to drop the panel border line the model may draw.
                inset = max(1, cell_w // 80)
                panels.append(rgb[:, i * cell_w + inset:(i + 1) * cell_w - inset])
    else:
        cols = max(1, expect // rows)
        cell_w = w // cols
        cell_h = h // rows
        for row in range(rows):
            for col in range(cols):
                x0 = col * cell_w
                y0 = row * cell_h
                inset = max(2, cell_w // 100)
                panels.append(rgb[y0 + inset:y0 + cell_h - inset,
                                  x0 + inset:x0 + cell_w - inset])

    return panels if len(panels) == expect else None


# ------------------------------------------------------- artwork subject mask
def background_colours(rgb):
    """Every colour that counts as background, not just the border.

    Most image models return a sheet with TWO background tones: a dark outer frame and a
    lighter plate drawn inside each panel. Taking only the border colour classified the inner
    plate as subject, so it was kept as artwork and baked onto the model - measured as 61.8% of
    the front view's alpha being near-black, which is what turned the body dark.

    Returns the border colour plus any second flat tone that covers a large share of the image
    and is close enough in luminance to be a plate rather than fur. Both are then treated as
    background by the flood fill and by the plate strip.
    """
    border = pp.border_background(rgb).astype(np.int16)
    flat = rgb.reshape(-1, 3).astype(np.int16)
    # Quantise so antialiasing and compression noise land in the same bucket.
    key = (flat // 8).astype(np.int64)
    packed = key[:, 0] * 1024 + key[:, 1] * 32 + key[:, 2]
    counts = np.bincount(packed)
    if counts.size == 0:
        return [border]
    order = np.argsort(counts)[::-1][:6]
    out = [border]
    total = float(flat.shape[0])
    for bin_id in order:
        share = counts[bin_id] / total
        if share < 0.06:
            continue
        members = flat[packed == bin_id]
        if members.size == 0:
            continue
        colour = members.mean(axis=0)
        lum = float(colour.mean())
        # Plates are dark and desaturated. A saturated or bright tone is fur, not background.
        sat = float(colour.max() - colour.min())
        if lum > 135 or sat > 42:
            continue
        if any(np.abs(colour - c).sum() < 30 for c in out):
            continue
        out.append(colour.astype(np.int16))
        if len(out) >= 3:
            break
    return out


def flood_background(rgb):
    """Mask of pixels reachable from the border through background-like colour.

    White fur inside the body must never be classified as a white background, so
    reachability - not colour similarity alone - decides what is background.
    """
    colours = background_colours(rgb)
    close = np.zeros(rgb.shape[:2], dtype=bool)
    for bg in colours:
        close |= np.abs(rgb.astype(np.int16) - bg.astype(np.int16)).sum(axis=2) \
            <= BG_MATCH_THRESHOLD

    h, w = close.shape
    scale = 4
    sh, sw = h // scale, w // scale
    small = close[: sh * scale, : sw * scale]
    small = small.reshape(sh, scale, sw, scale).all(axis=(1, 3))

    reach = np.zeros((sh, sw), dtype=bool)
    reach[0, :] = small[0, :]
    reach[-1, :] = small[-1, :]
    reach[:, 0] = small[:, 0]
    reach[:, -1] = small[:, -1]

    while True:
        grown = reach.copy()
        grown[1:, :] |= reach[:-1, :]
        grown[:-1, :] |= reach[1:, :]
        grown[:, 1:] |= reach[:, :-1]
        grown[:, :-1] |= reach[:, 1:]
        grown &= small
        if np.array_equal(grown, reach):
            break
        reach = grown

    up = np.repeat(np.repeat(reach, scale, axis=0), scale, axis=1)
    full = np.zeros((h, w), dtype=bool)
    full[: up.shape[0], : up.shape[1]] = up
    return full & close


def artwork_box(rgb):
    """Subject mask (border-flood + near-black) reduced to its main island, plus bbox.

    The image model returns its art on a pure black background. Flooding from the border is
    not enough on its own: black wedges enclosed by the silhouette - between the
    legs, under the tail, in the crook of an elbow - are unreachable from the edge
    and would be kept as "subject", then restored as true black and paint the model
    black. Anything essentially black is therefore background too. The design's own
    dark navy sums to ~80, well clear of the 30 threshold, so it survives.
    """
    bg = flood_background(rgb)
    # Do NOT use the border colour as a background test HERE.
    #
    # This runs on the raw artwork, before any registration, so there is no reference
    # silhouette to gate it. On a charcoal plate (#242424 or the renderer's #3A3A3A) every
    # black cheetah spot, the nose, the paw pads and the tear stripes all match the plate
    # colour, so they were classified as background - bleed_edges then overpainted them with
    # the surrounding tan, and spots wider than the alpha dilation came out as holes. Dark
    # markings have to survive this stage.
    #
    # Enclosed plate-coloured gaps are stripped later, in align_view, where the registered
    # reference mask is available to say which pixels are outside the model.
    near_black = rgb.astype(np.int16).sum(axis=2) < 30
    subject = ~bg & ~near_black

    labels, blobs, (sh, sw) = pp._components(subject)
    if not blobs:
        return subject, [0, 0, rgb.shape[1], rgb.shape[0]]

    # Keep EVERY substantial blob, not just the largest. `max(blobs)` deleted legitimately
    # disconnected parts of a set: the Fluff sheet is a ruff PLUS separate ankle tufts and a
    # tail/hip cluster, so keeping only the biggest island threw away most of the artwork and
    # the projection had nothing to paint those surfaces with.
    #
    # The floor is relative to the largest blob (so a genuinely small set still works) with an
    # absolute speck floor, which drops antialiasing noise without dropping real pieces.
    biggest = max(b["area"] for b in blobs)
    min_area = max(16, int(biggest * 0.02))
    keep_ids = {b["id"] for b in blobs if b["area"] >= min_area}

    mask = np.isin(labels, list(keep_ids))
    keep = np.repeat(np.repeat(mask, pp.DOWNSAMPLE, axis=0),
                     pp.DOWNSAMPLE, axis=1)
    kept = np.zeros_like(subject)
    kept[: keep.shape[0], : keep.shape[1]] = keep & subject[: keep.shape[0], : keep.shape[1]]

    ys, xs = np.nonzero(kept)
    if not len(xs):
        return kept, [0, 0, rgb.shape[1], rgb.shape[0]]
    return kept, [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


# ------------------------------------------------------------------ edge bleed
# Painter's viewport background, measured on the raw captures: every corner reads exactly
# (36,36,36) and 85.8% of pixels sit at that value. Background fill must match it so the
# padding is invisible under the alpha and merges with the render.
SCENE_BG = 36.0


def shift_bounded(a, dy, dx):
    h, w = a.shape[:2]
    out = np.zeros_like(a)
    dy0, dy1 = max(0, dy), min(h, h + dy)
    dx0, dx1 = max(0, dx), min(w, w + dx)
    if dy0 >= dy1 or dx0 >= dx1:
        return out
    out[dy0:dy1, dx0:dx1] = a[dy0 - dy:dy1 - dy, dx0 - dx:dx1 - dx]
    return out


def bleed_edges(rgb, subject, radius=48):
    """Extend artwork colour a bounded distance past the silhouette.

    The artwork's contour routinely sits a few pixels inside or outside the 3D
    silhouette. Without any bleed the projection shows a light or dark rim at every
    model edge, and pixels left pure black blackened the hind paws where the reference
    silhouette extended past the drawing.

    The reach is BOUNDED on purpose. An earlier version iterated until every pixel held
    colour, which flooded the entire canvas outward from the subject: the result was
    long horizontal streaks across the background, and subject colour bleeding
    arbitrarily far from where it belonged. Anything beyond `radius` is filled with the
    subject's median colour instead - neutral, never black, never a streak.

    `radius` is in full-resolution pixels and is generous for a silhouette mismatch
    (the observed misalignment is single-digit pixels).
    """
    h, w = subject.shape
    scale = 4
    sh, sw = max(1, h // scale), max(1, w // scale)

    small_rgb = np.asarray(
        Image.fromarray(rgb, "RGB").resize((sw, sh), Image.BOX)).astype(np.float32)
    small_mask = np.asarray(
        Image.fromarray((subject * 255).astype(np.uint8), "L").resize(
            (sw, sh), Image.BOX)) > 64

    col = small_rgb * small_mask[..., None]
    filled = small_mask.copy()

    # Everything beyond the bleed gets the SCENE background, not the subject's colour.
    # Using the subject median painted the whole canvas pale grey and left a stair-stepped
    # halo at the silhouette; the background must stay dark so it is invisible under the
    # alpha and indistinguishable from the render it sits on.
    background = np.array([SCENE_BG, SCENE_BG, SCENE_BG], dtype=np.float32)

    passes = max(1, int(round(radius / float(scale))))
    for _ in range(passes):
        acc = np.zeros_like(col)
        cnt = np.zeros(filled.shape, dtype=np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            wgt = shift_bounded(filled.astype(np.float32), dy, dx)
            acc += shift_bounded(col, dy, dx) * wgt[..., None]
            cnt += wgt
        todo = (~filled) & (cnt > 0)
        if not todo.any():
            break
        col[todo] = acc[todo] / cnt[todo][..., None]
        filled[todo] = True

    # Whatever the bounded bleed did not reach gets the neutral fill, so no pixel is
    # black and no colour is stretched across the background.
    remaining = ~filled
    if remaining.any():
        col[remaining] = background

    # The bleed grows on a coarse grid, so handing the cut straight to LANCZOS leaves a
    # visible stair-stepped halo at the silhouette. One 3x3 box blur at this scale smooths
    # the step into a soft ramp; it is far cheaper than bleeding at full resolution.
    for _ in range(2):
        acc = np.zeros_like(col)
        for dy, dx in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            acc += shift_bounded(col, dy, dx)
        col = acc / 5.0

    grown = np.asarray(Image.fromarray(
        np.clip(col, 0, 255).astype(np.uint8), "RGB").resize((w, h), Image.LANCZOS))

    # A 16-pass smoothing sweep used to run here over the whole canvas, recomputing
    # `dilate_mask` every iteration. It cost ~1 s per view at 2048 square - the single
    # biggest item in the align stage - and its benefit is invisible: the coarse fill is
    # already smooth because it grows outward from the artwork, and fast_apply dilates
    # again before baking. Dropped.
    out = np.clip(grown, 0, 255).astype(np.uint8)
    out[subject] = rgb[subject]
    return out, np.ones_like(subject)


def dilate_mask(mask, iterations):
    out = mask.copy()
    for _ in range(iterations):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


def erode_mask(mask, iterations):
    """Shrink a mask. De Morgan of dilate_mask, so the two always stay consistent."""
    return ~dilate_mask(~mask, iterations)


# ------------------------------------------------------------------- alignment
def _mask_at(mask, w, h):
    """Resize a boolean mask to (w, h) and threshold back to bool."""
    w = max(1, int(w))
    h = max(1, int(h))
    if mask.shape == (h, w):
        return mask
    img = Image.fromarray((mask.astype(np.uint8) * 255), "L").resize((w, h), Image.BILINEAR)
    return np.asarray(img) > 127


def paste_clipped(canvas, patch, px, py):
    """Paste `patch` at (px, py), clipping any part that falls outside the canvas.

    Returns the slice of the canvas that was actually written, as (y0, y1, x0, x1), or None
    if nothing landed. Needed because the isotropic fit is allowed to extend slightly beyond
    ref_box - a wider cheek tuft should land on the canvas, not force the whole subject to
    shrink to stay inside a box.
    """
    ch, cw = canvas.shape[:2]
    ph, pw = patch.shape[:2]
    y0, x0 = py, px
    y1, x1 = py + ph, px + pw
    sy0, sx0 = max(0, y0), max(0, x0)
    sy1, sx1 = min(ch, y1), min(cw, x1)
    if sy1 <= sy0 or sx1 <= sx0:
        return None
    dy0, dx0 = sy0 - y0, sx0 - x0
    patch_part = patch[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)]
    canvas[sy0:sy1, sx0:sx1] = patch_part
    return (sy0, sy1, sx0, sx1)


def solve_isotropic_iou(art_mask, ref_mask, ref_box, ds=4):
    """Fit the artwork silhouette to the reference silhouette with ONE uniform scale.

    Returns (scale, px, py, iou) in reference-pixel units.

    Why not bbox fitting: stretching art_box onto ref_box scales the axes independently, so a
    generator that draws wider cheek fluff squashes the face. An earlier fix clamped the
    ratio and letterboxed, which traded squashing for *shrinking the whole subject vertically*
    - measured 10.7% shorter at +10% width and 16.7% at +18%, which pulls eyes and paws off
    the mesh. Both are wrong because both derive the scale from the bbox extremes.

    What works: score by silhouette INTERSECTION-OVER-UNION against one isotropic scale plus a
    translation. The scale is then a property of the whole outline rather than of whichever
    two pixels happen to stick out furthest, so added fur widens the subject without changing
    its scale. sx == sy by construction, so aspect distortion is exactly zero.

    The translation search is a cross-correlation, done with rfft2 because that evaluates every
    shift at once: 32 scales at 256² plus one 1024² pass costs ~0.1 s, where testing the same
    shifts directly would be tens of millions of operations per scale.
    """
    H, W = ref_mask.shape
    ah, aw = art_mask.shape
    rx0, ry0, rx1, ry1 = ref_box
    rw, rh = max(rx1 - rx0, 1), max(ry1 - ry0, 1)

    # Starting guess: the average of the two bbox ratios. Only a seed - the search decides.
    s0 = 0.5 * (rh / float(max(ah, 1)) + rw / float(max(aw, 1)))

    hh, ww = max(1, H // ds), max(1, W // ds)
    rm = _mask_at(ref_mask, ww, hh).astype(np.float32)
    rm_sum = float(rm.sum())
    F_rm = np.fft.rfft2(rm)

    def evaluate(s, radius_cells, level_ds):
        """Best (iou, px, py) for one scale, searching a local window of shifts."""
        lh, lw = max(1, H // level_ds), max(1, W // level_ds)
        r = rm if level_ds == ds else _mask_at(ref_mask, lw, lh).astype(np.float32)
        r_sum = rm_sum if level_ds == ds else float(r.sum())
        f_r = F_rm if level_ds == ds else np.fft.rfft2(r)

        nw = int(round(aw * s / level_ds))
        nh = int(round(ah * s / level_ds))
        nw = max(1, min(lw, nw))
        nh = max(1, min(lh, nh))
        am = _mask_at(art_mask, nw, nh).astype(np.float32)
        a_sum = float(am.sum())
        if a_sum <= 0 or r_sum <= 0:
            return None

        pad = np.zeros((lh, lw), dtype=np.float32)
        pad[:nh, :nw] = am
        corr = np.fft.irfft2(f_r * np.conj(np.fft.rfft2(pad)), s=(lh, lw))

        # Expected paste position so the subject sits centred on ref_box.
        cy = (ry0 + ry1) * 0.5 - ah * s * 0.5
        cx = (rx0 + rx1) * 0.5 - aw * s * 0.5
        pyc, pxc = cy / level_ds, cx / level_ds

        y0 = max(0, int(round(pyc - radius_cells)))
        y1 = min(lh, int(round(pyc + radius_cells)) + 1)
        x0 = max(0, int(round(pxc - radius_cells)))
        x1 = min(lw, int(round(pxc + radius_cells)) + 1)
        if y1 <= y0 or x1 <= x0:
            return None

        sub = corr[y0:y1, x0:x1]
        flat = int(np.argmax(sub))
        dy, dx = divmod(flat, sub.shape[1])
        inter = float(sub[dy, dx])
        iou = inter / max(r_sum + a_sum - inter, 1e-6)
        return iou, float(s), (x0 + dx) * level_ds, (y0 + dy) * level_ds

    def best_of(results):
        return max(results, key=lambda r: r[0])

    coarse = [r for r in (evaluate(float(s), 20, ds)
                          for s in s0 * np.linspace(0.85, 1.15, 19)) if r]
    if not coarse:
        # Nothing scored at all - fall back to a plain height match.
        s = rh / float(max(ah, 1))
        return s, int(round((rx0 + rx1) * 0.5 - aw * s * 0.5)), \
            int(round((ry0 + ry1) * 0.5 - ah * s * 0.5)), 0.0

    best = best_of(coarse)

    fine = [r for r in (evaluate(float(s), 20, ds)
                        for s in best[1] * np.linspace(0.97, 1.03, 13)) if r]
    if fine:
        best = best_of(fine + [best])

    # Final 1-pixel refinement at full reference resolution around the winning shift.
    refined = evaluate(best[1], 4, 1)
    if refined and refined[0] >= best[0]:
        best = refined

    iou, s, px, py = best

    if iou < MIN_TRUSTED_IOU:
        s = rh / float(max(ah, 1))
        px = int(round((rx0 + rx1) * 0.5 - aw * s * 0.5))
        py = int(round((ry0 + ry1) * 0.5 - ah * s * 0.5))

    return float(s), int(px), int(py), float(iou)


def align_view(art_rgb, session, pose, out_path):
    """Warp one artwork view onto its reference silhouette and save it RGBA."""
    # Measure the plate colour from the ARTWORK, not from the finished canvas.
    #
    # The canvas is not a safe place to sample it: everything outside the pasted art is
    # overwritten with grown_canvas, whose unreachable corners are hardcoded SCENE_BG (36,36,36).
    # Reading the corners there always returned (36,36,36) - measured diff to the renderer's
    # real (58,58,58) plate is 66, well past the 42 threshold - so the plate strip below never
    # fired and enclosed grey gaps kept baking onto inner limbs. Sample the input instead.
    plate_colours = background_colours(art_rgb)
    subject_mask, art_box = artwork_box(art_rgb)
    ax0, ay0, ax1, ay1 = art_box
    if ax1 <= ax0 or ay1 <= ay0:
        raise SystemExit("no subject found in artwork")

    ref = session["poses"][pose]
    rx0, ry0, rx1, ry1 = ref["ref_box"]
    aw = ax1 - ax0
    ah = ay1 - ay0

    crop = art_rgb[ay0:ay1, ax0:ax1]
    crop_mask = subject_mask[ay0:ay1, ax0:ax1]

    # Fit with ONE uniform scale, chosen to maximise silhouette overlap.
    #
    # The two earlier approaches are both wrong and both are recorded here because they look
    # reasonable:
    #
    #   * Resize straight onto (target_w, target_h): scales the axes independently, so added
    #     cheek fluff squashes the face inward.
    #   * Clamp the ratio and letterbox: fixes the squash but shrinks the whole subject
    #     vertically instead. Measured 10.7% shorter at +10% width and 16.7% at +18%, which
    #     drags eyes and paws off the mesh.
    #
    # Neither is needed when the scale is solved from the silhouette: sx == sy by
    # construction, and the scale is set by the whole outline rather than by whichever two
    # pixels stick out furthest.
    ref_mask_px = np.asarray(
        Image.open(ref["mask"]).convert("L")) > 127
    best_s, fit_px, fit_py, fit_iou = solve_isotropic_iou(crop_mask, ref_mask_px, ref["ref_box"])

    new_w = max(1, int(round(aw * best_s * DETAIL)))
    new_h = max(1, int(round(ah * best_s * DETAIL)))

    art_img = Image.fromarray(crop, "RGB").resize((new_w, new_h), Image.LANCZOS)
    mask_img = Image.fromarray((crop_mask * 255).astype(np.uint8), "L").resize(
        (new_w, new_h), Image.LANCZOS)

    art_rgb_w = np.asarray(art_img).copy()
    art_mask_w = np.asarray(mask_img) > 127

    # Fill the artwork's own background with nearby artwork colour before the
    # reference alpha is applied, so no halo survives at the model edge.
    #
    # The reach is deliberately SHORT. An earlier version used 220 px to cover a generated
    # sheet being slimmer than the render, and that produced a visible octagonal halo of
    # smeared colour around every figure in the aligned view - the bleed was outrunning the
    # silhouette and being exposed by the alpha. 64 px covers the real contour mismatch
    # (single-digit pixels on a good repaint, tens on a generated one) without dragging
    # colour far from where it belongs; anything beyond that is filled with the scene
    # background further down, which is invisible under the alpha.
    bled, _filled = bleed_edges(art_rgb_w, art_mask_w, radius=64)

    canvas = np.zeros((CANVAS, CANVAS, 4), dtype=np.uint8)
    px, py = fit_px * DETAIL, fit_py * DETAIL
    # Clipped so a slightly-too-wide subject lands on the canvas instead of being cropped to
    # ref_box. This is what lets extra fur exist without changing the character's scale.
    paste_clipped(canvas[:, :, :3], bled, px, py)

    # ALPHA_DILATE pushes the alpha a few pixels past the pasted rectangle, and the
    # canvas there is still zero-filled - which shows up as black pixels *inside* the
    # alpha and blackens the model's rim. Give it a short halo of paste colour, then a
    # neutral fill, before the alpha is applied.
    pasted = np.zeros((CANVAS, CANVAS), dtype=bool)
    paste_clipped(pasted, np.ones((new_h, new_w), dtype=bool), px, py)
    if not pasted.all():
        # Bounded, for the same reason as bleed_edges: filling to completion smeared
        # artwork colour across the whole canvas as long streaks. A neutral fill beyond a
        # short halo is correct, because the alpha mask only exposes the subject anyway.
        col_small = np.asarray(Image.fromarray(canvas[:, :, :3], "RGB").resize(
            (CANVAS // 8, CANVAS // 8), Image.BOX)).astype(np.float32)
        mask_small = np.asarray(Image.fromarray(
            (pasted * 255).astype(np.uint8), "L").resize(
            (CANVAS // 8, CANVAS // 8), Image.BOX)) > 64
        filled = mask_small.copy()
        neutral = np.array([SCENE_BG, SCENE_BG, SCENE_BG], dtype=np.float32)
        # 8 passes on the 1/8 grid = 64 canvas pixels, matching the 64 px bleed above. The
        # earlier 24 passes (192 px) was sized to the oversized bleed and would have kept
        # the halo even after the bleed was tightened.
        for _ in range(8):
            acc = np.zeros_like(col_small)
            cnt = np.zeros(filled.shape, dtype=np.float32)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                wgt = shift_bounded(filled.astype(np.float32), dy, dx)
                acc += shift_bounded(col_small, dy, dx) * wgt[..., None]
                cnt += wgt
            todo = (~filled) & (cnt > 0)
            if not todo.any():
                break
            col_small[todo] = acc[todo] / cnt[todo][..., None]
            filled[todo] = True
        if (~filled).any():
            col_small[~filled] = neutral
        grown_canvas = np.asarray(Image.fromarray(
            np.clip(col_small, 0, 255).astype(np.uint8), "RGB").resize(
            (CANVAS, CANVAS), Image.LANCZOS))
        canvas[:, :, :3] = np.where(pasted[..., None], canvas[:, :, :3], grown_canvas)

    ref_mask = np.asarray(Image.open(ref["mask"]).convert("L").resize(
        (CANVAS, CANVAS), Image.LANCZOS)) > 127

    # Alpha must be the INTERSECTION of "where the artwork actually has colour" and the
    # reference silhouette - not the reference silhouette on its own.
    #
    # Taking ref_mask alone made alpha larger than the artwork's own shape wherever the
    # generated pose is slimmer than the render. Those extra pixels sit on the zero-filled
    # canvas, so the model edge picked up near-black - measured p1 32.7 against the source
    # panel's 69.7, and 14.5% of the front view under luminance 100 versus 3.9% in the
    # source. That is the dark rim every bake was reproducing.
    present = np.zeros((CANVAS, CANVAS), dtype=bool)
    paste_clipped(present, art_mask_w, px, py)
    alpha = dilate_mask(ref_mask, ALPHA_DILATE) & dilate_mask(present, ALPHA_DILATE)

    # Strip PLATE-COLOURED pixels that fall OUTSIDE the model.
    #
    # This is where the "enclosed grey gap" problem is actually solvable: ref_mask now says
    # which pixels belong to the model, so a pixel that both matches the plate colour and sits
    # outside the registered silhouette is genuinely background - the gap between the legs,
    # under the tail, inside a collar. Gating on ref_mask is what makes it safe: a cheetah spot
    # inside the body also matches the plate colour but is INSIDE the mask, so it survives.
    # Doing this test earlier, before registration, erased every dark marking.
    # Target-only silhouette for this set, when one was rendered.
    #
    # The reference mask is the WHOLE model, but a per-set shape sheet draws the target over a
    # faint body ghost. If an image model paints the ghost (it usually does), those pixels sit
    # inside ref_mask and would bake onto the set - body colour landing on fur card tips.
    # Intersecting with the target's own silhouette removes exactly those pixels.
    target_mask = None
    tm_path = session.get("_target_mask")
    if tm_path and os.path.exists(tm_path):
        try:
            order = session.get("panel_order") or list(session["poses"])
            idx = order.index(pose) if pose in order else 0
            tm_full = np.asarray(Image.open(tm_path).convert("L"))
            pw = tm_full.shape[1] // max(len(order), 1)
            slab = Image.fromarray(tm_full[:, idx * pw:(idx + 1) * pw])

            # Map the panel into the SESSION's projection, not a blind resize.
            #
            # The shape sheet is framed on the target's own centre with one shared span; the
            # session (and therefore ref_mask and the 3D map) frames each pose on the whole
            # model with that pose's own W_world. Stretching the slab straight to CANVAS
            # shifted and rescaled it by ~9%, and dilate(target_mask, 6) then sliced the top of
            # the snout off in side view.
            #
            # Both are axis-aligned orthographic for the same pose rotation, so the two frames
            # differ only by a scale and a translation, and the mapping is exact:
            #   panel = N/2 + (V - centre)/span*N
            #   canvas = CANVAS/2 + (V - pos)*CANVAS/W
            frames_path = os.path.splitext(tm_path)[0] + ".json"
            frames = []
            if os.path.exists(frames_path):
                with open(frames_path, "r", encoding="utf-8-sig") as fh:
                    frames = json.load(fh)
            # Panel order is the only key both sides share: the sheet names its poses
            # front/left/back, the session names them view000/view090/view180.
            fr = frames[idx] if isinstance(frames, list) and idx < len(frames) else None
            if fr and fr.get("span"):
                ref_pose = session["poses"][pose]
                W = float(ref_pose["W_world"])
                H = float(ref_pose["H_world"])
                # The panel projects `V @ R`; the session projects `(V - pos) @ R`. Rotate the
                # camera position into that same rotated space, or the offset is wrong for
                # every pose except view000 (where R is the identity and the two coincide).
                R = rotation(ref_pose.get("rotation") or (0.0, 0.0, 0.0))
                pos_rot = np.asarray(ref_pose["position"], dtype=np.float64) @ R
                px_, py_ = float(pos_rot[0]), float(pos_rot[1])
                cx_, cy_ = float(fr["centre"][0]), float(fr["centre"][1])
                N, span = float(fr["size"]), float(fr["span"])
                kx, ky = (N / span) * (W / CANVAS), (N / span) * (H / CANVAS)
                slab = slab.transform((CANVAS, CANVAS), Image.AFFINE,
                                      (kx, 0.0, N / 2.0 + (px_ - cx_) * N / span
                                                - (CANVAS / 2.0) * kx,
                                      0.0, ky, N / 2.0 + (cy_ - py_) * N / span
                                                - (CANVAS / 2.0) * ky),
                                      resample=Image.BILINEAR)
            else:
                # No frame recorded (older session): fall back to the plain stretch.
                slab = slab.resize((CANVAS, CANVAS), Image.LANCZOS)
            target_mask = np.asarray(slab) > 127
        except Exception:
            target_mask = None

    # Strip PLATE-COLOURED pixels that fall OUTSIDE the model.
    #
    # This is where the "enclosed grey gap" problem is actually solvable: ref_mask now says
    # which pixels belong to the model, so a pixel that both matches a plate colour and sits
    # outside the registered silhouette is genuinely background - the gap between the legs,
    # under the tail, inside a collar. Gating on ref_mask is what makes it safe: a cheetah spot
    # inside the body also matches the plate colour but is INSIDE the mask, so it survives.
    # Doing this test earlier, before registration, erased every dark marking.
    #
    # Use ALL background colours, not just the border: a sheet that draws a lighter plate
    # inside its panels would otherwise keep that plate as art and bake it onto the model.
    #
    # Gate on an ERODED ref_mask, not the raw one. `alpha` uses dilate_mask(ref_mask, 4), so its
    # outer edge already reaches 4 px beyond the true silhouette; testing against the undilated
    # mask would strip real rim pixels there and shave the outline.
    rgb_canvas = canvas[:, :, :3]
    canvas_i = rgb_canvas.astype(np.int16)
    plate_outside = np.zeros(alpha.shape, dtype=bool)
    for bg in plate_colours:
        diff = np.abs(canvas_i - bg.astype(np.int16)).sum(axis=2)
        plate_outside |= diff < 42
    plate_outside &= ~erode_mask(ref_mask, 2)

    # Also strip LARGE ENCLOSED plate-coloured gaps.
    #
    # The flood fill only reaches background connected to the border. A plate-coloured region
    # that the artwork's own shape encloses - the hollow middle of a fur ruff ring, the gap
    # under a curled tail - is unreachable, so it stayed "subject" and baked as a dark block.
    # Measured on a ruff sheet: 19.5% of the front view's alpha was that hole.
    #
    # Size is what separates a gap from a marking: the hole in a ruff is a large connected blob,
    # a cheetah spot or a tear stripe is small. Components below the floor are left alone, so
    # markings survive.
    enclosed = np.zeros(alpha.shape, dtype=bool)
    for bg in plate_colours:
        diff = np.abs(canvas_i - bg.astype(np.int16)).sum(axis=2)
        enclosed |= diff < 42
    enclosed &= alpha
    if enclosed.any():
        # _components works on a DOWNSAMPLE grid and returns labels at that size, so upscale
        # before using them against full-resolution alpha.
        labels, blobs, (sh, sw) = pp._components(enclosed)
        if blobs:
            biggest = max(b["area"] for b in blobs)
            # 12% of the largest blob: comfortably above a spot, below a real gap.
            floor = max(biggest * 0.12, 64)
            drop = [b["id"] for b in blobs if b["area"] >= floor]
            if drop:
                small = np.isin(labels, drop)
                full = np.repeat(np.repeat(small, pp.DOWNSAMPLE, axis=0),
                                 pp.DOWNSAMPLE, axis=1)
                if full.shape != alpha.shape:
                    full = np.asarray(Image.fromarray(full.astype(np.uint8) * 255).resize(
                        (alpha.shape[1], alpha.shape[0]), Image.NEAREST)) > 127
                alpha &= ~full

    if target_mask is not None:
        # Ghost-only pixels never survive, whatever the model drew there.
        # Erode into the target's interior first and bleed that colour back out across the
        # rim, so soft boundary pixels where the generator blended the painted ghost body
        # into the target (e.g. orange body fur next to white ruff plumes) cannot survive
        # inside the dilated alpha.
        core = present & erode_mask(target_mask, 3)
        if core.any():
            bled_target, _ = bleed_edges(canvas[:, :, :3], core, radius=32)
            ring = ~core & dilate_mask(target_mask, ALPHA_DILATE + 4)
            canvas[:, :, :3] = np.where(ring[..., None], bled_target, canvas[:, :, :3])
        alpha &= dilate_mask(target_mask, ALPHA_DILATE)

    canvas[:, :, 3] = np.where(alpha, 255, 0).astype(np.uint8)

    # Hard-off the outermost border so nothing clamps at the frame edge.
    canvas[:2, :, 3] = 0
    canvas[-2:, :, 3] = 0
    canvas[:, :2, 3] = 0
    canvas[:, -2:, 3] = 0

    Image.fromarray(canvas, "RGBA").save(out_path, "PNG")
    return {"pose": pose, "out": out_path,
            "art_box": art_box, "ref_box": ref["ref_box"],
            "scale": round(float(best_s), 5),
            "paste": [int(px), int(py)],
            "iou": round(float(fit_iou), 4),
            "target": [new_w, new_h]}


def main():
    # utf-8-sig: PowerShell's Set-Content writes a BOM, and a plain json.load rejects it
    # with "Unexpected UTF-8 BOM". Tolerating it makes the script usable from either
    # caller instead of only from the plugin.
    with open(sys.argv[1], "r", encoding="utf-8-sig") as fh:
        param = json.load(fh)

    session_path = param["session"]
    with open(session_path, "r", encoding="utf-8-sig") as fh:
        session = json.load(fh)
    # Hand the target-only silhouette through to align_view without mutating the session file
    # on disk. Private key: it is per-run, not part of the captured session.
    if param.get("target_mask"):
        session["_target_mask"] = param["target_mask"]

    out_dir = param["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    dropped = param["dropped"]
    panels = None
    mode = "unknown"

    panel_order = session.get("panel_order") or list(session["poses"])

    # A 3-view sheet supplied for one texture set must split into 3, not into the 5 poses the
    # session captured. Asking for 5 bands on a 3-panel sheet returns None, which silently
    # degraded to single_view and left every other pose unaligned - the model then rendered
    # with one view's art, or none.
    #
    # So try the requested count first, then the counts a sheet could plausibly hold, and use
    # the first that splits cleanly. `param["panels"]` pins it when the caller knows.
    if len(dropped) == 1:
        rgb = np.asarray(Image.open(dropped[0]).convert("RGB"))
        wanted = param.get("panels")
        # Try the pinned count, else the session's count, else any plausible sheet size. The
        # first count that splits cleanly wins, and the pose list is trimmed to match.
        candidates = [wanted] if wanted else [len(panel_order), 3, 4, 2]
        panels = None
        for n in candidates:
            if not n:
                continue
            found = split_sheet(rgb, int(n))
            if found:
                panels = found
                panel_order = panel_order[: len(found)]
                break
        mode = "contact_sheet" if panels else "single_view"
    else:
        mode = "multiple_files"

    results = []

    if mode == "contact_sheet":
        for pose, panel in zip(panel_order, panels):
            out_path = os.path.join(out_dir, "aligned_%s.png" % pose)
            results.append(align_view(panel, session, pose, out_path))
    elif mode == "single_view":
        pose = param.get("single_pose") or panel_order[0]
        out_path = os.path.join(out_dir, "aligned_%s.png" % pose)
        results.append(align_view(np.asarray(Image.open(dropped[0]).convert("RGB")),
                                  session, pose, out_path))
    else:
        # Match a file to a pose by angle or by the pose name in the filename.
        by_pose = {}
        for path in dropped:
            base = os.path.basename(path).lower()
            for pose in panel_order:
                angle = str(session["poses"][pose].get("angle_deg", ""))
                if pose in base or (angle and angle in base):
                    by_pose[pose] = path
                    break
        missing = [p for p in panel_order if p not in by_pose]
        if missing:
            raise SystemExit("could not map dropped files to poses; missing: %s" % missing)
        for pose in panel_order:
            rgb = np.asarray(Image.open(by_pose[pose]).convert("RGB"))
            out_path = os.path.join(out_dir, "aligned_%s.png" % pose)
            results.append(align_view(rgb, session, pose, out_path))

    # Right is never captured - it is the left view mirrored, as requested. Without
    # this the right flank has no view at all and renders as bare white base, which
    # is exactly what happened when the mirror was removed.
    left_path = os.path.join(out_dir, "aligned_view090.png")
    if os.path.exists(left_path):
        mirror_path = os.path.join(out_dir, "aligned_view270.png")
        ImageOps.mirror(Image.open(left_path)).save(mirror_path, "PNG")
        results.append({"pose": "view270", "out": mirror_path,
                        "mirrored_from": "view090"})

    print(json.dumps({"mode": mode, "results": results}, indent=2))


if __name__ == "__main__":
    main()
