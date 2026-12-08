"""Apply artwork using a precomputed sampling map - the fast path.

The expensive part of a bake is deciding WHERE each atlas texel reads from: 59k triangles
rasterised against four cameras. That mapping depends only on the mesh and the camera
poses, never on the picture, so it is built once (build_map.py) and stored.

Applying a new texture then becomes: load the map, sample each view's image at its
recorded position, gather into the atlas, fill gaps. No rasterising, no per-triangle
Python, and no 3072-square alpha erosion.

    python fast_apply.py <map.npz> <out.png> <view0.png> <view1.png> <view2.png> <view3.png>

Views must be given in the same order the map was built with (LAYER_ORDER).
"""

import json
import sys
import time

import numpy as np
from PIL import Image


def load_view(path):
    """Load a view as float RGB plus a solid-interior alpha mask."""
    im = Image.open(path)
    has_alpha = im.mode in ("RGBA", "LA") or "transparency" in im.info
    if has_alpha:
        arr = np.asarray(im.convert("RGBA"), dtype=np.float32)
        rgb = arr[..., :3]
        alpha = arr[..., 3] / 255.0
    else:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
        alpha = np.ones(rgb.shape[:2], dtype=np.float32)
    return rgb, alpha


def erode(mask, passes):
    out = mask.copy()
    for _ in range(int(passes)):
        s = out.copy()
        s[1:, :] &= out[:-1, :]
        s[:-1, :] &= out[1:, :]
        s[:, 1:] &= out[:, :-1]
        s[:, :-1] &= out[:, 1:]
        out = s
    return out


def shift_bounded(a, dy, dx):
    """Shift an array, zero-filling the vacated edge.

    np.roll wraps, so a dilation at the image border pulls colour from the OPPOSITE edge.
    On an atlas that means a fringe of unrelated colour appears along the outer frame.
    """
    out = np.zeros_like(a)
    h, w = a.shape[:2]
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = a[ys, xs]
    return out


def dilate_color(rgb, have, passes=6):
    """Push known colour outward so silhouette edges are not black.

    Done on a downscaled copy: the fill only needs to be plausible at the rim, and doing
    it at full resolution on a 3072-square image is what made the slow path slow.

    RGB is downsampled PREMULTIPLIED (colour times alpha), then divided by the downsampled
    alpha. Averaging colour and mask separately lets transparent black pixels drag the mean
    toward zero before the mask is applied, which shows up as a dark smear along every edge.
    """
    h, w = have.shape
    sc = 8
    sh, sw = max(1, h // sc), max(1, w // sc)

    have_f = have.astype(np.float32)
    premul = rgb.astype(np.float32) * have_f[..., None]
    small_premul = np.asarray(Image.fromarray(
        np.clip(premul, 0, 255).astype(np.uint8), "RGB").resize(
        (sw, sh), Image.BOX), dtype=np.float32)
    small_alpha = np.asarray(Image.fromarray(
        (have_f * 255.0).astype(np.uint8), "L").resize((sw, sh), Image.BOX),
        dtype=np.float32) / 255.0
    # Undo the premultiply where there is coverage; elsewhere the colour is meaningless.
    col = small_premul / np.maximum(small_alpha[..., None], 1e-3)
    have_s = small_alpha > 0.25

    for _ in range(passes):
        acc = np.zeros_like(col)
        cnt = np.zeros(have_s.shape, dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                a = shift_bounded(col, dy, dx)
                m = shift_bounded(have_s, dy, dx)
                acc += a * m[..., None]
                cnt += m
        take = (~have_s) & (cnt > 0)
        col[take] = acc[take] / cnt[take][:, None]
        have_s = have_s | take
    grown = np.asarray(Image.fromarray(
        np.clip(col, 0, 255).astype(np.uint8), "RGB").resize((w, h), Image.BILINEAR),
        dtype=np.float32)
    out = grown.copy()
    out[have] = rgb[have]
    return out


def load_and_prepare(view_paths):
    """Load each view once and prepare it for sampling.

    Split out from apply_map so several texture sets can share the work. Each view is a
    3072-square image; preparing it (alpha erosion plus the inward colour fill) costs about
    1.2 s per atlas, so doing it once for N sets instead of N times is a direct saving.
    """
    prepared = []
    for path in view_paths:
        rgb, alpha = load_view(path)
        # 3 passes, not 2: one extra ring of the image model's dark (36,36,36) antialiased
        # outline comes
        # off the spiky fur tips on the mirrored right view. Measured trade: 1.383% -> 0.976%
        # of surviving texels fall under luminance 60, for -1.3% solid coverage. A 4th pass
        # halves the dark again but starts eating thin features.
        usable = erode(alpha >= 0.98, 3)
        rgb = dilate_color(rgb, usable)
        prepared.append((rgb, usable.astype(np.float32)))
    return prepared


def apply_map_prepared(map_path, out_path, prepared, dilate=8):
    t0 = time.time()
    m = np.load(map_path)
    texel = m["texel"]
    view = m["view"]
    u = m["u"]
    v = m["v"]
    RES = int(m["resolution"])
    nviews = int(m["views"])

    atlas = np.zeros((RES * RES, 3), dtype=np.float32)
    filled = np.zeros(RES * RES, dtype=bool)

    for vi in range(min(nviews, len(prepared))):
        sel = view == vi
        if not sel.any():
            continue
        rgb, alpha = prepared[vi]
        h, w = rgb.shape[:2]
        xi = np.clip((u[sel] * w).astype(np.int64), 0, w - 1)
        yi = np.clip((v[sel] * h).astype(np.int64), 0, h - 1)
        col = rgb[yi, xi]
        ok = alpha[yi, xi] > 0.5
        idx = texel[sel][ok]
        atlas[idx] = col[ok]
        filled[idx] = True

    _finish(atlas, filled, RES, out_path, dilate)
    return {
        "seconds": round(time.time() - t0, 2),
        "coverage": round(float(filled.mean()), 4),
        "texels": int(filled.sum()),
    }


def _grow(grid, fgrid, rounds):
    """Grow the filled set outward `rounds` rings, taking neighbour colour.

    One ring per pass, in place. `shift_bounded` never wraps, so a ring at the image border
    pulls nothing from the opposite edge.
    """
    res = grid.shape[0]
    for _ in range(int(rounds)):
        if fgrid.all():
            break
        acc = np.zeros_like(grid)
        cnt = np.zeros((res, res), dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                a = shift_bounded(grid, dy, dx)
                mk = shift_bounded(fgrid, dy, dx)
                acc += a * mk[..., None]
                cnt += mk
        take = (~fgrid) & (cnt > 0)
        if not take.any():
            break
        grid[take] = acc[take] / cnt[take][:, None]
        fgrid = fgrid | take
    return grid, fgrid


def _down2(grid, fgrid):
    """Halve resolution: premultiplied colour mean plus a coverage mask.

    Uses NumPy reshape rather than PIL. The previous version round-tripped through uint8,
    which quantised the colour at every level *and* clipped anything above 255 before it could
    contribute to an average. Reshape-and-mean is exact and avoids two conversions per level.
    Requires even dimensions, which holds: the pyramid only ever halves a power of two.
    """
    h, w = grid.shape[0], grid.shape[1]
    sh, sw = max(1, h // 2), max(1, w // 2)
    if h < 2 or w < 2:
        return grid.copy(), fgrid.copy()

    mask = fgrid.astype(np.float32)
    premul = grid * mask[..., None]
    s_premul = premul.reshape(sh, 2, sw, 2, 3).mean(axis=(1, 3))
    s_alpha = mask.reshape(sh, 2, sw, 2).mean(axis=(1, 3))
    s_grid = s_premul / np.maximum(s_alpha[..., None], 1e-3)
    return s_grid, s_alpha > 0.25


def _up2(a, shape):
    """Nearest-neighbour upsample to `shape` (only used for the coverage mask)."""
    return np.asarray(Image.fromarray(
        (a * 255).astype(np.uint8), "L").resize(
        (shape[1], shape[0]), Image.NEAREST)) > 127


def _grow_pyramid(grid, fgrid, levels=5):
    """Fill gaps by flooding at the coarsest resolution, then refining upward.

    A single-resolution flood needs one ring per pass. This atlas is only ~48% covered, so
    gutters are dozens of texels wide and a full-resolution flood needs ~50 passes.

    The important structural point, and the reason an earlier version was slow: the *coarse*
    level is where flooding is cheap, so that is the only place it should run to completion.
    Growing 64 rings at every level cost 8.4 s on the Fluff atlas and still left 70,196 texels
    unreachable. Flooding to completion at 128x128 costs under 0.05 s, and each finer level
    then only has to close a ring or two because the coarse result already seeded it.

    scipy.ndimage.distance_transform_edt would do this in one call, but scipy is NOT installed
    in the worker interpreter - verified - so the pyramid is the portable route.
    """
    if fgrid.all():
        return grid, fgrid

    if levels <= 1 or min(grid.shape[0], grid.shape[1]) < 4:
        # Base case: flood here until nothing more can be reached. Bounded by the array size
        # so a pathological input cannot spin forever.
        limit = 4 * max(grid.shape[0], grid.shape[1])
        for _ in range(limit):
            if fgrid.all():
                break
            before = int(fgrid.sum())
            grid, fgrid = _grow(grid, fgrid, 1)
            if int(fgrid.sum()) == before:
                break
        return grid, fgrid

    s_grid, s_fill = _down2(grid, fgrid)
    s_grid, s_fill = _grow_pyramid(s_grid, s_fill, levels - 1)

    # Seed this level from the coarse result, then close only the remaining ring or two.
    seeded_rgb = np.asarray(Image.fromarray(
        np.clip(s_grid, 0, 255).astype(np.uint8), "RGB").resize(
        (grid.shape[1], grid.shape[0]), Image.BILINEAR), dtype=np.float32)
    grid[~fgrid] = seeded_rgb[~fgrid]

    # Carry the coarse COVERAGE up and never invent it. `fgrid = np.ones_like(fgrid)` here
    # claimed every texel was filled even where the coarse pass never reached, so the opacity
    # fallback had nothing to do and those texels stayed at 0 -> pure black. Measured: a
    # 453x353 rectangle of 158,101 black texels in the Fluff atlas, reported as full coverage.
    fgrid = fgrid | _up2(s_fill, grid.shape[:2])

    return _grow(grid, fgrid, 2)


def _finish(atlas, filled, RES, out_path, dilate):
    """Fill gaps and write an opaque atlas.

    History matters here, because two plausible designs were measured and rejected:

    1. Prefill every empty texel with the global mean, then dilate. The prefill is what made
       every UV seam pick up the same grey - the mean leaks into island borders before any
       local colour gets a chance.
    2. Dilate at /4 and upsample. Leaves 2.08 M of 4.19 M texels still empty at full
       resolution, because the coarse grid cannot propagate far enough; the rest then falls
       back to a flat colour.
    3. scipy.ndimage.distance_transform_edt would be ideal and the audit recommends it, but
       scipy is not installed in the worker interpreter (checked).

    What ships: a resolution pyramid that grows large gaps coarsely and then closes the last
    ring or two at full resolution, never writing anything that is not a neighbour's colour.
    """
    grid = atlas.reshape(RES, RES, 3)
    fgrid = filled.reshape(RES, RES)

    if int(dilate) > 0 and not fgrid.all():
        grid, fgrid = _grow_pyramid(grid, fgrid, levels=5)

    # Anything still empty is genuinely enclosed and unreachable from any island. Use the
    # mean of what landed so the atlas stays opaque (a transparent texel composites as black
    # in Painter).
    if not fgrid.all():
        fallback = grid[fgrid].mean(axis=0) if fgrid.any() else np.array(
            [224.0, 224.0, 224.0], dtype=np.float32)
        grid[~fgrid] = fallback

    Image.fromarray(np.clip(grid, 0, 255).astype(np.uint8), "RGB").save(out_path)


def apply_map(map_path, out_path, view_paths, dilate=8):
    prepared = load_and_prepare(view_paths)
    return apply_map_prepared(map_path, out_path, prepared, dilate)


def apply_batch(pairs, view_paths, dilate=8):
    """Apply several maps in one process, sharing the prepared artwork.

    pairs: list of (map_path, out_path).
    """
    prepared = load_and_prepare(view_paths)
    return [dict(apply_map_prepared(mp, op, prepared, dilate), map=mp, out=op)
            for mp, op in pairs]


if __name__ == "__main__":
    args = sys.argv[1:]

    # --batch <job.json> processes several maps in one process, sharing the prepared
    # artwork. The plugin uses this so two texture sets cost one image load, not two.
    if args and args[0] == "--batch":
        with open(args[1], "r", encoding="utf-8-sig") as fh:
            job = json.load(fh)
        stats = apply_batch([(p[0], p[1]) for p in job["pairs"]], job["views"])
        print(json.dumps(stats, indent=2))
    elif len(args) >= 3:
        stats = apply_map(args[0], args[1], args[2:])
        print(json.dumps(stats, indent=2))
    else:
        raise SystemExit(__doc__)
