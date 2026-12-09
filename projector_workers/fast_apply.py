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
import os
import sys
import time
import traceback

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


# Upper bound on how many donor samples take part in the spatial nearest-colour search. The
# lookup is quadratic in donor density for a fixed radius, and past this point extra samples
# only add cost - they carry near-identical colour to their neighbours.
#
# Measured on the reference model (Fluff borrowing from Body, 77,226 candidate texels):
#   budget 180k, radius 12 -> 25.9 s, fills 100%, reference output
#   budget  60k, radius 12 ->  9.3 s, fills 100%, mean difference 0.18
#   budget  25k, radius 12 ->  4.3 s, fills 100%, mean difference 0.23   <- ships
# The difference from the densest donor is a quarter of one luminance step, which is invisible;
# the saving is 6x. Radius 6 was also tried: 1.1-5.2 s but only reaches 95% of the candidates,
# so the larger radius with the smaller budget is strictly better.
DONOR_MAX_SAMPLES = 25_000


def _positions(m):
    """World position per stored sample, in the same order as texel/view/u/v."""
    if "pos" not in m:
        return None
    scale = float(m["pos_scale"]) if "pos_scale" in m else 100.0
    return m["pos"].astype(np.float32) / scale


def texel_positions(map_path, res):
    """World position per ATLAS TEXEL, for every texel the map knows geometry for.

    Deliberately NOT filtered by colour coverage. A texel can have geometry and still carry no
    colour: the camera saw the surface, but that pixel of the artwork was background (outside
    the silhouette). Measured on the reference model, 5.4% of the Fluff set is exactly that -
    77,226 texels - and they are the ones a spatial transfer exists to rescue. Filtering by
    `filled` here would hide them and the transfer would find nothing to do.

    Returns (res*res, 3) with NaN rows where no geometry maps to that texel at all.
    """
    m = np.load(map_path)
    pos = _positions(m)
    if pos is None:
        return None
    out = np.full((res * res, 3), np.nan, dtype=np.float32)
    out[m["texel"]] = pos
    return out


def transfer_unseen_from(donor_map_path, donor_atlas, donor_filled,
                         atlas, filled, own_pos, cutoff):
    """Give texels no camera saw the colour of the nearest seen surface in SPACE.

    Why this exists: thin card sets (fur) are edge-on to every camera, so most of their UV
    islands are never directly visible and the 2D gap fill has to invent colour from whatever
    UV neighbours happen to be adjacent - which on fur cards are frequently unrelated regions.

    The cards sit ON the body, so the right colour for a hidden card texel is what the body has
    at that same point in space. This looks each unseen texel's world position up against the
    donor set's seen texel positions and copies the donor's already-baked colour there.

    No UV relationship is assumed; cost is one spatial lookup over the unseen texels. Only
    texels within `cutoff` world units of a donor sample are taken - a card floating far from
    the body keeps the 2D fill rather than borrowing an unrelated surface.

    Returns (filled_count, attempted_count).
    """
    if not donor_map_path or donor_atlas is None or own_pos is None or cutoff <= 0:
        return 0, 0

    need = np.nonzero(~filled)[0]
    if not len(need):
        return 0, 0

    try:
        d = np.load(donor_map_path)
    except Exception:
        traceback.print_exc()
        return 0, 0

    donor_pos = _positions(d)
    if donor_pos is None or not len(donor_pos):
        return 0, 0

    dtexel = d["texel"]
    # Only samples whose donor texel actually holds baked colour are usable. The donor atlas is
    # a flat RGB array, so validity has to come from its coverage mask.
    donor_ok = donor_filled[dtexel]
    if not donor_ok.any():
        return 0, 0
    donor_pos = donor_pos[donor_ok]
    donor_col = donor_atlas[dtexel[donor_ok]]

    # Thin the donor before the distance search. The donor map holds ~1.8M samples; against a
    # large search radius that is quadratic and cost 270 s on the reference model. For a
    # nearest-COLOUR lookup the extra density buys nothing - neighbouring samples differ by a
    # fraction of a texel and carry near-identical colour - so a bounded spatial stride keeps
    # the result visually identical at a small fraction of the cost.
    # Measured: 1.8M -> ~180k samples took the 12-unit pass from 270 s to a few seconds while
    # still filling every candidate texel.
    if len(donor_pos) > DONOR_MAX_SAMPLES:
        stride = int(np.ceil(len(donor_pos) / float(DONOR_MAX_SAMPLES)))
        donor_pos = donor_pos[::stride]
        donor_col = donor_col[::stride]

    # Grid hash. A single integer key per cell lets the donor samples be grouped once and
    # sliced cheaply, which keeps the per-cell lookup out of the inner loop.
    cell = float(cutoff)
    dtype = np.int64
    offset = 1 << 20

    def cell_keys(p):
        k = np.floor(p / cell).astype(dtype) + offset
        return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]

    donor_keys = cell_keys(donor_pos)
    order = np.argsort(donor_keys, kind="stable")
    dk_s = donor_keys[order]
    pos_s = donor_pos[order]
    col_s = donor_col[order]

    # cell key -> half-open slice into the sorted donor arrays
    uniq_d, starts = np.unique(dk_s, return_index=True)
    ends = np.append(starts[1:], len(dk_s))
    cell_slice = {int(u): (int(a), int(b)) for u, a, b in zip(uniq_d, starts, ends)}

    # `own_pos` is per-atlas-texel; only the unwritten texels that HAVE a world position can
    # borrow (a texel with no geometry behind it has nothing to look up).
    target = own_pos[need]
    valid = ~np.isnan(target[:, 0])
    if not valid.any():
        return 0, 0
    need = need[valid]
    target = target[valid]
    tkeys = cell_keys(target)
    col_out = np.full((len(need), 3), np.nan, dtype=np.float32)
    cutoff_sq = np.float32(cutoff * cutoff)

    # One pass per distinct target cell; each looks at its 27 neighbouring donor cells.
    t_uniq, t_inv = np.unique(tkeys, return_inverse=True)
    for grp in range(len(t_uniq)):
        members = np.nonzero(t_inv == grp)[0]
        key = int(t_uniq[grp])
        kx = (key >> 42) - offset
        ky = ((key >> 21) & 0x1FFFFF) - offset
        kz = (key & 0x1FFFFF) - offset

        spans = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    nk = (((kx + dx + offset) << 42)
                          | ((ky + dy + offset) << 21)
                          | (kz + dz + offset))
                    span = cell_slice.get(nk)
                    if span:
                        spans.append(span)
        if not spans:
            continue

        idx = np.concatenate([np.arange(a, b) for a, b in spans])
        cp = pos_s[idx]
        cc = col_s[idx]
        pts = target[members]

        # Chunked nearest-neighbour. A cell and its 27 neighbours can hold hundreds of thousands
        # of samples; the full pairwise matrix was 40 GB on the reference model, so the distance
        # search runs in bounded blocks. 2M float32 per block keeps it well under any limit.
        per_row = max(1, len(cp))
        step = max(1, 2_000_000 // per_row)
        best = np.empty(len(members), dtype=np.int64)
        best_d2 = np.empty(len(members), dtype=np.float32)
        for start in range(0, len(members), step):
            stop = min(start + step, len(members))
            d2 = ((pts[start:stop, None, :] - cp[None, :, :]) ** 2).sum(axis=2)
            b = np.argmin(d2, axis=1)
            best[start:stop] = b
            best_d2[start:stop] = d2[np.arange(stop - start), b]

        okd = best_d2 <= cutoff_sq
        col_out[members[okd]] = cc[best[okd]]

    got = np.nonzero(~np.isnan(col_out[:, 0]))[0]
    if len(got):
        atlas[need[got]] = col_out[got]
        filled[need[got]] = True
    return len(got), len(need)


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


def _pose_from_path(path):
    stem = os.path.splitext(os.path.basename(str(path)))[0]
    return stem[len("aligned_"):] if stem.startswith("aligned_") else None


def _render_map(map_path, prepared, view_paths=None):
    """Gather each texel's colour from the view that won it. Returns (atlas, filled, RES)."""
    m = np.load(map_path)
    texel = m["texel"]
    view = m["view"]
    u = m["u"]
    v = m["v"]
    RES = int(m["resolution"])
    nviews = int(m["views"])
    map_poses = [str(p) for p in m["poses"]] if "poses" in m else None

    by_pose = {}
    if view_paths and len(view_paths) == len(prepared):
        for path, item in zip(view_paths, prepared):
            pose = _pose_from_path(path)
            if pose:
                by_pose[pose] = item

    atlas = np.zeros((RES * RES, 3), dtype=np.float32)
    filled = np.zeros(RES * RES, dtype=bool)

    for vi in range(nviews):
        sel = view == vi
        if not sel.any():
            continue
        if map_poses and vi < len(map_poses) and map_poses[vi] in by_pose:
            rgb, alpha = by_pose[map_poses[vi]]
        elif vi < len(prepared):
            rgb, alpha = prepared[vi]
        else:
            continue
        h, w = rgb.shape[:2]
        xi = np.clip((u[sel] * w).astype(np.int64), 0, w - 1)
        yi = np.clip((v[sel] * h).astype(np.int64), 0, h - 1)
        col = rgb[yi, xi]
        ok = alpha[yi, xi] > 0.5
        idx = texel[sel][ok]
        atlas[idx] = col[ok]
        filled[idx] = True
    return atlas, filled, RES


def _finish_map(atlas, filled, RES, out_path, dilate):
    t0 = time.time()
    _finish(atlas, filled, RES, out_path, dilate)
    return {
        "seconds": round(time.time() - t0, 2),
        "coverage": round(float(filled.mean()), 4),
        "texels": int(filled.sum()),
    }


def apply_map_prepared(map_path, out_path, prepared, dilate=8, view_paths=None):
    t0 = time.time()
    atlas, filled, RES = _render_map(map_path, prepared, view_paths=view_paths)
    _finish(atlas, filled, RES, out_path, dilate)
    return {
        "seconds": round(time.time() - t0, 2),
        "coverage": round(float(filled.mean()), 4),
        "texels": int(filled.sum()),
    }


def apply_map(map_path, out_path, view_paths, dilate=8):
    prepared = load_and_prepare(view_paths)
    return apply_map_prepared(map_path, out_path, prepared, dilate, view_paths=view_paths)


def apply_batch(pairs, view_paths, dilate=8, donor_of=None, donor_cutoff=0.0):
    """Apply several maps in one process, sharing the prepared artwork.

    pairs: list of (map_path, out_path, set_name).

    `donor_of` lets one set borrow colour from another in SPACE. Thin card sets are edge-on to
    every camera, so most of their UV islands are never directly seen; the fur cards sit on the
    body, so the body's baked colour at the same world position is the right answer where the
    2D fill would be guessing. The donor is baked first and its atlas is held in memory.

    donor_of: optional callable(set_name) -> donor set name (or None)
    """
    prepared = load_and_prepare(view_paths)
    baked = {}
    stats_out = []

    ordered = list(pairs)
    if donor_of is not None:
        # Donors first, so their atlases exist before anything borrows from them.
        ordered.sort(key=lambda p: 0 if donor_of(p[2]) is None else 1)

    for map_path, out_path, set_name in ordered:
        atlas, filled, res = _render_map(map_path, prepared, view_paths=view_paths)
        donor_name = donor_of(set_name) if donor_of is not None else None
        transferred = (0, 0)
        if donor_name == set_name:
            # SELF-transfer: borrow from this set's own SEEN texels.
            #
            # This is the right fallback when no other set is a suitable donor. The Fluff set
            # is thin cards, most of them edge-on to every camera, so ~63% of its UVs never
            # get a direct sample. Its own outer plumes sit 1-3 cm in front of the hidden
            # inner cards and carry exactly the right colour, so borrowing across 3D space
            # from them beats both guessing from unrelated 2D UV islands and borrowing body
            # skin from a different set.
            #
            # `donor_name in baked` can never match here: baked[set_name] is only written
            # after this block, so self-donation has to be handled explicitly.
            own = texel_positions(map_path, res)
            if own is not None:
                # Snapshot first: the donor must describe what was SEEN, not the filled result.
                transferred = transfer_unseen_from(
                    map_path, atlas.copy(), filled.copy(),
                    atlas, filled, own, donor_cutoff)
        elif donor_name and donor_name in baked:
            donor_map, donor_atlas, donor_filled = baked[donor_name]
            own = texel_positions(map_path, res)
            if own is not None:
                transferred = transfer_unseen_from(
                    donor_map, donor_atlas, donor_filled, atlas, filled, own, donor_cutoff)
        # Snapshot BEFORE gap fill: the donor must describe what was actually seen, otherwise
        # borrowed colour would be fed back into itself through the fill.
        baked[set_name] = (map_path, atlas.copy(), filled.copy())
        stats = _finish_map(atlas, filled, res, out_path, dilate)
        stats.update(map=map_path, out=out_path, set=set_name,
                     transferred=transferred[0], transfer_tried=transferred[1])
        stats_out.append(stats)
    return stats_out


if __name__ == "__main__":
    args = sys.argv[1:]

    # --batch <job.json> processes several maps in one process, sharing the prepared
    # artwork. The plugin uses this so two texture sets cost one image load, not two.
    if args and args[0] == "--batch":
        with open(args[1], "r", encoding="utf-8-sig") as fh:
            job = json.load(fh)
        donors = job.get("donors") or {}
        stats = apply_batch(
            [(p[0], p[1], p[2] if len(p) > 2 else os.path.splitext(os.path.basename(p[1]))[0])
             for p in job["pairs"]],
            job["views"],
            dilate=int(job.get("dilate", 8)),
            donor_of=(lambda s: donors.get(s)) if donors else None,
            donor_cutoff=float(job.get("donor_cutoff", 0.0)))
        print(json.dumps(stats, indent=2))
    elif len(args) >= 3:
        stats = apply_map(args[0], args[1], args[2:])
        print(json.dumps(stats, indent=2))
    else:
        raise SystemExit(__doc__)
