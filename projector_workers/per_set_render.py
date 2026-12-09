"""Render ONE texture set's geometry in isolation, as a 3-view sheet.

WHY THIS EXISTS
Painter's Python API cannot hide a texture set's mesh - `save_viewport` renders whatever
geometry is visible, and the only hide helper in Adobe's own tests hides layer STACKS, which
changes texture, not geometry. So a per-set capture has to come from the exported OBJ, which
carries per-material faces.

WHY IT MATTERS (measured)
The Fluff set is not a second skin - it is the neck ruff and mane cards only. Projecting a
whole-dog artwork panel onto it therefore stretched a dog's chest across a ruff, which is why
the fluff never looked right. Each set needs art drawn for its OWN silhouette.

Renders three orthographic views (front, left, back) with lambert + depth shading so an image
model can see the form it is asked to paint.

    python per_set_render.py <job.json>
"""

import json
import math
import os
import sys

import numpy as np
from PIL import Image

SIZE = 1024


def load_obj(path):
    """Vertices, per-material triangles, and each triangle's group name."""
    verts, faces = [], []
    mtl = "?"
    group = "?"
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("usemtl "):
                mtl = line.split(None, 1)[1].strip()
            elif line.startswith("g "):
                group = line.split(None, 1)[1].strip()
            elif line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f "):
                idx = []
                for token in line.split()[1:]:
                    part = token.split("/")[0]
                    if not part:
                        continue
                    i = int(part)
                    # OBJ allows negative (relative) indices.
                    idx.append(i - 1 if i > 0 else len(verts) + i)
                # FAN triangulation, not idx[:3]. Most faces in this export are quads, and
                # taking only the first three vertices silently dropped the second triangle
                # of every quad - the rendered silhouette came out as a ribcage of missing
                # triangles with visible gaps.
                for k in range(1, len(idx) - 1):
                    faces.append((mtl, group, [idx[0], idx[k], idx[k + 1]]))
    return np.asarray(verts, dtype=np.float64), faces


def rotation(rot_deg):
    rx, ry, rz = [math.radians(float(v)) for v in rot_deg]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return mx @ my @ mz


def render(V, tris, fog, rot_deg, size, span, centre, depth_range):
    """Orthographic lambert + depth render of the given triangles."""
    R = rotation(rot_deg)
    P = V @ R

    # Project onto the camera's own X/Y, not world X/Y. Using world axes squashed the model
    # into a thin strip because the model's long axis is Z.
    px = (P[:, 0] - centre[0]) / span * size + size / 2.0
    py = size / 2.0 - (P[:, 1] - centre[1]) / span * size
    pz = P[:, 2]

    zbuf = np.full((size, size), -1e18, dtype=np.float64)
    shade = np.zeros((size, size), dtype=np.float32)

    # Camera looks along -Z, so the light comes from the viewer's upper left.
    light = np.array([-0.35, 0.45, 1.0])
    light /= np.linalg.norm(light)

    for tri in tris:
        x = px[tri]
        y = py[tri]
        z = pz[tri]
        if x.max() < 0 or x.min() > size or y.max() < 0 or y.min() > size:
            continue

        x0 = max(0, int(np.floor(x.min())))
        x1 = min(size, int(np.ceil(x.max())) + 1)
        y0 = max(0, int(np.floor(y.min())))
        y1 = min(size, int(np.ceil(y.max())) + 1)
        if x1 <= x0 or y1 <= y0:
            continue

        gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        ax, ay, bx, by, cx, cy = x[0], y[0], x[1], y[1], x[2], y[2]
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        w0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / den
        w1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / den
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue

        zz = w0[inside] * z[0] + w1[inside] * z[1] + w2[inside] * z[2]
        # `inside` is 2D (rows, cols). nonzero() therefore returns a TUPLE of row and column
        # indices. The previous code took [0] - the rows - and treated it as a flat pixel
        # index: rows // width is 0 for every row of a wider-than-tall triangle, so each
        # triangle collapsed onto a single 1-px line at its top edge. That is exactly the
        # horizontal ribcage striping in the shape sheets, and fan-triangulating the quads
        # could never fix it because the triangles were being drawn to the wrong pixels.
        ry, rx = inside.nonzero()
        yi = (y0 + ry).astype(np.int64)
        xi = (x0 + rx).astype(np.int64)
        closer = zz > zbuf[yi, xi]
        if not closer.any():
            continue

        # Face normal in world space, rotated into camera space for lambert shading.
        p3 = V[tri]
        n = np.cross(p3[1] - p3[0], p3[2] - p3[0])
        ln = np.linalg.norm(n)
        if ln < 1e-12:
            continue
        n = (n / ln) @ R
        intensity = float(np.clip(abs(n @ light), 0.18, 1.0))

        zbuf[yi[closer], xi[closer]] = zz[closer]
        # Keep the lambert term. An earlier version computed it and then wrote a constant 1.0,
        # producing a featureless flat-white cutout that gave an image model no idea of the
        # form it was being asked to paint. Plateaus are clamped so dark sides stay readable.
        shade[yi[closer], xi[closer]] = 0.45 + 0.55 * intensity

    # NO depth cue. Multiplying per-texel depth into the shading aliased into heavy speckle
    # on thin card geometry (every card has a slightly different depth, so neighbouring
    # pixels jumped between brightness levels). Flat lambert plus the silhouette is what the
    # image model needs; the shading is guidance, not a beauty render.
    hit = zbuf > -1e17
    # zbuf is returned so the caller can depth-composite a second pass against this one. Two
    # independent renders composited by mask alone paint the ghost through the target: the
    # front of a ruff appeared on the BACK view because nothing compared depths.
    return shade, hit, zbuf


def dilate_mask(mask, passes):
    """Grow a boolean mask by `passes` pixels, without wrapping at the border."""
    out = mask.copy()
    for _ in range(int(passes)):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


def grow_shade(shade, keep):
    """Give newly-dilated pixels a shade from their neighbours, so edges are not black."""
    out = shade.copy()
    have = (out > 0) & keep
    for _ in range(2):
        acc = np.zeros_like(out)
        cnt = np.zeros_like(out)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            src = np.zeros_like(out)
            h, w = out.shape
            ys = slice(max(0, dy), h + min(0, dy))
            yd = slice(max(0, -dy), h + min(0, -dy))
            xs = slice(max(0, dx), w + min(0, dx))
            xd = slice(max(0, -dx), w + min(0, -dx))
            src[yd, xd] = out[ys, xs]
            m = np.zeros_like(out)
            m[yd, xd] = have[ys, xs].astype(np.float32)
            acc += src * m
            cnt += m
        fill = (~have) & keep & (cnt > 0)
        if not fill.any():
            break
        out[fill] = acc[fill] / cnt[fill]
        have = have | fill
    return out


def main():
    job_path = sys.argv[1]
    with open(job_path, "r", encoding="utf-8-sig") as fh:
        job = json.load(fh)

    V, faces = load_obj(job["mesh"])
    material = job["material"]
    exclude = set(job.get("exclude_groups") or [])
    out_path = job["out"]
    size = int(job.get("size", SIZE))

    # Only the assembled character. The exported OBJ carries an exploded duplicate of the
    # body and a second fur card set ~200 units below, which rendered as a second creature
    # under the first - so the sheet showed two of everything.
    tris = [idx for mtl, grp, idx in faces
            if mtl == material and grp not in exclude]
    if not tris:
        raise SystemExit("no faces for material %r (excluded %s)"
                         % (material, sorted(exclude)))

    # Companion geometry, drawn faintly behind the target set.
    #
    # Two problems this solves:
    #   * Body excludes `usemtl Eyes`, so the body sheet had empty eye holes. The instruction
    #     is to KEEP the eyes visible in the body reference while never baking onto them.
    #   * A ruff-only sheet with no context is just some white blobs - an image model has no
    #     way to know they are neck fur on a dog. A faint body ghost makes it legible.
    # Companions are rendered dimmer and never get the target's dilation.
    ghost_mtls = job.get("ghost_materials")
    if ghost_mtls is None:
        ghost_mtls = {"Body": ["Eyes"], "Fluff": ["Body", "Eyes"]}.get(material, [])
    if isinstance(ghost_mtls, str):
        ghost_mtls = [ghost_mtls]
    ghost_tris = [idx for mtl, grp, idx in faces
                  if mtl in ghost_mtls and grp not in exclude]
    ghost_shade = float(job.get("ghost_shade", 0.22))

    # The fur set is made of thin CARDS, essentially edge-on to every view. Rasterising them
    # literally leaves horizontal 1-pixel stripes: each card is a flat quad seen at ~0
    # degrees, so its projected area is a sliver and adjacent cards do not touch. The sheet
    # this produces is a SHAPE REFERENCE for an image model, not a beauty render, so closing
    # those gaps is the point - a striped silhouette is unusable as a painting guide.
    # 6 px at 640 wide merges neighbouring cards into one form without inventing new outline.
    default_dilate = 6 if material.lower() == "fluff" else 2
    dilate_px = int(job.get("dilate_px", default_dilate))

    poses = job.get("poses") or [
        {"name": "front", "rotation": [0, 0, 0]},
        {"name": "left", "rotation": [0, 90, 0]},
        {"name": "back", "rotation": [0, 180, 0]},
    ]

    # Frame on the same material's own geometry in the assembled model, with a margin.
    used = np.unique(np.asarray(tris).ravel())
    lo, hi = V[used].min(axis=0), V[used].max(axis=0)

    # ONE shared scale for every panel.
    #
    # Framing each pose independently gave the side view a much larger span than
    # front/back (the dog is long), so the middle panel was drawn ~30% smaller than its
    # neighbours. An image model painting a 3-panel sheet then produced three different
    # creature sizes, and the projection was inconsistent between views. The span is taken
    # across ALL poses so every panel shares one pixel-per-unit scale; each pose keeps its own
    # centre so the subject stays centred.
    frame_used = used if not ghost_tris else np.unique(
        np.concatenate([np.asarray(used), np.asarray(ghost_tris).ravel()]))
    pose_frames = {}
    shared_span = 0.0
    for pose in poses:
        R = rotation(pose["rotation"])
        Pc = V @ R
        lo2, hi2 = Pc[frame_used].min(axis=0), Pc[frame_used].max(axis=0)
        pose_frames[pose["name"]] = (lo2, hi2)
        shared_span = max(shared_span,
                          float(hi2[0] - lo2[0]), float(hi2[1] - lo2[1]))
    shared_span = max(shared_span * 1.20, 1e-6)

    panels = []
    stats = {}
    target_only = []
    for pose in poses:
        # Frame in the CAMERA's own plane for this rotation, so every pose is centred and
        # fills the panel identically. Framing on world axes squashed the model into a strip.
        #
        # The frame uses the TARGET plus its companions, not the target alone: framing a ruff
        # to itself zoomed it up until it looked like a whole creature, which is what made a
        # generated "fur shawl" plausible. The companion bounds keep the real scale.
        lo2, hi2 = pose_frames[pose["name"]]
        centre2 = ((lo2 + hi2) / 2.0)
        span2 = shared_span
        depth_span = float(hi2[2] - lo2[2])

        # Ghost pass first, then the target, DEPTH-TESTED against it.
        g_shade = g_hit = g_zbuf = None
        if ghost_tris:
            g_shade, g_hit, g_zbuf = render(
                V, ghost_tris, None, pose["rotation"], size, span2,
                (centre2[0], centre2[1], 0.0), depth_span)
            g_shade = (g_shade * ghost_shade).astype(np.float32)

        t_shade, t_hit, t_zbuf = render(
            V, tris, None, pose["rotation"], size, span2,
            (centre2[0], centre2[1], 0.0), depth_span)

        if g_shade is None:
            shade, hit = t_shade, t_hit
            t_front = t_hit
        else:
            # Target wins only where it is actually in FRONT of the ghost. Compositing on the
            # mask alone put the front of the ruff onto the back view, and wrote eye-socket
            # walls over the eyeballs, because a second render knows nothing about the first.
            # Larger camera-space Z is nearer.
            t_front = t_hit & (~g_hit | (t_zbuf >= g_zbuf - 1e-3))
            shade = np.where(t_front, t_shade, g_shade).astype(np.float32)
            hit = t_hit | g_hit

        if dilate_px > 0:
            before = hit.copy()
            hit = dilate_mask(hit, dilate_px)
            # Shading must follow the dilated silhouette or the added band stays black.
            for _ in range(dilate_px * 2):
                shade = grow_shade(shade, hit)
            # Only the target's own dilation should brighten; keep ghosts dim.
            added = hit & ~before
            shade = np.where(added, np.maximum(shade, ghost_shade), shade)

        rgb = np.repeat(np.clip(shade * 235.0, 0, 255)[..., None], 3, axis=2)
        rgb[~hit] = np.array(job.get("background", [58, 58, 58]), dtype=np.float32)
        panels.append(rgb.astype(np.uint8))
        # Target-only silhouette, as a separate panel sheet. align_views intersects the
        # final alpha with this so ghost-mannequin pixels can never bake onto fur card tips:
        # the whole-dog reference mask is far larger than the ruff, so an alpha clipped only
        # by ref_mask would accept whatever Gemini painted over the dim ghost body.
        target_only.append((t_front if g_shade is not None else t_hit))
        stats[pose["name"]] = {"painted_pct": round(100.0 * float(hit.mean()), 2)}

    sheet = np.concatenate(panels, axis=1)
    Image.fromarray(sheet, "RGB").save(out_path, "PNG")

    # Save the target-only mask beside the sheet when there is a ghost to exclude.
    mask_path = job.get("mask_out")
    if mask_path and target_only:
        masks = [np.where(m, 255, 0).astype(np.uint8) for m in target_only]
        Image.fromarray(np.concatenate(masks, axis=1), "L").save(mask_path, "PNG")

    # Record the exact frame each panel was drawn with.
    #
    # This sheet is framed on the target's own centre with ONE shared span across poses, while
    # session.json (and therefore ref_mask and the 3D map) frames each pose on the whole model
    # with that pose's own W_world - measured 230.3 / 204.1 / 199.2 against a shared span of
    # ~222. Stretching a panel straight to the canvas therefore shifts AND rescales it by ~9%,
    # which was slicing the top of the snout off. Both projections are axis-aligned
    # orthographic for the same pose rotation, so the two frames differ only by a scale and a
    # translation: writing the numbers down lets the aligner map them exactly.
    # Recorded as a LIST in panel order, not keyed by pose name.
    #
    # The sheet's pose names are front/left/back while session.json uses view000/view090/
    # view180. Keying by name meant the aligner's lookup always missed and silently fell back
    # to the blind stretch - the bug this frame data exists to prevent. Panel order is the one
    # thing both sides already agree on.
    mask_frames = []
    for pose in poses:
        lo2, hi2 = pose_frames[pose["name"]]
        centre2 = ((lo2 + hi2) / 2.0)
        mask_frames.append({
            "name": pose["name"],
            "centre": [float(centre2[0]), float(centre2[1])],
            "span": float(shared_span),
            "size": int(sheet.shape[0]),
        })
    print(json.dumps({
        "out": out_path,
        "set": material,
        "mask_frames": mask_frames,
        "panels": [p["name"] for p in poses],
        "size": [int(sheet.shape[1]), int(sheet.shape[0])],
        "stats": stats,
        "tris": len(tris),
        "ghost_tris": len(ghost_tris),
        "ghost_materials": ghost_mtls,
    }, indent=2))


if __name__ == "__main__":
    main()
