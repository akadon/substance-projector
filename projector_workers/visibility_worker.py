"""Bake per-view visibility masks so a planar layer only paints what it could see.

Planar projection paints every surface inside its cone, including faces pointing away
from the camera. That is why the face smears and why stitched views leave streaks: two
layers both claim the same texels and the upper one wins with data from the wrong
angle.

This computes, for each view, which UV texels are actually visible from that camera:

  1. Rasterise the mesh into a screen-space z-buffer, recording the nearest depth per
     pixel.
  2. For every texel a triangle covers, get its world position and depth.
  3. Mark it visible only if it is front-facing AND its depth matches the z-buffer at
     that pixel - i.e. nothing else is in front of it.

Output is a black/white mask per view, in the same UV space as the atlas, suitable for
a layer mask.

    python visibility_worker.py <job.json>
"""

import json
import math
import os
import sys

import numpy as np
from PIL import Image

import multiview_worker as mv


def load_obj(path):
    """Read vertices, UVs and per-group triangles from an OBJ.

    Kept only so this module still imports standalone; main() uses mv.load_obj, which
    understands (group, usemtl) and is the single source of truth for face selection.
    """
    verts = []
    uvs = []
    groups = {}
    order = []
    current = ""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(("g ", "o ")):
                current = line.split(None, 1)[1].strip()
                if current not in groups:
                    groups[current] = []
                    order.append(current)
            elif line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("vt "):
                p = line.split()
                uvs.append((float(p[1]), float(p[2])))
            elif line.startswith("f "):
                vi, ti = [], []
                for q in line.split()[1:]:
                    s = q.split("/")
                    vi.append(int(s[0]) - 1)
                    ti.append(int(s[1]) - 1 if len(s) > 1 and s[1] else -1)
                for k in range(1, len(vi) - 1):
                    groups.setdefault(current, []).append(
                        (vi[0], vi[k], vi[k + 1], ti[0], ti[k], ti[k + 1]))
    return (np.array(verts, dtype=np.float64), np.array(uvs, dtype=np.float64),
            groups, order)


def rotation_matrix(rot_deg):
    """Painter camera Euler order (X then Y then Z), no transpose.

    An earlier version transposed this product, which left the 90-degree side view
    entirely behind the camera: every vertex reported depth <= 0 and its mask came out
    empty. This ordering is the one validated against real viewport captures.
    """
    rx, ry, rz = [math.radians(float(v)) for v in rot_deg]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return mx @ my @ mz


def project(P, rot, pos, focal, W, H, offset):
    M = rotation_matrix(rot)
    c = (P + offset - pos) @ M
    z = -c[:, 2]
    safe = np.where(np.abs(z) < 1e-9, 1e-9, z)
    px = c[:, 0] * focal / safe + W * 0.5
    py = H * 0.5 - c[:, 1] * focal / safe
    return px, py, z


def project_ortho(P, rot, pos, scale, W, H, offset):
    """Orthographic projection, matching the orthographic captures exactly.

    The captures use `CameraProjectionType.Orthographic`, so a perspective ray here
    would test occlusion along the wrong line and mark the wrong texels visible.
    `scale` is pixels per world unit: image height divided by the captured span.
    """
    M = rotation_matrix(rot)
    c = (P + offset - pos) @ M
    px = c[:, 0] * scale + W * 0.5
    py = H * 0.5 - c[:, 1] * scale
    return px, py, -c[:, 2]


def main():
    job = json.load(open(sys.argv[1], encoding="utf-8"))
    # Reuse the shared loader so this worker sees the same (group, usemtl) split as the main
    # bake. Keeping a second copy of the parser here is how the eyeball faces would creep
    # back into a visibility mask even though the atlas was fixed.
    V, T, groups, order = mv.load_obj(job["mesh"])

    target_groups = job.get("target_groups") or job.get("groups")
    target_faces, _used = mv.select_faces(
        groups, order, target_groups, job.get("target_materials"),
        job.get("exclude_groups") or [])
    if not target_faces:
        raise SystemExit("no target faces: groups=%s available=%s" % (target_groups, order))
    F = np.array(target_faces, dtype=np.int64)
    used = np.unique(F[:, 0:3])
    # Place the mesh by its BOUNDING-BOX centre, which is what the plugin records as
    # model_center and aims the cameras at. Using the vertex mean instead landed the
    # mesh 48 units off in Z, because vertex density is not symmetric.
    lo = V[used].min(axis=0)
    hi = V[used].max(axis=0)
    offset = np.asarray(job["scene_center"], dtype=np.float64) - (lo + hi) / 2.0

    W = H = int(job.get("screen", 1024))
    RES = int(job.get("resolution", 1024))
    OUT = job["out_dir"]
    os.makedirs(OUT, exist_ok=True)

    # Face normals, for the front-facing test.
    w0 = V[F[:, 0]] + offset
    w1 = V[F[:, 1]] + offset
    w2 = V[F[:, 2]] + offset
    normals = np.cross(w1 - w0, w2 - w0)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

    report = {}

    for view in job["views"]:
        pose = view["pose"]
        cam = view["camera"]
        pos = np.asarray(cam["position"], dtype=np.float64)
        rot = list(cam["rotation"])
        span = cam.get("span_world")
        rot_m = rotation_matrix(rot)
        if span:
            # Orthographic: pixels per world unit, matching the capture exactly.
            scale = H / float(span)
            proj = lambda P, off: project_ortho(P, rot, pos, scale, W, H, off)
            eye = lambda pts: np.full(len(pts), 1.0)  # parallel rays, all in front
        else:
            focal = (float(cam["height"]) * 0.5) / math.tan(
                math.radians(float(cam["fov"] or 50.0)) / 2.0)
            proj = lambda P, off: project(P, rot, pos, focal, W, H, off)
            eye = lambda pts: np.ones(len(pts))

        px, py, z = proj(V, offset)

        # Pass 1: screen-space z-buffer of the nearest triangle per pixel.
        zbuf = np.full((H, W), np.inf, dtype=np.float64)
        tv = F[:, 0:3]
        x0, x1, x2 = px[tv[:, 0]], px[tv[:, 1]], px[tv[:, 2]]
        y0, y1, y2 = py[tv[:, 0]], py[tv[:, 1]], py[tv[:, 2]]
        z0, z1, z2 = z[tv[:, 0]], z[tv[:, 1]], z[tv[:, 2]]

        for i in range(len(F)):
            if min(z0[i], z1[i], z2[i]) <= 1e-3:
                continue
            mnx = int(max(0, math.floor(min(x0[i], x1[i], x2[i]))))
            mxx = int(min(W - 1, math.ceil(max(x0[i], x1[i], x2[i]))))
            mny = int(max(0, math.floor(min(y0[i], y1[i], y2[i]))))
            mxy = int(min(H - 1, math.ceil(max(y0[i], y1[i], y2[i]))))
            if mxx < mnx or mxy < mny:
                continue
            den = (y1[i] - y2[i]) * (x0[i] - x2[i]) + (x2[i] - x1[i]) * (y0[i] - y2[i])
            if abs(den) < 1e-12:
                continue
            gy, gx = np.mgrid[mny:mxy + 1, mnx:mxx + 1]
            qx, qy = gx + 0.5, gy + 0.5
            l0 = ((y1[i] - y2[i]) * (qx - x2[i]) + (x2[i] - x1[i]) * (qy - y2[i])) / den
            l1 = ((y2[i] - y0[i]) * (qx - x2[i]) + (x0[i] - x2[i]) * (qy - y2[i])) / den
            l2 = 1.0 - l0 - l1
            ins = (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
            if not ins.any():
                continue
            zz = l0[ins] * z0[i] + l1[ins] * z1[i] + l2[ins] * z2[i]
            yy, xx = gy[ins], gx[ins]
            closer = zz < zbuf[yy, xx]
            zbuf[yy[closer], xx[closer]] = zz[closer]

        # Pass 2: walk texels, keep those front-facing and at the z-buffer depth.
        mask = np.zeros((RES, RES), dtype=np.uint8)
        uvp = T[F[:, 3:6]] * RES
        uvp[:, :, 1] = RES - uvp[:, :, 1]
        tol = float(job.get("depth_tolerance", 0.06))

        for i in range(len(F)):
            ux, uy = uvp[i, :, 0], uvp[i, :, 1]
            mnx = int(max(0, math.floor(ux.min())))
            mxx = int(min(RES - 1, math.ceil(ux.max())))
            mny = int(max(0, math.floor(uy.min())))
            mxy = int(min(RES - 1, math.ceil(uy.max())))
            if mxx < mnx or mxy < mny:
                continue
            den = (uy[1] - uy[2]) * (ux[0] - ux[2]) + (ux[2] - ux[1]) * (uy[0] - uy[2])
            if abs(den) < 1e-9:
                continue
            gy, gx = np.mgrid[mny:mxy + 1, mnx:mxx + 1]
            qx, qy = gx + 0.5, gy + 0.5
            l0 = ((uy[1] - uy[2]) * (qx - ux[2]) + (ux[2] - ux[1]) * (qy - uy[2])) / den
            l1 = ((uy[2] - uy[0]) * (qx - ux[2]) + (ux[0] - ux[2]) * (qy - uy[2])) / den
            l2 = 1.0 - l0 - l1
            ins = (l0 >= -0.001) & (l1 >= -0.001) & (l2 >= -0.001)
            if not ins.any():
                continue

            a = l0[ins][:, None]
            b = l1[ins][:, None]
            c = l2[ins][:, None]
            wx = a * w0[i, 0] + b * w1[i, 0] + c * w2[i, 0]
            wy = a * w0[i, 1] + b * w1[i, 1] + c * w2[i, 1]
            wz = a * w0[i, 2] + b * w1[i, 2] + c * w2[i, 2]
            pts = np.stack([wx[:, 0], wy[:, 0], wz[:, 0]], axis=1)

            # Front-facing. Under orthographic every ray is parallel, so the "toward
            # camera" direction is a constant - the camera basis's +Z column. Using
            # (pos - point) there would tilt the test by up to the model's own size.
            if span:
                toward = rot_m[:, 2]
                # normals[i] is a single 3-vector, so the test is one scalar for the
                # whole triangle; broadcast it to the triangle's texels.
                facing = np.full(len(pts), bool((normals[i] * toward).sum() > 0.0),
                                 dtype=bool)
            else:
                to_cam = pos[None, :] - pts
                facing = (to_cam * normals[i][None, :]).sum(axis=1) > 0
            if not facing.any():
                continue

            # Re-project the interpolated point the SAME way the z-buffer was built,
            # or the depth comparison is between two different camera models.
            sx, sy, sz = proj(pts, np.zeros(3))
            ok = facing & (sz > 1e-3) & (sx >= 0) & (sx < W) & (sy >= 0) & (sy < H)
            if not ok.any():
                continue
            sxi = np.clip(sx[ok].astype(np.int64), 0, W - 1)
            syi = np.clip(sy[ok].astype(np.int64), 0, H - 1)
            # Visible only if this surface is what the camera actually sees there.
            seen = np.abs(zbuf[syi, sxi] - sz[ok]) <= tol * np.maximum(sz[ok], 1.0)
            if not seen.any():
                continue
            txs = gx[ins][ok][seen]
            tys = gy[ins][ok][seen]
            mask[tys, txs] = 255

        out_path = os.path.join(OUT, "vis_%s.png" % pose)
        Image.fromarray(mask, "L").save(out_path)
        report[pose] = {"path": out_path, "coverage": round(float((mask > 0).mean()), 4)}

    with open(os.path.join(OUT, "visibility.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
