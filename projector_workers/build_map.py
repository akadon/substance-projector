"""Build a reusable UV -> artwork-coordinate table, once per mesh+camera setup.

The sampling geometry does not depend on the artwork. For every covered atlas texel we can
record, per view, the normalised position in that view's image. Then applying a different
texture is a table lookup instead of re-rasterising 59k triangles x 4 views and re-running
the alpha erosion on a 3072-square image.

Output: map.npz with
  texel        flat index of each sample (ty*RES+tx)
  view         which view the sample came from
  u, v         position in that view's image, normalised 0..1
  dup          float priority; when several samples share a texel the highest wins

Building it costs the same as one bake, but every later texture is a gather.
"""

import json
import math
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multiview_worker as mv

# Both directories are overridable so the worker does not depend on this machine's layout.
# The plugin passes them explicitly; the defaults only matter for a manual run.
JDIR = os.environ.get(
    "GP_JDIR",
    os.path.join(tempfile.gettempdir(), "substance_projector", "latest_session",
                 "multiview", "Body"))
OUT_DIR = os.environ.get(
    "GP_OUT_DIR",
    os.path.join(tempfile.gettempdir(), "substance_projector", "cache"))

# A triangle counts as "seen face-on" by a camera above this cosine. 0.35 is roughly
# 70 degrees off-axis - past that a planar view contributes almost nothing but stretched
# edge pixels, so it should not win an island.
FACE_ON = 0.35

# Steepness of the visibility ramp above the per-set grazing floor. The weight a camera gets
# for a texel is ((facing - min_facing) / (1 - min_facing)) ** POWER, so higher values hand a
# texel more decisively to the camera that saw it most head-on.
#
# This is only the DEFAULT. The per-job value was previously ignored: the weighting loop read
# this module constant directly instead of POWER, so every job ran at 2.0 no matter what the
# plugin asked for. That soft blend is what let side-view artwork creep across the muzzle and
# nose bridge - a 2.0 ramp still gives a grazing camera ~40% of a 45-degree neighbour's weight,
# so the profile drawing bled into the frontal face.
ANGLE_POWER = 2.0

# World positions are stored as integers at this many units per step. For nearest-surface
# lookup between texture sets, sub-millimetre precision is well past what matters, and int16
# keeps the cached map compact.
POS_SCALE = 100.0


def build(job, out_path):
    RES = int(job.get("resolution", 2048))
    SCR = int(job.get("screen", 1024))
    POWER = float(job.get("angle_power", 8.0))
    TOL = float(job.get("depth_tolerance", 0.04))
    MIN_FACING = float(job.get("min_facing", 0.20))

    V, T, groups, order = mv.load_obj(job["mesh"])

    # Target vs occluder, same split as multiview_worker. The target is what gets UV samples;
    # the occluder only fills the z-buffer so hidden surfaces cannot be sampled through.
    target_groups = job.get("target_groups")
    target_materials = job.get("target_materials")
    exclude = job.get("exclude_groups") or []
    if target_groups is None:
        target_groups = job.get("groups")   # jobs written before the split

    target_faces, _used = mv.select_faces(
        groups, order, target_groups, target_materials, exclude)
    if not target_faces:
        raise SystemExit("no target faces: groups=%s materials=%s available=%s"
                         % (target_groups, target_materials, order))
    F = np.array(target_faces, dtype=np.int64)

    occluder_faces, _okeys = mv.select_faces(
        groups, order, job.get("occluder_groups"), job.get("occluder_materials"),
        exclude)
    if not occluder_faces:
        occluder_faces = target_faces
    Fo = np.array(occluder_faces, dtype=np.int64)

    used = np.unique(F[:, 0:3])
    lo, hi = V[used].min(axis=0), V[used].max(axis=0)
    offset = (np.asarray(job["scene_center"], dtype=np.float64) - (lo + hi) / 2.0
              if job.get("scene_center") is not None else np.zeros(3))
    # The assembled model is already in world space, so an offset means the wrong group was
    # picked. Every time this has been non-zero it has been a bug.
    if job.get("assert_zero_offset") and np.any(np.abs(offset) > 1e-6):
        raise SystemExit("offset should be zero for the assembled model, got %s"
                         % offset.tolist())

    w0, w1, w2 = V[F[:, 0]] + offset, V[F[:, 1]] + offset, V[F[:, 2]] + offset
    normals = np.cross(w1 - w0, w2 - w0)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

    uvp = T[F[:, 3:6]] * RES
    uvp[:, :, 1] = RES - uvp[:, :, 1]

    # --- per-island view choice (identical to the worker) ---------------------
    face_scores = np.zeros((len(job["views"]), len(F)), dtype=np.float64)
    face_norm = np.zeros((len(job["views"]), len(F)), dtype=np.float64)
    face_area = np.zeros(len(F), dtype=np.float64)
    face_centres = (w0 + w1 + w2) / 3.0
    for vi, view in enumerate(job["views"]):
        rot_m = mv.rotation_matrix(list(view["camera"]["rotation"]))
        facing = normals @ rot_m[:, 2]
        face_norm[vi] = facing
        face_scores[vi] = np.where(facing > 0, facing ** POWER, -1.0)
    # Triangle area, so island scoring can be area weighted rather than triangle counted.
    face_area = np.linalg.norm(np.cross(w1 - w0, w2 - w0), axis=1) * 0.5
    face_area = np.maximum(face_area, 1e-9)

    # Default is per-TEXEL. Measured on this project: per-texel reaches 61.7% atlas
    # coverage on Body and 36.7% on Fluff, with views balanced 23/22/11/44 and 29/29/23/19.
    # Per-island collapses to 18.6% on the fur cards, because every card island is seen
    # edge-on by every camera and the vote then picks near-arbitrarily.
    #
    # Per-tile patching is not a problem in practice: the tint test (one colour per view)
    # confirmed each rendered pose is dominated by its own view's colour - front 48%,
    # left 64%, back 38%, right 76%.
    mode = os.environ.get("MAP_MODE", "texel")

    # The UV island union-find and the per-island camera vote are ONLY used by the
    # "island" mode. Building them unconditionally ran a full union-find over every triangle
    # on every map build and then threw the result away, since "texel" is the default.
    island_view, island_best, roots = {}, {}, None
    if mode == "island":
        uv_key = F[:, 3:6]
        parent = np.arange(len(F))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        from collections import defaultdict as _dd
        users = _dd(list)
        for tri in range(len(F)):
            for v in uv_key[tri]:
                users[int(v)].append(tri)
        for _v, tris in users.items():
            base = tris[0]
            for other in tris[1:]:
                ra, rb = find(base), find(other)
                if ra != rb:
                    parent[rb] = ra

        roots = np.array([find(i) for i in range(len(F))])
        for root in np.unique(roots):
            members = np.nonzero(roots == root)[0]
            area = face_area[members]
            total_area = float(area.sum())

            # Score a camera by the fraction of the island's AREA it sees reasonably
            # face-on, not by the sum of facing scores. Summing rewards a camera that catches
            # one strongly-facing sliver while most of the island is edge-on or behind it -
            # which is exactly how front-camera artwork ended up painted on the right flank,
            # arriving at the silhouette as dark patches.
            covered = (face_norm[:, members] >= FACE_ON) * area[None, :]
            share = covered.sum(axis=1) / max(total_area, 1e-9)
            # Break ties with the summed soft score so two cameras seeing the island equally
            # well resolve to the more directly-facing one.
            soft = face_scores[:, members].sum(axis=1) / max(total_area, 1e-9)
            combined = share * 10.0 + soft
            best = int(np.argmax(combined))
            island_view[int(root)] = best
            island_best[int(root)] = float(share[best])

    if mode == "island":
        face_view = np.array([island_view[int(r)] for r in roots], dtype=np.int64)
        face_ok = np.array([island_best[int(r)] > 1e-6 for r in roots], dtype=bool)
    else:
        # Per texel: the sample table keeps every triangle's contribution and the
        # strongest facing wins per texel during the dedupe below. This is the classic
        # multi-view choice and is the one that keeps each surface showing the camera
        # that actually saw it, which is what "correct from every side" requires.
        face_view = np.array([int(np.argmax(face_scores[:, i])) for i in range(len(F))],
                             dtype=np.int64)
        face_ok = np.array([face_scores[face_view[i], i] > 1e-6 for i in range(len(F))],
                           dtype=bool)

    texel_parts, view_parts, u_parts, v_parts, w_parts, pos_parts = [], [], [], [], [], []

    for vi, view in enumerate(job["views"]):
        cam = view["camera"]
        rot_m = mv.rotation_matrix(list(cam["rotation"]))
        pos = np.asarray(cam["position"], dtype=np.float64)
        scale = SCR / float(view["span_world"])
        toward = rot_m[:, 2]

        # z-buffer from the OCCLUDERS, so hidden targets cannot be sampled through them
        cs = mv.camera_space(V, rot_m, pos, offset)
        sx_all = cs[:, 0] * scale + SCR * 0.5
        sy_all = SCR * 0.5 - cs[:, 1] * scale
        sz_all = -cs[:, 2]
        zbuf = np.full((SCR, SCR), np.inf, dtype=np.float64)
        tv = Fo[:, 0:3]
        z0, z1, z2 = sz_all[tv[:, 0]], sz_all[tv[:, 1]], sz_all[tv[:, 2]]
        x0, x1, x2 = sx_all[tv[:, 0]], sx_all[tv[:, 1]], sx_all[tv[:, 2]]
        y0, y1, y2 = sy_all[tv[:, 0]], sy_all[tv[:, 1]], sy_all[tv[:, 2]]
        for i in range(len(Fo)):
            mnx = int(max(0, math.floor(min(x0[i], x1[i], x2[i]))))
            mxx = int(min(SCR - 1, math.ceil(max(x0[i], x1[i], x2[i]))))
            mny = int(max(0, math.floor(min(y0[i], y1[i], y2[i]))))
            mxy = int(min(SCR - 1, math.ceil(max(y0[i], y1[i], y2[i]))))
            if mxx < mnx or mxy < mny:
                continue
            gy, gx = np.mgrid[mny:mxy + 1, mnx:mxx + 1]
            l0, l1, l2, ins = mv.tri_barycentrics(
                x0[i], y0[i], x1[i], y1[i], x2[i], y2[i], gx + 0.5, gy + 0.5)
            if not ins.any():
                continue
            zz = l0[ins] * z0[i] + l1[ins] * z1[i] + l2[ins] * z2[i]
            yy, xx = gy[ins], gx[ins]
            closer = zz < zbuf[yy, xx]
            zbuf[yy[closer], xx[closer]] = zz[closer]

        for i in range(len(F)):
            if face_view[i] != vi or not face_ok[i]:
                continue
            facing = float(normals[i] @ toward)
            # Grazing-angle handling, in two parts.
            #
            # 1. A hard floor, because a triangle at 89 degrees to the camera covers a sliver of
            #    artwork that then stretches across many UV texels - the smeared stripes along
            #    limb silhouettes. The ~2-texel seam it leaves is filled by _grow_pyramid from
            #    clean neighbouring colour.
            # 2. Above that floor the weight RAMPS instead of jumping to full value. A pixel at
            #    the floor is worth almost nothing, rising smoothly to 1.0 head-on. This is what
            #    decides which camera wins a texel, so a face seen at 20 degrees no longer
            #    competes equally with one seen at 80 - and the transition between views is
            #    gradual rather than a step, which is where seam banding comes from.
            #
            # Per-set because a thin card is edge-on by design: a high floor on fur would drop
            # most of the set to fix a smear that matters far less there.
            if facing <= MIN_FACING:
                continue
            span = max(1.0 - MIN_FACING, 1e-6)
            ramp = (facing - MIN_FACING) / span           # 0 at the floor, 1 head-on
            weight_val = float(ramp ** POWER)
            ux, uy = uvp[i, :, 0], uvp[i, :, 1]
            mnx = int(max(0, math.floor(ux.min())))
            mxx = int(min(RES - 1, math.ceil(ux.max())))
            mny = int(max(0, math.floor(uy.min())))
            mxy = int(min(RES - 1, math.ceil(uy.max())))
            if mxx < mnx or mxy < mny:
                continue
            gy, gx = np.mgrid[mny:mxy + 1, mnx:mxx + 1]
            l0, l1, l2, ins = mv.tri_barycentrics(
                ux[0], uy[0], ux[1], uy[1], ux[2], uy[2], gx + 0.5, gy + 0.5)
            if not ins.any():
                continue
            a, b, c = l0[ins][:, None], l1[ins][:, None], l2[ins][:, None]
            px = a * w0[i, 0] + b * w1[i, 0] + c * w2[i, 0]
            py = a * w0[i, 1] + b * w1[i, 1] + c * w2[i, 1]
            pz = a * w0[i, 2] + b * w1[i, 2] + c * w2[i, 2]
            cc = mv.camera_space(np.stack([px[:, 0], py[:, 0], pz[:, 0]], axis=1),
                                 rot_m, pos, np.zeros(3))
            sxp = cc[:, 0] * scale + SCR * 0.5
            syp = SCR * 0.5 - cc[:, 1] * scale
            szp = -cc[:, 2]
            ok = (szp > 1e-6) & (sxp >= 0) & (sxp < SCR) & (syp >= 0) & (syp < SCR)
            if not ok.any():
                continue
            sxi = np.clip(sxp[ok].astype(np.int64), 0, SCR - 1)
            syi = np.clip(syp[ok].astype(np.int64), 0, SCR - 1)
            seen = np.abs(zbuf[syi, sxi] - szp[ok]) <= TOL * np.maximum(szp[ok], 1.0)
            if not seen.any():
                continue

            txs = gx[ins][ok][seen]
            tys = gy[ins][ok][seen]
            nx = sxp[ok][seen]
            ny = syp[ok][seen]

            texel_parts.append((tys * RES + txs).astype(np.int64))
            view_parts.append(np.full(len(txs), vi, dtype=np.int8))
            u_parts.append((nx / SCR).astype(np.float32))
            v_parts.append((ny / SCR).astype(np.float32))
            w_parts.append(np.full(len(txs), weight_val, dtype=np.float32))
            # The texel's world position, so a later pass can relate one texture set to
            # another in space rather than through UV neighbours. Stored quantised (see below)
            # to keep the map file small.
            # px/py/pz are already (n, 1) column vectors; concatenate to get (n, 3).
            pos_parts.append(np.concatenate(
                [px[ok][seen], py[ok][seen], pz[ok][seen]], axis=1).astype(np.float32))

    texel = np.concatenate(texel_parts)
    view = np.concatenate(view_parts)
    u = np.concatenate(u_parts)
    v = np.concatenate(v_parts)
    weight = np.concatenate(w_parts)
    pos = np.concatenate(pos_parts)

    # Keep one sample per texel: the strongest facing. Sorting once and taking the last
    # occurrence of each texel is enough and keeps the table small.
    order = np.lexsort((weight, texel))
    texel_s, view_s = texel[order], view[order]
    u_s, v_s, w_s = u[order], v[order], weight[order]
    pos_s = pos[order]
    last = np.ones(len(texel_s), dtype=bool)
    last[:-1] = texel_s[:-1] != texel_s[1:]
    np.savez_compressed(
        out_path,
        texel=texel_s[last], view=view_s[last],
        u=u_s[last], v=v_s[last], weight=w_s[last],
        # Centimetre-scale integers are plenty for nearest-surface lookup and much smaller
        # than float32. Scale is stored so the reader can undo it exactly. int32 rather than
        # int16 because a model in millimetre-ish units would overflow int16 at 100x.
        pos=np.round(pos_s[last] * POS_SCALE).astype(np.int32),
        pos_scale=np.float32(POS_SCALE),
        poses=np.array([str(v["pose"]) for v in job["views"]]),
        resolution=np.int32(RES), views=np.int32(len(job["views"])))
    return int(last.sum())


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    # A job path may be passed explicitly; otherwise fall back to the set's session job.
    job_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(JDIR, "job.json")
    with open(job_path, encoding="utf-8-sig") as fh:
        job = json.load(fh)

    # MAP_OUT selects the output file. Without it every set would write bodymap.npz and
    # the second build would silently consume the first - which is exactly how the Body
    # map went missing and the apply fell back to an 18.6% coverage atlas.
    out_name = os.environ.get("MAP_OUT", "bodymap.npz")
    out_path = out_name if os.path.isabs(out_name) else os.path.join(OUT_DIR, out_name)
    t0 = time.time()
    n = build(job, out_path)
    print(json.dumps({"samples": n, "seconds": round(time.time() - t0, 2),
                      "out": out_path}))
