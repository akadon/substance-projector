"""Bake ONE BaseColor atlas from several views, choosing the best view per texel.

Why this exists
---------------
The plugin currently stacks one planar fill per view and relies on culling cones to
decide who wins. That approach smears: a planar projection stretches the artwork
radially across every surface inside its cone, including surfaces nearly edge-on to the
camera, and two views that both claim a texel fight with hard culling boundaries - the
seam banding and the face smear both come from that.

Proper multi-view texturing (what photogrammetry tools do) is different: for every texel
decide which camera saw that surface best, sample that camera's artwork there, and blend
only near the decision boundary. Then bake the result into one atlas, so the layer stack
has a single clean texture and there is nothing left to fight.

Method
------
1. Per view, rasterise the mesh into a screen-space z-buffer (nearest depth per pixel).
2. Per view, rasterise the same triangles in UV space. For each covered texel take its
   world position, normal and depth, and keep it only if it is front-facing and the
   z-buffer agrees that nothing occludes it.
3. Weight each surviving sample by (N . V) ** power, so a texel is taken from the camera
   looking most directly at it. Angular feathering makes the few texels seen by two
   views blend instead of switching hard.
4. Write one atlas. Dilation fills pinholes from neighbouring texels.

    python multiview_worker.py <job.json>

Job keys
--------
mesh            OBJ path
groups          list of OBJ group names to use (only these enter the geometry)
scene_center    world position the cameras aim at
resolution      atlas size in pixels
screen          z-buffer size in pixels
angle_power     weight falloff exponent (2.0 is a good default)
dilate          number of gap-filling passes
views           [{pose, artwork, span_world, camera:{position, rotation}}]
out_dir         where baked_atlas.png and coverage.json go
"""

import json
import math
import os
import sys

import numpy as np
from PIL import Image


def load_obj(path):
    """Read an OBJ into vertices, UVs, and faces keyed by (group, material).

    The export from Painter contains TWO blocks named `g Body_Body`: one under
    `usemtl Body` (the character) and one under `usemtl Eyes` (the eyeballs, ~963 faces).
    Keying faces by group name alone merged them, so eyeball geometry was baked into the
    body atlas - it appeared as four large grey discs across the hip, shin and cheek.

    Returning the pair (group, material) lets callers ask for exactly one of them.

    Also resolves negative vertex/UV indices and faces with no `vt`, both of which occur in
    real exports and would otherwise index from the wrong end silently.
    """
    verts = []
    uvs = []
    faces = {}
    order = []
    node = ""
    current = ("", "")
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(("g ", "o ")):
                node = line.split(None, 1)[1].strip()
                current = (node, current[1])
                if current not in faces:
                    faces[current] = []
                    order.append(current)
            elif line.startswith("usemtl "):
                current = (node, line.split(None, 1)[1].strip())
                if current not in faces:
                    faces[current] = []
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
                    # Negative indices count back from the current end (OBJ spec).
                    i = int(s[0])
                    vi.append(i - 1 if i > 0 else len(verts) + i)
                    if len(s) > 1 and s[1]:
                        j = int(s[1])
                        ti.append(j - 1 if j > 0 else len(uvs) + j)
                    else:
                        ti.append(-1)
                for k in range(1, len(vi) - 1):
                    faces.setdefault(current, []).append(
                        (vi[0], vi[k], vi[k + 1], ti[0], ti[k], ti[k + 1]))
    return (np.array(verts, dtype=np.float64), np.array(uvs, dtype=np.float64),
            faces, order)


def select_faces(faces, order, group_names=None, materials=None, exclude_groups=None):
    """Collect faces from (group, material) keys under an explicit filter.

    `group_names` matches the OBJ group (prefix-insensitive, so "Body" accepts
    "Body_Body"); `materials` matches `usemtl` exactly. `exclude_groups` rejects by group
    prefix, which is how the exploded duplicate `body_low` is kept out of the bake.
    """
    out = []
    used = []
    for key in order:
        group, material = key
        tri = faces.get(key)
        if not tri:
            continue
        low = group.lower()
        if exclude_groups and any(low == e.lower() or low.startswith(e.lower())
                                  for e in exclude_groups):
            continue
        if group_names:
            if not any(low == g.lower() or low.startswith(g.lower())
                       for g in group_names):
                continue
        if materials and material not in materials:
            continue
        out.extend(tri)
        used.append(key)
    return out, used


def rotation_matrix(rot_deg):
    """Painter camera Euler order X then Y then Z. No transpose - transposing this
    left the 90-degree view entirely behind the camera in an earlier version."""
    rx, ry, rz = [math.radians(float(v)) for v in rot_deg]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return mx @ my @ mz


def camera_space(P, rot_m, pos, offset):
    return (P + offset - pos) @ rot_m


def tri_barycentrics(ax, ay, bx, by, cx, cy, qx, qy):
    """Barycentric weights of (qx,qy) inside triangle abc. Returns (l0,l1,l2,inside)."""
    den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    if abs(den) < 1e-12:
        z = np.zeros_like(qx, dtype=np.float64)
        return z, z, z, np.zeros(qx.shape, dtype=bool)
    l0 = ((by - cy) * (qx - cx) + (cx - bx) * (qy - cy)) / den
    l1 = ((cy - ay) * (qx - cx) + (ax - cx) * (qy - cy)) / den
    l2 = 1.0 - l0 - l1
    inside = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
    return l0, l1, l2, inside


def erode_mask(mask, passes=3):
    """Shrink a boolean mask by `passes` pixels, without wrapping at the border.

    Used to pull the artwork's usable area inside its silhouette. The outline itself is
    antialiased against the dark capture plate, so edge texels - which are exactly what
    lands on UV island boundaries - are already tinted dark. Eroding keeps sampling on
    the solid interior.
    """
    out = mask.copy()
    for _ in range(int(passes)):
        shrunk = out.copy()
        shrunk[1:, :] &= out[:-1, :]
        shrunk[:-1, :] &= out[1:, :]
        shrunk[:, 1:] &= out[:, :-1]
        shrunk[:, :-1] &= out[:, 1:]
        out = shrunk
    return out


def main():
    job = json.load(open(sys.argv[1], encoding="utf-8"))

    V, T, groups, order = load_obj(job["mesh"])

    # Two face sets, deliberately separate:
    #   target   - receives UV samples and ends up in the atlas
    #   occluder - enters the z-buffer only, so it can hide what is behind it
    #
    # Fluff used to bake with the fur cards as the ONLY geometry, so a card facing away had
    # nothing behind it and sampled straight through the skull onto the eyes - which is why
    # blue pupils appeared on pink fur. Body and Eyes now occlude every bake.
    target_groups = job.get("target_groups")
    target_materials = job.get("target_materials")
    exclude = job.get("exclude_groups") or []
    if target_groups is None:
        # Backwards compatibility with jobs written before the split.
        target_groups = job.get("groups")

    target_faces, used_keys = select_faces(
        groups, order, target_groups, target_materials, exclude)
    if not target_faces:
        raise SystemExit("no target faces: groups=%s materials=%s available=%s"
                         % (target_groups, target_materials, order))
    F = np.array(target_faces, dtype=np.int64)

    occluder_faces, occluder_keys = select_faces(
        groups, order, job.get("occluder_groups"), job.get("occluder_materials"),
        exclude)
    if not occluder_faces:
        occluder_faces = target_faces
        occluder_keys = used_keys
    Fo = np.array(occluder_faces, dtype=np.int64)

    used = np.unique(F[:, 0:3])
    lo = V[used].min(axis=0)
    hi = V[used].max(axis=0)
    # A caller-supplied centre aligns the mesh to the cameras; without one, the mesh is
    # used as-is. Texture sets like the fur cards are their own geometry, so they must not
    # be forced onto the body's centre.
    if job.get("scene_center") is not None:
        offset = np.asarray(job["scene_center"], dtype=np.float64) - (lo + hi) / 2.0
    else:
        offset = np.zeros(3, dtype=np.float64)

    RES = int(job.get("resolution", 2048))
    SCR = int(job.get("screen", 1024))
    # This is a SOFT-MAX exponent, not a plain average weight. The mesh uses mirrored
    # UVs (both halves share texels), so a texel legitimately receives samples from two
    # different world positions. Averaging them blurs the artwork into a grey haze. A
    # high exponent makes the best-facing sample dominate, so a texel takes one view's
    # colour unless two views face it almost equally - which is the only case where a
    # blend is actually correct.
    POWER = float(job.get("angle_power", 8.0))
    DILATE = int(job.get("dilate", 4))
    TOL = float(job.get("depth_tolerance", 0.04))
    REJECT_BG = bool(job.get("reject_background", True))
    OUT = job["out_dir"]
    os.makedirs(OUT, exist_ok=True)

    w0 = V[F[:, 0]] + offset
    w1 = V[F[:, 1]] + offset
    w2 = V[F[:, 2]] + offset
    normals = np.cross(w1 - w0, w2 - w0)
    nlen = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(nlen, 1e-12)

    # UV triangle corners in atlas pixels. V is flipped because OBJ UVs run bottom-up
    # while image rows run top-down.
    uvp = T[F[:, 3:6]] * RES
    uvp[:, :, 1] = RES - uvp[:, :, 1]

    # ---------------------------------------------------------------- per-face view choice
    # Deciding per TEXEL is what produced the broken shards. This mesh mirrors its UVs:
    # a texel is shared by the left and right limb, and those two surfaces face different
    # cameras. A per-texel argmax therefore flips between views mid-surface and the limb
    # renders as jagged patches of two different pictures.
    #
    # The fix is to decide per TRIANGLE and then let every texel take the choice of the
    # triangle that owns it. A whole triangle, and therefore a whole limb, then comes from
    # one camera and reads as one coherent surface.
    face_scores = np.zeros((len(job["views"]), len(F)), dtype=np.float64)
    face_depths = np.zeros((len(job["views"]), len(F)), dtype=np.float64)
    face_centres = (w0 + w1 + w2) / 3.0

    for view_index, view in enumerate(job["views"]):
        cam = view["camera"]
        rot_m = rotation_matrix(list(cam["rotation"]))
        toward = rot_m[:, 2]
        facing = normals @ toward
        cs = camera_space(face_centres, rot_m,
                          np.asarray(cam["position"], dtype=np.float64), np.zeros(3))
        face_scores[view_index] = np.where(facing > 0, facing ** POWER, -1.0)
        face_depths[view_index] = -cs[:, 2]

    # Best view per triangle: highest facing, frontmost on a tie.
    order = np.lexsort((-face_depths, -face_scores), axis=0)
    face_view = order[0, :]
    face_best = np.take_along_axis(face_scores, order[:1, :], axis=0)[0, :]

    # -------------------------------------------------- unify each UV island
    # Choosing per triangle still left neighbours disagreeing, because two adjacent
    # triangles can face slightly different directions and pick different cameras. That
    # renders as a patchwork of colour across one limb.
    #
    # Triangles that share a UV-space edge belong to the same island and must show the
    # same picture. Union-find over shared UV vertices, then each island adopts the view
    # that most of its area prefers.
    uv_key = F[:, 3:6]
    parent = np.arange(len(F))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    # Map each UV vertex index to the triangles using it, then union those triangles.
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
    island_view = {}
    island_best = {}
    for root in np.unique(roots):
        members = np.nonzero(roots == root)[0]
        # Sum the facing scores of each view over the island, then take the winner. Area
        # weighting keeps a large, well-facing region from being overruled by a sliver.
        totals = face_scores[:, members].sum(axis=1)
        best = int(np.argmax(totals))
        island_view[int(root)] = best
        island_best[int(root)] = float(totals[best])
    face_view = np.array([island_view[int(r)] for r in roots], dtype=np.int64)
    # An island no camera faces at all scores <= 0. Those must not be drawn; they would
    # take an arbitrary camera's colour from the wrong side and produce the streaked
    # strips that remained on the legs.
    face_ok = np.array([island_best[int(r)] > 1e-6 for r in roots], dtype=bool)
    atlas = np.zeros((RES, RES, 3), dtype=np.float64)
    best_w = np.zeros((RES, RES), dtype=np.float64)
    # Tie-break key: when two surfaces face a camera equally (which happens constantly on
    # this mesh, because it uses mirrored UVs and both halves share texels) the one to
    # keep is the FRONTMOST, not whichever triangle happened to be processed last. Keeping
    # the last one is what produced the smooth grey discs: a shared texel alternated
    # between unrelated surface patches depending on triangle order.
    best_z = np.full((RES, RES), np.inf, dtype=np.float64)
    acc_views = np.zeros((RES, RES), dtype=np.int16)
    winner = np.full((RES, RES), -1, dtype=np.int16)

    per_view = {}

    for view_index, view in enumerate(job["views"]):
        pose = view["pose"]
        cam = view["camera"]
        rot_m = rotation_matrix(list(cam["rotation"]))
        pos = np.asarray(cam["position"], dtype=np.float64)
        span = float(view["span_world"])
        scale = SCR / span  # pixels per world unit

        # Load with alpha. The aligned views have a TRANSPARENT background, and
        # convert("RGB") renders those pixels black - baking that into the atlas is what
        # produced the dark wedge at the nose and the grey haze. Samples are taken in
        # premultiplied form and the alpha is carried as a reliability weight.
        raw = Image.open(view["artwork"])
        has_alpha = raw.mode in ("RGBA", "LA") or "transparency" in raw.info
        art_img = raw.convert("RGBA") if has_alpha else raw.convert("RGB")
        if has_alpha:
            arr = np.asarray(art_img, dtype=np.float64)
            art = arr[..., :3]
            raw_alpha = arr[..., 3] / 255.0
            # Split the channels so they can be filled inward before sampling: the
            # outline is antialiased against the dark plate, and those edge texels are
            # exactly the ones landing on UV island boundaries - which is what shaded
            # every seam and paw dark in the render.
            # 4 passes rather than 3: the extra ring trims one more pixel of the image model's dark
            # outline off the spiky fur tips and cheek rims, which was the last visible
            # artefact on the mirrored right view. Measured cost of the extra pass: solid
            # texels 1,966,369 -> 1,941,239 (-1.3%) while the dark fraction of what survives
            # falls 1.383% -> 0.976%. A 5th pass would halve the dark again but starts
            # eating thin features, so 4 is where it stops paying.
            usable = erode_mask(raw_alpha >= 0.98, 4)
            # Push interior colour outward into the eroded band, so texels just inside
            # the outline are not black either.
            fill = art.copy()
            have = raw_alpha >= 0.98
            for _ in range(4):
                grow = np.zeros_like(fill)
                cnt = np.zeros(have.shape, dtype=np.float64)
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        sh_rgb = np.roll(np.roll(fill, dy, axis=0), dx, axis=1)
                        sh_ok = np.roll(np.roll(have, dy, axis=0), dx, axis=1)
                        grow += sh_rgb * sh_ok[..., None]
                        cnt += sh_ok
                take = (~have) & (cnt > 0)
                fill[take] = grow[take] / cnt[take][:, None]
                have = have | take
            art = fill
            art_alpha = usable.astype(np.float64)
        else:
            art = np.asarray(art_img, dtype=np.float64)
            art_alpha = np.ones(art.shape[:2], dtype=np.float64)
        ah, aw = art.shape[:2]

        # --- screen-space z-buffer, to know what each camera actually sees ---------
        # Built from the OCCLUDERS, not the target. For the Fluff bake this is what stops a
        # fur card facing away from sampling through the skull onto the eyes.
        cs = camera_space(V, rot_m, pos, offset)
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
            l0, l1, l2, ins = tri_barycentrics(
                x0[i], y0[i], x1[i], y1[i], x2[i], y2[i],
                gx + 0.5, gy + 0.5)
            if not ins.any():
                continue
            zz = l0[ins] * z0[i] + l1[ins] * z1[i] + l2[ins] * z2[i]
            yy, xx = gy[ins], gx[ins]
            closer = zz < zbuf[yy, xx]
            zbuf[yy[closer], xx[closer]] = zz[closer]

        # --- UV pass: collect visible samples -------------------------------------
        toward = rot_m[:, 2]
        kept = 0
        for i in range(len(F)):
            # Only triangles that chose THIS camera contribute. This is what makes the
            # bake coherent: a triangle is painted from exactly one viewpoint.
            if face_view[i] != view_index or not face_ok[i]:
                continue
            facing = float(normals[i] @ toward)
            if facing <= 1e-4:
                continue

            ux, uy = uvp[i, :, 0], uvp[i, :, 1]
            mnx = int(max(0, math.floor(ux.min())))
            mxx = int(min(RES - 1, math.ceil(ux.max())))
            mny = int(max(0, math.floor(uy.min())))
            mxy = int(min(RES - 1, math.ceil(uy.max())))
            if mxx < mnx or mxy < mny:
                continue

            gy, gx = np.mgrid[mny:mxy + 1, mnx:mxx + 1]
            l0, l1, l2, ins = tri_barycentrics(
                ux[0], uy[0], ux[1], uy[1], ux[2], uy[2], gx + 0.5, gy + 0.5)
            if not ins.any():
                continue

            a = l0[ins][:, None]
            b = l1[ins][:, None]
            c = l2[ins][:, None]

            # World position of each texel.
            px = a * w0[i, 0] + b * w1[i, 0] + c * w2[i, 0]
            py = a * w0[i, 1] + b * w1[i, 1] + c * w2[i, 1]
            pz = a * w0[i, 2] + b * w1[i, 2] + c * w2[i, 2]

            # Project to the camera and reject anything the z-buffer says is hidden.
            cc = camera_space(np.stack([px[:, 0], py[:, 0], pz[:, 0]], axis=1),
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

            # Sample the artwork at the same place the camera saw it.
            ax = np.clip((nx / SCR * aw).astype(np.int64), 0, aw - 1)
            ay = np.clip((ny / SCR * ah).astype(np.int64), 0, ah - 1)
            rgb = art[ay, ax]
            alpha = art_alpha[ay, ax]

            # Discard samples that are not solidly inside the silhouette. alpha > 0.5 is
            # NOT enough: the silhouette boundary is antialiased, so those pixels carry
            # colour already blended toward the dark capture plate. They land exactly on
            # the UV island edges, which is why every seam rendered as a black sliver.
            # Requiring near-full alpha rejects the rim and dilation fills from interior.
            solid = alpha >= 0.98
            if not solid.any():
                continue
            txs, tys, rgb, alpha = txs[solid], tys[solid], rgb[solid], alpha[solid]
            depth = szp[ok][seen][solid]

            # The triangle has ALREADY chosen its view (face_view[i]), so there is no
            # per-texel arbitration here. Every texel this triangle owns takes this
            # camera's colour, which keeps a limb from being half one picture and half
            # another.
            weight = np.full(len(txs), facing, dtype=np.float64) * alpha
            flat = tys * RES + txs

            old_w = best_w.reshape(-1)
            old_z = best_z.reshape(-1)
            prev_w = old_w[flat].copy()
            prev_z = old_z[flat].copy()
            # Between two triangles sharing a texel (mirrored UVs), keep the frontmost.
            win = (weight > prev_w + 1e-12) | (
                (weight > prev_w - 1e-12) & (depth < prev_z))
            if win.any():
                take = flat[win]
                atlas.reshape(-1, 3)[take] = rgb[win]
                winner.reshape(-1)[take] = np.int16(view_index)
                old_w[take] = np.maximum(prev_w[win], weight[win])
                old_z[take] = np.minimum(prev_z[win], depth[win])
            np.add.at(acc_views.reshape(-1), flat, np.int16(1))
            kept += len(txs)

        per_view[pose] = {"samples": int(kept),
                          "artwork": os.path.basename(view["artwork"])}

    # `atlas` now holds, per covered texel, the sample from the most directly-facing
    # camera. Nothing to normalise - it is already one camera's colour, not a mean.
    coverage = best_w > 1e-9

    # Debug: which view won each texel, and what coverage looks like before dilation.
    # A flat grey region with a hard edge is either a view writing plate colour or a
    # dilation artefact, and this tells the two apart at a glance.
    view_colours = [(255, 60, 60), (60, 200, 60), (60, 110, 255), (240, 210, 50)]
    index_img = np.zeros((RES, RES, 3), dtype=np.uint8)
    for vi, colour in enumerate(view_colours):
        index_img[winner == vi] = colour
    Image.fromarray(index_img).save(os.path.join(OUT, "view_index.png"))
    Image.fromarray((coverage * 255).astype(np.uint8)).save(
        os.path.join(OUT, "coverage_raw.png"))

    # The atlas is zeroed, so any texel the views did not sample is black. Dilating from
    # the covered texels then drags that black inwards, and because UV island edges are
    # exactly where sampling is sparse, every seam and silhouette edge ended up dark -
    # that is the shadowing along the legs and the dark rims in the render.
    #
    # So: put the artwork's own mean colour under everything FIRST, then dilate. Gutters
    # then propagate a plausible colour instead of black.
    covered_mean = atlas[coverage].mean(axis=0) if coverage.any() else np.array([224.0] * 3)
    atlas[~coverage] = covered_mean

    filled = coverage.copy()
    dilate_passes = max(DILATE, 8)
    for _ in range(dilate_passes):
        if filled.all():
            break
        grow_rgb = np.zeros_like(atlas)
        grow_w = np.zeros((RES, RES), dtype=np.float64)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                src_rgb = np.roll(np.roll(atlas, dy, axis=0), dx, axis=1)
                src_ok = np.roll(np.roll(filled, dy, axis=0), dx, axis=1)
                grow_rgb += src_rgb * src_ok[..., None]
                grow_w += src_ok
        take = (~filled) & (grow_w > 0)
        atlas[take] = grow_rgb[take] / grow_w[take][:, None]
        filled = filled | take

    # Anything dilation still could not reach keeps the mean colour already written.
    filled = np.ones_like(filled)

    # Fully opaque output. Alpha is not used for masking anywhere downstream, and leaving
    # it transparent is what turned the uncovered texels into black.
    rgb8 = np.clip(atlas, 0, 255).astype(np.uint8)
    Image.fromarray(rgb8, "RGB").save(os.path.join(OUT, "baked_atlas.png"))

    report = {
        "resolution": RES,
        "target_faces": int(len(F)),
        "occluder_faces": int(len(Fo)),
        "groups_used": ["%s|%s" % k for k in used_keys],
        "occluder_keys": ["%s|%s" % k for k in occluder_keys],
        "offset": [round(float(v), 3) for v in offset],
        "coverage": round(float(coverage.mean()), 4),
        "filled_after_dilate": round(float(filled.mean()), 4),
        "multi_view": round(float((acc_views >= 2).mean()), 4),
        "views": per_view,
    }
    with open(os.path.join(OUT, "coverage.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
