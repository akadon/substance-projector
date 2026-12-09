"""Paint an eye texture into each eye UV island, procedurally.

WHY NOT PROJECT AN IMAGE
The eye UV set is a sphere unwrap: one 3D position can appear up to 32 times in UV, and the
two eyeballs occupy four separate disk islands. Sampling a photo of an eye through that
mapping produced concentric rings no matter how the ray was cast, because the photo's own
concentric structure got re-projected on top of the unwrap's.

WHY A RADIAL GRADIENT IS CORRECT HERE
On a sphere unwrap, UV distance from the island centre equals the polar angle from the front
pole. So a radially symmetric texture in UV becomes a radially symmetric eye on the ball:
  r = 0.00  -> the point aimed straight at the viewer -> pupil
  r ~ 0.45  -> iris
  r = 1.00  -> the far side / silhouette -> sclera edge and lid shadow
That is exactly the structure of a real eye texture, it needs no camera, and it cannot ring.

Colours come from the job so a different creature only needs different values.

    python eye_worker.py <job.json>
"""

import json
import os
import sys

import numpy as np
from PIL import Image


def read_obj(path):
    verts, uvs, faces = [], [], []
    mtl = "?"
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("usemtl "):
                mtl = line.split(None, 1)[1].strip()
            elif line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("vt "):
                p = line.split()
                uvs.append((float(p[1]), 1.0 - float(p[2])))
            elif line.startswith("f "):
                pairs = []
                for token in line.split()[1:]:
                    parts = token.split("/")
                    i = int(parts[0])
                    # OBJ allows negative (relative) indices; -1 is the most recent vertex.
                    vi = i - 1 if i > 0 else len(verts) + i
                    ti = -1
                    if len(parts) > 1 and parts[1]:
                        t = int(parts[1])
                        ti = t - 1 if t > 0 else len(uvs) + t
                    pairs.append((vi, ti))
                if len(pairs) >= 3:
                    faces.append((mtl, pairs))
    return np.asarray(verts, dtype=np.float64), np.asarray(uvs, dtype=np.float64), faces


def islands(verts, uvs, faces, material):
    """One entry per UV connected component of the eye faces.

    The eye set is NOT two islands. Each eyeball is a sphere unwrap that lands on TWO UV
    disks, so there are four in total. Grouping only by 3D X collapsed each pair into one
    bounding box that spanned the empty UV space between them - producing two giant circles
    centred on nothing, overlapping across the whole atlas instead of an iris in each disk.

    Union-find on shared `vt` indices gives the real components. Each component is then sized
    from its own extent, so the pupil lands in the middle of each disk.
    """
    comp_faces = []
    for mtl, pairs in faces:
        if mtl != material:
            continue
        tis = [ti for _vi, ti in pairs if 0 <= ti < len(uvs)]
        if len(tis) >= 3:
            comp_faces.append(tis)
    if not comp_faces:
        return {}

    parent = {}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for tis in comp_faces:
        for ti in tis:
            parent.setdefault(ti, ti)
        for ti in tis[1:]:
            union(tis[0], ti)

    groups = {}
    for tis in comp_faces:
        root = find(tis[0])
        bucket = groups.setdefault(root, {"ti": set()})
        bucket["ti"].update(tis)

    out = {}
    raw = []
    for idx, (root, bucket) in enumerate(sorted(groups.items())):
        tis = sorted(bucket["ti"])
        pts = np.asarray([uvs[ti] for ti in tis])
        if not len(pts):
            continue
        raw.append({
            "centre": (float((pts[:, 0].min() + pts[:, 0].max()) / 2.0),
                       float((pts[:, 1].min() + pts[:, 1].max()) / 2.0)),
            "size": (float(pts[:, 0].max() - pts[:, 0].min()),
                     float(pts[:, 1].max() - pts[:, 1].min())),
            "points": int(len(pts)),
        })

    # Merge NESTED islands. One eyeball is a sphere unwrap that lands as several concentric
    # UV rings - measured here as radii 0.244 / 0.139 / 0.048 around the SAME centre. Painting
    # each ring with its own radial ramp would nest three irises inside one another, so rings
    # sharing a centre are one eye and the ramp must use the LARGEST radius.
    TOL = 0.03
    merged = []
    # Largest first, so the OUTER boundary ring anchors each cluster's centre and radius.
    # Iterating in file order let a tiny inner ring (r=0.048) anchor a cluster whose outer
    # ring is r=0.244, producing a pupil-sized eye in the middle of the real island.
    for isl in sorted(raw, key=lambda i: i["size"][0] * i["size"][1], reverse=True):
        for m in merged:
            if (abs(isl["centre"][0] - m["centre"][0]) < TOL
                    and abs(isl["centre"][1] - m["centre"][1]) < TOL):
                m["size"] = (max(m["size"][0], isl["size"][0]),
                             max(m["size"][1], isl["size"][1]))
                m["points"] += isl["points"]
                break
        else:
            merged.append(dict(isl))

    for idx, isl in enumerate(merged):
        cx, cy = isl["centre"]
        sw, sh = isl["size"]
        # Label by position so logs are readable; the key only has to be unique.
        side = "right" if cx > 0.5 else "left"
        out["%s_%d" % (side, idx)] = {
            "centre": (cx, cy),
            "size": (sw, sh),
            "bbox": (cx - sw / 2.0, cy - sh / 2.0, cx + sw / 2.0, cy + sh / 2.0),
            "points": isl["points"],
        }
    return out


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def main():
    job_path = sys.argv[1]
    with open(job_path, "r", encoding="utf-8-sig") as fh:
        job = json.load(fh)

    verts, uvs, faces = read_obj(job["mesh"])
    material = job.get("material", "Eyes")
    res = int(job.get("resolution", 2048))

    cols = job.get("colours") or {}
    pupil_col = np.array(cols.get("pupil", [8, 8, 10]), dtype=np.float32)
    iris_in = np.array(cols.get("iris_inner", [214, 150, 60]), dtype=np.float32)
    iris_out = np.array(cols.get("iris_outer", [120, 70, 26]), dtype=np.float32)
    sclera = np.array(cols.get("sclera", [226, 220, 210]), dtype=np.float32)
    rim = np.array(cols.get("rim", [26, 18, 14]), dtype=np.float32)

    # Radii as a fraction of the island radius.
    #
    # 0.34 / 0.86 rather than 0.34 / 0.72. At 0.72 the sclera occupied the outer 28% of the
    # ball, which on a stylised creature reads as a pale RING around the iris rather than as an
    # eye - that halo was the most visible defect on the face. A real canine eye is almost all
    # iris from the front; only a thin sliver of sclera shows at the corners. Pushing the iris
    # to 0.86 and keeping the rim dark leaves the pale band only at the very edge.
    pupil_r = float(job.get("pupil_radius", 0.34))
    iris_r = float(job.get("iris_radius", 0.86))

    isl = islands(verts, uvs, faces, material)
    if not isl:
        raise SystemExit("no eye faces for material %r" % material)

    atlas = np.zeros((res, res, 3), dtype=np.float32)
    covered = np.zeros((res, res), dtype=bool)
    info = {}

    for side, spec in isl.items():
        cu, cv = spec["centre"]
        su, sv = spec["size"]
        # A disk island fills its bbox, so half the smaller span is the radius in UV.
        ru, rv = su / 2.0, sv / 2.0

        px0 = max(0, int(np.floor(spec["bbox"][0] * res)))
        px1 = min(res, int(np.ceil(spec["bbox"][2] * res)) + 1)
        py0 = max(0, int(np.floor(spec["bbox"][1] * res)))
        py1 = min(res, int(np.ceil(spec["bbox"][3] * res)) + 1)
        if px1 <= px0 or py1 <= py0:
            continue

        gx, gy = np.meshgrid(np.arange(px0, px1) + 0.5, np.arange(py0, py1) + 0.5)
        # Normalised radius: 0 at the island centre (front pole), 1 at its edge.
        du = (gx / res - cu) / max(ru, 1e-9)
        dv = (gy / res - cv) / max(rv, 1e-9)
        r = np.hypot(du, dv)

        # Concentric bands, blended with smoothstep so there are no hard edges.
        iris_mix = smoothstep(iris_r * 0.55, iris_r, r)          # inner -> outer iris
        iris = iris_in * (1.0 - iris_mix[..., None]) + iris_out * iris_mix[..., None]

        # Beyond the iris: sclera, then a dark lid shadow at the very edge.
        to_sclera = smoothstep(iris_r - 0.02, iris_r + 0.06, r)[..., None]
        col = iris * (1.0 - to_sclera) + sclera * to_sclera
        to_rim = smoothstep(0.90, 1.00, r)[..., None]
        col = col * (1.0 - to_rim) + rim * to_rim

        # Pupil last so it stays round on top of everything.
        to_pupil = (1.0 - smoothstep(pupil_r - 0.02, pupil_r + 0.02, r))[..., None]
        col = col * (1.0 - to_pupil) + pupil_col * to_pupil

        # Only inside the disk (r <= 1); outside is not eye geometry.
        inside = r <= 1.0
        region = atlas[py0:py1, px0:px1]
        region[inside] = col[inside]
        covered[py0:py1, px0:px1][inside] = True

        info[side] = {
            "centre_uv": [round(cu, 4), round(cv, 4)],
            "radius_uv": [round(ru, 4), round(rv, 4)],
            "points": spec["points"],
        }

    out = np.where(covered[..., None], atlas, 0.0)
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB").save(job["out"], "PNG")
    print(json.dumps({
        "out": job["out"],
        "resolution": res,
        "coverage": round(float(covered.mean()), 4),
        "islands": info,
    }, indent=2))


if __name__ == "__main__":
    main()
