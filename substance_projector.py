"""Substance Projector for Substance 3D Painter 12.x.

Capture three fixed orthographic poses (front / left / back) of the assembled model,
write them to the Desktop as one contact sheet, and project the returned artwork back
onto the mesh as live Planar fill layers.

Keyless mode only writes the contact sheet to the Desktop. It does not touch the
clipboard and does not call any API.

Projection maths (verified against Painter 12.1.5):
`Projection3DParams` is normalised against the scene bounding box, not world metres.
`offset = (target - box.center) / box.radius`,
`scale = extent / (2 * box.radius)`.
"""

import base64
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

import PySide6.QtCore as QtCore
import PySide6.QtGui as QtGui
import PySide6.QtWidgets as QtWidgets

import substance_painter.display as sp_display
import substance_painter.colormanagement as sp_colormanagement
import substance_painter.export as sp_export
import substance_painter.layerstack as sp_layerstack
import substance_painter.project as sp_project
import substance_painter.resource as sp_resource
import substance_painter.textureset as sp_textureset
import substance_painter.ui as sp_ui

CONFIG_FILE = Path(__file__).with_suffix(".json")
WORK_DIR = Path(tempfile.gettempdir()) / "substance_projector"
SESSION_DIR = WORK_DIR / "latest_session"
# Where an image pasted or dragged straight out of a browser is written, since the pipeline
# is path-based end to end.
CLIP_DIR = WORK_DIR / "clipboard"

# Geometry and framing instructions only. The design brief is the user's to write -
# colours, fur, markings, accessories all belong in their own prompt, not baked in
# here. This text says nothing about what the character should look like.
PROMPT = (
    "Repaint this creature. "
    "The image has three panels: left = front view, middle = left side view, "
    "right = back view. All three figures are aligned at the same height. "
    "Keep the exact silhouette, pose, camera framing and panel layout of each view - "
    "do not move, resize, crop, add or remove anything. "
    "The design must be seamless across all three views. "
    "Paint flat, soft, evenly lit base colour: no harsh cast shadows, no rim lighting, "
    "no specular highlights. "
    "Output the same three panels side by side, same overall size, solid #242424 dark "
    "grey background, no borders and no divider lines."
)

# ---- Three captures, four projected views --------------------------------
# Eight angles were tried and measured worse, not better: with only three pieces of
# artwork each was reused across 2-3 views, overlapping duplicates disagreed and the
# exported texture went from 2.9% near-black to 6.9 / 16.2 / 20.5 / 33.4% depending
# on the culling angle. Three captures with one artwork each is what measured best.
#
# Right is never captured - it is the left image mirrored, as requested. Without it
# the right flank has no view at all and shows only the white base.
CAPTURE_ANGLES = (0, 90, 180)
POSE_BY_ANGLE = {0: "view000", 90: "view090", 180: "view180"}
POSE_ANGLE = {"view000": 0.0, "view090": 90.0, "view180": 180.0,
              "view270": 270.0}

# Pitched views. The three level views cannot see the top of the back or the underside, so
# those surfaces never get artwork - measured on the real bake, Body coverage plateaued at
# 38.5% and the tail rendered flat grey because no camera ever saw its upper side.
#
# Each entry is (yaw, pitch) in degrees: the model is orbited to `yaw` then raised by
# `pitch`. Only two, because each extra view costs a capture plus another projection cone
# to reconcile. Up-front catches the back, tail top and ear inners; down-front catches the
# belly, chin and paw undersides.
PITCH_POSES = {
    "view000up": {"yaw": 0.0, "pitch": 40.0},
    "view000down": {"yaw": 0.0, "pitch": -40.0},
}

# Every pose that is captured from the model. Right (view270) is mirrored from left, never
# captured.
CAPTURED_POSES = tuple(POSE_BY_ANGLE[a] for a in CAPTURE_ANGLES) + tuple(PITCH_POSES)

# Projection order, BOTTOM of the stack first. insert_fill places each layer at index
# 0, so the last name here ends up on top. Front must win over back: an earlier order
# put Back on top, which painted the rear view across the face.
LAYER_ORDER = ("view270", "view090", "view180", "view000")

# Culling. The spine ridge and the belly sit at exactly 90 degrees to a horizontal
# camera, so the flank views must reach past 90 or the back and underbelly are left
# unpainted (that was the brown stripe). Front and back stay narrower and harder so
# they only cover their own faces.
GRAZING_CULL = 68.0
GRAZING_HARDNESS = 0.40
LAYER_ANGLES = {}
for _pose, _angle in POSE_ANGLE.items():
    LAYER_ANGLES[_pose] = {
        "body": GRAZING_CULL,
        "fluff": GRAZING_CULL + 7.0,
        "hardness": GRAZING_HARDNESS,
        "enabled": True,
        "angle_deg": _angle,
    }
# Both flank views need the wider cone: each is the only view that reaches its side
# of the spine ridge and belly, and those sit at exactly 90 degrees.
for _pose in ("view090", "view270"):
    LAYER_ANGLES[_pose]["body"] = 95.0
    LAYER_ANGLES[_pose]["fluff"] = 105.0
    LAYER_ANGLES[_pose]["hardness"] = 0.70

# Painter's planar rotation is applied about Y, so a yaw beyond 180 is written as
# the equivalent negative angle (270 -> -90).
LAYER_YAW = dict(POSE_ANGLE)
LAYER_ROTATION = {
    _pose: [0.0, float(_angle if _angle <= 180 else _angle - 360), 0.0]
    for _pose, _angle in POSE_ANGLE.items()
}

_plugin_widget = None
_plugin_dock = None
_plugin_action = None


# --------------------------------------------------------------------- config
def _load_config():
    if CONFIG_FILE.exists():
        try:
            return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except Exception:
            traceback.print_exc()
    return {}


def _save_config(data):
    try:
        CONFIG_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        traceback.print_exc()


def _desktop_dir():
    return Path(os.path.expanduser("~")) / "Desktop"


_CACHED_PYTHON = None

# Variables that would make an external interpreter inherit Painter's embedded environment.
# Painter does NOT currently set any of them - verified live: os.environ contains neither
# PYTHONHOME nor PYTHONPATH, and a child launched from Painter reports home=None, path=None.
# Stripping them is therefore precautionary, not a fix for an observed failure: the embedded
# runtime is CPython 3.13 while the workers run 3.12, and if a future Painter release (or a
# different install) started exporting either one, every worker would fail to import its own
# standard library with an error that looks like a broken script rather than a broken env.
_PYTHON_ENV_STRIP = ("PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONEXECUTABLE")


def _worker_env():
    """Environment for a child Python: this process's, minus the embedded-runtime overrides."""
    env = dict(os.environ)
    for key in _PYTHON_ENV_STRIP:
        env.pop(key, None)
    return env


def _find_system_python():
    """Locate a Python that has numpy and PIL.

    Painter's own interpreter has neither, and `sys.executable` is the
    Painter binary - probing it would launch a second copy of the application. Skip both.

    The result is cached in a module global. Without that, every drop probed each candidate
    with `py -c "import numpy, PIL"`, costing 0.5-0.8 s per call and this is called from both
    _run_align and _fast_apply_maps.
    """
    global _CACHED_PYTHON
    if _CACHED_PYTHON is not None:
        return _CACHED_PYTHON

    config = _load_config()
    configured = config.get("python_exe")
    if configured and Path(configured).exists():
        _CACHED_PYTHON = configured
        return configured

    candidates = ["python", "python3", "py"]
    launcher = shutil.which("py")
    if launcher:
        candidates.insert(0, launcher)

    own = Path(sys.executable).resolve() if sys.executable else None
    for candidate in candidates:
        try:
            if own is not None and Path(candidate).exists():
                if Path(candidate).resolve() == own:
                    continue
            probe = subprocess.run(
                [candidate, "-c", "import numpy, PIL; print('ok')"],
                capture_output=True, text=True, timeout=60, env=_worker_env())
            if probe.returncode == 0 and "ok" in probe.stdout:
                _CACHED_PYTHON = candidate
                return candidate
        except Exception:
            continue
    return None


# ------------------------------------------------------------- model bounds
def _parse_obj_groups(path):
    """Group faces and UVs from an OBJ, in pure Python (Painter has no numpy)."""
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
                parts = line.split()
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("vt "):
                parts = line.split()
                uvs.append((float(parts[1]), float(parts[2])))
            elif line.startswith("f "):
                vi, ti = [], []
                for token in line.split()[1:]:
                    pieces = token.split("/")
                    vi.append(int(pieces[0]) - 1)
                    ti.append(int(pieces[1]) - 1 if len(pieces) > 1 and pieces[1] else -1)
                for k in range(1, len(vi) - 1):
                    groups.setdefault(current, []).append(
                        (vi[0], vi[k], vi[k + 1], ti[0], ti[k], ti[k + 1]))
    return verts, uvs, groups, order


def _uv_coverage(uvs, faces, res=128):
    """Fraction of UV space a group's triangles occupy.

    The real body was authored against the texture set, so its islands fill more
    UV space than an exploded duplicate does. This is what tells them apart.
    """
    if not faces:
        return 0.0
    covered = set()
    for f in faces:
        a, b, c = uvs[f[3]], uvs[f[4]], uvs[f[5]]
        if a[0] < 0 or b[0] < 0 or c[0] < 0:
            continue
        ax, bx, cx = a[0] * (res - 1), b[0] * (res - 1), c[0] * (res - 1)
        ay, by, cy = a[1] * (res - 1), b[1] * (res - 1), c[1] * (res - 1)
        x0 = max(0, int(min(ax, bx, cx)))
        x1 = min(res - 1, int(max(ax, bx, cx)) + 1)
        y0 = max(0, int(min(ay, by, cy)))
        y1 = min(res - 1, int(max(ay, by, cy)) + 1)
        if x1 < x0 or y1 < y0:
            continue
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        for gy in range(y0, y1 + 1):
            for gx in range(x0, x1 + 1):
                if (gx, gy) in covered:
                    continue
                qx, qy = gx + 0.5, gy + 0.5
                l0 = ((by - cy) * (qx - cx) + (cx - bx) * (qy - cy)) / den
                l1 = ((cy - ay) * (qx - cx) + (ax - cx) * (qy - cy)) / den
                l2 = 1.0 - l0 - l1
                if l0 >= -0.02 and l1 >= -0.02 and l2 >= -0.02:
                    covered.add((gx, gy))
    return len(covered) / float(res * res)


def _find_clean_model_bounds(force=False):
    """Bounds of the assembled model.

    Choosing it by UV coverage alone is unsafe: `body_low` has MORE faces than the real body
    (28,788 vs 28,722) and shares its UV space, so an export that lists it first would aim
    every camera at the exploded duplicate and nobody would notice until the render looked
    wrong.

    What actually distinguishes the assembled model is that OTHER parts cluster around it:
    the real body has the eyeballs and the fur cards sitting on it, while the exploded copy
    sits alone (only its own duplicate fur nearby). So the score is the number of separate
    groups whose bounding boxes overlap this one, with UV coverage as the tie-break.
    """
    uuid = str(sp_project.get_uuid())
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    cache = WORK_DIR / ("bounds_%s.json" % uuid)
    if cache.exists() and not force:
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except Exception:
            traceback.print_exc()

    obj_path = WORK_DIR / ("mesh_%s.obj" % uuid)
    result = sp_export.export_mesh(str(obj_path), sp_export.MeshExportOption.BaseMesh)
    status = getattr(result, "status", None)
    if status is not None and getattr(status, "name", "") not in ("Success", "OK"):
        raise RuntimeError("mesh export failed: %s" % getattr(result, "message", status))

    verts, uvs, groups, order = _parse_obj_groups(obj_path)

    # Bounding box per candidate group.
    boxes = {}
    for name in order:
        faces = groups.get(name) or []
        if len(faces) < 200:
            continue
        used = set()
        for f in faces:
            used.add(f[0])
            used.add(f[1])
            used.add(f[2])
        pts = [verts[i] for i in sorted(used)]
        lo = [min(p[i] for p in pts) for i in range(3)]
        hi = [max(p[i] for p in pts) for i in range(3)]
        boxes[name] = (lo, hi)

    def overlaps(a, b):
        (alo, ahi), (blo, bhi) = a, b
        for i in range(3):
            if ahi[i] < blo[i] or bhi[i] < alo[i]:
                return False
        return True

    best_name = None
    best_key = None
    centres = [((b[0][i] + b[1][i]) / 2.0 for i in range(3)) for b in boxes.values()]
    centres = [list(c) for c in centres]
    median = [sorted(c[i] for c in centres)[len(centres) // 2] for i in range(3)]

    for name in boxes:
        lo, hi = boxes[name]
        neighbours = sum(1 for other in boxes if other != name
                         and overlaps(boxes[name], boxes[other]))
        coverage = _uv_coverage(uvs, groups[name])
        # Tie-break by closeness to the median centre of all groups: the assembled body sits
        # where the parts gather, the exploded copy sits apart. Face count would be a poor
        # tie-break because body_low has slightly MORE faces than the real body.
        centre = [(lo[i] + hi[i]) / 2.0 for i in range(3)]
        drift = sum((centre[i] - median[i]) ** 2 for i in range(3)) ** 0.5
        key = (neighbours, -drift, coverage)
        if best_key is None or key > best_key:
            best_key = key
            best_name = name

    if best_name is None:
        raise RuntimeError("no usable mesh group in the export")

    lo, hi = boxes[best_name]
    best_score = _uv_coverage(uvs, groups[best_name])

    bounds = {
        "group": best_name,
        "uv_coverage": round(best_score, 4),
        "model_center": [(lo[i] + hi[i]) / 2.0 for i in range(3)],
        "model_size": [hi[i] - lo[i] for i in range(3)],
    }
    cache.write_text(json.dumps(bounds, indent=2), encoding="utf-8")
    return bounds


def _scene_bounds():
    box = sp_project.get_scene_bounding_box()
    return {
        "center": [float(v) for v in box.center],
        "radius": max(float(box.radius), 1e-4),
        "dimensions": [float(v) for v in box.dimensions],
    }


# ---------------------------------------------------------------------- poses
# World units per unit of Camera.orthographic_height, measured live on this project:
# orthographic_height 2.0 gave a 548 px model for a 129.776-unit body, and 4.0 gave
# 274 px. Both give 121.25 world units per ortho unit, so the relation is exactly
# linear and ORTHO_UNITS_PER_UNIT holds for any pose.
ORTHO_UNITS_PER_UNIT = 121.25

# ---- Fixed camera, deliberately not derived from anything at runtime ----------
# Zoom: one span used to frame the capture, 30% larger than the model's longest axis.
# A single value is what makes the three panels a true turnaround: ears, eyes and paws
# land on the same pixel row in every panel, so the repaint has nothing to reinterpret.
FRAMING_MARGIN = 1.30
# Orthographic so scale is identical at every depth. With perspective, a muzzle
# closer to the lens than the hind legs lands at a different scale and no projection
# offset can undo it.
#
# NOTE on spans: this captures with ONE shared orthographic_height (verified in
# session.json: all poses report 1.972353), so the *model* projects at the same pixel
# height in every view. But the per-view silhouette masks do not come out equal - the
# raw ref_boxes are 578 / 652 / 668 px, and the aligned images inherit that spread
# (1163 / 1311 / 1339 px, 15.1%). The projection therefore has to use each view's own
# span to match the image it samples, which is what pose_prep's per-pose calibration
# does. Forcing one span here while the aligned images differ is what produced the
# 12.9% scale error that put painted eyes on the cheeks.
CAPTURE_PROJECTION = "orthographic"
CAPTURE_SIZE = 1024


def _pose_camera_spec(pose_name, model_center, model_size, scene_radius):
    """Deterministic orthographic camera for one pose.

    Orthographic is what this needs to be: `ProjectionMode.Planar` projects along
    parallel rays, so a perspective capture puts the muzzle at a different scale than
    the hind legs and no projection offset can undo it. Under a tele-18-degree
    perspective the reference boxes differed by 18% in height between front and
    side; orthographic has zero depth parallax.

    The capture uses ONE shared orthographic_height, but the resulting per-view masks do not
    measure equal (raw ref_boxes 578/652/668 px, aligned 1163/1311/1339 px). The projection
    must match the image it samples, so pose_prep derives the span per pose from that pose's
    own rendered height. See the NOTE above CAPTURE_PROJECTION for the measurements.
    """
    # Span has to cover the model's own extent, not the scene's: the scene box also
    # contains the exploded duplicate, so using it would frame both dogs and shrink
    # the subject. Add a margin for the model rotating through any azimuth.
    sx, sy, sz = model_size
    span = max(sx, sy, sz) * FRAMING_MARGIN
    ortho_height = span / ORTHO_UNITS_PER_UNIT

    # Distance only has to clear the model; orthographic scale does not depend on it.
    distance = max(scene_radius * 4.0, span * 2.0)

    pitched = PITCH_POSES.get(pose_name)
    if pitched:
        yaw = math.radians(pitched["yaw"])
        pitch = math.radians(pitched["pitch"])
        # Orbit at elevation: the camera sits above or below the model centre, looking
        # down (or up) at it. cos(pitch) shrinks the horizontal radius so the total
        # distance stays fixed; sin(pitch) sets the height.
        radius = distance * math.cos(pitch)
        position = [
            model_center[0] + radius * math.sin(yaw),
            model_center[1] + distance * math.sin(pitch),
            model_center[2] + radius * math.cos(yaw),
        ]
        rotation = [float(-pitched["pitch"]), float(pitched["yaw"]), 0.0]
        angle_deg = float(pitched["yaw"])
    else:
        yaw = math.radians(LAYER_YAW[pose_name])
        position = [
            model_center[0] + distance * math.sin(yaw),
            model_center[1],
            model_center[2] + distance * math.cos(yaw),
        ]
        rotation = list(LAYER_ROTATION[pose_name])
        angle_deg = LAYER_YAW[pose_name]

    return {
        "position": [float(v) for v in position],
        "rotation": rotation,
        "angle_deg": angle_deg,
        "pitch_deg": float(pitched["pitch"]) if pitched else 0.0,
        "orthographic_height": float(ortho_height),
        "fov": 0.0,
        "target_world": [float(v) for v in model_center],
        "W_world": float(span),
        "H_world": float(span),
        "D_world": float(span),
        "width": 1024,
        "height": 1024,
    }


def _force_3d_viewport():
    """Make sure the 3D Material view is what `save_viewport` captures.

    Two viewport traps ruin captures:
      1. Layout on "2D only" renders the flat UV atlas instead of the 3D mesh.
      2. View mode on "Base color" (shortcut C, saved in some .spp files) renders an
         unlit flat single-channel silhouette with zero 3D nose/muzzle/fur/AO shading.
    Force "3D only", switch the viewport display combo to "Material", and ensure the
    symmetric studio environment is active.
    """
    switched = False
    try:
        _ensure_symmetric_environment()
        window = sp_ui.get_main_window()
        for menu in window.findChildren(QtWidgets.QMenu):
            for action in menu.actions():
                if (action.text() or "") == "3D only":
                    action.trigger()
                    switched = True
                    break
            if switched:
                break
        for cb in window.findChildren(QtWidgets.QComboBox):
            items = [cb.itemText(i) for i in range(cb.count())]
            if "Material" in items and "Base color" in items:
                idx = items.index("Material")
                if cb.currentIndex() != idx:
                    cb.setCurrentIndex(idx)
                cb.activated.emit(idx)
        for _ in range(8):
            QtWidgets.QApplication.processEvents()
        return True
    except Exception:
        traceback.print_exc()
    return switched


def _capture_viewport_exact(path, width=1024, height=1024):
    """Capture the live viewport from the current camera.

    The 4th argument of save_viewport is `use_current_camera`, not `active_set_only`.
    Passing False selects Adobe's fixed auto-frame regression camera, which ignores
    the camera entirely and returns the same frame no matter where the camera is -
    that is what made every pose identical. True uses the live camera and renders
    all visible texture sets together.

    The renderer can lag by MORE than one frame after a layer edit, so one throwaway
    capture is not always enough: two consecutive runs came back byte-identical after a
    material change, which silently reports stale results. Pump the event loop and
    discard three frames before keeping the fourth.
    """
    import _substance_painter.display as private_display
    import PySide6.QtWidgets as _qtw

    app = _qtw.QApplication.instance()
    if app is not None:
        for _ in range(3):
            app.processEvents()

    warm = Path(path).with_name("_warmup_throwaway.png")
    for _ in range(3):
        private_display.save_viewport(str(warm), width, height, True)
        if app is not None:
            app.processEvents()

    target = Path(path)
    if target.exists():
        target.unlink()
    private_display.save_viewport(str(target), width, height, True)
    if warm.exists():
        warm.unlink()
    return target.exists() and target.stat().st_size > 0


# ------------------------------------------------------------------- planar
def _apply_exact_planar(fill, target_world, rotation_deg, w_world, h_world, d_world,
                        backface_angle, backface_hardness, backface_enabled=True):
    """Normalise the projection gizmo against the scene bounding box.

    World-unit values are the classic failure: scale 263 stretched one pixel across
    the whole model and offset 268.85 floated the frame clear above it.
    """
    scene = _scene_bounds()
    cx, cy, cz = scene["center"]
    radius = scene["radius"]

    fill.set_projection_mode(sp_layerstack.ProjectionMode.Planar)
    params = fill.get_projection_parameters()

    p3d = params.projection_3d
    p3d.offset = [
        (float(target_world[0]) - cx) / radius,
        (float(target_world[1]) - cy) / radius,
        (float(target_world[2]) - cz) / radius,
    ]
    p3d.rotation = [float(v) for v in rotation_deg]
    p3d.scale = [
        float(w_world) / (2.0 * radius),
        float(h_world) / (2.0 * radius),
        float(d_world) / (2.0 * radius),
    ]

    uv = params.uv_transformation
    uv.scale_mode = sp_layerstack.ScaleMode.Factors
    uv.scale = [1.0, 1.0]
    uv.rotation = 0.0
    uv.offset = [0.0, 0.0]

    params.uv_wrapping_mode = sp_layerstack.UVWrapMode.RepeatNone
    params.shape_crop_mode = sp_layerstack.ShapeCropMode.CroppedToShape
    params.filtering_mode = sp_layerstack.FilteringMode.BilinearHQ
    params.depth_culling = sp_layerstack.ProjectionCullingParams(enabled=True, hardness=1.0)
    params.backface_culling = sp_layerstack.ProjectionCullingParams(
        enabled=bool(backface_enabled), hardness=float(backface_hardness))
    params.backface_culling_angle = float(backface_angle)

    fill.set_projection_parameters(params)


def _delete_plugin_layers(stack):
    """Remove every previously applied plugin layer from this set.

    Matches the "Projector " prefix only. An earlier version also matched the exact name
    "Fill", to sweep up a layer left behind by a run that inserted a fill and then failed
    before renaming it. That was destructive: "Fill" is the DEFAULT NAME Substance Painter
    gives a new fill layer, and plenty of artists leave it, so a first drop on a set would
    permanently delete the user's own work. The half-finished-apply case it was guarding
    against is already covered - insert_fill and the rename run back to back inside one
    ScopedModification, so a failure rolls the whole thing back rather than leaving a stray
    layer.
    """
    for node in list(sp_layerstack.get_root_layer_nodes(stack)):
        name = node.get_name()
        if name.startswith("Projector "):
            try:
                sp_layerstack.delete_node(node)
            except Exception:
                traceback.print_exc()


def _is_fluff(name):
    lowered = name.lower()
    return "fluff" in lowered or "fur" in lowered or "cube" in lowered


def _is_eyes(name):
    return "eye" in name.lower()


def _insert_colour_fill(stack, name, level, matte=False):
    """Insert a Fill layer with a uniform sRGB grey/white source.

    Verified live: set_source(channel, Color(r,g,b)) yields SourceUniformColor, so
    no solid PNG resource is needed.

    `matte=True` also flattens Roughness to 1.0 and Metallic to 0.0, but only for channels the
    stack actually has. That removes the old specular highlights from a capture, so the
    capture shows flat albedo and cannot bake the previous lighting into the returned design
    as permanent bright patches. Applied to the whole stack rather than one channel: a clay
    turnaround is
    useless if the highlight survives on a channel that was not overridden.
    """
    fill = sp_layerstack.insert_fill(
        sp_layerstack.InsertPosition.from_textureset_stack(stack))
    # From here to the end the layer exists but is still called "Fill" - Painter's default.
    # If any configuration step throws, delete it before propagating: a stray "Fill" layer is
    # exactly what an earlier version tried to clean up by name, which risked deleting the
    # user's own layer. Deleting the node we just made is precise and cannot hit theirs.
    try:
        fill.set_name(name)
        base = sp_colormanagement.Color(float(level), float(level), float(level))
        channels = {sp_textureset.ChannelType.BaseColor}
        if matte:
            try:
                existing = set(stack.all_channels())
            except Exception:
                traceback.print_exc()
                existing = set()
            matte_pairs = []
            for attr, val in (("Roughness", 1.0), ("SpecularRoughness", 1.0),
                              ("Metallic", 0.0), ("BaseMetalness", 0.0)):
                ch = getattr(sp_textureset.ChannelType, attr, None)
                if ch is not None and ch in existing:
                    channels.add(ch)
                    matte_pairs.append((ch, val))
        else:
            matte_pairs = []
        fill.active_channels = channels
        fill.set_source(sp_textureset.ChannelType.BaseColor, base)
        for channel, value in matte_pairs:
            fill.set_source(
                channel, sp_colormanagement.Color(value, value, value))
    except Exception:
        try:
            sp_layerstack.delete_node(fill)
        except Exception:
            traceback.print_exc()
        raise
    return fill


def _projection_sets(set_names):
    """Sets that get the ARTWORK projected onto them: body, fur, and anything similar.

    Eyes are deliberately excluded. They are their own texture set, and the artwork carries
    no iris or pupil - projecting the body sheet across the eyeballs produced flat tan skin
    with black smears, which is nothing like an eye. Eyes are painted by
    _paint_eye_texture() from a dedicated eye image instead, mapped into their own UV disks.
    """
    return [n for n in set_names if not _is_eyes(n)]


def _eye_sets(set_names):
    return [n for n in set_names if _is_eyes(n)]


def _bulk_sets(set_names):
    """Sets made of solid surfaces, for the coverage report.

    Separate from _projection_sets because "is this a thin card" changes how a bake is
    measured, not whether it runs.
    """
    return [n for n in set_names if not _is_fluff(n)]


# True while mcp_apply is projecting per-set artwork. The bake spec needs it: when each set
# has its own fur-less or ruff-only sheet, the OTHER set's geometry must not occlude it, or
# surfaces hidden behind that geometry get no samples at all.
_PER_SET_MODE = {"on": False}


def _session_for(aligned_dir):
    """The session file that describes `aligned_dir`.

    Per-set artwork means each group aligns into its own directory, but the session (poses,
    reference boxes, mask paths) is captured once and is shared. Prefer a session sitting
    beside the views - the old single-directory layout - and fall back to the shared one.
    """
    local = Path(aligned_dir) / "session.json"
    if local.exists():
        return local
    return SESSION_DIR / "session.json"


def _bake_visibility_masks(aligned_dir):
    """Bake a per-view visibility mask so each layer only paints what its camera saw.

    Planar projection paints every surface inside its cone, including faces pointing
    away from the camera - that is what smears the face and leaves streaks where views
    meet. visibility_worker.py rasterises the mesh with a z-buffer and marks the texels
    that are front-facing and unoccluded from that camera.

    All FOUR projected poses are solved, including the mirrored right view: its mask is
    not the left mask flipped, because the UV shells of the two flanks are independent.

    Returns {pose: mask_png_path}. Empty if the worker cannot run; the caller then
    projects without masks rather than failing.
    """
    python_exe = _find_system_python()
    if not python_exe:
        return {}

    session = json.loads(_session_for(aligned_dir).read_text(encoding="utf-8"))
    mesh = WORK_DIR / "vis_mesh.obj"
    try:
        sp_export.export_mesh(str(mesh), sp_export.MeshExportOption.BaseMesh)
    except Exception:
        traceback.print_exc()
        return {}

    out_dir = Path(aligned_dir) / "vis"
    out_dir.mkdir(parents=True, exist_ok=True)

    center = session["model_center"]
    # Only the group the projection is aimed at may enter the z-buffer. The scene also
    # contains the fur cards and an exploded duplicate; rasterising those made the fur
    # occlude the body, so the mask marked real body texels invisible and the export
    # lost 17% of its artwork for 0.2% gained. Older sessions predate this field, so
    # fall back to the bounds cache rather than silently masking nothing.
    group = session.get("baked_group")
    if not group:
        group = _find_clean_model_bounds().get("group")

    views = []
    for pose in LAYER_ORDER:
        spec = session["poses"].get(pose)
        if spec is None:
            # view270 is never captured; derive its camera from the left pose, which
            # differs only in yaw.
            left = session["poses"]["view090"]
            yaw = math.radians(LAYER_YAW[pose])
            distance = math.sqrt(sum((left["position"][i] - center[i]) ** 2
                                     for i in range(3)))
            spec = {
                "position": [center[0] + distance * math.sin(yaw),
                             center[1],
                             center[2] + distance * math.cos(yaw)],
                "rotation": list(LAYER_ROTATION[pose]),
                "W_world": left["W_world"],
                "H_world": left["H_world"],
            }
        views.append({"pose": pose, "camera": {
            "position": spec["position"],
            "rotation": spec["rotation"],
            # The span the capture used, so the worker builds the same orthographic
            # ray set. Passing a fov here would test occlusion along the wrong line.
            "span_world": spec.get("W_world"),
            "fov": 0.0,
            "width": CAPTURE_SIZE,
            "height": CAPTURE_SIZE,
        }})

    job = {
        "mesh": str(mesh),
        "groups": [group] if group else None,
        "scene_center": center,
        "resolution": 1024,
        "screen": 512,
        "depth_tolerance": 0.06,
        "out_dir": str(out_dir),
        "views": views,
    }
    job_path = out_dir / "vis_job.json"
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")

    script = _worker("visibility_worker.py")
    done = subprocess.run([python_exe, str(script), str(job_path)],
                          capture_output=True, text=True, env=_worker_env())
    # Surface the worker's own failure rather than silently projecting without masks:
    # a silent empty result once hid a bad interpreter path for a whole run.
    (out_dir / "vis_error.txt").write_text(
        "exit=%s\n\nSTDOUT:\n%s\n\nSTDERR:\n%s"
        % (done.returncode, done.stdout[-4000:], done.stderr[-4000:]),
        encoding="utf-8")
    if done.returncode != 0:
        return {}

    report = json.loads((out_dir / "visibility.json").read_text(encoding="utf-8"))
    return {pose: info["path"] for pose, info in report.items()
            if info.get("coverage", 0) > 0.01}


def _apply_visibility_mask(fill, mask_resource_id):
    """Confine a fill layer to the texels its camera could see.

    The mask is already in UV space, so it uses UV projection - projecting it through
    the camera again would offset it.
    """
    fill.add_mask(sp_layerstack.MaskBackground.Black)
    fill.enable_mask(True)
    pos = sp_layerstack.InsertPosition.inside_node(fill, sp_layerstack.NodeStack.Mask)
    mfill = sp_layerstack.insert_fill(pos)
    mfill.set_name("Visibility")
    mfill.set_source(None, mask_resource_id)
    mfill.set_projection_mode(sp_layerstack.ProjectionMode.UV)


def _mesh_groups_by_set():
    """Map each texture set to the OBJ group(s) that make up its geometry.

    A texture set names its meshes, and the exported OBJ names its groups after the same
    meshes. Body owns the main body and its low-poly duplicate; Fluff owns the two fur
    card meshes. Baking everything from one group projected fur geometry against the
    body's UVs, which is why jagged shards appeared along the flanks.
    """
    mapping = {}
    for texset in sp_textureset.all_texture_sets():
        # all_mesh_names(), not all_meshes(): the latter does not exist and silently
        # returned an empty map, so every bake fell back to "all groups" and coverage
        # collapsed from 67% to 7%.
        try:
            meshes = list(texset.all_mesh_names())
        except Exception:
            traceback.print_exc()
            meshes = []
        if meshes:
            mapping[texset.name()] = meshes
    return mapping


def _bake_multiview_atlas(aligned_dir, sets, resolution=2048):
    """Bake one atlas per texture set from all captured views.

    This replaces the stacked-planar approach, which smears: a planar fill stretches the
    artwork radially across every surface inside its cone, including surfaces nearly
    edge-on to the camera, and two layers claiming the same texel fight at hard culling
    boundaries. That is the source of both the face smear and the seam banding.

    multiview_worker.py instead decides per texel which camera saw that surface most
    directly, samples that camera's artwork there, and writes a single atlas. Measured on
    this project: 67% atlas coverage against 45% for stacked planar, with the dark smear
    outside the face cut from 17.1% to 7.7%.

    Returns {set_name: atlas_png_path}.
    """
    python_exe = _find_system_python()
    if not python_exe:
        return {}

    session = json.loads(_session_for(aligned_dir).read_text(encoding="utf-8"))
    center = session["model_center"]
    body_group = session.get("baked_group") or _find_clean_model_bounds().get("group")

    mesh = WORK_DIR / "mv_mesh.obj"
    try:
        sp_export.export_mesh(str(mesh), sp_export.MeshExportOption.BaseMesh)
    except Exception:
        traceback.print_exc()
        return {}

    # Build the four view entries. Right is never captured - derive its camera from the
    # left pose, which differs only in yaw.
    views = []
    for pose in LAYER_ORDER:
        art = Path(aligned_dir) / ("aligned_%s.png" % pose)
        if not art.exists():
            continue
        spec = session["poses"].get(pose)
        if spec is None:
            left = session["poses"]["view090"]
            yaw = math.radians(LAYER_YAW[pose])
            dist = math.sqrt(sum((left["position"][i] - center[i]) ** 2
                                 for i in range(3)))
            spec = {
                "position": [center[0] + dist * math.sin(yaw), center[1],
                             center[2] + dist * math.cos(yaw)],
                "rotation": LAYER_ROTATION[pose],
                "W_world": left["W_world"],
            }
        views.append({"pose": pose, "artwork": str(art),
                      "span_world": spec["W_world"],
                      "camera": {"position": spec["position"],
                                 "rotation": spec["rotation"]}})

    if not views:
        return {}

    script = _worker("multiview_worker.py")
    results = {}
    for set_name in sets:
        # Targets and occluders are decided per set. Selecting by material (not group) is
        # what keeps the `usemtl Eyes` block out of the body atlas, and Body is never
        # occluded by the fur cards.
        (target_groups, target_materials, exclude,
         occluders, occluder_materials, min_facing) = _bake_spec(set_name, _base_group())
        is_body = set_name.lower() == "body"
        out_dir = Path(aligned_dir) / "multiview" / set_name
        out_dir.mkdir(parents=True, exist_ok=True)
        job = {
            "mesh": str(mesh),
            "target_groups": target_groups,
            "target_materials": target_materials,
            "exclude_groups": exclude,
            "occluder_groups": occluders,
            "occluder_materials": occluder_materials,
            "min_facing": min_facing,
            "scene_center": center if is_body else None,
            "assert_zero_offset": True,
            "resolution": int(resolution),
            "screen": 1024,
            "angle_power": ANGLE_POWER,
            "dilate": 4,
            "depth_tolerance": 0.04,
            "out_dir": str(out_dir),
            "views": views,
        }
        job_path = out_dir / "job.json"
        job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")

        done = subprocess.run([python_exe, str(script), str(job_path)],
                              capture_output=True, text=True, env=_worker_env())
        (out_dir / "error.txt").write_text(
            "exit=%s\n\nSTDOUT:\n%s\n\nSTDERR:\n%s"
            % (done.returncode, done.stdout[-4000:], done.stderr[-4000:]),
            encoding="utf-8")
        atlas = out_dir / "baked_atlas.png"
        if done.returncode == 0 and atlas.exists():
            results[set_name] = str(atlas)
    return results


# Environment used while capturing and reviewing a turnaround.
#
# "Panorama" (Painter's default here) is a directional HDRI: it lights one flank and shadows
# the other. Measured on this project with every layer hidden and a flat grey BaseColor, the
# left and right flanks differed by 92.9 luminance - so no texture could ever look even from
# all four sides.
#
# Measured across seventeen candidates. Ranked by symmetry first, then by level, because a
# turnaround needs even flanks AND enough light to read the design:
#   Soft 1Front 2Backs         gap 2.0   mean 201.1   <- chosen
#   Soft 4TubeBank 2BlackFlags gap 2.6   mean 153.9
#   Soft 1LowContrastFront 2B  gap 3.2   mean 185.5
#   Studio 02                  gap 10.9  mean 180.0
#   Soft 2RingLowContrast      gap 0.1   mean 161.1   (even but dim)
#   Studio White Umbrella      gap 81.5
#   Panorama (default)         gap 92.9
#
# "Soft 1Front 2Backs" gives a gap of 2.0 at a mean of 201.1, which matches the source panels
# (181-210) far better than the dimmer symmetric options.
SYMMETRIC_ENVIRONMENT = "Soft 1Front 2Backs"


def _find_environment(name):
    """Locate an environment resource by its display name.

    gui_name is a METHOD on Resource, not a property. Comparing the bound method to a string
    silently never matches, which made every lookup fail until that was found.

    Searches each word and keeps whatever matches exactly: the first word of a name is often a
    weak term ("Soft" returns 43 results), so trying every token finds the right one.
    """
    for token in name.split():
        try:
            candidates = sp_resource.search(token)
        except Exception:
            continue
        for candidate in candidates:
            try:
                label = candidate.gui_name
                if callable(label):
                    label = label()
                if str(label) != name:
                    continue
                if not any("ENVIRONMENT" in str(u).upper() for u in candidate.usages()):
                    continue
                return candidate
            except Exception:
                continue
    return None


def _ensure_symmetric_environment():
    """Switch the viewer to an evenly-lit environment, once per session.

    Returns a status string. Never raises: a failure here must not break an apply, it just
    leaves the project's own lighting alone.
    """
    try:
        current = sp_display.get_environment_resource()
        try:
            if SYMMETRIC_ENVIRONMENT in str(current):
                return "already"
        except Exception:
            pass

        target = _find_environment(SYMMETRIC_ENVIRONMENT)
        if target is None:
            return "not found"
        # set_environment_resource wants a ResourceID, not a Resource.
        sp_display.set_environment_resource(target.identifier())
        return "set"
    except Exception:
        traceback.print_exc()
        return "failed"


WORKER_DIR = Path(__file__).parent / "projector_workers"


def _worker(name):
    """Resolve a helper script inside projector_workers/.

    The helpers live in a SUBFOLDER with no __init__.py on purpose. Painter's plugin scanner
    (substance_painter_plugins._list_available_plugins) walks the plugins folder with
    `pkgutil.iter_modules` and imports every top-level module it finds; `iter_modules` only
    yields packages, so a plain directory is invisible to it. Before this, seven helper
    scripts importing numpy were imported at startup into an interpreter that has no numpy.

    Falls back to the old flat location so a half-migrated install still works.
    """
    path = WORKER_DIR / name
    if path.exists():
        return path
    return Path(__file__).with_name(name)


MAP_CACHE = WORK_DIR / "cache"


MAP_VERSION = "v8"

# How decisively a texel is handed to the camera that saw it most head-on.
#
# One definition, used by every bake job AND by the map cache key. It has to be in the key:
# this value decides which camera wins each texel, so a change alters the cached map. When the
# key omitted it, tuning this looked like a no-op - the old map was reused and the render came
# back unchanged.
#
# 8.0 rather than the worker's 2.0 default. At 2.0 a grazing camera keeps a large share of a
# neighbouring view's weight, so side-view artwork bled across the muzzle; at 8.0 the frontal
# view owns the face and the tear stripes, nose and forehead spots land correctly.
ANGLE_POWER = 8.0


def _set_map_path(set_name):
    """Cache path for a set's sampling map, keyed by project AND capture.

    A bare `<set>map.npz` has no project or version component, so a map from a different mesh
    (or from before a geometry fix) is loaded silently. That exact failure already happened
    once: coverage collapsed from 66% to 7% and the only symptom was a worse-looking bake.
    Keying on the project UUID and a version makes a stale map a clean miss.

    The capture fingerprint matters just as much as the UUID. A sampling map is derived from
    the mesh AND the camera poses, so re-capturing the three poses - or changing the model -
    invalidates it. Keying only on (uuid, set, version) meant `map_path.exists()` stayed true
    and a new capture was ignored forever, silently projecting through the old cameras.
    The fingerprint is the model centre plus every pose's span, which is exactly what the
    map's projection depends on.
    """
    try:
        uuid = str(sp_project.get_uuid())
    except Exception:
        uuid = "noproject"

    fingerprint = "nocapture"
    try:
        session_file = SESSION_DIR / "session.json"
        if session_file.exists():
            session = json.loads(session_file.read_text(encoding="utf-8"))
            parts = []
            parts.append(repr([round(float(v), 3) for v in session["model_center"]]))
            # The pose set itself is part of the fingerprint, not just the spans. Adding
            # pitched views left every span unchanged, so the key stayed identical, the
            # old 4-view map was reused, and the new captures were silently ignored - the
            # bake kept reporting views=4 while 6 aligned images sat on disk.
            parts.append("poses:" + ",".join(
                p for p in sorted(session.get("poses", {}))
                if p in LAYER_ORDER
                or bool(_load_config().get("pitched_views", False))))
            # Occlusion differs in per-set mode, so the map must be rebuilt when it changes.
            parts.append("perset:%d" % (1 if _PER_SET_MODE.get("on") else 0))
            # The SAMPLING SETTINGS are part of the map, not just the geometry and cameras.
            # angle_power and min_facing decide which camera wins each texel, so changing
            # either changes the map's contents. They were missing from this key, which made
            # a tuning change look like a no-op: `_use_fast` found the cached .npz, the bake
            # reused the old per-texel weights, and the only symptom was an unchanged render.
            # That is exactly how "raise angle_power to sharpen the face" silently did nothing
            # until the cache was cleared by hand.
            try:
                for name in ("Body", "Fluff"):
                    spec = _bake_spec(name, _base_group())
                    parts.append("%s:%.3f:%.3f" % (name, float(spec[5]), ANGLE_POWER))
            except Exception:
                parts.append("spec:unknown")
            for pose in sorted(session.get("poses", {})):
                parts.append("%s:%.3f" % (pose, float(session["poses"][pose]["W_world"])))
            fingerprint = hashlib.sha256(
                "|".join(parts).encode("utf-8")).hexdigest()[:12]
    except Exception:
        traceback.print_exc()

    return MAP_CACHE / ("%s_%s_%s_%s.npz"
                        % (uuid, set_name.lower(), MAP_VERSION, fingerprint))


# Groups that must never be treated as the assembled character. `body_low` is an exploded
# duplicate sitting ~190 units below the real model; the fur cards are separate geometry that
# belongs to the Fluff set, not the body.
EXPLODED_GROUPS = ("body_low",)

# Cube.001 and Cube.002 are the SAME geometry: both report 13,512 faces and identical
# extents [51.6, 92.0, 119.2], 208 units apart in Y. Cube.001 sits at Y=280 (on the model,
# whose centre is Y=268.8); Cube.002 at Y=72 is the exploded copy. Baking both paints one
# atlas twice from two unrelated places in space, so only Cube.001 is ever used.
FUR_GROUPS = ("Cube.001",)
FUR_DUPLICATES = ("Cube.002",)

# Occlusion is by the WHOLE assembled model, plus every other set's geometry that can sit in
# front of it - the fur cards especially.
#
# The earlier version excluded the fur cards from the body bake's z-buffer, arguing that body
# skin under a fur card is invisible anyway and including them cost 1.0% of samples. That
# reasoning was wrong in a way that shows badly: without the cards in the z-buffer, a body
# texel that is physically BEHIND a fur card samples the artwork straight through it and
# takes the fur's colour. The body then carries cheetah-spot smears where the ruff and mane
# cover it. Occluding with every other set costs a little coverage on hidden skin - which is
# invisible - and removes the smear.
def _bake_spec(set_name, base_group="Body"):
    """Which faces a set bakes from, and which faces may hide them.

    Returns (target_groups, target_materials, exclude_groups, occluder_groups,
    occluder_materials, min_facing).

    `base_group` is the assembled model's group, detected by _find_clean_model_bounds() rather
    than assumed. It used to be the literal string "Body", which meant any project whose mesh
    group is called something else - "Character", "Armor", "Head" - selected zero faces and
    died with "no target faces".

    The target is still selected by MATERIAL as well as group. The export contains two
    `g Body_Body` blocks, the second under `usemtl Eyes` (1,792 faces); matching on the group
    alone baked the eyeballs into the body atlas as four large grey discs.

    The OCCLUDER is every other set as well as this one, so a surface hidden behind another
    set cannot be sampled through it. One extra occluder group covers both directions: body
    under fur (fur cards hide skin) and fur under body (the body hides the card roots), so
    each set is baked against the same complete model and there is nothing left to smear.
    """
    exclude = list(EXPLODED_GROUPS) + list(FUR_DUPLICATES)
    # How face-on a triangle must be before a camera may sample it directly.
    #
    # Solid meshes: 0.20 (~78 degrees). A triangle at 79-89.9 degrees is edge-on to that
    # camera, so it covers a sliver of the artwork that then stretches across many UV texels -
    # the smeared stripes along limb silhouettes. Rejecting it leaves a 2-texel seam for
    # _grow_pyramid to close from clean neighbouring colour, which reads far better.
    #
    # Thin card sets: 0.03. A fur card IS edge-on by design, so a high floor would drop most of
    # it and lose far more than the smear costs.
    is_card = _is_fluff(set_name)
    # Solid meshes: 0.35 (~70 degrees). Raised from 0.20 after looking at the exported atlas:
    # at 0.20 a triangle up to 78 degrees off-axis was still sampled, and its projection is
    # a sliver that stretches across many UV texels - the long smears covering most of the
    # Body atlas. Rejecting those leaves a seam for _grow_pyramid to close from clean
    # neighbour colour, which reads as continuous fur instead of streaks.
    #
    # Thin card sets stay at 0.03: a fur card IS edge-on by design, so a high floor would
    # drop most of it and lose more than the smear costs.
    #
    # 0.20 restored. 0.22 and 0.35 were both tried this session and both made the FACE worse:
    # with only four horizontal cameras the muzzle underside, brow and inner forelegs are
    # near-edge-on to every camera, so raising the floor starves them of any sample and the
    # gap fill paints streaks across the snout. The real fix for those surfaces is more camera
    # angles, not a higher threshold.
    min_facing = 0.03 if is_card else 0.20
    # The OBJ usemtl name, not the user-visible set name - they differ after a rename.
    material = _material_name(set_name)

    # Occluders. In per-set mode the body has its own fur-less artwork, so the fur cards must
    # NOT occlude it: doing so punched zero-sample holes across the neck, cheeks and chest
    # where the ruff physically covers the skin, even though the body sheet has no ruff in it.
    # With a shared whole-dog sheet the cards DO occlude, which is what stopped the ruff's
    # spots bleeding onto neck skin.
    per_set = bool(_PER_SET_MODE.get("on"))
    occluders = [base_group]
    if not (per_set and not is_card):
        occluders += [g for g in FUR_GROUPS if g not in (base_group,)]

    if is_card:
        return (list(FUR_GROUPS), None, exclude, occluders, None, min_facing)
    if _is_eyes(set_name):
        return ([base_group], ["Eyes"], exclude, occluders, None, min_facing)
    return ([base_group], [material], exclude, occluders, None, min_facing)


def _base_group():
    """The assembled model's mesh group, detected rather than assumed.

    Falls back to "Body" so a detection failure degrades to the old behaviour instead of
    taking the whole bake down.
    """
    try:
        return _find_clean_model_bounds().get("group") or "Body"
    except Exception:
        traceback.print_exc()
        return "Body"


def _material_name(set_name):
    """The material name this texture set appears under in the exported OBJ.

    The OBJ carries the ORIGINAL material name, not the display name. A set the user renamed
    to "Body" keeps `usemtl Body_Body`, so filtering faces by `set_name` selects nothing and
    the bake dies with "no target faces". `TextureSet.original_name` is documented for exactly
    this and Adobe's own test asserts it survives a rename - fall back to the display name
    only if the property is unavailable.
    """
    try:
        texset = sp_textureset.TextureSet.from_name(set_name)
        original = texset.original_name
        return str(original) if original else set_name
    except Exception:
        traceback.print_exc()
        return set_name


def _build_set_map(set_name, map_path, python_exe):
    """Build one set's sampling map on demand.

    Writes a job from the current session and calls build_map.py with MAP_OUT pointed at the
    project-keyed filename, so the caller finds the map exactly where it expects it.
    """
    try:
        session_file = SESSION_DIR / "session.json"
        if not session_file.exists():
            return False
        session = json.loads(session_file.read_text(encoding="utf-8"))
        center = session["model_center"]

        mesh = WORK_DIR / "mv_mesh.obj"
        sp_export.export_mesh(str(mesh), sp_export.MeshExportOption.BaseMesh)

        views = []
        # Every pose the BAKER will feed it, not every pose captured. These two lists have to
        # agree or the map describes views the render never supplies (or vice versa). The
        # pitched poses are opt-in via the same config flag _fast_apply_maps reads, so a
        # generated sheet - whose top/underside panels do not match this model - is not
        # forced to use them.
        include_pitched = bool(_load_config().get("pitched_views", False))
        ordered_poses = list(LAYER_ORDER)
        if include_pitched:
            ordered_poses += sorted(p for p in CAPTURED_POSES if p not in LAYER_ORDER)

        # Keep the exact order `_fast_apply_maps` feeds `fast_apply.py` (LAYER_ORDER first,
        # starting with view270). Appending view270 at the end shifted every view index by 1:
        # left got right, back got left, front got back, and right got front.
        for pose in ordered_poses:
            if pose == "view270" and not session["poses"].get("view270"):
                left = session["poses"].get("view090")
                if not left:
                    continue
                yaw = math.radians(LAYER_YAW["view270"])
                dist = math.sqrt(sum((left["position"][i] - center[i]) ** 2
                                     for i in range(3)))
                views.append({
                    "pose": "view270",
                    "span_world": left["W_world"],
                    "camera": {
                        "position": [center[0] + dist * math.sin(yaw), center[1],
                                     center[2] + dist * math.cos(yaw)],
                        "rotation": LAYER_ROTATION["view270"],
                    },
                })
            elif session["poses"].get(pose):
                spec = session["poses"][pose]
                views.append({"pose": pose, "span_world": spec["W_world"],
                              "camera": {"position": spec["position"],
                                         "rotation": spec["rotation"]}})

        (target_groups, target_materials, exclude,
         occluders, occluder_materials, min_facing) = _bake_spec(set_name, _base_group())
        is_body = set_name.lower() == "body"
        job = {
            "mesh": str(mesh),
            "target_groups": target_groups,
            "target_materials": target_materials,
            "exclude_groups": exclude,
            "occluder_groups": occluders,
            "occluder_materials": occluder_materials,
            "min_facing": min_facing,
            # Fur cards are edge-on by design, so the sliver test would reject most of the set.
            "scene_center": center if is_body else None,
            "assert_zero_offset": True,
            "resolution": 2048,
            "screen": 1024,
            "angle_power": ANGLE_POWER,
            "views": views,
        }
        # build_map.py reads JDIR for the job and MAP_OUT for the destination, so the job is
        # written next to the map and pointed at explicitly.
        job_path = map_path.with_suffix(".job.json")
        job_path.parent.mkdir(parents=True, exist_ok=True)
        job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")

        env = _worker_env()
        env["MAP_MODE"] = "texel"
        env["MAP_OUT"] = map_path.name
        env["MAP_JOB"] = str(job_path)
        script = _worker("build_map.py")
        done = subprocess.run([python_exe, str(script), str(job_path)],
                              capture_output=True, text=True, env=env)
        (MAP_CACHE / ("build_%s.log" % set_name.lower())).write_text(
            "exit=%s\n\nSTDOUT:\n%s\n\nSTDERR:\n%s"
            % (done.returncode, done.stdout[-3000:], done.stderr[-3000:]),
            encoding="utf-8")
        return done.returncode == 0 and map_path.exists()
    except Exception:
        traceback.print_exc()
        return False


ATLAS_STORE = WORK_DIR / "atlases"

# Set by the panel checkbox; read by the bake so the worker learns whether to run the
# cross-set spatial transfer.
_transfer_flag = {"enabled": True}


def _transfer_enabled():
    return bool(_transfer_flag.get("enabled", True))


def _content_addressed_atlas(set_name, stage_path):
    """Move a freshly rendered atlas to a content-addressed path and return it.

    Why this matters: import_project_resource() embeds a COPY of the bitmap in the .spp at
    import time, but Painter keeps referencing the source file, and re-importing into the SAME
    path is the documented trigger for
        [ResourceImage] Can't serialize empty surface
    - a project that can no longer be saved. Reusing `atlas_<set>.png` did exactly that on every
    drop for dozens of iterations.

    Naming the file after its own bytes makes each version immutable: the same artwork reuses
    the same file (dedupe, no project growth on a repeat drop), different artwork gets a new
    file (the old one is never rewritten underneath a live resource).
    """
    ATLAS_STORE.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(stage_path.read_bytes()).hexdigest()[:12]
    final = ATLAS_STORE / ("atlas_%s_%s.png" % (set_name, digest))
    if not final.exists():
        shutil.move(str(stage_path), str(final))
    else:
        stage_path.unlink()
    return final


def _fast_apply_maps(sets, aligned_dir=None):
    """Generate one atlas per set from precomputed sampling maps - the fast path.

    The expensive part of a bake is deciding where each atlas texel reads from: 59k
    triangles against four cameras. That depends only on the mesh and the camera poses,
    never on the picture, so it is built once by build_map.py and cached. Applying a new
    texture then becomes a gather instead of a rasterise.

    All sets are produced by ONE subprocess. Loading and preparing the four 3072-square
    views costs ~1.2 s and is identical work for every set, so doing it once instead of
    once per set is a direct saving.

    Measured: 93.75 s end to end for the old rasterise-every-time path, 11.9 s for this one.
    """
    python_exe = _find_system_python()
    if not python_exe:
        return {}

    # Every aligned view that exists, not just the fixed LAYER_ORDER. Hardcoding the four
    # level poses here meant the two pitched captures were made, aligned, and then ignored:
    # the sampling map was rebuilt (so the cache looked fresh) but still described 4 views,
    # and the flat tail never improved. Order is LAYER_ORDER first so the existing
    # view indices stay stable, then anything else in a deterministic order.
    #
    # Pitched views are OPT-IN (config "pitched_views", default off) because they only help
    # when their panels genuinely show this model's top and underside. A generated sheet
    # draws its own creature, so its pitched panels rarely match - measured, they add
    # mismatched art and read as streaks. With a true repaint of the capture, turn them on.
    ordered = list(LAYER_ORDER)
    if bool(_load_config().get("pitched_views", False)):
        ordered += sorted(p for p in CAPTURED_POSES if p not in LAYER_ORDER)
    # The aligned views for THIS group. Per-set artwork means Body and Fluff each have their
    # own aligned directory, so reading the fixed session dir would feed one set's art to
    # the other.
    view_dir = Path(aligned_dir) if aligned_dir else SESSION_DIR
    views = [str(view_dir / ("aligned_%s.png" % p)) for p in ordered]
    views = [v for v in views if Path(v).exists()]
    if len(views) < len(LAYER_ORDER):
        return {}

    out_dir = SESSION_DIR / "fast"
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = []
    staged = {}
    for set_name in sets:
        map_path = _set_map_path(set_name)
        if not map_path.exists():
            # Build it on demand. The map key now carries the project UUID and a version, so
            # a first run on a project - or the first run after a geometry fix - legitimately
            # has no map yet. Requiring a manual build_set_map.py call is how a stale or
            # missing map turns into a silently worse bake.
            built = _build_set_map(set_name, map_path, python_exe)
            if not built:
                continue
        # The worker writes to a staging path. The final name is content-addressed below,
        # once the bytes exist.
        stage = out_dir / ("staging_%s.png" % set_name)
        staged[set_name] = stage
        pairs.append([str(map_path), str(stage), set_name])
    if not pairs:
        return {}

    # Thin card sets can borrow colour from a solid set in SPACE rather than from 2D UV
    # neighbours. A fur card is edge-on to every camera, so most of its islands are never
    # directly seen; the card sits on the body, so the body's baked colour at that world
    # position is the right answer where the 2D fill would be guessing.
    #
    # Opt-in because it costs real time: measured at 4.3 s to rescue 77,226 texels (100% of the
    # cards' geometry-without-colour set, lifting Fluff coverage 32.3% -> 34.1%). On a body-only
    # job it is pure waste, so it follows the checkbox.
    donors = {}
    if _transfer_enabled():
        body_like = [s for s in sets if not _is_fluff(s) and not _is_eyes(s)]
        for s in sets:
            if not _is_fluff(s):
                continue
            if body_like:
                donors[s] = body_like[0]
            else:
                # Per-set artwork: the ruff has its OWN design and body skin is the wrong
                # colour for it. Borrow from the set itself instead - the outer plumes carry
                # the right colour and sit 1-3 cm in front of the hidden inner cards. Without
                # this, ~63% of the cards' UVs fell back to a 2D UV guess across unrelated
                # islands, which is the muddiness on the ruff.
                donors[s] = s
    donor_cutoff = 12.0

    script = _worker("fast_apply.py")
    job_path = out_dir / "batch.json"
    job_path.write_text(json.dumps({"pairs": pairs, "views": views,
                                    "donors": donors, "donor_cutoff": donor_cutoff},
                                   indent=2),
                        encoding="utf-8")

    done = subprocess.run([python_exe, str(script), "--batch", str(job_path)],
                          capture_output=True, text=True, env=_worker_env())
    (out_dir / "batch_error.txt").write_text(
        "exit=%s\n\nSTDOUT:\n%s\n\nSTDERR:\n%s"
        % (done.returncode, done.stdout[-3000:], done.stderr[-3000:]),
        encoding="utf-8")
    if done.returncode != 0:
        return {}

    results = {}
    for set_name, stage in staged.items():
        if stage.exists():
            results[set_name] = str(_content_addressed_atlas(set_name, stage))
    return results


# Remembers which atlas hash each layer was last given, keyed by node uid.
#
# This exists because Painter offers no way to ASK a fill layer which image it uses: verified
# against Adobe's shipped modules, FillLayerNode has no get_source (only generator and filter
# nodes do), and there is no SourceEditorMixin. Resource.from_id() also does not exist.
#
# So the honest approach is to remember what WE wrote. That covers the case that matters -
# iterating drop after drop in one session - and when the plugin has no record (a fresh launch,
# or a layer the user created) it reports "unknown" and the caller re-imports, which is a
# wasted import but never wrong pixels.
_LAYER_ATLAS = {}


def _atlas_hash(atlas_path):
    """The content hash carried in an atlas filename, or None if it is not one of ours."""
    stem = Path(atlas_path).stem
    if not stem.startswith("atlas_"):
        return None
    tail = stem.rsplit("_", 1)[-1]
    return tail if len(tail) == 12 else None


def _layer_already_reads(node, atlas_path):
    """True when we know this layer already points at this exact atlas.

    Only ever True on a proven match: `node.uid()` must be a key we wrote ourselves and the
    recorded hash must equal this atlas's. Anything else - unknown layer, renamed, fresh
    process - returns False so the caller does the safe thing and re-imports.
    """
    wanted = _atlas_hash(atlas_path)
    if wanted is None:
        return False
    try:
        return _LAYER_ATLAS.get(int(node.uid())) == wanted
    except Exception:
        return False


def _remember_layer_atlas(node, atlas_path):
    digest = _atlas_hash(atlas_path)
    if digest is None:
        return
    try:
        _LAYER_ATLAS[int(node.uid())] = digest
    except Exception:
        traceback.print_exc()


def _apply_atlases(atlases, tag="fast"):
    """Put a generated atlas on each texture set as one UV-projected fill.

    NEVER calls set_active_stack. Switching the active stack forces Painter to rebuild and
    upload that set's textures, and it is by far the most expensive thing in this function:

        set_active_stack(Fluff)   1.6 - 1.9 s
        set_active_stack(Body)    9.6 - 10.5 s
        same set again            0.0 s

    That was the entire 12 s "apply" cost that had been blamed on memory. Measured with the
    switch removed: import 0.007 s, insert 0.035 s, configure 0.372 s - 0.41 s per set.

    Layers can be created on a non-active set: InsertPosition.from_textureset_stack works
    with any TextureSet, and the resulting node accepts set_source, projection and channel
    edits without the set ever becoming active. The active stack is left exactly as the user
    had it.

    Reuses an existing "Projector <set> Baked" layer when present (0.11 s vs 0.49 s to
    rebuild), which also keeps whatever stack position the user gave it.
    """
    applied = []
    # Lighting first: a directional environment makes one flank dark no matter how good the
    # atlas is, so the turnaround cannot be judged until this is even. Cheap and idempotent.
    lighting = _ensure_symmetric_environment()
    for set_name, atlas_path in atlases.items():
        texset = sp_textureset.TextureSet.from_name(set_name)
        stack = texset.get_stack()

        # Find the existing baked layer BEFORE importing anything. If it already reads this
        # exact atlas (same content hash in the filename), there is nothing to do - importing
        # again would embed a duplicate copy of the bitmap into the .spp for no reason.
        existing = None
        for node in sp_layerstack.get_root_layer_nodes(stack):
            if node.get_name() != "Projector %s Baked" % set_name:
                continue
            if existing is None:
                existing = node
                continue
            # More than one baked layer means an earlier run left a duplicate. Keep the
            # first and drop the rest so they cannot stack up over repeated applies.
            try:
                sp_layerstack.delete_node(node)
            except Exception:
                traceback.print_exc()

        if existing is not None and _layer_already_reads(existing, atlas_path):
            applied.append("%s/unchanged" % set_name)
            continue

        ident = sp_resource.import_project_resource(
            atlas_path, sp_resource.Usage.TEXTURE,
            name="projector_%s_baked_%s" % (set_name, Path(atlas_path).stem.rsplit("_", 1)[-1])
        ).identifier
        if callable(ident):
            ident = ident()

        if existing is not None:
            try:
                with sp_layerstack.ScopedModification("Projector %s %s" % (tag, set_name)):
                    existing.set_source(sp_textureset.ChannelType.BaseColor, ident)
                _remember_layer_atlas(existing, atlas_path)
                applied.append("%s/updated" % set_name)
                continue
            except Exception:
                # Reusing is only an optimization; fall through to a clean rebuild.
                traceback.print_exc()

        _delete_plugin_layers(stack)
        with sp_layerstack.ScopedModification("Projector %s %s" % (tag, set_name)):
            fill = sp_layerstack.insert_fill(
                sp_layerstack.InsertPosition.from_textureset_stack(stack))
            fill.set_name("Projector %s Baked" % set_name)
            fill.active_channels = {sp_textureset.ChannelType.BaseColor}
            fill.set_source(sp_textureset.ChannelType.BaseColor, ident)
            fill.set_projection_mode(sp_layerstack.ProjectionMode.UV)
            params = fill.get_projection_parameters()
            params.uv_wrapping_mode = sp_layerstack.UVWrapMode.RepeatNone
            params.filtering_mode = sp_layerstack.FilteringMode.BilinearHQ
            fill.set_projection_parameters(params)
        _remember_layer_atlas(fill, atlas_path)
        applied.append("%s/baked" % set_name)
    if applied:
        applied.append("lighting:%s" % lighting)
    return applied


def _paint_eye_texture(eye_colours=None, set_name="Eyes"):
    """Paint a procedural eye into a set's own UV islands.

    Eyes are not a projection problem, and they are not an image-mapping problem either.
    Measured on this project: the Eyes set is a sphere unwrap - one 3D position appears up
    to 32 times in UV, across four disk islands - so sampling a photo of an eye through that
    mapping produced concentric rings no matter how the ray was cast.

    On a sphere unwrap, UV distance from the island centre IS the polar angle from the front
    pole. A radially symmetric texture is therefore exactly right: pupil at the centre, iris
    around it, sclera and lid shadow at the edge. eye_worker.py draws that directly, so the
    result is an eye on the ball and it cannot ring.

    `eye_colours` overrides the defaults (iris_inner, iris_outer, pupil, sclera, rim) so a
    different creature only needs different values.
    """
    python_exe = _find_system_python()
    if not python_exe:
        raise RuntimeError("No Python with numpy+PIL found for the eye pass.")

    out_dir = SESSION_DIR / "eyes"
    out_dir.mkdir(parents=True, exist_ok=True)

    mesh = WORK_DIR / "mv_mesh.obj"
    if not mesh.exists():
        sp_export.export_mesh(str(mesh), sp_export.MeshExportOption.BaseMesh)

    out_png = out_dir / ("eye_%s.png" % set_name.lower())
    job = {
        "mesh": str(mesh),
        "material": _material_name(set_name),
        "resolution": 2048,
        "out": str(out_png),
    }
    if eye_colours:
        job["colours"] = eye_colours
    job_path = out_dir / "eye_job.json"
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")

    done = subprocess.run([python_exe, str(_worker("eye_worker.py")), str(job_path)],
                          capture_output=True, text=True, env=_worker_env())
    (out_dir / "eye_error.txt").write_text(
        "exit=%s\n\nSTDOUT:\n%s\n\nSTDERR:\n%s"
        % (done.returncode, done.stdout[-2000:], done.stderr[-3000:]),
        encoding="utf-8")
    if done.returncode != 0:
        raise RuntimeError("eye_worker failed: %s" % (done.stderr or done.stdout)[-600:])

    texset = sp_textureset.TextureSet.from_name(set_name)
    stack = texset.get_stack()
    # Content-addressed resource name. import_project_resource dedupes by name, so reusing
    # "projector_eyes_eye" on every run made Painter keep the FIRST imported bitmap forever -
    # the eye layer then pointed at an old texture while the fresh PNG sat unused on disk.
    # That is why the exported Eye set showed body artwork instead of the iris.
    digest = hashlib.sha256(out_png.read_bytes()).hexdigest()[:12]
    ident = sp_resource.import_project_resource(
        str(out_png), sp_resource.Usage.TEXTURE,
        name="projector_%s_eye_%s" % (set_name.lower(), digest)).identifier
    if callable(ident):
        ident = ident()

    _delete_plugin_layers(stack)
    with sp_layerstack.ScopedModification("Projector %s Eye" % set_name):
        fill = sp_layerstack.insert_fill(
            sp_layerstack.InsertPosition.from_textureset_stack(stack))
        fill.set_name("Projector %s Eye" % set_name)
        fill.active_channels = {sp_textureset.ChannelType.BaseColor}
        fill.set_source(sp_textureset.ChannelType.BaseColor, ident)
        # UV, not Planar: the worker already placed the art in this set's own islands.
        fill.set_projection_mode(sp_layerstack.ProjectionMode.UV)
        params = fill.get_projection_parameters()
        params.uv_wrapping_mode = sp_layerstack.UVWrapMode.RepeatNone
        params.filtering_mode = sp_layerstack.FilteringMode.BilinearHQ
        fill.set_projection_parameters(params)
    return "%s/eye" % set_name


def _run_align(param_path):
    """Run align_views.py, skipping it when the same sheet was already aligned.

    Align is ~3 s of the ~7 s total and depends only on the sheet plus the reference
    silhouettes, so re-dropping identical artwork is pure waste. align_cache.py keys on the
    sheet's SHA-256 plus the reference mtimes and verifies the cached PNGs' own hashes, so a
    stale or partial cache misses cleanly instead of serving wrong pixels.

    Falls back to a direct call if the cache script is unavailable, so this can only ever save
    time, never break the pipeline.
    """
    python_exe = _find_system_python()
    if not python_exe:
        return False

    cache_script = _worker("align_cache.py")
    if cache_script.exists():
        done = subprocess.run([python_exe, str(cache_script), str(param_path)],
                              capture_output=True, text=True, env=_worker_env())
        if done.returncode == 0:
            try:
                report = json.loads(done.stdout)
                self_status = report.get("status")
                if self_status in ("hit", "miss"):
                    return True
            except Exception:
                pass

    script = _worker("align_views.py")
    done = subprocess.run([python_exe, str(script), str(param_path)],
                          capture_output=True, text=True, env=_worker_env())
    if done.returncode != 0:
        # Surface the reason. Returning a bare False here made an align failure look like an
        # unexplained "align_views fehlgeschlagen." with the actual traceback discarded.
        detail = (done.stderr or done.stdout or "").strip()
        print("align_views failed (exit %s):\n%s"
              % (done.returncode, detail[-3000:]))
    return done.returncode == 0


def _apply_multiview(sets, aligned_dir, resolution=2048):
    """Replace a texture set's BaseColor with a single baked multi-view atlas.

    Prefers the cached-map fast path; falls back to a full bake when a set has no map
    yet, so a freshly loaded project still works on the first run.
    """
    atlases = _fast_apply_maps(sets, aligned_dir)
    missing = [s for s in sets if s not in atlases]
    if missing:
        atlases.update(_bake_multiview_atlas(aligned_dir, missing, resolution))
    if not atlases:
        return []
    return _apply_atlases(atlases)


def _apply_views(aligned_dir, set_names, use_white_base=True, use_visibility=False):
    """Create one planar layer per view on each selected texture set.

    Fallback path only - `_apply_multiview` is the quality path and runs first. Kept
    because it needs no system Python, so it still works if numpy/PIL is unavailable.

    Visibility masks default OFF: measured on the exported atlas they cut dark smear from
    17.1% to 7.7% but hid 16.7% of artwork for 0.2% gained and dropped face saturation
    18.0 -> 14.4. Opt in only when investigating planar smearing.
    """
    # The session file lives in the SHARED session dir, not the per-group aligned dir: the
    # reference masks and poses are captured once and are the same for every group. Falling
    # back keeps the old single-directory layout working.
    session_file = Path(aligned_dir) / "session.json"
    if not session_file.exists():
        session_file = SESSION_DIR / "session.json"
    session = json.loads(session_file.read_text(encoding="utf-8"))

    resources = {}
    # Any aligned view that exists, in the same order the bake uses. A fixed LAYER_ORDER
    # raised "missing aligned view" once the pose set changed, which took down the whole
    # no-numpy fallback.
    ordered = list(LAYER_ORDER) + sorted(
        p for p in CAPTURED_POSES if p not in LAYER_ORDER)
    present = [p for p in ordered
               if (Path(aligned_dir) / ("aligned_%s.png" % p)).exists()]
    if not present:
        raise RuntimeError("no aligned views in %s" % aligned_dir)
    for pose in present:
        path = Path(aligned_dir) / ("aligned_%s.png" % pose)
        ident = sp_resource.import_project_resource(
            str(path), sp_resource.Usage.TEXTURE, name="projector_%s" % pose).identifier
        if callable(ident):
            ident = ident()
        resources[pose] = ident

    mask_ids = {}
    if use_visibility:
        try:
            for pose, mask_path in _bake_visibility_masks(aligned_dir).items():
                mid = sp_resource.import_project_resource(
                    mask_path, sp_resource.Usage.TEXTURE,
                    name="projector_vis_%s" % pose).identifier
                if callable(mid):
                    mid = mid()
                mask_ids[pose] = mid
        except Exception:
            traceback.print_exc()

    applied = []
    for set_name in set_names:
        texset = sp_textureset.TextureSet.from_name(set_name)
        # No set_active_stack: switching forces a texture rebuild (Body ~10 s, Fluff ~1.9 s).
        # The stack object works directly, and the user's active set stays untouched.
        stack = texset.get_stack()
        _delete_plugin_layers(stack)

        kind = "fluff" if _is_fluff(set_name) else "body"

        # One engine recompute and one Ctrl+Z per set.
        with sp_layerstack.ScopedModification("Projector Projection %s" % set_name):
            # A flat white base under the projections, then the four planar layers
            # above it. Even with wide culling there are places no camera sees -
            # armpits, inner thighs, between the toes, the mouth slit - and without
            # this they keep the original brown paint.
            if use_white_base:
                _insert_colour_fill(stack, "Projector %s White Base" % set_name, 1.0)

            for pose in present:
                # Angles only exist for the four level poses; a pitched view has no
                # hand-tuned cone, so it falls back to the same grazing angle as front.
                angles = LAYER_ANGLES.get(pose) or LAYER_ANGLES["view000"]
                # The session holds the captured poses. Right (270) is a mirror of the left
                # image, so it reuses the left pose's geometry - only the rotation differs.
                spec = session["poses"].get(pose)
                if spec is None and pose == "view270":
                    spec = session["poses"].get("view090")
                if spec is None:
                    continue
                fill = sp_layerstack.insert_fill(
                    sp_layerstack.InsertPosition.from_textureset_stack(stack))
                fill.set_name("Projector %s %s" % (set_name, pose.capitalize()))
                fill.active_channels = {sp_textureset.ChannelType.BaseColor}
                fill.set_source(sp_textureset.ChannelType.BaseColor, resources[pose])
                _apply_exact_planar(
                    fill,
                    spec["target_world"],
                    LAYER_ROTATION.get(pose, LAYER_ROTATION["view000"]),
                    spec["W_world"], spec["H_world"], spec["D_world"],
                    angles[kind], angles["hardness"],
                    angles.get("enabled", True))
                if pose in mask_ids:
                    try:
                        _apply_visibility_mask(fill, mask_ids[pose])
                    except Exception:
                        traceback.print_exc()
                applied.append("%s/%s" % (set_name, pose))
    return applied


# ------------------------------------------------------------- mcp surface
# Everything below runs without the dock widget. The MCP server calls these; the panel
# calls the same functions, so there is exactly one implementation of each pipeline and a
# fix here reaches both entry points.
#
# These are deliberately plain module functions, not panel methods: the panel object only
# exists once start_plugin() has run, and an MCP request must work whether or not the user
# ever opened the dock.


def mcp_project_state():
    """What the MCP caller needs before it can ask a useful question."""
    try:
        if not sp_project.is_open():
            return {"open": False, "texture_sets": [], "session": None}
    except Exception:
        return {"open": False, "texture_sets": [], "session": None}

    names = []
    try:
        names = [t.name for t in sp_textureset.all_texture_sets()]
    except Exception:
        traceback.print_exc()

    session_path = SESSION_DIR / "session.json"
    session = None
    if session_path.exists():
        try:
            meta = json.loads(session_path.read_text(encoding="utf-8"))
            # Only report what a caller can act on. The poses are large; the caller needs
            # to know a capture exists and which project it belongs to.
            session = {
                "project_uuid": meta.get("project_uuid"),
                "poses": sorted(meta.get("poses", {})),
                "contact_sheet": meta.get("contact_sheet"),
                "model_size": meta.get("model_size"),
                "panel_margin_ok": meta.get("panel_margin_ok", True),
            }
        except Exception:
            traceback.print_exc()

    return {
        "open": True,
        "name": _safe_call(sp_project.name),
        "path": _safe_call(sp_project.file_path),
        "texture_sets": names,
        "projection_sets": _projection_sets(names),
        "session": session,
        "desktop_dir": str(_desktop_dir()),
    }


def _safe_call(fn):
    try:
        value = fn()
        return str(value) if value is not None else None
    except Exception:
        return None


def mcp_capture(white_base=True, size=1024):
    """Capture front/back/left at fixed poses and build the contact sheet.

    Same code path as the panel's Capture button. Returns the paths, because the caller
    (Gemini) has to send those images to an image model or show them to the user.
    """
    if not sp_project.is_open():
        raise RuntimeError("No project is open in Substance Painter.")

    bounds = _find_clean_model_bounds()
    scene = _scene_bounds()
    cam = sp_display.Camera.get_default_camera()
    original = {
        "position": list(cam.position),
        "rotation": list(cam.rotation),
        "projection_type": cam.projection_type,
        "orthographic_height": cam.orthographic_height,
        "field_of_view": cam.field_of_view,
    }

    raw_dir = SESSION_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    poses = {}
    raw_paths = {}
    sets = _projection_sets([t.name for t in sp_textureset.all_texture_sets()])
    try:
        if white_base:
            for set_name in sets:
                try:
                    stack = sp_textureset.TextureSet.from_name(set_name).get_stack()
                    _insert_colour_fill(stack, "Projector Capture Clay %s" % set_name,
                                        0.88, matte=True)
                except Exception:
                    traceback.print_exc()

        _force_3d_viewport()

        # THREE views only: front, left, back. Right is mirrored from left by align_views.
        #
        # The two pitched captures used to be unconditional, which produced five-panel
        # contact sheets. Those panels have to be painted as well, and a generated sheet's
        # top/underside never match this model, so they added mismatched art and read as
        # streaks - while also making the sheet 5 panels instead of 3. They are now opt-in via
        # the same `pitched_views` flag the baker reads, so capture and bake always agree.
        poses_to_capture = tuple(POSE_BY_ANGLE[a] for a in CAPTURE_ANGLES)
        if bool(_load_config().get("pitched_views", False)):
            poses_to_capture += tuple(PITCH_POSES)
        for pose in poses_to_capture:
            spec = _pose_camera_spec(pose, bounds["model_center"],
                                     bounds["model_size"], scene["radius"])
            cam.position = list(spec["position"])
            cam.rotation = list(spec["rotation"])
            cam.projection_type = sp_display.CameraProjectionType.Orthographic
            cam.orthographic_height = spec["orthographic_height"]

            path = raw_dir / ("raw_%s.png" % pose)
            if not _capture_viewport_exact(str(path), size, size):
                raise RuntimeError("capture failed for %s" % pose)
            poses[pose] = spec
            raw_paths[pose] = str(path)
    finally:
        # The clay exists only for the capture. Sweep every set, not just the projected
        # ones: a stale clay layer on Fluff survived a previous run for exactly that reason.
        for set_name in [t.name for t in sp_textureset.all_texture_sets()]:
            try:
                stack = sp_textureset.TextureSet.from_name(set_name).get_stack()
                for node in list(sp_layerstack.get_root_layer_nodes(stack)):
                    if node.get_name().startswith("Projector Capture Clay "):
                        sp_layerstack.delete_node(node)
            except Exception:
                traceback.print_exc()
        cam.position = original["position"]
        cam.rotation = original["rotation"]
        cam.projection_type = original["projection_type"]
        cam.orthographic_height = original["orthographic_height"]
        cam.field_of_view = original["field_of_view"]

    param = {
        "out_dir": str(SESSION_DIR),
        "raw": raw_paths,
        "scene_center": scene["center"],
        "scene_radius": scene["radius"],
        "model_center": bounds["model_center"],
        "model_size": bounds["model_size"],
        "baked_group": bounds.get("group"),
        "project_uuid": str(sp_project.get_uuid()),
        "desktop_dir": str(_desktop_dir()),
        "poses": poses,
    }
    param_path = SESSION_DIR / "pose_prep_param.json"
    param_path.write_text(json.dumps(param, indent=2), encoding="utf-8")

    python_exe = _find_system_python()
    if not python_exe:
        raise RuntimeError(
            "No Python with numpy+PIL found - set 'python_exe' in substance_projector.json.")
    done = subprocess.run([python_exe, str(_worker("pose_prep.py")), str(param_path)],
                          capture_output=True, text=True, env=_worker_env())
    if done.returncode != 0:
        raise RuntimeError("pose_prep failed: %s" % done.stderr[-800:])

    session = json.loads((SESSION_DIR / "session.json").read_text(encoding="utf-8"))
    views = {}
    for key in ("contact_sheet", "turnaround"):
        value = session.get(key)
        if value and Path(value).exists():
            views[key] = str(value)
    return {
        "contact_sheet": session.get("contact_sheet"),
        "desktop": str(_desktop_dir()),
        "views": views,
        "raw": raw_paths,
        "poses": sorted(poses),
        "model_size": session.get("model_size"),
        "panel_margin_ok": session.get("panel_margin_ok", True),
    }


def _render_set_sheet(set_name, size=None):
    """Render ONE set's geometry in isolation as a 3-view shape sheet.

    Painter cannot hide a set's mesh, so this comes from the exported OBJ. The Fluff set is
    just the neck ruff and mane cards - projecting a whole-dog panel onto it stretched a
    dog's chest over a collar, which is why it never looked right. Each set needs artwork
    drawn for its own silhouette, and this is the reference to draw from.
    """
    python_exe = _find_system_python()
    if not python_exe:
        raise RuntimeError("No Python with numpy+PIL found.")

    mesh = WORK_DIR / "mv_mesh.obj"
    if not mesh.exists():
        sp_export.export_mesh(str(mesh), sp_export.MeshExportOption.BaseMesh)

    out_dir = SESSION_DIR / "per_set"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / ("shape_%s.png" % set_name.lower())
    mask_png = out_dir / ("shape_%s_mask.png" % set_name.lower())

    job = {
        "mesh": str(mesh),
        "material": _material_name(set_name),
        "exclude_groups": list(EXPLODED_GROUPS) + list(FUR_DUPLICATES),
        "size": int(size or 640),
        "out": str(out_png),
        # Target-only silhouette, drawn without the ghost companions. Pair it with the shape
        # sheet when generating artwork so pixels a model paints over the dim body ghost can
        # be excluded from the bake.
        "mask_out": str(mask_png),
    }
    job_path = out_dir / ("shape_%s.job.json" % set_name.lower())
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")

    done = subprocess.run(
        [python_exe, str(_worker("per_set_render.py")), str(job_path)],
        capture_output=True, text=True, env=_worker_env())
    (out_dir / ("shape_%s.error.txt" % set_name.lower())).write_text(
        "exit=%s\n\n%s\n\n%s" % (done.returncode, done.stdout[-1500:], done.stderr[-2000:]),
        encoding="utf-8")
    if done.returncode != 0 or not out_png.exists():
        raise RuntimeError("per_set_render failed for %s: %s"
                           % (set_name, (done.stderr or done.stdout)[-500:]))

    # Persist the frame each panel was drawn with, so the aligner can map the target mask into
    # the session's projection instead of stretching the panel blindly to the canvas.
    try:
        info = json.loads(done.stdout[done.stdout.find("{"):done.stdout.rfind("}") + 1])
        frames = info.get("mask_frames")
        if frames:
            (out_dir / ("shape_%s_mask.json" % set_name.lower())).write_text(
                json.dumps(frames, indent=2), encoding="utf-8")
    except Exception:
        pass
    return out_png


def mcp_set_shapes(sets=None, size=640):
    """Render a shape sheet for each requested set. No painting, safe to call freely."""
    available = [t.name for t in sp_textureset.all_texture_sets()]
    chosen = sets or available
    unknown = [s for s in chosen if s not in available]
    if unknown:
        raise RuntimeError("Unknown set(s): %s" % ", ".join(unknown))
    out = {}
    for name in chosen:
        if _is_eyes(name):
            continue
        out[name] = str(_render_set_sheet(name, size))
    return {"sheets": out, "sets": [s for s in chosen if not _is_eyes(s)]}


def mcp_apply(sheet_path, sets=None, eye_colours=None, sheet_for=None):
    """Run a dropped artwork sheet through align + bake onto the model.

    Body and fur sets get the artwork projected. Eye sets are handled separately and are
    NEVER given the artwork: an eye needs an iris and a pupil, which a body sheet does not
    contain - projecting it produced flat tan skin.

    `eye_colours` paints the eyes (see _paint_eye_texture). Without it, eye sets are left
    untouched and reported as skipped.

    This is the step that must be confirmed before calling: it replaces the plugin's layers
    on every set it touches.
    """
    if not sp_project.is_open():
        raise RuntimeError("No project is open in Substance Painter.")
    sheet = Path(sheet_path)
    if not sheet.exists():
        raise RuntimeError("Image not found: %s" % sheet_path)

    if not (SESSION_DIR / "session.json").exists():
        raise RuntimeError("No capture session - run the capture step first.")

    available = [t.name for t in sp_textureset.all_texture_sets()]
    if sets:
        unknown = [s for s in sets if s not in available]
        if unknown:
            raise RuntimeError("Unknown texture set(s): %s. Available: %s"
                               % (", ".join(unknown), ", ".join(available)))
        requested = list(sets)
    else:
        requested = list(available)

    chosen = _projection_sets(requested)
    eyes = _eye_sets(requested)

    applied = []
    skipped = []

    # Per-set artwork. `sheet_for` maps a set name to its OWN sheet, which is the point:
    # Fluff is only the neck ruff and mane, so a whole-dog panel stretches a chest over a
    # collar. Sets not named in `sheet_for` fall back to `sheet_path`.
    per_set_sheets = {}
    if sheet_for:
        for set_name, path in sheet_for.items():
            if set_name not in chosen:
                continue
            p = Path(path)
            if not p.exists():
                raise RuntimeError("Sheet for %s not found: %s" % (set_name, path))
            per_set_sheets[set_name] = p

    groups = {}
    for set_name in chosen:
        groups.setdefault(per_set_sheets.get(set_name, sheet), []).append(set_name)

    # How many panels this session's sheet actually has, so a 3-view capture is not aligned
    # against a 5-pose assumption.
    try:
        _sess = json.loads((SESSION_DIR / "session.json").read_text(encoding="utf-8"))
        capture_poses = list(_sess.get("panel_order") or _sess.get("poses") or LAYER_ORDER)
    except Exception:
        traceback.print_exc()
        capture_poses = list(LAYER_ORDER)

    # Tell the bake spec whether each set has its own artwork. It changes occlusion: a
    # fur-less body sheet must not be occluded by the fur cards, or the neck and chest get
    # no samples. Restored in the finally so a failed apply cannot leave it stuck on.
    _PER_SET_MODE["on"] = bool(per_set_sheets)
    try:
        for group_sheet, group_sets in groups.items():
            # Each group aligns into its OWN directory. align_views writes aligned_<pose>.png
            # by fixed name, so two groups sharing one directory would have the second one's
            # sheets overwrite the first before it was baked.
            tag = group_sets[0].lower().replace(" ", "_")
            group_dir = SESSION_DIR / ("aligned_%s" % tag)
            group_dir.mkdir(parents=True, exist_ok=True)
            param = {
                "session": str(SESSION_DIR / "session.json"),
                "out_dir": str(group_dir),
                "dropped": [str(group_sheet)],
                # Tell the aligner how many panels to expect. `single_pose` used to be passed
                # here as a mere fallback name, but align_cache read it as "this really is a
                # one-panel drop" and only ever validated aligned_view000.png - so a full
                # align with stale siblings reported a cache hit.
                "panels": len(capture_poses),
                # Target-only silhouette, ONLY where the ghost is a real hazard.
                #
                # A per-set sheet draws the target over a faint body ghost, so a model that
                # paints the ghost can bleed body colour onto fur tips - that is Fluff's
                # problem and this mask fixes it.
                #
                # Body must NOT get one. Its 3D map already excludes usemtl Eyes, so it has no
                # ghost to defend against; meanwhile the silhouette carries eye sockets, and
                # punching those as alpha holes makes fast_apply's 3-px erosion of
                # (alpha >= 0.98) eat outward into the eyelids, brow and nose bridge.
                "target_mask": (str(SESSION_DIR / "per_set"
                                    / ("shape_%s_mask.png" % tag))
                                if _is_fluff(group_sets[0]) else ""),
            }
            param_path = group_dir / "align_param.json"
            param_path.write_text(json.dumps(param, indent=2), encoding="utf-8")

            if not _run_align(param_path):
                raise RuntimeError("align_views failed for %s - see %s"
                                   % (tag, group_dir))

            applied.extend(_apply_multiview(group_sets, group_dir) or
                           _apply_views(group_dir, group_sets, use_white_base=False))
    finally:
        _PER_SET_MODE["on"] = False

    mode = "baked" if applied else "eyes-only"

    # Eyes are a separate, non-projected pass.
    if eyes:
        if eye_colours is not None:
            for set_name in eyes:
                applied.append(_paint_eye_texture(eye_colours, set_name))
        else:
            skipped.extend(eyes)

    if not applied:
        raise RuntimeError("Nothing was applied - see skipped and the session logs.")

    return {"applied": applied, "mode": mode, "sets": chosen,
            "eyes": eyes, "skipped": skipped, "sheet": str(sheet)}


# ------------------------------------------------------------------ image model api
# Calls the configured image-generation endpoint (currently Google's generateContent API;
# DEFAULT_MODEL names the model). Swapping providers means replacing this one function.
def _call_model(api_key, model, prompt, image_bytes):
    url = ("https://generativelanguage.googleapis.com/v1beta/models/"
           "%s:generateContent?key=%s" % (model, api_key))
    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/png",
                                 "data": base64.b64encode(image_bytes).decode("ascii")}},
            ]
        }]
    }
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=300) as response:
        body = json.loads(response.read().decode("utf-8"))
    return body["candidates"][0]["content"]["parts"][0]["inlineData"]["data"]


# ------------------------------------------------------------------------- UI
class DropZone(QtWidgets.QLabel):
    dropped = QtCore.Signal(list)

    def __init__(self):
        super().__init__("Drop the returned image here\n(contact sheet, 3 files or 1 view)\n"
                         "or right-click Copy in the browser and paste")
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setMinimumHeight(110)
        self.setStyleSheet(
            "QLabel { border: 2px dashed #666; border-radius: 6px; padding: 8px; }")
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event):
        # hasImage() covers dragging straight out of a browser ("Copy image" then drag), where
        # the payload is a QImage and there is no file on disk at all.
        if event.mimeData().hasUrls() or event.mimeData().hasImage():
            event.acceptProposedAction()

    def dropEvent(self, event):
        mime = event.mimeData()
        paths = [u.toLocalFile() for u in mime.urls()
                 if u.toLocalFile().lower().endswith((".png", ".jpg", ".jpeg", ".webp"))]
        if not paths and mime.hasImage():
            saved = _save_clipboard_image(mime.imageData())
            if saved:
                paths = [saved]
        if paths:
            self.dropped.emit(paths)


def _save_clipboard_image(image):
    """Persist a QImage/QPixmap from the clipboard or a drop to a temp PNG.

    The whole pipeline is path-based - align, bake and Painter's importer all take a filename
    - so an in-memory image has to land somewhere before it can be used. Name it by content
    hash so re-pasting the same image reuses one file and the align cache still hits.
    """
    try:
        if isinstance(image, QtGui.QPixmap):
            image = image.toImage()
        if image is None or image.isNull():
            return None
        CLIP_DIR.mkdir(parents=True, exist_ok=True)
        buf = QtCore.QBuffer()
        buf.open(QtCore.QIODevice.WriteOnly)
        image.save(buf, "PNG")
        payload = bytes(buf.data())
        digest = hashlib.sha256(payload).hexdigest()[:16]
        path = CLIP_DIR / ("clip_%s.png" % digest)
        if not path.exists():
            path.write_bytes(payload)
        return str(path)
    except Exception:
        traceback.print_exc()
        return None


class ProjectorPanel(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self._config = _load_config()
        self._session = {}

        layout = QtWidgets.QVBoxLayout(self)

        self.capture_button = QtWidgets.QPushButton("Capture 3 poses \u2192 Desktop")
        self.capture_button.clicked.connect(self._on_capture)
        layout.addWidget(self.capture_button)

        self.drop_zone = DropZone()
        self.drop_zone.dropped.connect(self._on_drop)
        layout.addWidget(self.drop_zone)

        self.paste_button = QtWidgets.QPushButton("Paste from clipboard")
        self.paste_button.setToolTip(
            "Right-click Copy on the result in the browser, then paste it here.\n"
            "No need to save it to the Desktop first.")
        self.paste_button.clicked.connect(self._on_paste)
        layout.addWidget(self.paste_button)

        self.white_base_check = QtWidgets.QCheckBox(
            "Start on a white base layer")
        self.white_base_check.setChecked(True)
        self.white_base_check.setToolTip(
            "Capture: neutral clay turnaround for the repaint.\n"
            "Projection: white base under the planar layers so the old texture "
            "never shows through.")
        layout.addWidget(self.white_base_check)

        self.transfer_check = QtWidgets.QCheckBox(
            "Fill thin sets from the body in 3D (+4 s)")
        self.transfer_check.setChecked(True)
        self.transfer_check.setToolTip(
            "Fur cards are edge-on to every camera, so most of their surface is never seen\n"
            "directly. This gives those texels the body's colour at the same world position\n"
            "instead of guessing from unrelated UV neighbours.\n"
            "Costs about 4 s; switch off for body-only work.")
        self.transfer_check.toggled.connect(
            lambda on: _transfer_flag.__setitem__("enabled", bool(on)))
        layout.addWidget(self.transfer_check)

        layout.addWidget(QtWidgets.QLabel("Texture sets:"))
        self._set_checks = {}
        # Kept so refresh_sets() can insert and remove boxes in place instead of rebuilding
        # the whole panel. _sets_layout_index is the position the first checkbox occupies.
        self._sets_layout = layout
        self._sets_layout_index = layout.count()
        for name in self._texture_set_names():
            box = QtWidgets.QCheckBox(name)
            box.setChecked(True)
            self._set_checks[name] = box
            layout.addWidget(box)

        self.status = QtWidgets.QLabel("Ready.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addStretch(1)

    def _texture_set_names(self):
        """Display names for the checkbox list, in project order.

        `name` is what the user sees and may have renamed; `original_name` is the imported
        material name and is what the mesh export carries. Layers must be addressed by `name`
        (from_name takes the display name), so both are kept: the checkbox carries `name` and
        the bake resolves the material through `original_name`.
        """
        try:
            return [t.name for t in sp_textureset.all_texture_sets()]
        except Exception:
            traceback.print_exc()
            return []

    def _status(self, text):
        self.status.setText(text)

    def _busy(self):
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)

    def _unbusy(self):
        QtWidgets.QApplication.restoreOverrideCursor()

    def _selected_sets(self):
        return [n for n, box in self._set_checks.items() if box.isChecked()]

    def refresh_sets(self):
        """Rebuild the Texture Set checkboxes from the currently open project.

        This has to be callable long after __init__: start_plugin() runs at Painter startup,
        before any .spp is open, so _texture_set_names() returns [] and the panel would
        otherwise keep an empty checkbox list forever. The symptom is every drop failing with
        "No texture set selected." even though the project plainly has sets, and
        switching .spp files leaving stale names on screen.

        Checked state is preserved for sets that still exist, so a refresh triggered by an
        unrelated event does not silently change what the user selected.
        """
        names = self._texture_set_names()
        if [n for n in names] == list(self._set_checks):
            return

        previous = {n: box.isChecked() for n, box in self._set_checks.items()}
        for box in self._set_checks.values():
            box.setParent(None)
            box.deleteLater()
        self._set_checks = {}

        insert_at = self._sets_layout_index
        for offset, name in enumerate(names):
            box = QtWidgets.QCheckBox(name)
            box.setChecked(previous.get(name, True))
            self._set_checks[name] = box
            self._sets_layout.insertWidget(insert_at + offset, box)

    def _on_capture(self):
        self.refresh_sets()
        self._busy()
        try:
            self._capture_impl()
        except Exception as exc:
            traceback.print_exc()
            self._status("Error: %s" % exc)
        finally:
            self._unbusy()

    def _capture_impl(self):
        """Panel entry point. The work lives in mcp_capture so the MCP server shares it."""
        result = mcp_capture(white_base=self.white_base_check.isChecked())
        self._session = json.loads(
            (SESSION_DIR / "session.json").read_text(encoding="utf-8"))
        note = "" if result.get("panel_margin_ok", True) else \
            "\nAchtung: Subjekt beruehrt den Panelrand."
        self._status("Contact-Sheet auf dem Desktop: %s%s"
                     % (result.get("contact_sheet"), note))

    # -------------------------------------------------------------- drop
    def _on_paste(self):
        """Take an image off the system clipboard and run it through the normal drop path.

        This is the shortest loop available: copy the result in the image model's web UI,
        paste here,
        and the texture is applied - no file on the Desktop in between.
        """
        try:
            clipboard = QtGui.QGuiApplication.clipboard()
            image = clipboard.image() if clipboard is not None else None
            if image is None or image.isNull():
                # Some sources put the image on the clipboard as a pixmap only.
                image = clipboard.pixmap() if clipboard is not None else None
            path = _save_clipboard_image(image)
            if not path:
                self._status("Clipboard holds no image.")
                return
            self._status("Clipboard: %s" % Path(path).name)
            self._on_drop([path])
        except Exception as exc:
            traceback.print_exc()
            self._status("Paste failed: %s" % exc)

    def _on_drop(self, paths):
        # Refresh first: a drop can be the first interaction after opening a project, and the
        # checkbox list would still be empty from startup.
        self.refresh_sets()
        self._busy()
        try:
            self._drop_impl(paths)
        except Exception as exc:
            traceback.print_exc()
            self._status("Error: %s" % exc)
        finally:
            self._unbusy()

    def _drop_impl(self, paths):
        """Panel entry point. The work lives in mcp_apply so the MCP server shares it."""
        selected = self._selected_sets()
        if not selected:
            raise RuntimeError("No texture set selected.")

        # The panel can drop several sheets at once; the pipeline aligns one sheet per run,
        # so take the first and report the rest as ignored rather than silently dropping
        # them (that used to look like a successful multi-image apply).
        primary = paths[0]
        result = mcp_apply(primary, selected)
        verb = "Baked" if result["mode"] == "baked" else "Projected (no bake)"
        extra = "" if len(paths) <= 1 else \
            " - only the first of %d images was used" % len(paths)
        self._status("%s: %s%s" % (verb, ", ".join(result["applied"]), extra))

    # --------------------------------------------------------------- api
    def _on_generate(self, image_path):
        api_key = (self._config.get("api_key") or "").strip()
        if not api_key:
            raise RuntimeError("No API key set - Desktop mode active.")
        # The model id is provider-specific and lives in the config, not in code, so swapping
        # providers means editing substance_projector.json rather than the plugin.
        model = (self._config.get("model") or "").strip()
        if not model:
            raise RuntimeError(
                "No image model set - add \"model\" to substance_projector.json.")
        image_bytes = Path(image_path).read_bytes()
        data = _call_model(api_key, model, PROMPT, image_bytes)
        out = SESSION_DIR / ("generated_%s.png" % time.strftime("%Y%m%d_%H%M%S"))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(base64.b64decode(data))
        self._on_drop([str(out)])


def _on_project_entered(*_args):
    """Refresh the set checkboxes when a project is opened or switched.

    start_plugin() runs at Painter startup with no project loaded, so the panel is built
    against an empty texture-set list. Without this hook the checkboxes stay empty until
    something else happens to call refresh_sets(), and every drop fails with
    "No texture set selected." on a project that plainly has sets.

    Guarded: the event API differs between Painter versions and a failure here must not stop
    the plugin from loading. The lazy refresh in _on_drop and _on_capture is the backstop.
    """
    if _plugin_widget is None:
        return
    try:
        _plugin_widget.refresh_sets()
    except Exception:
        traceback.print_exc()


def start_plugin():
    global _plugin_widget, _plugin_dock, _plugin_action

    _plugin_widget = ProjectorPanel()
    _plugin_dock = sp_ui.add_dock_widget(_plugin_widget, sp_ui.UIMode.Edition)
    _plugin_dock.setWindowTitle("Substance Projector")
    _plugin_dock.setObjectName("substance-projector-dock")
    _plugin_dock.show()
    _plugin_dock.raise_()

    _plugin_action = QtGui.QAction("Substance Projector", None)
    _plugin_action.triggered.connect(_toggle_dock)
    sp_ui.add_action(sp_ui.ApplicationMenu.Window, _plugin_action)

    # A project may already be open if the plugin is reloaded mid-session.
    _on_project_entered()
    try:
        import substance_painter.event as sp_event
        sp_event.DISPATCHER.connect(
            sp_event.ProjectEditionEntered, _on_project_entered)
    except Exception:
        traceback.print_exc()


def _toggle_dock():
    if _plugin_dock is None:
        return
    if _plugin_dock.isVisible():
        _plugin_dock.hide()
    else:
        _plugin_dock.show()
        _plugin_dock.raise_()


def close_plugin():
    global _plugin_widget, _plugin_dock, _plugin_action

    try:
        import substance_painter.event as sp_event
        sp_event.DISPATCHER.disconnect(
            sp_event.ProjectEditionEntered, _on_project_entered)
    except Exception:
        # Not connected, or the event API differs - neither is worth reporting on shutdown.
        pass

    if _plugin_dock is not None:
        sp_ui.delete_ui_element(_plugin_dock)
    elif _plugin_widget is not None:
        sp_ui.delete_ui_element(_plugin_widget)
    if _plugin_action is not None:
        _plugin_action.setParent(None)
        _plugin_action.deleteLater()
