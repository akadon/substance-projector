# Substance Projector

A Substance 3D Painter plugin that puts your artwork onto a 3D model as a real texture:
capture fixed orthographic views, have an image model repaint them, drop the result back in,
and get one baked UV-atlas layer per texture set.

Built and tested against Substance 3D Painter 12.1.5 (API 0.3.5).

## Workflow

1. **Capture 3 poses** — renders front / left / back in matte clay (Roughness 1, Metallic 0),
   packs them into a 2560x1440 16:9 sheet on the Desktop and saves the reference silhouettes.
2. **Send the sheet to your image model** with the prompt below, then bring the result back —
   by dropping the file on the dock, dragging it out of the browser, or Copy Image →
   "Paste from clipboard".
3. The plugin aligns the artwork to each silhouette, bakes one atlas per texture set and
   replaces the set's BaseColor with a single `Projector <Set> Baked` fill layer.

The right view is never captured; it is the left image mirrored, so both flanks match.

## Prompt

> Repaint this creature. The image has three panels: left = front view, middle = left side
> view, right = back view. All three figures are aligned at the same height. Keep the exact
> silhouette, pose, camera framing and panel layout of each view - do not move, resize, crop,
> add or remove anything. The design must be seamless across all three views. Paint flat, soft,
> evenly lit base colour: no harsh cast shadows, no rim lighting, no specular highlights.
> Output the same three panels side by side, same overall size, solid #242424 dark grey
> background, no borders and no divider lines.

## Install

Copy `substance_projector.py`, `substance_projector.json` (rename from
`substance_projector.example.json`, put your API key in it, and set `model` to the id your
image API expects) and the `projector_workers/` directory into Painter's
`python/plugins/`, then restart Painter or toggle the plugin under the Python menu.

The bake path needs an external Python with **numpy and PIL**. Without it the plugin falls back
to stacked planar projection — worse, but still puts the artwork on the model.

## How it works

- Alignment solves **one isotropic scale plus a translation** by maximising silhouette IoU
  against the reference mask (`np.fft.rfft2` cross-correlation, ~0.1 s per view). `sx == sy`
  by construction, so extra fur or accessories cannot squash or shrink the subject.
- A per-set sampling map (`<uuid>_<set>_v6.npz`) is built once from the mesh and camera poses,
  then reused, so applying a new image is a gather rather than a rasterise.
- Fills run as a resolution pyramid: flood to completion only at the coarsest level, then
  refine upward. No global-mean prefill anywhere.
- The plugin never calls `set_active_stack` (each switch costs a full texture rebuild) and
  never deletes a layer by a generic name such as "Fill".

## State

Measured on a quadruped with three texture sets: warm drop-to-viewport **~2.8 s**, left/right
brightness gap **−0.9** on a symmetric HDRI, zero black texels in both atlases. Alignment
self-test (sheet round-trip) scores IoU 0.94, which is the ceiling imposed by resampling — the
search itself is verified optimal.

## Roadmap

1. **Save button** — the plugin edits the live stack but saving is still manual.
2. **Roughness from artwork** — bake a roughness map from the design's luminance so the
   material matches the art instead of inheriting whatever the set had.
3. **More coverage on thin card sets** — dedicated card-facing poses (36.8% UV coverage today).
4. **Per-view blending by angle and depth** for the few texels where two views meet.
5. **Height/normal from the design** for fur relief.
6. **Export button** — write Unity-ready textures to a folder straight from the dock.

## Licence

Private, single-author project.
