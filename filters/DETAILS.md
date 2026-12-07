# filters: photo → Instagram-style filter

Pick a photo whose look you like. This turns it into a filter you can apply to any other photo (JPEG, PNG or RAW),
and can export the look as a `.cube` LUT for Lightroom, Photoshop, DaVinci Resolve or phone editors.

The method is a port of the *Reference Lab RAW Style Matching* notebook (`reference-lab-raw-style-matching.ipynb`
in this folder), including its subject/foreground/background masks and its sliders. It gives the notebook's output
to within float rounding (max difference < 1e-6 on the notebook's three references, both globally and with masks and
every control set), as a reusable library, command-line tools and a slider window.

```bash
pip install -r requirements.txt        # numpy, scipy, Pillow, matplotlib (+ optional rawpy, tifffile, rembg)
```

## Use it

```bash
cd ~/Downloads/cs180-final-project/filters

# 1. make a filter from a reference photo  -> looks/amber.json
python3 make_filter.py cozy_room.jpg --name amber

# 2. apply it                              -> out/<photo>_amber.jpg
python3 apply_filter.py looks/amber.json photo1.jpg P1060804.dng
python3 apply_filter.py looks/amber.json P1060804.dng --format tif --raw-ev 1   # 16-bit TIFF, RAW +1 stop

# tweak it (same controls as the notebook's sliders)
python3 apply_filter.py looks/amber.json photo.jpg --strength 0.6 --contrast 0.1 --vibrance 0.2 \
        --zones 0 0.02 0 0 -0.03 --hsl green=-10,-0.15,0 --clarity 0.2

# 3. optional: LUT fitted to a photo (global grade only: no regions, clarity or texture)
python3 apply_filter.py looks/amber.json photo.jpg --cube amber.cube

# comparison sheet (rows = filters, columns = photos) -> out/demo.jpg
python3 demo.py --refs a.jpg b.jpg --targets x.jpg y.jpg
```

Controls given to `make_filter.py` are saved as the filter's defaults; `apply_filter.py` flags override them.

### Interactive sliders (`tune.py`)

```bash
python3 tune.py looks/amber.json photo.jpg
python3 tune.py looks/portrait.json me.jpg --subject-mask me_subject.png      # with regions
python3 tune.py looks/amber.json photo.jpg --save-as looks/amber_soft.json   # keep the original filter
```

A window with a live preview. Left: strength, tone, colour and all finishing controls, plus the five tonal zones.
Right: view (after / before / split / masks / reference), a region picker with that region's strength, exposure and
saturation, and an HSL band picker with that band's hue, saturation and lightness.
**Save filter** writes the settings into the filter `.json`; **Save full-size image** renders to `out/`.

### Webcam app (`camera.py`)

```bash
python3 camera.py                                # lenses in lenses/, colour filters in looks/
python3 camera.py --lens alien --look golden     # start on a given lens / filter
python3 camera.py looks/amber.json --strength .6 # only these filters, with control overrides
```

Face lenses and colour filters on the webcam; the controls are listed in the [main README](../README.md) and on
screen (**h**). Keys work in the video window or in the terminal (`ui.py`).

**Face lenses** (`facemesh.py`). MediaPipe tracks a 478-point face mesh every frame (model downloaded to `models/`
on first run). A lens moves mesh vertices and the frame is warped piecewise-affinely (inverse mapping over a
Delaunay triangulation, as in face morphing) inside a fixed ring of anchor points, so the background stays put.
Moves are stored in **face coordinates** (origin between the eyes, x along the eye line, y towards the chin, unit =
eye distance), so a lens follows your head as you move, turn and tilt, and works mirrored or not. A lens `.json`
holds `ops` (parametric edits the presets use: `bulge`, `move`, `squeeze`, `stretch`, `swirl`) and `offsets` (478 × 2
per-vertex moves from dragging); both are added together. Dragging a vertex moves its neighbours with a Gaussian
falloff (brush radius `[` / `]`). Presets (`none`, `big_eyes`, `slim`, `smile`, `tiny_mouth`, `alien`,
`long_face`) are never overwritten: saving an edited preset creates `lenses/<preset>_1.json`, editing `none` gives
`custom_1.json`.

**Colour filters** (`livegrade.py`), applied after the lens. Every 2 s (`--refit`) a background thread refits the
filter to what the camera sees and bakes the global grade into a lookup table, smoothed over time (`--smooth`) so it
doesn't flicker; each frame is then one table lookup (~15 ms at 720p). Like a `.cube`, the live view has no
regions, clarity or texture; snapshots (`out/cam_<lens>_<filter>_<time>.jpg` plus `_before.jpg`) re-render the
colour with the full pipeline.

**Effect stacks** (`layers.py`), applied last; `f` / `d` cycle through `stacks/`. See below.

### Region masks (subject / foreground / background)

Masks let the subject, near scenery and the rest be matched separately, e.g. a face to the reference's face and the
sky to its background. They need to exist in **both** photos: give the reference's masks to `make_filter.py` and the
photo's to `apply_filter.py` / `tune.py`.

```bash
python3 make_filter.py portrait_ref.jpg --name portrait --subject-mask ref_subject.png
python3 apply_filter.py looks/portrait.json me.jpg --subject-mask me_subject.png \
        --local subject=1,0.15,1 --local background=1,0,0.85     # strength,exposure,saturation
python3 apply_filter.py looks/portrait.json me.jpg --auto-subject # detect it (pip install "rembg[cpu]")
```

- Masks are white-on-black images with the same framing and orientation as their photo (any resolution).
  `--foreground-mask` is near scenery, separate from the subject. Subject wins where they overlap; anything not
  covered is background. Edges are softened slightly.
- **Match meaning, not position:** the reference's subject mask should cover the same kind of thing.
- A region below 1.5% of either image, or missing from either, falls back to the global grade (with a warning).
- `--auto-subject` uses rembg's small u2netp model. It finds a *salient* subject, not semantic classes, so it can be
  wrong on landscapes, clutter, hair, glass or several subjects. Always look at the `*_masks.jpg` preview that
  `make_filter.py` / `apply_filter.py` save (red subject, green foreground, blue background), or the Masks view
  in `tune.py`.
- Masks are computed at fitting size (≤1280 px) and scaled up for the full-size render, as in the notebook, so check
  fine edges at full size.

| Control | Default | Range | Meaning |
|---|---|---|---|
| `strength` | 0.85 | 0–1 | overall mix of the matched look |
| `tone` | 0.85 | 0–1 | how much of the light curve |
| `color` | 0.80 | 0–1 | how much of the colour curves + zone offsets |
| `exposure` | 0 | −2–2 | stops |
| `temperature`, `tint` | 0 | −1–1 | warm/cool and green/magenta bias (not Kelvin) |
| `contrast` | 0 | −0.5–0.5 | |
| `saturation` | 1 | 0–2 | |
| `vibrance` | 0 | −0.5–0.5 | saturation that favours muted colours |
| `zones` | 0×5 | −0.2–0.2 each | lift blacks, shadows, midtones, highlights, whites |
| `hsl` | 0 | | per band `[hue°, saturation, lightness]`; bands red, orange, yellow, green, aqua, blue, purple, magenta |
| `clarity`, `texture` | 0 | −0.5–0.5 | local contrast at coarse / fine scale |
| `shadow_hue`, `highlight_hue` | 200, 40 | 0–360 | split toning colours (degrees: 0 red, 120 green, 240 blue) |
| `shadow_amt`, `highlight_amt` | 0 | 0–1 | how strongly to tint the dark / bright parts (brightness-neutral) |
| `fade` | 0 | 0–1 | lift the blacks towards grey (matte) |
| `mix` | 1 | 0–1 | how much of the whole filter to apply (0 = the original photo) |

Split toning, fade and mix run last, after clarity/texture (`finish()`; they came from Filter Studio). At their
defaults they change nothing, so older filters render exactly as before.

## Effect stacks (`layers.py`)

Photoshop-style layers over the photo or frame, ported from the sister project mock-photoshop (`core/src/blend.cpp`,
`core/src/compositor.cpp`). A stack is JSON in `stacks/`; layers are composited bottom to top:

```json
{"format": "layerstack-1", "name": "film", "layers": [
  {"type": "solid",    "blend": "soft_light", "opacity": 0.35, "color": "#ffb46b"},
  {"type": "grain",    "blend": "overlay",    "opacity": 1.0,  "amount": 0.045, "size": 1.5},
  {"type": "vignette", "blend": "multiply",   "opacity": 0.8,  "amount": 0.5}]}
```

| Type | Makes | Options (defaults) | Typical blend |
|---|---|---|---|
| `glow` | bright parts of the image below, blurred | `radius` .03 (of long edge), `threshold` .5, `intensity` 1 | screen |
| `blur` | the image below, blurred | `radius` .01 | normal, low opacity |
| `mono` | the image below in black and white | | normal |
| `grain` | noise around mid grey, new every frame | `amount` .12, `size` 1.5 px, `mono` true, `seed` | overlay / soft light |
| `vignette` | white centre fading to `color` at the edges | `amount` .6, `radius` .55, `softness` .45, `color` black | multiply |
| `solid` | one colour | `color` | soft light / overlay |
| `gradient` | linear gradient through `colors` | `colors`, `angle` 90 (top to bottom) | overlay / soft light |
| `image` | a texture file scaled to cover (PNG alpha kept) | `path` (relative to `filters/`) | screen / multiply |
| `paint` | face paint warped onto the face (needs a face; no `mask`) | `path`: RGBA PNG from camera.py | normal |

Every layer also takes `blend` (default `normal`), `opacity` (1), `visible` (true) and an optional `mask`. Colours are `"#rrggbb"`,
0–255 or 0–1 triples. Blend modes, in Photoshop's order: `normal`, `multiply`, `screen`, `overlay`, `soft_light`,
`hard_light`, `color_dodge`, `color_burn`, `darken`, `lighten`, `difference` (names like `"Soft Light"` work too).

### Face masks (`facemask.py`)

A layer with a `mask` only applies to part of the face, and the mask follows the face:

```json
{"type": "solid", "blend": "overlay", "opacity": 0.6, "color": "#c2185b", "mask": {"face": "lips", "feather": 0.02}}
{"type": "blur", "blend": "normal", "mask": {"face": "background", "grow": 0.5, "feather": 0.35}}
```

| Mask option | Default | Meaning |
|---|---|---|
| `face` | | region name or list (unioned): `face`, `skin` (face minus eyes, brows, lips), `lips`, `mouth` (the opening), `eyes`, `left_eye`, `right_eye`, `irises`, `brows`, `nose`, `background` (not the face) |
| `feather` | .04 | soft edge (Gaussian sigma) |
| `grow` | 0 | grow (> 0) or shrink (< 0) the region |
| `invert` | false | everything except the region |

`"mask": "lips"` is short for `{"face": "lips"}`. Sizes are in face units (1 = distance between the eyes), so a mask
fits the same near or far. Regions are outlines from the MediaPipe mesh (the connection sets chained into polygons;
irises are circles, the nose is a convex hull) filled with antialiasing, then grown with a distance transform and
feathered. In the camera app the masks use the lens-moved landmarks, so lipstick stays on the lips of the `smile`
lens and coloured irises grow with `big_eyes`. Without a face, masked layers are skipped, except inverted ones
(such as `background`), which then cover the whole frame. `layers.py` detects the face in photos itself.

A masked layer is blended only inside its mask's bounding box, and layers with the same mask share it, so `glam`
costs about the same as `film` (~35 ms at 720p); `portrait` (background blur) is ~50 ms.

### Face paint (`facepaint.py`)

Paint is stored in a texture laid out on a fixed frontal "flat face" (`face_uv.npy`: the mesh of a frontal Kodak face,
rotated to face the camera using MediaPipe's depth, then made left-right symmetric by averaging each point with its
mirror partner), plus two rings of points around the face oval (1.35x and 1.8x) so paint can extend past the face.
The flat face is Delaunay-triangulated once. Each frame the same triangles are drawn into a triangle-id map, each
pixel is mapped to the texture by its triangle's affine transform, and the texture is sampled (premultiplied, so
edges don't go dark). Fixed triangles mean a turned face compresses the paint instead of folding it; triangles that
flip are on the far side and aren't drawn. Painting maps the mouse back to the texture the same way; brush size is in
face units. ~10 ms per frame at 720p.

How it works:

- `blend()` is the full premultiplied-RGBA compositor from mock-photoshop: the mode acts only where both layers have
  coverage. The tests check it against mock-photoshop's golden images (`tests/golden/`, within 1/255).
- Photos and frames are opaque, which simplifies it to `base + cover · (mode(base, layer) − base)` on straight RGB
  (`blend_opaque`, tested equal to `blend`). That's what stacks use.
- A one-colour layer is a curve per channel, so it is tabulated (4096 entries) and applied with `cv2.remap`.
  Overlay and soft light are rewritten without branches, and glow is thresholded and blurred on a shrunk copy.
- Speed at 720p: 25–40 ms per frame for the starter stacks (vs. ~400 ms for the naive per-layer premultiplied version).
  Vignettes, gradients and textures are made once per frame size.

## How it works (`photofilter.py`)

All in display sRGB, values 0–1. Photos are fitted on 40,000 sampled pixels at ≤1280 px, then applied at full size.

1. **Light curve.** Match 25 luma quantiles (1–99%) of the photo to the reference with a monotonic PCHIP curve.
   The ends are pinned (black stays black, white stays white), each point moves ≤ 0.30, and the result is
   85% curve + 15% identity. It's applied as an additive luma shift, so colour differences are kept.
2. **RGB curves.** Same fit per channel (≤ 0.18), luma of the change removed so it only alters colour.
3. **Zone offsets.** Mean RGB difference in five overlapping tonal zones, capped at 0.15, luma removed,
   down-weighted where a zone has few pixels.
4. **Regions.** With masks, steps 1–3 are fitted separately per region, each region gets its own strength, exposure
   and saturation, and the results are blended by the soft masks.
5. **Mix.** colour change = 0.65 × RGB curves + 0.35 × zone offsets, then the finishing controls.

A saved filter stores only the reference's statistics (quantiles, zone means and zone weights, globally and per
region) plus control settings, so the curves are refitted to each new photo, as in the notebook. Once fitted, the
global grade is per-pixel apart from clarity/texture, so it can be baked into a 33³ `.cube` LUT (mean error vs.
direct ≈ 0.004).

Not carried over from the notebook: its Colab-specific parts (embedded files, uploads, Drive) and tiled export.

## Limits and ideas

- It matches whole-image distributions, so content counts as "look": a blue sky in the reference pulls colour toward
  blue. Region masks reduce this; estimating tints from neutral pixels only would protect object colours further, at
  the cost of a weaker look.
- The reference's subject matter isn't recreated: no light rays, fog, blur or grain.
- Next steps: learning a LUT from a before/after pair; comparing against Reinhard (2001) and Pitié (2005) colour
  transfer.
