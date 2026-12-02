# Filter Studio

A simple photo filter and LUT maker for beginners. Open a photo, copy the look of any photo you love, start from a
preset, fine-tune it with sliders, then save the photo or export the filter as a `.cube` LUT for Lightroom,
Photoshop, Premiere, DaVinci Resolve, Final Cut, CapCut, VN, FFmpeg and more.

There are two versions with the same features: a **web app** (nothing to install) and a **desktop app** (Python).

## Web app

Open `index.html` in Chrome, Safari, Firefox or Edge. It runs entirely in the browser, and your photos never leave
your computer.

- **Open Photo** (or drop a photo anywhere): the photo to edit. Without one you get a colourful sample image.
- **Match a Look**: pick a reference photo, and its light and colours are matched onto your photo. Tune it with
  **Look amount**, **Copy light** and **Copy colors**.
- **Presets** below the photo: Faded Film, Golden Hour, Moody Teal, Clean & Bright, Vintage 70s, Cool Winter,
  Black & White Matte.
- **CS180 looks** below the photo: the looks in `looks/` (golden, mono, night, pastel, teal, vintage), built in.
- **Sliders**: brightness, contrast, fade, warmth, tint, saturation, shadow and highlight colour (split toning),
  film grain, vignette and overall filter strength. Double-click a slider's name to reset it.
- **Compare** (or hold Space): see the original.
- **Recipes**: save your settings as a `.json` recipe and load it again later. `looks/*.json` files load too.
- **Export LUT**: a `.cube` 3D LUT of the filter. Grain and vignette aren't in LUTs, so add those in your editing
  app.
- **Save Photo**: the edited photo at full size.

Shortcuts: ⌘/Ctrl O open, ⌘/Ctrl S save, ⌘/Ctrl E export LUT, ⌘/Ctrl Z undo, ⇧⌘/Ctrl Shift Z redo.

## Desktop app

```bash
pip3 install numpy pillow scipy
python3 filter_studio.py
```

`scipy` is optional. With it, **Match a photo** uses `match_photo.py` for the most accurate results (smooth PCHIP
curves). Without it, a built-in copy of the same method is used (straight-line curves: very close, not identical).
The window uses Tkinter, which comes with Python from python.org. With Homebrew's Python, run
`brew install python-tk` if `import tkinter` fails.

## Files

| File | What |
|---|---|
| `index.html`, `style.css`, `app.js` | The web app's page and interface |
| `engine.js` | The filter maths, photo matching and LUT export (a JavaScript port of the Python) |
| `looks.js` | The `looks/` folder built into the web app |
| `filter_studio.py` | The desktop app |
| `match_photo.py` | The photo-matching engine, from the CS180 "Reference Lab RAW Style Matching" notebook |
| `looks/*.json` | The CS180 looks: colour statistics of reference photos |

## How "Match a look" works

The reference photo is reduced to colour statistics: brightness quantiles, per-channel colour quantiles and the mean
colour of five tonal zones (blacks, shadows, midtones, highlights, whites). They're fitted to your photo as:

1. a light curve,
2. colour curves (colour only, so they don't change brightness),
3. per-zone colour offsets.

They're then mixed by **Look amount**, **Copy light** and **Copy colors**. Details are at the top of
`match_photo.py`.
