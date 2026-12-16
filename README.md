# cs180-final-project

Photo filters and Snapchat-style face lenses on your webcam.

## For teammates

**Live site:** https://filters.142-93-20-186.sslip.io (Filter of the Day: a daily prompt, a filter editor in
the browser, 1v1 voting). The site is three pages: the **feed** at `/` (today's and yesterday's filters with a before /
after toggle, today's prompt, past winners, and **Submit a request**, which opens a form for asking for a filter;
list requests with `python -m app.admin requests`), the **editor** at `/make` and **voting** at `/vote/<day>`. Old
links to the archive, day, filter, credits, join and login pages redirect to the feed. Nothing to install to use it: open **Make a filter**. The editor works on your webcam or
a photo of your own (neither leaves your device), and a new filter starts plain. It has:

- **Top bar** (the page header): **← Filter of the Day** back to the site (today's filters, voting, requests);
  **Webcam** / **Open Photo**; undo / redo (⌘Z, ⇧⌘Z, or Ctrl+Z, Ctrl+Y); **Export LUT** (the colour as a .cube for
  Lightroom, Premiere, CapCut, Resolve, ...) and **Save Photo** (the picture with your filter, full size).
- **Preview:** a badge for the source (live webcam or your photo), the layer count ("3 layers · 2 face"),
  **Compare** (hold it, or hold Space, to see the original) and, on the webcam, **Freeze frame**.
- **Name it and post** under the preview: the filter's name, **Post filter**, your name (first time only) and where
  it goes (today's prompt, with the time left).
- **Layers** panel on the right, the top layer first. Effect layers can be dragged (or moved with the arrows) to
  reorder them; each card has show / hide and remove, and one card is open at a time.
  - **Image** (always there): the colour. **Start from a look**: **Match photo** (copy the colours and light of a
    photo you love), None, the colour presets (Faded Film, Golden Hour, Moody Teal, ...) and the CS180 looks, drawn on
    your own picture. Then **Adjust** (strength, brightness, warmth, contrast, saturation, sharpness), **Color
    grading** (shadow and highlight tints) and **More adjustments** (tint, vibrance, fade, clarity, exact tint colours and amounts).
  - **Face · Shape** (added from **+ Face layer**): a face lens (big eyes, slim, smile, alien, bubble nose, pinched
    face, twisted, ...) with an **Amount**, and hand tools that work as soon as the card is open: **Push** drags the face's points;
    **Bulge**, **Pinch** and **Swirl** stamp an effect where you click (all with undo). **Show Mesh** draws the points
    and **Reset shape** puts the face back. It always
    applies first, under the colour and the effect layers.
  - **Face paint** (**+ Face layer**) and **effect layers** (**+ Effect layer**): glow, blur, grain, vignette and gradient. Each
    has a blend mode and opacity, and can be masked to part of the face (lips, eyes, skin, background, ...).
  - **Stack presets** loads a ready-made set of effect layers; **Reset all** removes every layer and resets the Image
    layer (Undo brings it back).

Submitting sends only the filter (its settings, plus any face paint): the server checks it and stores it, and the
editor goes straight back to the feed. Nothing is rendered on the server. The feed and voting draw every filter in the
browser (`app/static/editor/live.js`), live on the viewer's webcam, or on a photo they pick with a post's **Try it**
button; **See before** shows the picture unfiltered. Webcam frames and photos never leave the device.

**Code:** `main` has everything; day-to-day work happens on `keagan-filters` and is merged into `main`.

| Folder | What |
|---|---|
| `filters/` | The Python filter code (colour looks, face lenses, masks, paint, effect layers) and the desktop tools. The server uses it to check submissions (`bundle.py check`). |
| `platform/` | The website: FastAPI + SQLite app, the browser editor (`app/static/editor/`), deploy scripts. Plan and decisions: [`platform/PLAN.md`](platform/PLAN.md). |
| `filter_studio/` | Filter Studio, the desktop photo filter and LUT maker: `python3 filter_studio/filter_studio.py`. On the website its presets are the editor's gallery, and its sliders, Match a Look and LUT export are in the editor. The colour engine is shared: `filters/photofilter.py` in Python, `platform/app/static/editor/look.js` in the browser (the editor reads the looks in `filters/looks/` from `/api/looks`). |
| `notes.md` | Ideas for later. |

**Run the site locally:**

```bash
cd platform
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt pytest httpx
.venv/bin/python -m app.admin prompt add $(TZ=America/Los_Angeles date +%F) "Test prompt"
.venv/bin/uvicorn app.main:app --reload          # http://127.0.0.1:8000 (data in platform/data/, gitignored)
.venv/bin/pytest tests                            # and in filters/: python3 -m pytest tests; repo root: python3 -m pytest filter_studio/tests
```

Browser checks (headless Chrome against a local server started with `FILTERS_DEV=1 .venv/bin/uvicorn app.main:app
--port 8811`): `.venv/bin/python tests/parity.py` checks that the editor's preview matches the server's render for every
starter, lens and colour look, and `.venv/bin/python tests/e2e_editor.py` clicks through the editor and submits.

**Test photos** (`filters/testphotos/`, credits in `filters/testphotos/photos.json`): used by the Python tools and the
parity tests only; the website no longer shows them. The people are hand-picked from the Kaggle "Human Faces" dataset,
the rest are Kodak and Unsplash photos. To change them, edit `sources.json` and run `python3 filters/testphotos/build.py`
(it needs the dataset in `data/Humans/`, downloaded by hand from Kaggle).

**Deploying** (`platform/deploy.sh`) needs SSH access to the droplet. Don't share keys. Send Keagan your **public**
key (`cat ~/.ssh/id_ed25519.pub`; make one with `ssh-keygen -t ed25519` if you have none). Once it's added, put
this in `~/.ssh/config`, check that `ssh cs180` works, then run `platform/deploy.sh` from the repo root:

```
Host cs180
    HostName 142.93.20.186
    User root
```

Running the site (prompts, hiding a submission, filter requests) is in [`platform/README.md`](platform/README.md).
The droplet also runs another app (mock-beli); `deploy.sh` only touches Filter of the Day.

**Never commit:** private keys, the server's `/etc/filters.env` (it signs everyone's cookies), or any `.env` file.
The IP above is fine to share: it's part of the site's address anyway.

## Setup

```bash
pip install -r filters/requirements.txt
python3 get_sample_photos.py        # optional: ~124 sample photos into data/ (gitignored)
cd filters                          # run everything below from here
```

The camera app needs no photos: the starter colour filters (`filters/looks/`) and lenses (`filters/lenses/`) are
in the repo. The sample photos are only for making new filters or trying the photo tools, and aren't committed;
the script downloads them (Kodak test set + Unsplash photos via picsum, credits in `data/picsum/CREDITS.md`).

On macOS, allow camera access for the app you run these from (Terminal or VS Code) in
**System Settings > Privacy & Security > Camera**. If it isn't listed, run once and click **Allow** on the popup.

Keys work in the video window **or** in the terminal you started the app from. Press **h** to show or hide
the controls on screen.

## Camera app: `python3 camera.py`

Your webcam with Snapchat-style face lenses (big eyes, slim, smile, alien, ...), Instagram-style colour filters and
Photoshop-style effect layers (glow, grain, vignette, gradients), together or separately. Drag the face mesh to make your own lens.

| Key | Does |
|---|---|
| `n` / `p` | next / previous lens |
| drag | move mesh vertices (nearby ones follow) |
| `[` / `]` | brush smaller / bigger |
| `e` | freeze the frame to edit / back to live |
| `u` / `r` | undo / clear lens edits |
| `w` | save lens to `lenses/` |
| `g` | mesh overlay on / off |
| `c` / `x` | next / previous colour filter (from `looks/`) |
| `-` / `=` | colour strength down / up |
| `l` | lock the colour filter / keep adapting |
| `f` / `d` | next / previous effect stack (from `stacks/`) |
| `b` | paint mode on / off: drag to paint on the face (`k` colour, `j` eraser, `[` `]` size, `u` / `r` undo / clear, `w` save) |
| `v` | view: after / split / before |
| `space` | snapshot to `out/` |
| `m` | mirror |
| `h` | show / hide controls |
| `q` | quit |

Start on a given lens, colour filter or effect stack: `python3 camera.py --lens alien --look golden --fx film`.

## Make your own colour filter

```bash
python3 make_filter.py ../data/picsum/picsum_0065.jpg --name golden   # photo you like -> looks/golden.json
python3 apply_filter.py looks/golden.json photo.jpg                   # -> out/photo_golden.jpg
python3 tune.py looks/golden.json photo.jpg                           # sliders, live preview
```

## Make your own effect stack

An effect stack is a list of layers (glow, blur, mono, grain, vignette, solid colour, gradient, texture image), each
with a Photoshop blend mode and an opacity, in a small JSON file. A layer can be masked to part of the face (lips,
eyes, irises, skin, background, ...) and the mask follows the face, e.g. lipstick or a blurred background. Copy a
stack from `filters/stacks/` and edit it:

```bash
python3 layers.py stacks/film.json photo.jpg       # -> out/photo_film.jpg
python3 -m pytest tests                             # blend modes checked against mock-photoshop's golden images
```

Starter filters are in `filters/looks/`, starter lenses in `filters/lenses/` and starter effect stacks
(`dreamy`, `film`, `sunset`, face-masked `glam` and `portrait`, and face-painted `cat`) in `filters/stacks/`.

## Face paint

In the camera app press `b` and drag on your face: the paint sticks to the face as you move, and can go a little past
it (ears, hair). `w` saves it as `paints/paint_N.png` plus a stack `stacks/paint_N.json`, so it shows up with `f` / `d`
and can be combined with other layers.
How it all works, and every option: [`filters/DETAILS.md`](filters/DETAILS.md).
