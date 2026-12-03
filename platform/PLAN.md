# Filter of the Day: platform plan

A daily prompt ("golden hour", "make it feel like a dream", "villain origin story"). People build a filter for it
with the Python tools in `filters/`, upload it from their machine, and everyone votes on 1v1 matchups. The server
renders each filter on the same fixed test photos, so matchups compare filters, not photos.

Status: **decisions made (section 7); building M0.**

**Privacy: no photos of people are uploaded or stored.** A submission is only filter numbers and drawings:
colour statistics (not the reference photo, and its file path is stripped), mesh-point moves, effect settings and
paint drawn on a blank flat-face template. Webcam frames and local previews never leave the laptop. The only faces
on the server are two portraits from the public Kodak test image set, used as fixed test photos.

## 1. What a submission is

Filters are made with the still-photo tools (the "simpler Python app path"), and the server renders them with the
same code:

| Part | Made with | File | Optional |
|---|---|---|---|
| colour look | `make_filter.py` / `tune.py` / Filter Studio, or the web editor's Colour panel | `looks/*.json` | yes |
| face lens | `camera.py` (drag the mesh, `w`) | `lenses/*.json` | yes |
| effect stack | hand-edited / `camera.py` paint (`w`) | `stacks/*.json` (+ paint PNGs) | yes |

At least one part is required. They're applied in the camera app's order: lens, then look, then stack.

**Bundle format** (`filter-bundle-1`): one JSON file, at most 2 MB, made by a new `filters/submit.py`:

```json
{"format": "filter-bundle-1", "title": "Sunburnt", "prompt": "2026-12-03",
 "look": {...}, "lens": {...}, "stack": {...},
 "assets": {"paint_1.png": "<base64>"}}
```

`submit.py` fills in the bundle from file names, and removes anything local before upload. For example, a look's
`source` field holds a path on your Mac, so it is dropped. Paint `path`s are rewritten to bundled asset names.
`image` layers (arbitrary texture files) are bundled the same way or rejected.

```bash
python3 submit.py --look looks/golden.json --stack stacks/cat.json --title "Golden cat"   # uploads to today's prompt
python3 submit.py ... --dry-run --out bundle.json                                          # render locally, no upload
```

## 2. How the server renders a submission

- **Fixed test photos:** 4 of them, 1024 px on the long edge. Two are portraits, so lenses, masks and paint have a
  face to act on; two are scenes. Their face landmarks are computed **once, offline**, and committed as `.npy`, so
  the **server never runs MediaPipe**. MediaPipe would be about 150 MB of RAM and a heavy install on a 458 MB box.
- **One refactor this needs:** `facemesh.py` reads mesh topology from MediaPipe at import time. That topology
  (tessellation, contours, regions) gets exported once to `filters/mesh_topology.json`, and the code falls back to it
  when MediaPipe isn't installed. Server dependencies are then numpy, scipy, opencv-python-headless and Pillow.
- **New function** `render_bundle(bundle, photo, landmarks) -> image` in `filters/render.py`. The tests, `submit.py`
  dry runs and the server worker all use it.
- **Output per submission:** 4 preview JPEGs (1024 px) and 4 thumbnails (400 px), written to `/var/lib/filters/media/`
  and served by Caddy as static files.
- **Safety:** uploaded JSON is never trusted.
  - Each part is validated against a schema: formats, array shapes, finite values, ranges, layer types, at most
    12 layers.
  - The paint PNGs are size-capped and checked for pixel dimensions.
  - Rendering runs in a **separate worker process** with an address-space limit (`RLIMIT_AS` about 400 MB) and a
    60 s timeout. One job runs at a time.
  - A failed render marks the submission `failed` with a reason the uploader can see.

## 3. Voting: Elo plus Beli-style placement

Voters see two filters for the same prompt side by side, on the same test photo, and pick one; skipping is allowed.
Arrow keys or swipe on phones.

- **Rating:** Elo, starting at 1500. K is 40 for a submission's first 10 games, then 20. A skip changes nothing.
- **Placement, Beli-style:** a new submission is placed in the day's ranking by binary search.
  - It keeps a rank window `[lo, hi]`, which starts as the whole list.
  - Its next opponent is the submission at the middle rank of the window.
  - A win moves `lo` up to that rank; a loss moves `hi` down.
  - After about log2(n) votes, `lo` meets `hi`: the submission is placed, and its rating starts from that position
    (interpolated between its neighbours).
  - From then on, normal Elo applies.
  - This mirrors how Beli places a new restaurant by comparing it against ones you've already ranked. New entries get
    a fair position quickly, instead of starting at 1500 with nothing near them.
- **Choosing the next matchup for a voter:**
  1. If a submission is still being placed (fewest placement votes first), use it against its window's middle.
  2. Otherwise, pick a submission with few games and an opponent close in rating, since close matchups tell you the
     most.
  3. Never show a voter their own submission, or a pair they've already voted on.
  4. Each matchup shows a random photo from the 4 test photos.
- **Prompt lifecycle:** day D runs midnight to midnight in America/Los_Angeles.
  - Submissions are open during day D, and voting is open on day D and day D+1.
  - The results are then frozen.
  - The winner gets a "Filter of the Day" badge on the archive.
- **Anti-abuse (class scale):**
  - Voting needs no account: a random voter id in a signed cookie.
  - At most one vote per voter per pair, and you can't vote on your own uploads (same cookie).
  - Rate limit per cookie and per IP: 300 votes per hour.
  - Votes are stored raw (who, which pair, which photo, when), so ratings can be recomputed or audited.

## 4. Backend

- **Stack:** FastAPI with uvicorn, Jinja templates and a little vanilla JS. No build step.
- **Database: SQLite** (WAL mode), one file at `/var/lib/filters/filters.db`. That's simpler than Postgres: no
  server, role or migrations tool, backup is a file copy, and tests run against a temporary file. The schema is
  one `schema.sql`.
- **Tables:**
  - `makers` (display name, upload token hash, invite code used)
  - `prompts` (date, text)
  - `submissions` (user, prompt, title, bundle, status, rating, games, placement window)
  - `votes` (voter, a, b, winner or skip, photo, time)
  - Render state lives on the submission (`pending` / `ready` / `failed` + error); there is no separate jobs table.
- **Pages:**
  - `/`: today's prompt, a vote button and a submission count
  - `/vote`: the matchup UI
  - `/d/{date}`: leaderboard and gallery for a day
  - `/f/{id}`: one filter, with its 4 previews and a **Download** link for the bundle, so anyone can try it in their
    own camera app
  - `/join`: invite code + display name -> your upload token (shown once; `submit.py --login` saves it)
  - `/archive`: past prompts and winners
  - No passwords or login pages.
- **API** (for `submit.py`, using a Bearer token):
  - `POST /api/submissions`
  - `GET /api/prompt/today`
  - `GET /api/submissions/{id}` (render status)
- **Admin:** a CLI on the server, `python -m app.admin prompts add 2026-12-05 "…"`. There is no admin web UI yet. A
  queue of upcoming prompts means days never go blank.

## 5. Deployment on the droplet

| Piece | Where |
|---|---|
| code | `/opt/cs180-filters` (this repo's `filters/` + `platform/`), Python venv, user `filters` |
| app | systemd `filters`: uvicorn, 1 worker, `127.0.0.1:8100`; renders submissions one at a time in a subprocess (pending ones are picked up again after a restart) |
| media | `/var/lib/filters/media`, served by Caddy |
| HTTPS | **new** Caddy site block `filters.142-93-20-186.sslip.io`, which gets its own certificate |
| backups | nightly `sqlite3 .backup` via cron to `/var/backups/filters`, keeping 14 days |
| deploy | `platform/deploy.sh` on the Mac: rsync, install, migrate, restart, health check |

**The existing mock-beli site block, service and Postgres database are not touched.** The Caddyfile change only *adds* a
block, and it is checked with `caddy validate` before `systemctl reload caddy`.

**Memory budget** (about 250 MB available now):

| Piece | Estimate |
|---|---|
| API (FastAPI, uvicorn) | about 60 MB |
| worker, idle | about 30 MB |
| worker, rendering (numpy/scipy/cv2 + four 1024 px images) | about 150–200 MB, briefly |

This fits, with renders sometimes dipping into swap. To keep idle memory low, the worker starts a fresh rendering
subprocess for each job, which exits afterwards. If it's still tight, previews drop to 768 px.

## 6. Milestones

| # | Milestone | Done when |
|---|---|---|
| M0 | Headless filters: `mesh_topology.json`, `render.py`, bundle schema + validation, test photos + landmarks, `submit.py --dry-run` | tests pass with MediaPipe uninstalled |
| M1 | Backend core: DB schema, invite codes + tokens, submissions API, render subprocess | a submission uploaded locally gets 4 previews |
| M2 | Voting: matchup selection, placement, Elo, leaderboard | simulated voters recover a known ranking (test) |
| M3 | Web pages: vote, day, filter, archive, join | usable on a phone |
| M4 | Deploy: user, venv, systemd, Caddy block, backups, `deploy.sh` | live at `https://filters.142-93-20-186.sslip.io` |
| M5 | Polish: camera-app key to submit the current lens+look+stack, prompt queue, badges | |

M0 to M2 can be built and tested entirely on the Mac. Nothing touches the droplet until M4.

## 7. Decisions

1. Voting: anonymous (cookie), no accounts.
2. Uploading: open to everyone (changed from invite codes): the editor asks for a display name on the first
   submission, which signs that browser in; a token is shown for other devices / `submit.py`. Limits: none on filters
   (removed at the user's request), 5 new names per IP per day; `hide` for moderation.
3. URL: `https://filters.142-93-20-186.sslip.io`.
4. Photos: none of users are stored (see the top). Test photos are 4 Kodak test images (2 portraits, 2 scenes).
5. Timing: Pacific time; submit on day D, vote on D and D+1. Prompts are queued with the admin CLI.
6. Scope: all three parts (look, lens, stack incl. paint), with simplicity preferred wherever there's a choice
   (SQLite, one service, no passwords, server-rendered pages).

## 8. Web editor (filters made in the browser)

Users never install anything: the whole filter editor runs in the browser (JavaScript + WebGL), and the
droplet keeps the Python renderer as the authority.

- **Flow:** the browser builds the filter and submits it as the same bundle JSON (`filter-bundle-1`) that
  `submit.py` makes. The server validates it and renders the official previews with Python (`filters/bundle.py`).
  The browser only renders the live preview while editing.
- **Why the server renders:** previews uploaded from browsers can't be trusted (anyone could send any image), and
  a JavaScript renderer on the server would need a headless browser (~300 MB+; the droplet has ~250 MB free).
- **Two renderers, one format:** JS/WebGL for editing, Python for previews. A parity test (headless Chrome vs
  Python on the starter filters) keeps them close.
- **Sign-in:** the first submission with a display name sets a signed `maker` cookie (no invite code, no join step). The upload token is
  still shown once, to sign in on another device (`/login`) or to use `submit.py`, which keeps working.
- **Privacy is unchanged:** the webcam and any reference photo stay in the browser; only the filter's numbers and
  drawings are uploaded.
- **No build step:** plain ES modules and WebGL2 served by Caddy. All rendering is on the visitor's device.

| Step | Adds | Done when |
|---|---|---|
| W1 | `/make`: effect-stack editor on the test photos (add / reorder / remove layers, blend modes, sliders, colours, texture upload), before/after, Submit | a filter made in the browser appears on the site with server previews |
| W2 | webcam + face tracking (MediaPipe web), face masks on layers (test portraits and webcam) | masked layers follow a live face |
| W3 | lens editing: presets + dragging the mesh (WebGL triangle warp) | lens filters submit and match the server |
| W4 | face paint | paint follows the face; submits as a paint layer |
| W5 | colour looks: reference photo -> statistics in the browser -> curves -> 3D LUT, plus sliders (done: the Colour panel, with Filter Studio's presets, split toning, fade and .cube export; `static/editor/colour.js`, `look.js`) | looks submit and match the server |
| W6 | parity test in CI-style script (headless Chrome vs Python) | mean difference under a set threshold per starter filter, face lens and colour look |
