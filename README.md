# cs180-final-project

Photo filters and Snapchat-style face lenses on your webcam.

## Setup

```bash
pip install -r filters/requirements.txt
python3 get_sample_photos.py        # optional: ~124 sample photos into data/ (gitignored)
cd filters                          # run everything below from here
```

On macOS, allow camera access for the app you run these from (Terminal or VS Code) in
**System Settings > Privacy & Security > Camera**. If it isn't listed, run once and click **Allow** on the popup.

Keys work in the video window **or** in the terminal you started the app from. Press **h** to show or hide
the controls on screen.

## Face lenses: `python3 lens.py`

Tracks a face mesh on your webcam and warps it (big eyes, slim, smile, alien, ...). Drag the mesh to make your own.

| Key | Does |
|---|---|
| drag | move mesh vertices (nearby ones follow) |
| `[` / `]` | brush smaller / bigger |
| `e` | freeze the frame to edit / back to live |
| `u` / `r` | undo / clear your edits |
| `w` | save lens to `lenses/` |
| `n` / `p` | next / previous lens |
| `c` | colour filter (from `looks/`) |
| `g` | mesh overlay on / off |
| `v` | before / after |
| `space` | snapshot to `out/` |
| `m` | mirror |
| `h` | show / hide controls |
| `q` | quit |

## Live colour filters: `python3 live.py looks/*.json`

Your webcam with a photo-matched colour filter.

| Key | Does |
|---|---|
| `n` / `p` | next / previous filter |
| `-` / `=` | strength down / up |
| `v` | after / split / before |
| `l` | lock the filter / keep adapting |
| `space` | snapshot to `out/` |
| `m` | mirror |
| `h` | show / hide controls |
| `q` | quit |

## Make your own colour filter

```bash
python3 make_filter.py ../data/picsum/picsum_0065.jpg --name golden   # photo you like -> looks/golden.json
python3 apply_filter.py looks/golden.json photo.jpg                   # -> out/photo_golden.jpg
python3 tune.py looks/golden.json photo.jpg                           # sliders, live preview
```

Starter filters are in `filters/looks/` and starter lenses in `filters/lenses/`.
How it all works, and every option: [`filters/README.md`](filters/README.md).
