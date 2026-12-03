# Test photos

Fixed photos every submitted filter is rendered on (`render.py`), so matchups compare filters, not photos: 15 of
people and 15 without. `sources.json` lists them; `build.py` makes the files and `photos.json` (names, faces, credits).

- **People** (`person_01`-`person_15`): hand-picked from the Kaggle "Human Faces" dataset (`data/Humans`, not
  committed), skipping watermarked, stock-style and publicity photos and anyone who looks under 18. The dataset
  doesn't name the photographers. `*_face.npy` / `.json` are their 478 face mesh landmarks (pixels), computed once
  with `facemesh.FaceTracker` so the server never runs face detection.
- **Everything else:** two from the Kodak Lossless True Color Image Suite (parrots, lighthouse), released by Kodak for
  unrestricted use, and Unsplash photos via picsum.photos (credited per photo).
