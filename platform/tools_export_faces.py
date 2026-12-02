"""Export face data the web editor needs, from the Python (so the two can't drift):

    python3 platform/tools_export_faces.py

- platform/app/static/editor/face_regions.json: facemask.py's region outlines (landmark indices), irises, which
  outlines each region adds and cuts, the eye groups (for face scale) and the default feather.
- platform/app/static/editor/mesh.json: facemesh.py's lens presets, landmark groups, key points, anchor rings
  and the mesh edges (for the drag overlay).
- platform/app/static/editor/paint.json: facepaint.py's flat-face texture layout (mesh + ring points in texture
  pixels), its fixed triangulation and the texture size.
- filters/testphotos/<photo>_face.json: the test portraits' landmarks (from the .npy files).
tests/test_api.py checks that the exported regions still match facemask.py.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / 'filters'))
import facemask as M  # noqa: E402
import facemesh as fm  # noqa: E402


def regions():
    outlines = {k: ([a.tolist() for a in v] if isinstance(v, tuple) else np.asarray(v).tolist())
                for k, v in M.OUTLINES.items()}
    return {'outlines': outlines, 'hull': ['nose'], 'irises': M.IRISES,
            'iris_pts': {str(k): v for k, v in M.IRIS_PTS.items()},
            'regions': {k: {'add': a, 'cut': c} for k, (a, c) in M.REGIONS.items()},
            'eyes': {'left': fm.GROUPS['left_eye'].tolist(), 'right': fm.GROUPS['right_eye'].tolist()},
            'default_feather': M.DEFAULT_FEATHER}


def mesh():
    return {'presets': fm.PRESETS, 'groups': {k: v.tolist() for k, v in fm.GROUPS.items()},
            'chin': fm.CHIN, 'forehead': fm.FOREHEAD, 'nose_tip': fm.NOSE_TIP, 'mouth_corners': fm.MOUTH_CORNERS,
            'ring_scales': list(fm.RING_SCALES), 'tesselation': fm.TESSELATION.tolist(),
            'contours': fm.CONTOURS.tolist()}


def paint():
    import facepaint as fp
    return {'uv_px': np.round(fp.UV_PX.astype(float), 4).tolist(), 'tris': fp.TRIS.tolist(),
            'tex_w': int(fp.TEX_W), 'tex_h': int(fp.TEX_H), 'px_per_unit': fp.PX_PER_UNIT,
            'ring_scales': list(fp.RING_SCALES), 'n_face': len(fp.UV)}


if __name__ == '__main__':
    out = ROOT / 'platform' / 'app' / 'static' / 'editor' / 'face_regions.json'
    out.write_text(json.dumps(regions(), separators=(',', ':')))
    print(out)
    out = out.with_name('mesh.json')
    out.write_text(json.dumps(mesh(), separators=(',', ':')))
    print(out)
    out = out.with_name('paint.json')
    out.write_text(json.dumps(paint(), separators=(',', ':')))
    print(out)
    for npy in sorted((ROOT / 'filters' / 'testphotos').glob('*_face.npy')):
        pts = np.load(npy)
        npy.with_suffix('.json').write_text(json.dumps(np.round(pts.astype(float), 3).tolist(), separators=(',', ':')))
        print(npy.with_suffix('.json'))
