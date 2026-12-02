"""looks.js must match filters/looks/ (run filter_studio/build_looks.py after changing a look)."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('build_looks', HERE / 'build_looks.py')
build_looks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_looks)


def test_looks_js_up_to_date():
    assert (HERE / 'looks.js').read_text() == build_looks.build(), \
        'looks.js is out of date: run python3 filter_studio/build_looks.py'


def test_every_look_included():
    names = {p.stem for p in build_looks.LOOKS_DIR.glob('*.json')}
    text = (HERE / 'looks.js').read_text()
    assert names and all(f'"{n}":' in text for n in names)
