"""Click through the web editor in real Chrome (Playwright): pick a colour look and preset, export a LUT, edit layers,
upload a texture, submit with a name.

    FILTERS_DEV=1 FILTERS_DATA=/tmp/fotd .venv/bin/uvicorn app.main:app --port 8811 &
    FILTERS_DATA=/tmp/fotd .venv/bin/python -m app.admin prompt add $(TZ=America/Los_Angeles date +%F) "Test"
    .venv/bin/pip install playwright && .venv/bin/python tests/e2e_editor.py http://127.0.0.1:8811
"""
import secrets
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright



def pick(dd, value):
    """Choose `value` in one of the editor's dropdowns (a .dd: button + menu over a hidden <select>)."""
    dd.locator('.dd-btn').click()
    dd.locator(f'.dd-item[data-value="{value}"]').click()

def main(server):
    errors = []
    with sync_playwright() as p:
        b = p.chromium.launch(channel='chrome', args=['--use-angle=swiftshader', '--enable-unsafe-swiftshader'])
        pg = b.new_page(viewport={'width': 1300, 'height': 1000})
        pg.on('pageerror', lambda e: errors.append(str(e)))
        pg.on('console', lambda m: m.type == 'error' and not m.text.startswith('INFO:') and errors.append(m.text))  # MediaPipe logs info via console.error
        pg.on('dialog', lambda d: d.accept())
        pg.goto(f'{server}/make')
        pg.evaluate('localStorage.clear()')
        pg.reload()
        pg.wait_for_function('window.__editor && window.__editor.cameraTried')   # headless: no camera (its message is out of the way)
        assert pg.locator('#layers .layer').count() == 0, 'a new draft starts with no layers'
        # Colour: a CS180 look, a preset (its grain / vignette become layers), a slider, a LUT
        pg.locator('#look-strip .tile', has_text='golden').click()                 # a CS180 look from the gallery
        pg.locator('#preset-strip .tile', has_text='Faded Film').click()            # the gallery under the preview
        pg.locator('#colour-sliders label.ctl', has_text='Fade').locator('input').evaluate(
            "e => { e.value = 42; e.dispatchEvent(new Event('input', {bubbles: true})); }")
        assert pg.locator('#layers .layer', has_text='Grain').count() == 1
        with pg.expect_download() as dl:
            pg.click('#export-lut')
        cube = Path(dl.value.path()).read_text().splitlines()
        assert 'LUT_3D_SIZE 33' in cube and len([l for l in cube if l[:1].isdigit()]) == 33 ** 3
        assert 'LUT' in pg.inner_text('#status')
        colour = pg.evaluate('window.__editor.colour().toJSON()')
        assert colour['match']['name'] == 'golden' and colour['p']['fade'] == 42
        n = pg.locator('#layers .layer').count()
        pick(pg.locator('.dd:has(#add-effect)'), 'gradient')
        grad = pg.locator('#layers .layer', has_text='Gradient')
        grad.locator('button[title="Add colour"]').click()
        pick(pg.locator('#layers .layer', has_text='Gradient').locator('.dd').first, 'soft_light')
        # a face mask on the gradient, previewed on a portrait
        pick(pg.locator('#layers .layer', has_text='Gradient').locator('.mask .dd'), 'lips')
        assert pg.locator('[data-photo]').count() == 0, 'test photos should only appear after submitting'
        photos = Path(__file__).parents[2] / 'filters' / 'testphotos'
        pg.set_input_files('#own-photo', str(photos / 'person_02.jpg'))      # "Open Photo": stays in the browser
        pg.wait_for_function("document.getElementById('status').textContent === ''", timeout=90000)
        assert pg.inner_text('#facestatus') == '', 'face not found in own photo'
        # the gallery: tiles drawn on the photo; the active preset, look and lens are marked; a lens tile picks it
        assert 'on' in pg.get_attribute('#look-strip .tile:has-text("golden")', 'class')
        assert pg.evaluate('''() => [...document.querySelectorAll('#preset-strip canvas, #lens-strip canvas')]
            .every(c => c.getContext('2d').getImageData(84, 84, 1, 1).data[3] > 0)'''), 'gallery tiles not drawn'
        pick(pg.locator('.dd:has(#add-face)'), 'lens')                     # "+ Face layer" → Face shape
        pg.locator('#lens-strip .tile', has_text='Alien').click()
        assert pg.evaluate('window.__editor.lens()')['name'] == 'alien' and 'on' in pg.get_attribute('#lens-strip .tile:has-text("Alien")', 'class')
        pg.click('#undo')
        assert pg.evaluate('window.__editor.lens()')['name'] == 'none'
        # the face mesh: a preset, a drag (the tools are live as soon as the card is open), then "Reset shape"
        assert pg.locator('#mesh-tool').is_visible() and pg.locator('#mesh-reset').is_disabled()
        pg.locator('#lens-strip .tile', has_text='Big eyes').click()
        assert pg.inner_text('#lens-name') == 'Big Eyes · 100%'
        pg.click('#edit-mesh')                                       # "Show Mesh" only draws the points
        assert pg.inner_text('#edit-mesh') == 'Hide Mesh'
        x, y = pg.evaluate('''() => {                     // the nose tip on screen (the preview is letterboxed)
            const c = document.querySelector('#preview'), r = c.getBoundingClientRect(), [px, py] = window.__editor.shown()[1];
            const s = Math.min(r.width / c.width, r.height / c.height);
            return [r.left + (r.width - c.width * s) / 2 + (px + .5) * s, r.top + (r.height - c.height * s) / 2 + (py + .5) * s];
        }''')
        pg.mouse.move(x, y); pg.mouse.down(); pg.mouse.move(x + 25, y, steps=5); pg.mouse.up()
        lens = pg.evaluate('window.__editor.lens()')
        assert lens['name'] == 'big_eyes' and lens['offsets'], 'drag did not move the mesh'
        pg.click('#mesh-reset')
        lens = pg.evaluate('window.__editor.lens()')
        assert lens['name'] == 'none' and not lens['ops'] and not lens['offsets'] and pg.locator('#mesh-reset').is_disabled()
        pg.click('#lens-undo')
        assert pg.evaluate('window.__editor.lens()')['name'] == 'big_eyes' and pg.locator('#mesh-reset').is_enabled()
        pg.click('#mesh-reset'); pg.click('#edit-mesh')
        # undo / redo: the button and the keys, for layers and for the colour (Match a Look)
        layers = lambda: pg.locator('#layers .layer').count()
        k = layers()
        pick(pg.locator('.dd:has(#add-effect)'), 'blur'); pg.wait_for_timeout(600)
        assert layers() == k + 1
        pg.click('#undo'); assert layers() == k, 'undo did not remove the layer'
        pg.keyboard.press('Control+Shift+z'); assert layers() == k + 1, 'redo key did not bring it back'
        pg.keyboard.press('Control+z'); assert layers() == k
        pg.click('#image-layer .layer-head')                         # open the Image layer card
        with pg.expect_file_chooser() as fc:
            pg.click('#match-look')
        fc.value.set_files(str(photos / 'parrots.jpg')); pg.wait_for_timeout(800)
        assert pg.evaluate('window.__editor.colour().toJSON().match.kind') == 'photo'
        pg.click('#look-remove')                                     # the note's Remove button
        assert pg.evaluate('window.__editor.colour().toJSON().match') is None and pg.locator('#look-note').is_hidden()
        pg.click('#undo')
        assert pg.evaluate('window.__editor.colour().toJSON().match.kind') == 'photo', 'undo did not bring back the match'
        pg.click('#undo')
        assert pg.evaluate('window.__editor.colour().toJSON()') == colour, 'undo did not bring back the golden look'
        # Compare (hold Space), Save Photo (full size)
        pg.keyboard.down('Space')                          # focus is on a button: Space must not click it
        assert 'held' in pg.get_attribute('#hold', 'class'); pg.keyboard.up('Space')
        assert 'held' not in pg.get_attribute('#hold', 'class')
        with pg.expect_download() as dl:
            pg.click('#save-photo')
        assert Image.open(dl.value.path()).size == Image.open(photos / 'person_02.jpg').size
        pg.click('#hold')
        pg.fill('#title', 'e2e filter')
        name = 'e2e ' + secrets.token_hex(2)
        pg.fill('#maker-name', name)
        pg.click('#submit')
        try:                                                  # posted: straight back to the feed, at the new post
            pg.wait_for_url('**/#f-*', timeout=60000)
        except Exception:
            raise SystemExit('submit failed: ' + pg.inner_text('#status'))
        sid = pg.url.rsplit('#f-', 1)[1]
        flash = pg.inner_text('#hp-flash')
        assert 'e2e filter' in flash and 'token' in flash, flash   # first post: the upload token is shown once
        assert pg.locator(f'#f-{sid} .hp-pic canvas').count() == 1
        look = pg.evaluate(f"fetch('/api/filters/{sid}/bundle').then(r => r.json())")['bundle']['look']
        assert look['name'] == 'golden' and abs(look['controls']['fade'] - .42) < 1e-6, look
        pg.goto(f'{server}/make')
        pg.wait_for_function('window.__editor && window.__editor.ready()')
        assert pg.locator('#layers .layer').count() == n + 2, 'draft not restored'
        assert 'on' in pg.get_attribute('#look-strip .tile:has-text("golden")', 'class'), 'colour not restored'
        assert pg.evaluate('window.__editor.colour().toJSON()')['p'] == colour['p']
        pg.goto(f'{server}/make?try={sid}')                  # "Try it": the submitted look comes back
        pg.wait_for_function("window.__editor && window.__editor.colour().match")
        tried = pg.evaluate('window.__editor.colour().toJSON()')
        assert tried['match']['name'] == 'golden' and tried['p']['fade'] == 42, tried['p']
        assert 'on' in pg.get_attribute('#look-strip .tile:has-text("golden")', 'class') and 'golden' in pg.inner_text('#look-note')
        b.close()
    assert not errors, errors
    print('editor e2e: ok')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8811')
