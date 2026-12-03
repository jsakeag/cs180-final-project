"""Click through the web editor in real Chrome (Playwright): pick a colour look and preset, export a LUT, edit layers,
upload a texture, submit with a name.

    FILTERS_DEV=1 FILTERS_DATA=/tmp/fotd .venv/bin/uvicorn app.main:app --port 8811 &
    FILTERS_DATA=/tmp/fotd .venv/bin/python -m app.admin prompt add $(TZ=America/Los_Angeles date +%F) "Test"
    .venv/bin/pip install playwright && .venv/bin/python tests/e2e_editor.py http://127.0.0.1:8811
"""
import secrets
import sys
import tempfile
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright


def main(server):
    tex = Path(tempfile.mkdtemp()) / 'tex.png'
    Image.new('RGBA', (300, 200), (255, 120, 40, 160)).save(tex)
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
        pg.wait_for_selector('#layers .layer')
        # Colour: a CS180 look, a preset (its grain / vignette become layers), a slider, a LUT
        pg.select_option('#look-pick', 'look:golden')
        pg.locator('#colour-presets button', has_text='Faded Film').click()
        pg.locator('#colour-sliders label.ctl', has_text='Fade').locator('input').evaluate(
            "e => { e.value = 42; e.dispatchEvent(new Event('input', {bubbles: true})); }")
        assert pg.locator('#layers .layer', has_text='Film grain').count() == 1
        with pg.expect_download() as dl:
            pg.click('#export-lut')
        cube = Path(dl.value.path()).read_text().splitlines()
        assert 'LUT_3D_SIZE 33' in cube and len([l for l in cube if l[:1].isdigit()]) == 33 ** 3
        assert 'LUT' in pg.inner_text('#status')
        colour = pg.evaluate('window.__editor.colour().toJSON()')
        assert colour['match']['name'] == 'golden' and colour['p']['fade'] == 42
        n = pg.locator('#layers .layer').count()
        pg.select_option('#add', 'gradient')
        pg.select_option('#add', 'image')
        pg.set_input_files('#layers .layer:first-child input[type=file]', str(tex))
        grad = pg.locator('#layers .layer', has_text='Gradient')
        grad.locator('button[title="Add colour"]').click()
        pg.locator('#layers .layer', has_text='Gradient').locator('select').first.select_option('soft_light')
        # a face mask on the gradient, previewed on a portrait
        pg.locator('#layers .layer', has_text='Gradient').locator('.mask select').select_option('lips')
        assert pg.locator('[data-photo]').count() == 0, 'test photos should only appear after submitting'
        photos = Path(__file__).parents[2] / 'filters' / 'testphotos'
        pg.set_input_files('#own-photo', str(photos / 'person_02.jpg'))      # "Use a photo": stays in the browser
        pg.wait_for_function("document.getElementById('status').textContent === ''", timeout=90000)
        assert pg.inner_text('#facestatus') == '', 'face not found in own photo'
        # the face mesh: a preset, a drag, then "Reset the mesh" (and Undo brings it back)
        assert pg.locator('#mesh-reset').is_hidden()
        pg.select_option('#lens-preset', 'big_eyes')
        pg.click('#edit-mesh')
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
        assert lens['name'] == 'none' and not lens['ops'] and not lens['offsets'] and pg.locator('#mesh-reset').is_hidden()
        pg.click('#lens-undo')
        assert pg.evaluate('window.__editor.lens()')['name'] == 'big_eyes' and pg.locator('#mesh-reset').is_visible()
        pg.click('#mesh-reset'); pg.click('#edit-mesh')
        pg.click('#hold')
        pg.fill('#title', 'e2e filter')
        name = 'e2e ' + secrets.token_hex(2)
        pg.fill('#maker-name', name)
        pg.click('#submit')
        try:
            pg.wait_for_selector('#status a', timeout=60000)
        except Exception:
            raise SystemExit('submit failed: ' + pg.inner_text('#status'))
        assert pg.inner_text('#submit') == f'Submit as {name}' and 'token' in pg.inner_text('#status')
        sid = pg.get_attribute('#status a', 'href').rstrip('/').split('/')[-1]
        look = pg.evaluate(f"fetch('/api/filters/{sid}/bundle').then(r => r.json())")['bundle']['look']
        assert look['name'] == 'golden' and abs(look['controls']['fade'] - .42) < 1e-6, look
        pg.goto(f'{server}/make')
        pg.wait_for_selector('#layers .layer')
        assert pg.locator('#layers .layer').count() == n + 2, 'draft not restored'
        assert pg.input_value('#look-pick') == 'look:golden', 'colour not restored'
        assert pg.evaluate('window.__editor.colour().toJSON()')['p'] == colour['p']
        pg.goto(f'{server}/make?try={sid}')                  # "Try it": the submitted look comes back
        pg.wait_for_function("window.__editor && window.__editor.colour().match")
        tried = pg.evaluate('window.__editor.colour().toJSON()')
        assert tried['match']['name'] == 'golden' and tried['p']['fade'] == 42, tried['p']
        assert pg.input_value('#look-pick') == 'look:golden'
        b.close()
    assert not errors, errors
    print('editor e2e: ok')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8811')
