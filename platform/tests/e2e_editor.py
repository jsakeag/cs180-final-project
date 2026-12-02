"""Click through the web editor in real Chrome (Playwright): edit layers, upload a texture, submit with a name.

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
        pg.set_input_files('#own-photo', str(photos / 'portrait_b.jpg'))      # "Use a photo": stays in the browser
        pg.wait_for_function("document.getElementById('status').textContent === ''", timeout=90000)
        assert pg.inner_text('#facestatus') == '', 'face not found in own photo'
        pg.click('#hold')
        pg.fill('#title', 'e2e filter')
        name = 'e2e ' + secrets.token_hex(2)
        pg.fill('#maker-name', name)
        pg.click('#submit')
        pg.wait_for_selector('#status a', timeout=60000)
        assert pg.inner_text('#submit') == f'Submit as {name}' and 'token' in pg.inner_text('#status')
        pg.goto(f'{server}/make')
        pg.wait_for_selector('#layers .layer')
        assert pg.locator('#layers .layer').count() == n + 2, 'draft not restored'
        b.close()
    assert not errors, errors
    print('editor e2e: ok')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8811')
