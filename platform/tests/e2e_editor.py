"""Click through the web editor in real Chrome (Playwright): join, edit layers, upload a texture, submit.

    FILTERS_DEV=1 FILTERS_DATA=/tmp/fotd .venv/bin/uvicorn app.main:app --port 8811 &
    FILTERS_DATA=/tmp/fotd .venv/bin/python -m app.admin prompt add $(TZ=America/Los_Angeles date +%F) "Test"
    FILTERS_DATA=/tmp/fotd .venv/bin/python -m app.admin invite new --code WEB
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
        pg.on('console', lambda m: m.type == 'error' and errors.append(m.text))
        pg.on('dialog', lambda d: d.accept())
        pg.goto(f'{server}/join')
        pg.fill('input[name=code]', 'WEB')
        pg.fill('input[name=name]', 'e2e ' + secrets.token_hex(2))
        pg.click('button[type=submit]')
        pg.click('text=Make a filter >> nth=-1')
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
        pg.click('[data-photo=portrait_b]')
        pg.click('#hold')
        pg.click('[data-photo=parrots]')
        pg.fill('#title', 'e2e filter')
        pg.click('#submit')
        pg.wait_for_selector('#status a', timeout=60000)
        pg.goto(f'{server}/make')
        pg.wait_for_selector('#layers .layer')
        assert pg.locator('#layers .layer').count() == n + 2, 'draft not restored'
        b.close()
    assert not errors, errors
    print('editor e2e: ok')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8811')
