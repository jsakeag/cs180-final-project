// Helper for test_parity.py: the website editor's colour engine (look.js) on JSON from stdin.
import { readFileSync } from 'node:fs';
const E = await import(new URL('../../platform/app/static/editor/look.js', import.meta.url));
const job = JSON.parse(readFileSync(0, 'utf8'));
const out = {};
if (job.look) out.look = E.fromProjectLook(job.look);
if (job.settings) out.settings = { DEFAULTS: E.DEFAULTS, PRESETS: E.PRESETS, SLIDERS: E.SLIDERS,
                                   MATCH_SLIDERS: E.MATCH_SLIDERS };
process.stdout.write(JSON.stringify(out));
