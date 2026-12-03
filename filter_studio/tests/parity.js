// Helper for test_parity.py: runs engine.js on JSON from stdin, prints JSON results.
const fs = require('fs');
require('../engine.js');
const E = globalThis.FilterEngine;
const job = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = {};
const rgba = job.rgba ? Uint8ClampedArray.from(job.rgba) : null;
if (job.fit) {
  const m = E.fitModel(rgba, job.stats);
  out.fit = { light: Array.from(m.light), rgb: m.rgb.map(a => Array.from(a)), zones: m.zones };
}
const model = job.model ? Object.assign({}, job.model, { extras: job.extras || null }) : null;
if (job.grid) {
  const g = E.makeGrader(job.params, model), px = new Float64Array(3);
  out.grid = job.grid.map(c => Array.from(g(c[0], c[1], c[2], px)));
}
if (job.render) {
  out.exact = Array.from(E.render(rgba, job.w, job.h, job.params, model));
  out.fast = Array.from(E.render(rgba, job.w, job.h, job.params, model, null, { fast: true }));
}
if (job.look) out.look = E.fromProjectLook(job.look);
if (job.settings) out.settings = { DEFAULTS: E.DEFAULTS, PRESETS: E.PRESETS, SLIDERS: E.SLIDERS, MATCH_SLIDERS: E.MATCH_SLIDERS };
process.stdout.write(JSON.stringify(out));
