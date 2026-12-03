// Helper for test_look_js.py: runs app/static/editor/look.js on JSON from stdin, prints JSON results.
import { readFileSync } from 'node:fs';
const E = await import(new URL('../app/static/editor/look.js', import.meta.url));
const job = JSON.parse(readFileSync(0, 'utf8'));
const out = {};
const rgba = job.rgba ? Uint8ClampedArray.from(job.rgba) : null;
if (job.fit) {
  const m = E.fitModel(rgba, job.stats);
  out.fit = { light: Array.from(m.light), rgb: m.rgb.map(a => Array.from(a)), zones: m.zones };
}
if (job.stats_of) out.stats = E.referenceStats(rgba);
const model = job.model ? Object.assign({}, job.model, { extras: job.extras || null }) : null;
if (job.params) out.controls = E.toControls(job.params, job.extras || null);
if (job.grid) {
  const g = E.makeGrader(job.params, model), px = new Float64Array(3);
  out.grid = job.grid.map(c => Array.from(g(c[0], c[1], c[2], px)));
}
if (job.render) {
  out.exact = Array.from(E.render(rgba, job.w, job.h, job.params, model));
  out.fast = Array.from(E.render(rgba, job.w, job.h, job.params, model, null, { fast: true }));
}
if (job.look) out.look = E.fromProjectLook(job.look);
if (job.settings) out.settings = { DEFAULTS: E.DEFAULTS, PRESETS: E.PRESETS, SLIDERS: E.SLIDERS,
                                   MATCH_SLIDERS: E.MATCH_SLIDERS };
if (job.panel) {           // the editor's Colour panel (no UI): the bundle looks it would submit
  const { Colour } = await import(new URL('../app/static/editor/colour.js', import.meta.url));
  out.panel = job.panel.map(({ look, params }) => {
    const c = new Colour({ renderer: { setLook() {} }, onChange() {}, ensureLayer() {} });
    if (look) { c.match = { name: look.name, kind: 'look', stats: look.stats.global }; c.extras = E.lookExtras(look); }
    Object.assign(c.p, params || {});
    return c.bundleLook();
  });
}
process.stdout.write(JSON.stringify(out));
