// Vote page: fetch a matchup, draw both filters on your webcam (or a photo you pick), send the pick, repeat.
import {Live, readPhoto, cameraAllowed} from '/static/editor/live.js';

const arena = document.getElementById('arena');
const day = arena.dataset.day;
const picks = [document.getElementById('pick-a'), document.getElementById('pick-b')];
const status = document.getElementById('status');
const off = document.getElementById('vote-off'), note = document.getElementById('vote-note');
const live = new Live();
const views = picks.map(p => live.add(p.querySelector('canvas'), null));
let current = null, busy = false, photo = null;

function showPicture() {                 // the "turn on the webcam" cover, until there's a picture
  off.hidden = !!(live.camera || photo);
  document.getElementById('use-cam').hidden = !photo;
}
live.onCamera = (on, err) => {
  if (err) note.textContent = err.name === 'NotAllowedError' ? 'The webcam is blocked for this site: use a photo instead.'
                                                            : 'No webcam found: use a photo instead.';
  showPicture();
};
if (!live.renderer) note.textContent = 'This browser can’t draw filters (it has no WebGL2), so it can’t vote.';
document.getElementById('cam-on').onclick = () => live.startCamera().catch(() => {});
document.querySelectorAll('.use-photo').forEach(input => input.addEventListener('change', async e => {
  const file = e.target.files[0];
  e.target.value = '';
  if (!file) return;
  status.textContent = 'Reading your photo…';
  try {
    photo = await readPhoto(file);
    views.forEach(v => v.usePhoto(photo));
    status.textContent = photo.face ? '' : 'No face found in that photo: face effects are off.';
  } catch { status.textContent = 'Couldn’t read that photo.'; }
  showPicture();
}));
document.getElementById('use-cam').onclick = async () => {
  photo = null;
  views.forEach(v => v.useWebcam());
  if (!live.camera) await live.startCamera().catch(() => {});
  showPicture();
};

async function next() {
  busy = true;
  const r = await fetch(`/api/matchup?day=${day}`);
  const m = await r.json();
  if (!r.ok) { status.textContent = m.detail || 'Something went wrong.'; return; }
  if (m.done) { arena.hidden = true; document.getElementById('done').hidden = false; return; }
  current = m;
  [m.a, m.b].forEach((s, i) => {
    views[i].setFilter(s.id);
    picks[i].querySelector('.name').textContent = `${s.title} · ${s.maker}`;
    picks[i].classList.remove('chosen');
  });
  busy = false;
}

async function send(winner, el) {
  if (busy || !current) return;
  if (!live.camera && !photo) { status.textContent = 'Turn on the webcam or use a photo first.'; return; }
  busy = true;
  if (el) el.classList.add('chosen');
  const r = await fetch('/api/vote', {
    method: 'POST', headers: {'content-type': 'application/json'},
    body: JSON.stringify({day, a: current.a.id, b: current.b.id, winner, photo: photo ? 'photo' : 'webcam'}),
  });
  if (!r.ok) { const e = await r.json().catch(() => ({})); status.textContent = e.detail || 'Vote failed.'; }
  else status.textContent = '';
  setTimeout(next, el ? 180 : 0);
}

function showOriginal(on) { views.forEach(v => v.setBefore(on)); }

picks[0].onclick = () => send(current.a.id, picks[0]);
picks[1].onclick = () => send(current.b.id, picks[1]);
document.getElementById('skip').onclick = () => send(null, null);
const orig = document.getElementById('orig');
orig.addEventListener('pointerdown', () => showOriginal(true));
['pointerup', 'pointerleave', 'pointercancel'].forEach(e => orig.addEventListener(e, () => showOriginal(false)));
document.addEventListener('keydown', e => {
  if (e.repeat && e.key !== 'o') return;
  if (e.key === 'ArrowLeft') picks[0].click();
  else if (e.key === 'ArrowRight') picks[1].click();
  else if (e.key === 'ArrowDown') send(null, null);
  else if (e.key === 'o' || e.key === 'O') showOriginal(true);
});
document.addEventListener('keyup', e => { if (e.key === 'o' || e.key === 'O') showOriginal(false); });
showPicture();
next();
if (await cameraAllowed()) live.startCamera().catch(() => {});
