// Vote page: fetch a matchup, send the pick, repeat.
const arena = document.getElementById('arena');
const day = arena.dataset.day;
const picks = [document.getElementById('pick-a'), document.getElementById('pick-b')];
const status = document.getElementById('status');
let current = null, busy = false;

async function next() {
  busy = true;
  const r = await fetch(`/api/matchup?day=${day}`);
  const m = await r.json();
  if (!r.ok) { status.textContent = m.detail || 'Something went wrong.'; return; }
  if (m.done) { arena.hidden = true; document.getElementById('done').hidden = false; return; }
  current = m;
  [m.a, m.b].forEach((s, i) => {
    const img = picks[i].querySelector('img');
    img.src = s.img; img.dataset.filtered = s.img;
    picks[i].querySelector('.name').textContent = `${s.title} · ${s.maker}`;
    picks[i].classList.remove('chosen');
  });
  busy = false;
}

async function send(winner, el) {
  if (busy || !current) return;
  busy = true;
  if (el) el.classList.add('chosen');
  const r = await fetch('/api/vote', {
    method: 'POST', headers: {'content-type': 'application/json'},
    body: JSON.stringify({day, a: current.a.id, b: current.b.id, winner, photo: current.photo}),
  });
  if (!r.ok) { const e = await r.json().catch(() => ({})); status.textContent = e.detail || 'Vote failed.'; }
  else status.textContent = '';
  setTimeout(next, el ? 180 : 0);
}

function showOriginal(on) {
  if (!current) return;
  picks.forEach(p => { const img = p.querySelector('img'); img.src = on ? current.original : img.dataset.filtered; });
}

picks[0].onclick = () => send(current.a.id, picks[0]);
picks[1].onclick = () => send(current.b.id, picks[1]);
document.getElementById('skip').onclick = () => send(null, null);
const orig = document.getElementById('orig');
['pointerdown'].forEach(e => orig.addEventListener(e, () => showOriginal(true)));
['pointerup', 'pointerleave', 'pointercancel'].forEach(e => orig.addEventListener(e, () => showOriginal(false)));
document.addEventListener('keydown', e => {
  if (e.repeat && e.key !== 'o') return;
  if (e.key === 'ArrowLeft') picks[0].click();
  else if (e.key === 'ArrowRight') picks[1].click();
  else if (e.key === 'ArrowDown') send(null, null);
  else if (e.key === 'o' || e.key === 'O') showOriginal(true);
});
document.addEventListener('keyup', e => { if (e.key === 'o' || e.key === 'O') showOriginal(false); });
next();
