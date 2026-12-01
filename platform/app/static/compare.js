// Filter page: press and hold a photo to see the original.
document.querySelectorAll('.compare img').forEach(img => {
  const filtered = img.src;
  const on = () => { img.src = img.dataset.original; };
  const off = () => { img.src = filtered; };
  img.addEventListener('pointerdown', on);
  ['pointerup', 'pointerleave', 'pointercancel'].forEach(e => img.addEventListener(e, off));
  img.addEventListener('contextmenu', e => e.preventDefault());
});
