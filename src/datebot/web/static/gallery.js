// Reusable photo gallery overlay. Add `<script src="/static/gallery.js"></script>`, then either
//   openGallery(srcs, startIndex)   open the overlay on a list of image URLs, or
//   galleryImg(srcs, index)         an <img> thumbnail that opens the overlay at that photo when clicked.
// Close with the button, Esc or a click on the backdrop; navigate with the arrows, ← / → the arrow buttons, or a left/right swipe on touch screens.
// Navigation wraps around; the arrows are hidden when there is only one photo.
(() => {
  const css = `
  #gal { position:fixed; inset:0; z-index:100; display:flex; align-items:center; justify-content:center; background:rgba(0,0,0,.88); }
  #gal { touch-action:pan-y; }
  #gal img { max-width:92vw; max-height:90vh; object-fit:contain; border-radius:6px; user-select:none; }
  #gal button { position:absolute; border:0; background:rgba(255,255,255,.16); color:#fff; cursor:pointer; border-radius:99px;
    width:44px; height:44px; font:26px/1 system-ui, sans-serif; display:flex; align-items:center; justify-content:center; }
  #gal button:hover { background:rgba(255,255,255,.32); }
  #gal .gclose { top:16px; right:16px; } #gal .gprev { left:16px; top:50%; margin-top:-22px; } #gal .gnext { right:16px; top:50%; margin-top:-22px; }
  #gal .gcount { position:absolute; bottom:14px; left:0; right:0; text-align:center; color:#fff; font:13px system-ui, sans-serif; opacity:.8; }`;
  const style = document.createElement('style');
  style.textContent = css;
  document.head.append(style);

  let overlay = null, onKey = null;
  const close = () => {
    if (!overlay) return;
    overlay.remove(); overlay = null;
    document.removeEventListener('keydown', onKey, true);
  };

  window.openGallery = (srcs, start = 0) => {
    close();
    if (!srcs || !srcs.length) return;
    let i = Math.min(Math.max(start, 0), srcs.length - 1);
    const mk = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
    overlay = mk('div'); overlay.id = 'gal';
    overlay.setAttribute('role', 'dialog'); overlay.setAttribute('aria-label', 'Photo gallery');
    const img = mk('img'); img.alt = '';
    const closeBtn = mk('button', 'gclose', '×'); closeBtn.title = 'Close (Esc)'; closeBtn.setAttribute('aria-label', 'Close');
    const prev = mk('button', 'gprev', '‹'); prev.title = 'Previous'; prev.setAttribute('aria-label', 'Previous photo');
    const next = mk('button', 'gnext', '›'); next.title = 'Next'; next.setAttribute('aria-label', 'Next photo');
    const count = mk('div', 'gcount');
    const show = n => {
      i = n; img.src = srcs[i];
      prev.style.display = next.style.display = srcs.length > 1 ? '' : 'none';  // wraps around, so shown whenever there is more than one
      count.textContent = srcs.length > 1 ? `${i + 1} / ${srcs.length}` : '';
    };
    const step = d => { if (srcs.length > 1) show((i + d + srcs.length) % srcs.length); };
    closeBtn.onclick = close;
    prev.onclick = e => { e.stopPropagation(); step(-1); };
    next.onclick = e => { e.stopPropagation(); step(1); };
    overlay.onclick = e => { if (e.target === overlay) close(); };
    // Touch: a mostly-horizontal swipe of 40px+ changes photo (left swipe = next, right swipe = previous).
    let t0 = null;
    overlay.addEventListener('touchstart', e => { t0 = e.touches.length === 1 ? { x: e.touches[0].clientX, y: e.touches[0].clientY } : null; }, { passive: true });
    overlay.addEventListener('touchend', e => {
      if (!t0) return;
      const t = e.changedTouches[0], dx = t.clientX - t0.x, dy = t.clientY - t0.y;
      t0 = null;
      if (Math.abs(dx) >= 40 && Math.abs(dx) > 1.5 * Math.abs(dy)) step(dx < 0 ? 1 : -1);
    }, { passive: true });
    onKey = e => {
      if (e.key === 'Escape') close();
      else if (e.key === 'ArrowLeft') step(-1);
      else if (e.key === 'ArrowRight') step(1);
      else return;
      e.preventDefault(); e.stopPropagation(); // keep the page's own arrow-key shortcuts (rating) from firing behind it
    };
    document.addEventListener('keydown', onKey, true);
    overlay.append(img, prev, next, closeBtn, count);
    document.body.append(overlay);
    show(i);
  };

  window.galleryImg = (srcs, index) => {
    const img = document.createElement('img');
    img.src = srcs[index]; img.alt = ''; img.loading = 'lazy'; img.style.cursor = 'zoom-in';
    img.onclick = () => window.openGallery(srcs, index);
    return img;
  };
})();
