// Deck engine: 1920x1080 stage scaled to the window, keyboard / remote navigation, overview grid.
// Live slides register in window.LIVE_SLIDES[name] = {init(layer), enter(), leave(), key(e)}.
(function () {
  const stage = document.getElementById('stage');
  const slides = Array.from(stage.querySelectorAll('section.slide'));
  const num = document.getElementById('num');
  const ov = document.getElementById('overview');
  const LIVE = window.LIVE_SLIDES || {};
  let cur = -1, hideT = 0;
  if (/[?&]shot\b/.test(location.search)) document.body.classList.add('shot');   // no fade (screenshots)

  slides.forEach(s => {
    const name = s.dataset.live, mod = LIVE[name];
    if (name && mod) {
      try { mod.init(s.querySelector('.layer')); } catch (err) { console.error('live slide', name, err); }
    }
  });

  // section tabs at the top of each content slide: click -> first slide of that section
  const NAV = (window.DATA && window.DATA.nav) || [];
  slides.forEach(s => {
    if (!s.dataset.head) return;
    NAV.forEach(t => {
      const a = document.createElement('a');
      a.className = 'navtab';
      a.title = t.label + ' (slide ' + t.slide + ')';
      Object.assign(a.style, { left: t.r[0] + 'px', top: t.r[1] + 'px', width: t.r[2] + 'px', height: t.r[3] + 'px' });
      a.addEventListener('click', e => { e.preventDefault(); go(t.slide - 1); });
      s.appendChild(a);
    });
  });

  function fit() {
    const k = Math.min(innerWidth / 1920, innerHeight / 1080);
    stage.style.transform = `translate(-50%, -50%) scale(${k})`;
  }
  function mod(i) { const s = slides[i]; return s && LIVE[s.dataset.live]; }
  function go(i) {
    i = Math.max(0, Math.min(slides.length - 1, i));
    if (i === cur) return;
    if (cur >= 0) { slides[cur].classList.remove('active'); const m = mod(cur); if (m && m.leave) m.leave(); }
    cur = i;
    slides[cur].classList.add('active');
    const m = mod(cur); if (m && m.enter) m.enter();
    num.textContent = (cur + 1) + ' / ' + slides.length;
    history.replaceState(null, '', '#' + (cur + 1));
  }
  function overview(show) {
    if (show === undefined) show = ov.hidden;
    ov.hidden = !show;
    if (show) {
      const g = ov.querySelector('.ov-grid');
      if (!g.children.length) {
        slides.forEach((s, i) => {
          const a = document.createElement('a');
          const src = s.querySelector('.bg').getAttribute('src').replace('bg/', 'thumbs/');
          a.innerHTML = `<img src="${src}" alt=""><span>${i + 1}</span>`;
          a.onclick = () => { overview(false); go(i); };
          g.appendChild(a);
        });
      }
      Array.from(g.children).forEach((a, i) => a.classList.toggle('cur', i === cur));
      g.children[cur].scrollIntoView({ block: 'center' });
    }
  }
  function key(e) {
    const k = e.key;
    if (!ov.hidden) {
      if (k === 'Escape' || k === 'o' || k === 'O') { overview(false); return true; }
      return false;
    }
    const m = mod(cur);
    if (m && m.key && m.key(e)) return true;
    if (k === 'ArrowRight' || k === 'PageDown' || k === ' ' || k === 'ArrowDown') go(cur + 1);
    else if (k === 'ArrowLeft' || k === 'PageUp' || k === 'ArrowUp') go(cur - 1);
    else if (k === 'Home') go(0);
    else if (k === 'End') go(slides.length - 1);
    else if (k === 'o' || k === 'O' || k === 'Escape') overview(k !== 'Escape' ? undefined : false);
    else if (k === 'f' || k === 'F') {
      if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen();
    } else return false;
    return true;
  }
  addEventListener('keydown', e => {
    if (e.target.closest && e.target.closest('input[type=text], input[type=number], textarea, select')) return;
    if (e.target.matches && e.target.matches('input[type=range]') && /Arrow/.test(e.key)) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (key(e)) e.preventDefault();
  });
  addEventListener('resize', fit);
  addEventListener('mousemove', () => {
    document.body.classList.add('mouse');
    clearTimeout(hideT); hideT = setTimeout(() => document.body.classList.remove('mouse'), 2200);
  });
  document.getElementById('prev').onclick = () => go(cur - 1);
  document.getElementById('next').onclick = () => go(cur + 1);
  document.getElementById('grid').onclick = () => overview(true);
  document.getElementById('full').onclick = () => key({ key: 'f' });
  // buttons keep focus after a click; drop it so Space / arrows still drive the deck
  document.addEventListener('click', e => { const b = e.target.closest('button'); if (b) b.blur(); });
  fit();
  const h = parseInt(location.hash.slice(1), 10);
  go(isNaN(h) ? 0 : h - 1);
  addEventListener('hashchange', () => { const n = parseInt(location.hash.slice(1), 10); if (!isNaN(n)) go(n - 1); });
})();
