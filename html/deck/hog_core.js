// Shared HOG maths, data and SVG helpers for the live slides.
// The step-by-step maths mirrors scripts/make_figures.py: centred [-1, 0, 1] differences on the grey window
// (border gradient = 0), unsigned orientation, 9 bins of 20 deg with linear interpolation between bin centres.
(function () {
  const D = window.DATA;
  const H = {};
  const NS = 'http://www.w3.org/2000/svg';

  H.bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));

  // ---------- state shared by slides 3.2 - 3.5 (pick a cell on one slide, the others follow)
  const S = { cy: D.cell.cy, cx: D.cell.cx, r: D.cell.pix[0], c: D.cell.pix[1], by: D.cell.cy, bx: D.cell.cx,
    qy: D.cell.cy + 1, qx: D.cell.cx + 1 };
  // optional start state from the URL, e.g. index.html?pick=5,2,0,7#9  (cell row, cell col, pixel row, pixel col)
  const q = new URLSearchParams(location.search);
  if (q.get('pick')) {
    const [cy, cx, r, c] = q.get('pick').split(',').map(Number);
    Object.assign(S, { cy, cx, r, c, by: Math.min(cy, 14), bx: Math.min(cx, 6), qy: cy, qx: cx });
  }
  H.query = q;
  const subs = [];
  H.S = S;
  H.on = fn => subs.push(fn);
  H.set = patch => {
    Object.assign(S, patch);
    if ('cy' in patch || 'cx' in patch) {
      if (!('by' in patch)) { S.by = Math.min(S.cy, 14); S.bx = Math.min(S.cx, 6); }
      if (!('qy' in patch)) { S.qy = S.cy; S.qx = S.cx; }
    }
    subs.forEach(f => f(patch));
  };

  // ---------- maths
  H.gradients = function (g, W, Hh) {
    const n = W * Hh, gx = new Float64Array(n), gy = new Float64Array(n), mag = new Float64Array(n),
      ang = new Float64Array(n);
    for (let y = 0; y < Hh; y++) for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (x > 0 && x < W - 1) gx[i] = g[i + 1] - g[i - 1];
      if (y > 0 && y < Hh - 1) gy[i] = g[i + W] - g[i - W];
      mag[i] = Math.hypot(gx[i], gy[i]);
      let a = Math.atan2(gy[i], gx[i]) * 180 / Math.PI % 180;
      if (a < 0) a += 180;
      ang[i] = a;
    }
    return { gx, gy, mag, ang };
  };
  // linear vote between the two nearest bin centres (centres at (k + 0.5) * 180 / nb)
  H.split = function (theta, m, nb = 9) {
    const w = 180 / nb, pos = theta / w - 0.5, lo = Math.floor(pos), f = pos - lo;
    const md = k => ((k % nb) + nb) % nb;
    return [{ bin: md(lo), raw: lo, v: m * (1 - f), d: Math.abs(theta - (lo + 0.5) * w) },
            { bin: md(lo + 1), raw: lo + 1, v: m * f, d: Math.abs(theta - (lo + 1.5) * w) }];
  };
  H.cellHist = function (mag, ang, W, cy, cx, cell = 8, nb = 9) {
    const h = new Float64Array(nb);
    for (let r = 0; r < cell; r++) for (let c = 0; c < cell; c++) {
      const i = (cy * cell + r) * W + cx * cell + c;
      for (const p of H.split(ang[i], mag[i], nb)) h[p.bin] += p.v;
    }
    return h;
  };
  H.l2 = v => { let s = 0; for (const x of v) s += x * x; const k = 1 / Math.sqrt(s + 1e-10); return v.map(x => x * k); };
  H.l2hys = v => {
    let u = H.l2(v).map(x => Math.min(x, 0.2));
    let s = 0; for (const x of u) s += x * x; const k = 1 / Math.sqrt(s + 1e-10);
    return u.map(x => x * k);
  };

  // ---------- the 64 x 128 window
  const W = D.window.w, Hh = D.window.h;
  const wg = H.bytes(D.window.gray), wrgb = H.bytes(D.window.rgb);
  const grey = Float64Array.from(wg);
  H.win = Object.assign({ W, H: Hh, gray: grey, rgb: wrgb }, H.gradients(grey, W, Hh));
  H.at = (arr, y, x) => arr[y * W + x];

  // window as an image (optionally darkened / greyscale) -> data URL
  H.imageURL = function (rgb, w, h, opt = {}) {
    const cv = document.createElement('canvas'); cv.width = w; cv.height = h;
    const ctx = cv.getContext('2d'), im = ctx.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      let r, g, b;
      if (opt.gray) { r = g = b = opt.gray[i] * (opt.k || 1); }
      else { r = rgb[3 * i]; g = rgb[3 * i + 1]; b = rgb[3 * i + 2]; }
      if (opt.fade) { r = r * opt.fade + 255 * (1 - opt.fade); g = g * opt.fade + 255 * (1 - opt.fade); b = b * opt.fade + 255 * (1 - opt.fade); }
      im.data[4 * i] = r; im.data[4 * i + 1] = g; im.data[4 * i + 2] = b; im.data[4 * i + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
    return cv.toDataURL();
  };

  // ---------- colours (matplotlib colormaps exported by the build)
  const hex = s => [parseInt(s.slice(1, 3), 16), parseInt(s.slice(3, 5), 16), parseInt(s.slice(5, 7), 16)];
  const luts = {};
  for (const k in D.cmap) luts[k] = D.cmap[k].map(hex);
  H.cmap = function (name, t, alpha = 1) {
    const c = luts[name][Math.max(0, Math.min(255, Math.round(t * 255)))];
    const m = v => Math.round(alpha * v + (1 - alpha) * 255);
    return `rgb(${m(c[0])},${m(c[1])},${m(c[2])})`;
  };

  // ---------- formatting
  H.fmt = (v, d = 2) => {
    const s = (Math.round(v * 10 ** d) / 10 ** d).toFixed(d).replace(/\.?0+$/, '');
    return s === '-0' ? '0' : s;
  };
  H.minus = s => String(s).replace(/-/g, '−');
  H.niceTicks = function (lo, hi, n = 5) {
    const span = hi - lo, raw = span / n, p = 10 ** Math.floor(Math.log10(raw)), r = raw / p;
    const step = (r < 1.5 ? 1 : r < 3 ? 2 : r < 3.5 ? 2.5 : r < 7.5 ? 5 : 10) * p;
    const t = []; for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) t.push(+v.toFixed(10));
    return { ticks: t, step };
  };

  // ---------- SVG helpers
  H.el = function (tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    if (attrs) for (const k in attrs) if (attrs[k] !== undefined && attrs[k] !== null) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  };
  H.text = function (parent, x, y, s, attrs = {}) {
    const t = H.el('text', Object.assign({ x, y, 'text-anchor': 'middle', 'dominant-baseline': 'central',
      'font-size': 16, fill: '#1F1F1F' }, attrs), parent);
    t.textContent = s;
    return t;
  };
  // absolutely positioned box (stage px) holding one SVG of the same size
  H.box = function (layer, r, cls) {
    const d = document.createElement('div');
    d.className = 'live-box' + (cls ? ' ' + cls : '');
    Object.assign(d.style, { left: r[0] + 'px', top: r[1] + 'px', width: r[2] + 'px', height: r[3] + 'px' });
    layer.appendChild(d);
    const svg = H.el('svg', { width: r[2], height: r[3], viewBox: `0 0 ${r[2]} ${r[3]}` }, d);
    return { div: d, svg };
  };
  H.clear = g => { while (g.firstChild) g.removeChild(g.firstChild); };
  // pointer position in an SVG's own coordinates (works under the scaled stage)
  H.local = function (svg, e) {
    const p = svg.createSVGPoint(); p.x = e.clientX; p.y = e.clientY;
    return p.matrixTransform(svg.getScreenCTM().inverse());
  };
  H.arrowHead = function (defs, id, color, size = 9) {
    const m = H.el('marker', { id, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: size, markerHeight: size,
      markerUnits: 'userSpaceOnUse', orient: 'auto-start-reverse' }, defs);
    H.el('path', { d: 'M0,0 L10,5 L0,10 z', fill: color }, m);
    return `url(#${id})`;
  };
  // matplotlib-like axes: left + bottom spines, ticks outside
  H.axes = function (g, x, y, w, h, opt) {
    const { xlim, ylim, yticks, xticks, fs = 14 } = opt;
    const sx = v => x + (v - xlim[0]) / (xlim[1] - xlim[0]) * w;
    const sy = v => y + h - (v - ylim[0]) / (ylim[1] - ylim[0]) * h;
    const ax = H.el('g', {}, g);
    H.el('line', { x1: x, y1: y + h, x2: x + w, y2: y + h, stroke: '#000', 'stroke-width': 1 }, ax);
    H.el('line', { x1: x, y1: y, x2: x, y2: y + h, stroke: '#000', 'stroke-width': 1 }, ax);
    (yticks || []).forEach(v => {
      H.el('line', { x1: x - 5, x2: x, y1: sy(v), y2: sy(v), stroke: '#000' }, ax);
      H.text(ax, x - 8, sy(v), opt.yfmt ? opt.yfmt(v) : H.minus(H.fmt(v)), { 'text-anchor': 'end', 'font-size': fs });
    });
    (xticks || []).forEach(t => {
      const v = Array.isArray(t) ? t[0] : t, lab = Array.isArray(t) ? t[1] : H.minus(H.fmt(v));
      if (!opt.noxtickmarks) H.el('line', { x1: sx(v), x2: sx(v), y1: y + h, y2: y + h + 5, stroke: '#000' }, ax);
      H.text(ax, sx(v), y + h + 16, lab, { 'font-size': fs });
    });
    return { sx, sy, g: ax };
  };

  // ---------- equations: tiny builder for the STIX-typeset lines
  H.eq = {
    v: s => `<i>${s}</i>`,
    sub: (b, s) => `${b}<sub>${s}</sub>`,
    op: s => `<span class="op">${s}</span>`,
    num: v => H.minus(v),
  };
  H.eqDiv = function (layer, x, y, size, color) {
    const d = document.createElement('div');
    d.className = 'eq';
    Object.assign(d.style, { left: x + 'px', top: y + 'px', fontSize: size + 'px', color });
    layer.appendChild(d);
    return d;
  };
  H.setEq = function (d, html) {
    if (d.innerHTML === html) return;
    d.innerHTML = html;
    d.classList.remove('fade'); void d.offsetWidth; d.classList.add('fade');
  };

  window.HOG = H;
})();
