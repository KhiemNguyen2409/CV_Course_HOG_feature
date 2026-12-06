// Live slides 2.1, 3.2, 3.3, 3.4, 3.5. Each replaces the static figure at the same place on the slide
// (rectangles come from the PPTX, see scripts/build_html.py).
(function () {
  const H = window.HOG, D = window.DATA, R = D.rects, S = H.S, Wn = H.win;
  const BLUE = '#2F5FB3', RED = '#C62828', ORANGE = '#E36C0A', ACCENT = '#1F4E9A', GREEN = '#2E7D32',
    PURPLE = '#6A1B9A', GRID = '#C5CBD5';
  const LIVE = window.LIVE_SLIDES = window.LIVE_SLIDES || {};
  const { el, text } = H;
  const E = H.eq;
  const MINUS = '−';
  const winURL = H.imageURL(Wn.rgb, 64, 128);
  const winFade = H.imageURL(Wn.rgb, 64, 128, { fade: 0.55 });
  const pixelated = { 'image-rendering': 'pixelated', preserveAspectRatio: 'none' };
  const at = (a, y, x) => a[y * 64 + x];
  const ri = Math.round;
  const angOf = (y, x) => ri(at(Wn.ang, y, x)) % 180;
  const magOf = (y, x) => ri(at(Wn.mag, y, x));

  // ---------------------------------------------------------------- shared pieces
  // the 64 x 128 window with the 8 x 8 cell grid; click picks a cell
  function windowPicker(g, x, y, w, h, opt) {
    const grp = el('g', { class: 'pick' }, g);
    el('image', Object.assign({ href: opt.faded ? winFade : winURL, x, y, width: w, height: h }, pixelated), grp);
    const cw = w / 8, ch = h / 16;
    const hov = el('rect', { width: cw, height: ch, fill: 'none', stroke: '#fff', 'stroke-width': 2, opacity: 0,
      'pointer-events': 'none' }, grp);
    const sel = el('rect', { width: cw, height: ch, fill: 'none', stroke: ORANGE, 'stroke-width': 3,
      'pointer-events': 'none' }, grp);
    const hit = el('rect', { x, y, width: w, height: h, fill: 'transparent' }, grp);
    const cellAt = e => {
      const p = H.local(g.ownerSVGElement || g, e);
      return [Math.max(0, Math.min(15, Math.floor((p.y - y) / ch))), Math.max(0, Math.min(7, Math.floor((p.x - x) / cw)))];
    };
    hit.addEventListener('pointermove', e => {
      const [cy, cx] = cellAt(e);
      hov.setAttribute('x', x + cx * cw); hov.setAttribute('y', y + cy * ch); hov.setAttribute('opacity', 0.9);
    });
    hit.addEventListener('pointerleave', () => hov.setAttribute('opacity', 0));
    hit.addEventListener('click', e => { const [cy, cx] = cellAt(e); opt.onPick(cy, cx); });
    return {
      update() { sel.setAttribute('x', x + S.cx * cw); sel.setAttribute('y', y + S.cy * ch); }
    };
  }

  // 8 x 8 grid of numbers with an optional coloured background (as number_grid in make_figures_v2.py)
  function numberGrid(g, x, y, size, opt) {
    const cs = size / 8;
    for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
      const X = x + c * cs, Y = y + r * cs;
      if (opt.fill) el('rect', { x: X, y: Y, width: cs, height: cs, fill: opt.fill(r, c) }, g);
      const t = text(g, X + cs / 2, Y + cs / 2 + 1, H.minus(opt.val(r, c)),
        { 'font-size': opt.fs || 19, fill: opt.ink ? opt.ink(r, c) : '#1F1F1F' });
      if (opt.weight) t.setAttribute('font-weight', opt.weight(r, c));
    }
    for (let i = 0; i <= 8; i++) {
      el('line', { x1: x + i * cs, x2: x + i * cs, y1: y, y2: y + size, stroke: opt.grid || GRID, 'stroke-width': 1 }, g);
      el('line', { y1: y + i * cs, y2: y + i * cs, x1: x, x2: x + size, stroke: opt.grid || GRID, 'stroke-width': 1 }, g);
    }
    if (opt.title) text(g, x + size / 2, y - (opt.titleGap || 20), opt.title,
      { 'font-size': opt.titleSize || 22, 'font-weight': 700 });
    if (opt.onPick) {
      const hits = el('g', { class: 'pick' }, g);
      for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
        const h = el('rect', { x: x + c * cs + 1.5, y: y + r * cs + 1.5, width: cs - 3, height: cs - 3, fill: 'transparent',
          stroke: ORANGE, 'stroke-width': 2, 'stroke-opacity': 0, rx: 3 }, hits);
        h.addEventListener('pointerenter', () => h.setAttribute('stroke-opacity', 0.75));
        h.addEventListener('pointerleave', () => h.setAttribute('stroke-opacity', 0));
        h.addEventListener('click', () => opt.onPick(r, c));
      }
    }
    return { cs, cx: c => x + (c + 0.5) * cs, cy: r => y + (r + 0.5) * cs };
  }
  const circle = (g, x, y, rad, color, w = 2.6) =>
    el('circle', { cx: x, cy: y, r: rad, fill: 'none', stroke: color, 'stroke-width': w, 'pointer-events': 'none' }, g);

  const cellVals = (arr, f = v => v) => (r, c) => f(at(arr, S.cy * 8 + r, S.cx * 8 + c));
  const cellLim = () => {
    let m = 1;
    for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
      const y = S.cy * 8 + r, x = S.cx * 8 + c;
      m = Math.max(m, Math.abs(at(Wn.gx, y, x)), Math.abs(at(Wn.gy, y, x)));
    }
    return m;
  };
  const rdbu = lim => v => H.cmap('RdBu_r', (v + lim) / (2 * lim), 0.55);

  // =================================================================== 2.1 intensity profile
  LIVE.profile = {
    init(layer) {
      const r = R['profile.profile'], P = D.profile;
      const { div, svg } = H.box(layer, r);
      Object.assign(div.style, { border: '1.5px solid #000', borderRadius: Math.round(0.0715 * r[3]) + 'px',
        background: '#fff' });
      const g = el('g', {}, svg);
      const gray = H.bytes(P.gray);
      const imgURL = H.imageURL(H.bytes(P.rgb), P.w, P.h);
      // layout (stage px inside the 920 x 317 box), matched to the PPTX figure
      const IX = 10, IY = 66, IW = 192, IH = IW * P.h / P.w;
      const A1 = [250, 28, 302, 238], A2 = [610, 28, 300, 238];
      text(g, IX + IW / 2, IY - 13, 'Image I(x, y)', { 'font-size': 15 });
      const im = el('g', {}, g);
      el('image', { href: imgURL, x: IX, y: IY, width: IW, height: IH, preserveAspectRatio: 'none' }, im);
      const sxImg = IW / P.w, syImg = IH / P.h;
      const ln = el('g', { style: 'cursor: ns-resize' }, im);
      const hitLine = el('rect', { x: IX, width: IW, height: 16, fill: 'transparent' }, ln);
      const line = el('line', { x1: IX, x2: IX + IW, stroke: ORANGE, 'stroke-width': 2.5 }, ln);
      const knob = el('circle', { cx: IX + IW, r: 7, fill: ORANGE, stroke: '#fff', 'stroke-width': 2 }, ln);
      const lab = text(g, IX + IW / 2, IY + IH + 14, '', { 'font-size': 13, fill: '#555' });
      const cur = el('line', { y1: IY, y2: IY + IH, stroke: '#fff', 'stroke-width': 1.2, 'stroke-dasharray': '3 2',
        opacity: 0, 'pointer-events': 'none' }, im);

      const xs = [], xlim = [P.x0 - 9.5, P.x0 + P.w - 1 + 9.5];
      const plot = el('g', {}, g), dyn = el('g', {}, g);
      const ax1 = H.axes(plot, A1[0], A1[1], A1[2], A1[3], { xlim, ylim: [0, 255], fs: 12,
        yticks: [0, 50, 100, 150, 200, 250], xticks: [450, 500, 550, 600, 650] });
      const dl = H.niceTicks(-P.dlim, P.dlim, 4);
      const dlim = Math.ceil(P.dlim / dl.step) * dl.step;
      const ax2 = H.axes(plot, A2[0], A2[1], A2[2], A2[3], { xlim, ylim: [-dlim, dlim], fs: 12,
        yticks: H.niceTicks(-dlim, dlim, 6).ticks, xticks: [450, 500, 550, 600, 650] });
      el('line', { x1: A2[0], x2: A2[0] + A2[2], y1: ax2.sy(0), y2: ax2.sy(0), stroke: '#999', 'stroke-width': 1 }, plot);
      text(plot, A1[0] + A1[2] / 2, 13, 'Intensity along the orange row', { 'font-size': 14 });
      text(plot, A2[0] + A2[2] / 2, 13, 'Derivative  I(x+1) − I(x−1)', { 'font-size': 14 });
      text(plot, A1[0] + A1[2] / 2, A1[1] + A1[3] + 33, 'x (pixel)', { 'font-size': 13 });
      text(plot, A2[0] + A2[2] / 2, A2[1] + A2[3] + 33, 'x (pixel)', { 'font-size': 13 });
      text(plot, A1[0] - 38, A1[1] + A1[3] / 2, 'I', { 'font-size': 13, transform: `rotate(-90 ${A1[0] - 38} ${A1[1] + A1[3] / 2})` });
      const cp = el('clipPath', { id: 'clipD' }, el('defs', {}, svg));
      el('rect', { x: A2[0], y: A2[1] - 2, width: A2[2], height: A2[3] + 4 }, cp);
      const p1 = el('polyline', { fill: 'none', stroke: ACCENT, 'stroke-width': 2, 'stroke-linejoin': 'round' }, dyn);
      const p2 = el('polyline', { fill: 'none', stroke: ORANGE, 'stroke-width': 2, 'stroke-linejoin': 'round',
        'clip-path': 'url(#clipD)' }, dyn);
      for (let i = 0; i < P.w; i++) xs.push(P.x0 + i);

      // hover read-out (shared x cursor on both plots and on the image)
      const hv = el('g', { opacity: 0, 'pointer-events': 'none' }, g);
      const v1 = el('line', { y1: A1[1], y2: A1[1] + A1[3], stroke: '#888', 'stroke-dasharray': '3 3' }, hv);
      const v2 = el('line', { y1: A2[1], y2: A2[1] + A2[3], stroke: '#888', 'stroke-dasharray': '3 3' }, hv);
      const d1 = el('circle', { r: 4.5, fill: ACCENT }, hv), d2 = el('circle', { r: 4.5, fill: ORANGE }, hv);
      const t1 = text(hv, 0, A1[1] + 10, '', { 'font-size': 13, 'text-anchor': 'start', fill: ACCENT, 'font-weight': 700 });
      const t2 = text(hv, 0, A2[1] + 10, '', { 'font-size': 13, 'text-anchor': 'start', fill: '#B85507', 'font-weight': 700 });

      let row = P.row, I = [], Dv = [];
      const draw = () => {
        const y = IY + (row + 0.5) * syImg;
        line.setAttribute('y1', y); line.setAttribute('y2', y);
        hitLine.setAttribute('y', y - 8); knob.setAttribute('cy', y);
        lab.textContent = `row y = ${P.y0 + row}`;
        I = []; Dv = [];
        for (let i = 0; i < P.w; i++) I.push(gray[row * P.w + i]);
        for (let i = 0; i < P.w; i++) Dv.push(i > 0 && i < P.w - 1 ? I[i + 1] - I[i - 1] : 0);
        p1.setAttribute('points', I.map((v, i) => `${ax1.sx(xs[i]).toFixed(1)},${ax1.sy(v).toFixed(1)}`).join(' '));
        p2.setAttribute('points', Dv.slice(1, -1).map((v, i) => `${ax2.sx(xs[i + 1]).toFixed(1)},${ax2.sy(v).toFixed(1)}`).join(' '));
        if (hx !== null) hover(hx);
      };
      let hx = null;
      const hover = i => {
        hx = i;
        if (i === null) { hv.setAttribute('opacity', 0); cur.setAttribute('opacity', 0); return; }
        const X1 = ax1.sx(xs[i]), X2 = ax2.sx(xs[i]);
        v1.setAttribute('x1', X1); v1.setAttribute('x2', X1); v2.setAttribute('x1', X2); v2.setAttribute('x2', X2);
        d1.setAttribute('cx', X1); d1.setAttribute('cy', ax1.sy(I[i]));
        d2.setAttribute('cx', X2); d2.setAttribute('cy', ax2.sy(Dv[i]));
        const right = i > P.w * 0.62;
        t1.textContent = `x = ${xs[i]}:  I = ${I[i]}`;
        t2.textContent = (i > 0 && i < P.w - 1) ? `${I[i + 1]} − ${I[i - 1]} = ${H.minus(Dv[i])}` : 'border';
        for (const [t, X] of [[t1, X1], [t2, X2]]) {
          t.setAttribute('x', right ? X - 8 : X + 8); t.setAttribute('text-anchor', right ? 'end' : 'start');
        }
        const cx = IX + (i + 0.5) * sxImg;
        cur.setAttribute('x1', cx); cur.setAttribute('x2', cx);
        hv.setAttribute('opacity', 1); cur.setAttribute('opacity', 0.9);
      };
      // interaction: drag the orange row (anywhere on the image), hover the plots
      let dragging = false;
      const setRow = e => {
        const p = H.local(svg, e);
        row = Math.max(1, Math.min(P.h - 2, Math.floor((p.y - IY) / syImg)));
        draw();
      };
      const imHit = el('rect', { x: IX, y: IY, width: IW, height: IH, fill: 'transparent', style: 'cursor: ns-resize' }, im);
      im.appendChild(ln);
      for (const t of [imHit, hitLine, knob, line]) {
        t.addEventListener('pointerdown', e => { dragging = true; svg.setPointerCapture(e.pointerId); setRow(e); });
      }
      svg.addEventListener('pointermove', e => {
        if (dragging) { setRow(e); return; }
        const p = H.local(svg, e);
        let i = null;
        for (const [A, ax] of [[A1, ax1], [A2, ax2]]) {
          if (p.x >= A[0] && p.x <= A[0] + A[2] && p.y >= A[1] - 10 && p.y <= A[1] + A[3] + 10) {
            i = Math.round((p.x - A[0]) / A[2] * (xlim[1] - xlim[0]) + xlim[0] - P.x0);
          }
        }
        if (p.x >= IX && p.x <= IX + IW && p.y >= IY && p.y <= IY + IH) i = Math.floor((p.x - IX) / sxImg);
        hover(i === null ? null : Math.max(0, Math.min(P.w - 1, i)));
      });
      svg.addEventListener('pointerup', () => { dragging = false; });
      svg.addEventListener('pointerleave', () => { if (!dragging) hover(null); });
      draw();
    },
  };

  // =================================================================== 3.2 gradient computation Gx, Gy
  LIVE.zoom = {
    init(layer) {
      const r = R['zoom.zoom'];
      const { svg } = H.box(layer, r, 'panel-white');
      const g = el('g', {}, svg);
      // layout matched to grad_zoom.png
      const WX = 14, WY = 46, WW = 228, WH = 456;
      const GS = 416, GI = [326, 57], GX = [818, 57], GY = [1310, 57], RING = 26;
      text(svg, WX + WW / 2, 22, 'window', { 'font-size': 20 });
      const wp = windowPicker(svg, WX, WY, WW, WH, { onPick: (cy, cx) => H.set({ cy, cx }) });
      const ex = H.eqDiv(layer, R['zoom.eqx'][0] + 2, R['zoom.eqx'][1] - 5, 36, BLUE);
      const ey = H.eqDiv(layer, R['zoom.eqy'][0] + 2, R['zoom.eqy'][1] - 5, 36, RED);
      const pick = (rr, cc) => H.set({ r: rr, c: cc });

      function draw() {
        H.clear(g);
        wp.update();
        const y0 = S.cy * 8, x0 = S.cx * 8, cs = GS / 8, lim = cellLim();
        const I = (y, x) => (y >= 0 && y < 128 && x >= 0 && x < 64) ? at(Wn.gray, y, x) : null;
        // neighbour ring (the pixels just outside the cell, needed by the border pixels)
        const ring = el('g', {}, g);
        const ringCell = (rr, cc) => {
          const v = I(y0 + rr, x0 + cc);
          let X = GI[0] + cc * cs, Y = GI[1] + rr * cs, w = cs, h = cs;
          if (cc < 0) { X = GI[0] - RING; w = RING; } if (cc > 7) { X = GI[0] + GS; w = RING; }
          if (rr < 0) { Y = GI[1] - RING; h = RING; } if (rr > 7) { Y = GI[1] + GS; h = RING; }
          el('rect', { x: X, y: Y, width: w, height: h, fill: v === null ? '#F3F3F3' : `rgb(${v},${v},${v})`,
            opacity: v === null ? 1 : 0.5, stroke: '#fff', 'stroke-width': 1 }, ring);
          return { X, Y, w, h, v };
        };
        for (let k = -1; k <= 8; k++) { ringCell(-1, k); ringCell(8, k); if (k >= 0 && k <= 7) { ringCell(k, -1); ringCell(k, 8); } }
        text(g, GI[0] + GS / 2, GI[1] - RING - 16, 'Intensity I of the orange cell', { 'font-size': 22, 'font-weight': 700 });
        numberGrid(g, GI[0], GI[1], GS, {
          val: cellVals(Wn.gray), fs: 19, grid: '#555',
          fill: (rr, cc) => { const v = I(y0 + rr, x0 + cc); return `rgb(${v},${v},${v})`; },
          ink: (rr, cc) => I(y0 + rr, x0 + cc) > 110 ? '#000' : '#fff', onPick: pick,
        });
        const ngx = numberGrid(g, GX[0], GX[1], GS, { val: cellVals(Wn.gx), fill: (rr, cc) => rdbu(lim)(at(Wn.gx, y0 + rr, x0 + cc)),
          title: 'Gx = I(x+1) − I(x−1)', titleGap: RING + 16, onPick: pick });
        numberGrid(g, GY[0], GY[1], GS, { val: cellVals(Wn.gy), fill: (rr, cc) => rdbu(lim)(at(Wn.gy, y0 + rr, x0 + cc)),
          title: 'Gy = I(y+1) − I(y−1)', titleGap: RING + 16, onPick: pick });
        // neighbour boxes around the chosen pixel (blue: left/right, red: up/down), dashed orange: the pixel
        const hl = el('g', { 'pointer-events': 'none' }, g);
        const boxAt = (rr, cc, col, dash) => {
          let X = GI[0] + cc * cs, Y = GI[1] + rr * cs, w = cs, h = cs;
          if (cc < 0) { X = GI[0] - RING; w = RING; } if (cc > 7) { X = GI[0] + GS; w = RING; }
          if (rr < 0) { Y = GI[1] - RING; h = RING; } if (rr > 7) { Y = GI[1] + GS; h = RING; }
          el('rect', { x: X + 2.5, y: Y + 2.5, width: w - 5, height: h - 5, fill: 'none', stroke: col, 'stroke-width': 3.2,
            'stroke-dasharray': dash || null }, hl);
        };
        const rr = S.r, cc = S.c, y = y0 + rr, x = x0 + cc;
        boxAt(rr, cc - 1, BLUE); boxAt(rr, cc + 1, BLUE); boxAt(rr - 1, cc, RED); boxAt(rr + 1, cc, RED);
        boxAt(rr, cc, ORANGE, '7 4');
        // ring values written small, only next to the chosen pixel (keeps the grid calm)
        for (const [dr, dc] of [[0, -1], [0, 1], [-1, 0], [1, 0]]) {
          const R2 = rr + dr, C2 = cc + dc;
          if (R2 >= 0 && R2 <= 7 && C2 >= 0 && C2 <= 7) continue;
          const v = I(y0 + R2, x0 + C2);
          const X = C2 < 0 ? GI[0] - RING / 2 : C2 > 7 ? GI[0] + GS + RING / 2 : GI[0] + (C2 + 0.5) * cs;
          const Y = R2 < 0 ? GI[1] - RING / 2 : R2 > 7 ? GI[1] + GS + RING / 2 : GI[1] + (R2 + 0.5) * cs;
          text(hl, X, Y + 1, v === null ? '–' : String(v), { 'font-size': 13, 'font-weight': 700,
            fill: v === null ? '#888' : (v > 110 ? '#000' : '#fff') });
        }
        circle(g, ngx.cx(cc), ngx.cy(rr), cs * 0.47, BLUE);
        circle(g, GY[0] + (cc + 0.5) * cs, GY[1] + (rr + 0.5) * cs, cs * 0.47, RED);
        // equations
        const Ix = (dx) => I(y, x + dx), Iy = (dy) => I(y + dy, x);
        const gxs = at(Wn.gx, y, x), gys = at(Wn.gy, y, x);
        const head = (a) => `${E.sub(E.v('G'), E.v(a))}${E.op('=')}${E.v('I')}(${E.v(a)}${E.op('+')}1)${E.op(MINUS)}${E.v('I')}(${E.v(a)}${E.op(MINUS)}1)`;
        H.setEq(ex, head('x') + (Ix(-1) === null || Ix(1) === null
          ? `${E.op('=')}0<span class="note">window border (x = ${x}): no ${Ix(-1) === null ? 'left' : 'right'} neighbour, G<sub>x</sub> set to 0</span>`
          : `${E.op('=')}${Ix(1)}${E.op(MINUS)}${Ix(-1)}${E.op('=')}${E.num(gxs)}`));
        H.setEq(ey, head('y') + (Iy(-1) === null || Iy(1) === null
          ? `${E.op('=')}0<span class="note">window border (y = ${y}): no ${Iy(-1) === null ? 'upper' : 'lower'} neighbour, G<sub>y</sub> set to 0</span>`
          : `${E.op('=')}${Iy(1)}${E.op(MINUS)}${Iy(-1)}${E.op('=')}${E.num(gys)}`));
      }
      H.on(draw);
      draw();
    },
  };

  // =================================================================== 3.3 magnitude and orientation
  LIVE.magphase = {
    init(layer) {
      const r = R['magphase.mp'];
      const { svg } = H.box(layer, r, 'panel-white');
      const g = el('g', {}, svg);
      const GS = 384, GY0 = 50, XS = [14, 476, 935, 1396];
      const em = H.eqDiv(layer, R['magphase.eqm'][0] + 2, R['magphase.eqm'][1] + 4, 34, BLUE);
      const et = H.eqDiv(layer, R['magphase.eqt'][0] + 2, R['magphase.eqt'][1] - 4, 34, BLUE);
      const ra = R['magphase.arrows'];
      const A = H.box(layer, ra);
      const ag = el('g', {}, A.svg);
      // vector-sum panel in the free space right of the arrow figure
      const vr = [ra[0] + ra[2] + 20, ra[1], 268, ra[3]];
      const V = H.box(layer, vr);
      const defs = el('defs', {}, V.svg);
      const mk = { b: H.arrowHead(defs, 'vb', BLUE, 13), r: H.arrowHead(defs, 'vr', RED, 13),
        o: H.arrowHead(defs, 'vo', ORANGE, 15), g: H.arrowHead(defs, 'vg', '#B0B0B0', 12) };
      const vg = el('g', {}, V.svg);
      const pick = (rr, cc) => H.set({ r: rr, c: cc });
      let shown = null, anim = 0;

      function grids() {
        H.clear(g);
        const y0 = S.cy * 8, x0 = S.cx * 8, lim = cellLim();
        let mmin = 1e9, mmax = -1e9, amin = 1e9, amax = -1e9;
        for (let rr = 0; rr < 8; rr++) for (let cc = 0; cc < 8; cc++) {
          const m = magOf(y0 + rr, x0 + cc), a = angOf(y0 + rr, x0 + cc);
          mmin = Math.min(mmin, m); mmax = Math.max(mmax, m); amin = Math.min(amin, a); amax = Math.max(amax, a);
        }
        const T = ['Gx', 'Gy', '|∇I| = √(Gx² + Gy²)', 'θ = atan2(Gy, Gx) mod 180°'];
        const opts = [
          { val: cellVals(Wn.gx), fill: (a, b) => rdbu(lim)(at(Wn.gx, y0 + a, x0 + b)) },
          { val: cellVals(Wn.gy), fill: (a, b) => rdbu(lim)(at(Wn.gy, y0 + a, x0 + b)) },
          { val: (a, b) => magOf(y0 + a, x0 + b), fill: (a, b) => H.cmap('Greys', (magOf(y0 + a, x0 + b) - mmin) / Math.max(1, mmax - mmin), 0.55) },
          { val: (a, b) => angOf(y0 + a, x0 + b), fill: (a, b) => H.cmap('twilight', (angOf(y0 + a, x0 + b) - amin) / Math.max(1, amax - amin), 0.55) },
        ];
        opts.forEach((o, k) => {
          const ng = numberGrid(g, XS[k], GY0, GS, Object.assign({ title: T[k], titleGap: 21, onPick: pick, fs: 19 }, o));
          circle(g, ng.cx(S.c), ng.cy(S.r), ng.cs * 0.47, BLUE);
        });
        // arrows of the whole cell (grad_arrows_cell.png)
        H.clear(ag);
        const aw = ra[2], ah = ra[3], top = 30, gs = Math.min(aw - 12, ah - top - 6), gx0 = (aw - gs) / 2, cs = gs / 8;
        el('rect', { x: 0, y: 0, width: aw, height: ah, fill: '#fff' }, ag);
        text(ag, aw / 2, 15, '∇I = (Gx, Gy): arrow length ∝ |∇I|', { 'font-size': 15 });
        const adefs = el('defs', {}, ag), head = H.arrowHead(adefs, 'ah', ORANGE, 8);
        const mx = Math.max(1, ...Array.from({ length: 64 }, (_, i) => at(Wn.mag, y0 + (i >> 3), x0 + (i & 7))));
        const s = 0.95 / mx;
        for (let rr = 0; rr < 8; rr++) for (let cc = 0; cc < 8; cc++) {
          const v = at(Wn.gray, y0 + rr, x0 + cc);
          const X = gx0 + cc * cs, Y = top + rr * cs;
          const cell = el('rect', { x: X, y: Y, width: cs, height: cs, fill: `rgb(${v},${v},${v})`, class: 'pick' }, ag);
          cell.addEventListener('click', () => pick(rr, cc));
          const u = at(Wn.gx, y0 + rr, x0 + cc) * s, w = at(Wn.gy, y0 + rr, x0 + cc) * s;
          if (Math.hypot(u, w) > 0.02) {
            el('line', { x1: X + cs / 2 - u * cs / 2, y1: Y + cs / 2 - w * cs / 2, x2: X + cs / 2 + u * cs / 2,
              y2: Y + cs / 2 + w * cs / 2, stroke: ORANGE, 'stroke-width': 2, 'marker-end': head,
              'pointer-events': 'none' }, ag);
          }
        }
        circle(ag, gx0 + (S.c + 0.5) * cs, top + (S.r + 0.5) * cs, cs * 0.48, BLUE, 2.4);
        // equations
        const y = y0 + S.r, x = x0 + S.c, Gx = at(Wn.gx, y, x), Gy = at(Wn.gy, y, x);
        const m2 = Gx * Gx + Gy * Gy, raw = Math.atan2(Gy, Gx) * 180 / Math.PI, th = ((raw % 180) + 180) % 180;
        const par = v => v < 0 ? `(${E.num(v)})` : `${v}`;
        H.setEq(em, `|∇${E.v('I')}|${E.op('=')}<span class="rad">√</span><span class="sqrt">${E.v('G')}<span class="ss"><sup>2</sup><sub><i>x</i></sub></span>${E.op('+')}${E.v('G')}<span class="ss"><sup>2</sup><sub><i>y</i></sub></span></span>` +
          `${E.op('=')}<span class="rad">√</span><span class="sqrt">${par(Gx)}<sup>2</sup>${E.op('+')}${par(Gy)}<sup>2</sup></span>` +
          `${E.op('=')}<span class="rad">√</span><span class="sqrt">${m2}</span>${E.op('≈')}${ri(Math.sqrt(m2))}`);
        const atan = `atan2(${E.num(Gy)},${' '}${E.num(Gx)})`;
        H.setEq(et, `${E.v('θ')}${E.op('=')}atan2(${E.sub(E.v('G'), E.v('y'))}, ${E.sub(E.v('G'), E.v('x'))}) mod 180°${E.op('=')}` +
          (raw < -1e-9
            ? `${atan}${E.op('+')}180°${E.op('≈')}${ri(th) % 180}°`
            : `${atan}${E.op('=')}${th.toFixed(1)}°${E.op('≈')}${ri(th) % 180}°`));
        animateVector(Gx, Gy, mx);
      }

      // ------- vector sum: Gx (blue, along x) + Gy (red, along y, y points down) = gradient (orange)
      function animateVector(Gx, Gy, mx) {
        const target = { Gx, Gy, mx };
        const from = shown || target, t0 = performance.now();
        cancelAnimationFrame(anim);
        const step = now => {
          const t = Math.min(1, (now - t0) / 380), e = 1 - Math.pow(1 - t, 3);
          const cur = { Gx: from.Gx + (Gx - from.Gx) * e, Gy: from.Gy + (Gy - from.Gy) * e, mx: from.mx + (mx - from.mx) * e };
          drawVector(cur, target);
          shown = cur;
          if (t < 1) anim = requestAnimationFrame(step);
        };
        anim = requestAnimationFrame(step);
      }
      function drawVector(c, tgt) {
        H.clear(vg);
        const w = vr[2], h = vr[3];
        // fit the drawing (origin, Gx tip, gradient tip, and -grad when shown) into the panel, centred
        const neg = Math.atan2(c.Gy, c.Gx) < -1e-6;
        const xsU = [0, c.Gx].concat(neg ? [-c.Gx] : []), ysU = [0, c.Gy].concat(neg ? [-c.Gy] : []);
        const spanX = Math.max(...xsU) - Math.min(...xsU), spanY = Math.max(...ysU) - Math.min(...ysU);
        const s = Math.min(12, (w - 120) / Math.max(spanX, 1), (h - 120) / Math.max(spanY, 1));
        const ox = w / 2 - (Math.max(...xsU) + Math.min(...xsU)) / 2 * s;
        const oy = 36 + (h - 36) / 2 - (Math.max(...ysU) + Math.min(...ysU)) / 2 * s;
        const X = c.Gx * s, Y = c.Gy * s;
        el('rect', { x: 0, y: 0, width: w, height: h, fill: '#fff', stroke: '#d9dee7', rx: 6 }, vg);
        text(vg, w / 2, 16, 'Vector sum:  ∇I = Gx + Gy', { 'font-size': 15, 'font-weight': 700 });
        // axes (image coordinates: y points down)
        const ax = '#9AA3B2';
        el('line', { x1: 14, x2: w - 14, y1: oy, y2: oy, stroke: ax, 'stroke-width': 1 }, vg);
        el('line', { x1: ox, x2: ox, y1: 36, y2: h - 10, stroke: ax, 'stroke-width': 1 }, vg);
        text(vg, w - 10, oy - 11, 'x', { 'font-size': 15, 'font-style': 'italic', fill: '#555' });
        text(vg, ox + 11, h - 14, 'y', { 'font-size': 15, 'font-style': 'italic', fill: '#555' });
        // parallelogram (other path, dashed)
        el('path', { d: `M${ox},${oy} L${ox},${oy + Y} L${ox + X},${oy + Y}`, fill: 'none', stroke: '#C4CAD4',
          'stroke-width': 1.3, 'stroke-dasharray': '4 3' }, vg);
        const raw = Math.atan2(c.Gy, c.Gx), th = ((raw * 180 / Math.PI) % 180 + 180) % 180;
        const L = Math.hypot(X, Y);
        // unsigned orientation: if the vector points up (theta < 0), the same edge is reached by -grad
        if (raw < -1e-6 && L > 4) {
          el('line', { x1: ox, y1: oy, x2: ox - X, y2: oy - Y, stroke: ORANGE, 'stroke-width': 2, 'stroke-dasharray': '5 4',
            opacity: 0.55, 'marker-end': mk.g }, vg);
          text(vg, ox - X * 1.1, oy - Y * 1.1 + (Y > 0 ? -12 : 12), '−∇I', { 'font-size': 13, fill: '#B85507' });
        }
        // theta arc from +x, clockwise on screen (y down)
        if (L > 4) {
          const rr = Math.min(28, L * 0.45), a1 = th * Math.PI / 180;
          const x1 = ox + rr, y1 = oy, x2 = ox + rr * Math.cos(a1), y2 = oy + rr * Math.sin(a1);
          el('path', { d: `M${x1},${y1} A${rr},${rr} 0 ${th > 180 ? 1 : 0} 1 ${x2},${y2}`, fill: 'none', stroke: '#555',
            'stroke-width': 1.4 }, vg);
          const am = a1 / 2;
          text(vg, ox + (rr + 16) * Math.cos(am), oy + (rr + 14) * Math.sin(am), `θ = ${ri(th) % 180}°`,
            { 'font-size': 13, fill: '#333', 'text-anchor': Math.cos(am) < -0.2 ? 'end' : 'start' });
        }
        if (Math.abs(X) > 2) el('line', { x1: ox, y1: oy, x2: ox + X, y2: oy, stroke: BLUE, 'stroke-width': 3, 'marker-end': mk.b }, vg);
        if (Math.abs(Y) > 2) el('line', { x1: ox + X, y1: oy, x2: ox + X, y2: oy + Y, stroke: RED, 'stroke-width': 3, 'marker-end': mk.r }, vg);
        if (L > 3) el('line', { x1: ox, y1: oy, x2: ox + X, y2: oy + Y, stroke: ORANGE, 'stroke-width': 4, 'marker-end': mk.o }, vg);
        // labels (exact target values): Gx on the far side of the x axis from the vector, Gy outside the
        // right triangle, |grad| on the open side of the hypotenuse
        const fs = { 'font-size': 14, 'font-weight': 700 };
        text(vg, ox + X / 2, oy + (Y > 0 ? -12 : 14), `Gx = ${H.minus(tgt.Gx)}`, Object.assign({ fill: BLUE }, fs));
        text(vg, ox + X + (X >= 0 ? 8 : -8), oy + Y / 2, `Gy = ${H.minus(tgt.Gy)}`,
          Object.assign({ fill: RED, 'text-anchor': X >= 0 ? 'start' : 'end' }, fs));
        const m = Math.hypot(tgt.Gx, tgt.Gy);
        let nx = L > 0 ? -Y / L : 0, ny = L > 0 ? X / L : 0;            // a normal of the hypotenuse
        if (nx * X + ny * 0 > 0 || (nx * X === 0 && ny * Y > 0)) { nx = -nx; ny = -ny; }   // away from the (Gx, 0) corner
        text(vg, ox + X * 0.5 + nx * 26, oy + Y * 0.5 + ny * 26, `|∇I| = ${ri(m)}`,
          Object.assign({ fill: '#B85507', 'text-anchor': nx > 0.3 ? 'start' : nx < -0.3 ? 'end' : 'middle' }, fs));
      }
      H.on(grids);
      grids();
    },
  };

  // =================================================================== 3.4 orientation binning (votes + clip)
  LIVE.vote = {
    init(layer) {
      const r = R['vote.vote'];
      const { svg } = H.box(layer, r, 'panel-white');
      const defs = el('defs', {}, svg);
      const headB = H.arrowHead(defs, 'hb', BLUE, 13), headR = H.arrowHead(defs, 'hr', RED, 13);
      const g = el('g', {}, svg);
      const TG = [40, 60, 308], MG = [438, 60, 308], BINS = [16, 408, 756, 77], HA = [823, 78, 318, 444];
      const CENT = Array.from({ length: 9 }, (_, k) => (k + 0.5) * 20);
      // window thumbnail (picks the cell)
      const rt = R['vote.thumb'], T = H.box(layer, rt);
      el('rect', { x: 0, y: 0, width: rt[2], height: rt[3], fill: '#fff' }, T.svg);
      text(T.svg, rt[2] / 2, 34, 'orange cell', { 'font-size': 30 });
      text(T.svg, rt[2] / 2, 72, '(8×8 px)', { 'font-size': 30 });
      const tw = Math.min(rt[2] - 40, (rt[3] - 110) / 2);
      const wp = windowPicker(T.svg, (rt[2] - tw) / 2, 100, tw, tw * 2, { onPick: (cy, cx) => { stop(true); H.set({ cy, cx }); } });
      // equation lines + mini histogram / glyph
      const eb = H.eqDiv(layer, R['vote.eqb'][0] + 2, R['vote.eqb'][1] - 4, 30, BLUE);
      const er = H.eqDiv(layer, R['vote.eqr'][0] + 2, R['vote.eqr'][1] - 4, 30, RED);
      const rg = R['vote.glyph'], GL = H.box(layer, rg), gg = el('g', {}, GL.svg);
      // clip controls (under the bins)
      const ctrl = document.createElement('div');
      ctrl.className = 'ctrl';
      Object.assign(ctrl.style, { left: r[0] + 16 + 'px', top: r[1] + 528 + 'px' });
      ctrl.innerHTML = `<button class="primary" data-a="play">▶ Play</button><button data-a="step" title="One pixel">Step ›</button>` +
        `<button data-a="reset">Reset</button>` +
        `<button data-a="red" class="tog on" title="Show / hide the red (wrap-around) pixel  (R)"><i class="dot"></i>Red pixel</button>` +
        `<span style="margin-left:6px">Speed</span>` +
        `<input type="range" min="0" max="100" value="38"><span class="val"></span><span class="prog"></span>`;
      layer.appendChild(ctrl);
      let showRed = true;
      const bRed = ctrl.querySelector('[data-a=red]');
      const bPlay = ctrl.querySelector('[data-a=play]'), speed = ctrl.querySelector('input'),
        vSpeed = ctrl.querySelector('.val'), vProg = ctrl.querySelector('.prog');
      const pps = () => Math.round(Math.pow(2, speed.value / 100 * 6) * 10) / 10 * 0.5; // 0.5 .. 32 px/s
      const showSpeed = () => { vSpeed.textContent = H.fmt(pps(), 1) + ' px/s'; };
      speed.addEventListener('input', showSpeed); showSpeed();

      // clip state: k = pixels voted so far (raster order), playing flag
      let k = 0, playing = false, last = 0, acc = 0, raf = 0, clip = false;
      function cellData() {
        const y0 = S.cy * 8, x0 = S.cx * 8, P = [];
        for (let rr = 0; rr < 8; rr++) for (let cc = 0; cc < 8; cc++) {
          const a = angOf(y0 + rr, x0 + cc), m = magOf(y0 + rr, x0 + cc);
          P.push({ r: rr, c: cc, a, m, parts: H.split(a, m) });
        }
        const full = new Array(9).fill(0);
        P.forEach(p => p.parts.forEach(q => { full[q.bin] += q.v; }));
        return { P, full };
      }
      function wrapPick(P) {   // strongest pixel whose vote wraps around 0/180 deg (the "red" example)
        let best = null;
        P.forEach(p => { if ((p.a < 10 || p.a >= 170) && p.m > 0 && (!best || p.m > best.m)) best = p; });
        return best;
      }
      function line(p, label) {
        const parts = p.parts.map(q => {
          const ctr = (q.raw + 0.5) * 20, cname = (q.bin + 0.5) * 20;
          return `${E.sub(E.v('h'), cname)}<span class="op">+=</span>${p.m}${' '}(1${E.op(MINUS)}${H.fmt(q.d, 1)}/20)${E.op('=')}${H.fmt(q.v)}` +
            (ctr !== cname ? '' : '');
        });
        let note = '';
        const w = p.parts.find(q => (q.raw + 0.5) * 20 !== (q.bin + 0.5) * 20);
        if (w) note = `<span class="sp"></span>(${H.minus((w.raw + 0.5) * 20)}° ≡ ${(w.bin + 0.5) * 20}°)`;
        return `${label}:${' '}${E.v('θ')}${E.op('=')}${p.a}°,${' '}|∇${E.v('I')}|${E.op('=')}${p.m}` +
          `<span class="sp"></span>→<span class="sp"></span>${parts[0]},<span class="sp"></span>${parts[1]}${note}`;
      }

      function draw() {
        H.clear(g);
        wp.update();
        const { P, full } = cellData();
        const user = P[S.r * 8 + S.c], red = clip || !showRed ? null : wrapPick(P.filter(p => p !== user));
        const active = clip ? (k > 0 ? P[k - 1] : null) : user;
        // grids
        const done = i => clip && i < k;
        const tint = (rr, cc) => done(rr * 8 + cc) ? (P[rr * 8 + cc] === active ? '#FFE3CC' : '#E4EBF7') : '#fff';
        const ng1 = numberGrid(g, TG[0], TG[1], TG[2], { val: (a, b) => P[a * 8 + b].a, fill: tint, fs: 18,
          title: 'Gradient direction θ (°, 0–180)', titleGap: 19, titleSize: 19, grid: '#D5DAE2',
          onPick: (a, b) => { stop(true); H.set({ r: a, c: b }); } });
        const ng2 = numberGrid(g, MG[0], MG[1], MG[2], { val: (a, b) => P[a * 8 + b].m, fill: tint, fs: 18,
          title: 'Gradient magnitude |∇I|', titleGap: 19, titleSize: 19, grid: '#D5DAE2',
          onPick: (a, b) => { stop(true); H.set({ r: a, c: b }); } });
        // bins row
        const bw = BINS[2] / 9;
        for (let j = 0; j < 9; j++) {
          el('rect', { x: BINS[0] + j * bw, y: BINS[1], width: bw, height: BINS[3], fill: '#fff', stroke: '#8A8F98', 'stroke-width': 1.4 }, g);
          text(g, BINS[0] + (j + 0.5) * bw, BINS[1] + BINS[3] + 22, `${CENT[j]}°`, { 'font-size': 17, 'font-weight': 700 });
        }
        const picks = [];
        if (active) picks.push([active, BLUE, headB]);
        if (red) picks.push([red, RED, headR]);
        picks.forEach(([p, col, hd]) => {
          circle(g, ng1.cx(p.c), ng1.cy(p.r), ng1.cs * 0.46, col, 2.6);
          circle(g, ng2.cx(p.c), ng2.cy(p.r), ng2.cs * 0.46, col, 2.6);
          p.parts.forEach(q => {
            const bx = BINS[0] + (q.bin + 0.5) * bw;
            text(g, bx, BINS[1] + BINS[3] / 2 + 1, H.fmt(q.v, 2), { 'font-size': 21, fill: col, 'font-weight': 700 });
            el('line', { x1: ng2.cx(p.c), y1: ng2.cy(p.r) + ng2.cs * 0.46, x2: bx, y2: BINS[1] - 2, stroke: col,
              'stroke-width': 2, 'stroke-dasharray': '6 4', 'marker-end': hd, 'pointer-events': 'none', opacity: 0.9 }, g);
          });
        });
        // histogram
        let accH = new Array(9).fill(0);
        if (clip) P.slice(0, k).forEach(p => p.parts.forEach(q => { accH[q.bin] += q.v; }));
        const ymax = Math.max(...full) * 1.06 || 1;
        const tk = H.niceTicks(0, ymax, 8);
        const ax = H.axes(g, HA[0], HA[1], HA[2], HA[3], { xlim: [0, 180], ylim: [0, ymax], yticks: tk.ticks.filter(v => v <= ymax),
          xticks: CENT.map(c => [c, String(c)]), fs: 14, noxtickmarks: false });
        text(g, HA[0] + HA[2] / 2, HA[1] + HA[3] + 40, 'bin centre (°)', { 'font-size': 15 });
        text(g, HA[0] + HA[2] / 2 - 10, 19, clip ? `Running sum: ${k} of 64 pixels voted` : 'Sum of the votes of all 64 pixels', { 'font-size': 16 });
        text(g, HA[0] + HA[2] / 2 - 10, 40, clip ? '(ghost: final cell histogram)' : '(coloured: the pixels traced)', { 'font-size': 16, fill: '#444' });
        const bwid = HA[2] / 180 * 15;
        for (let j = 0; j < 9; j++) {
          const X = ax.sx(CENT[j]) - bwid / 2;
          if (clip) {
            el('rect', { x: X, y: ax.sy(full[j]), width: bwid, height: ax.sy(0) - ax.sy(full[j]), fill: '#F1F4FA',
              stroke: '#B7C3DA', 'stroke-dasharray': '4 3' }, g);
            const cur = active ? active.parts.filter(q => q.bin === j).reduce((s, q) => s + q.v, 0) : 0;
            const base = accH[j] - cur;
            el('rect', { x: X, y: ax.sy(base), width: bwid, height: ax.sy(0) - ax.sy(base), fill: '#9DB2DA' }, g);
            if (cur > 0) el('rect', { x: X, y: ax.sy(accH[j]), width: bwid, height: ax.sy(base) - ax.sy(accH[j]), fill: BLUE }, g);
          } else {
            el('rect', { x: X, y: ax.sy(full[j]), width: bwid, height: ax.sy(0) - ax.sy(full[j]), fill: '#C9D3E6' }, g);
            let b = 0;
            picks.forEach(([p, col]) => {
              const v = p.parts.filter(q => q.bin === j).reduce((s, q) => s + q.v, 0);
              if (v > 0) { el('rect', { x: X, y: ax.sy(b + v), width: bwid, height: ax.sy(b) - ax.sy(b + v), fill: col }, g); b += v; }
            });
          }
        }
        // equations
        H.setEq(eb, active ? line(active, clip ? `Pixel ${k}` : 'Blue') : '<span class="note" style="padding:0">Press Play: the 64 pixels of the cell vote one by one</span>');
        H.setEq(er, red ? line(red, 'Red') : '');
        vProg.textContent = clip ? `${k} / 64 pixels` : '';
        bRed.classList.toggle('on', showRed);
        bRed.disabled = clip;   // the clip traces one pixel at a time; the red example belongs to the static view
        bPlay.textContent = playing ? '❚❚ Pause' : (clip && k >= 64 ? '↻ Replay' : '▶ Play');
        // mini histogram + glyph (glyph_build.png)
        drawGlyph(clip ? accH : full, full);
      }
      function drawGlyph(h, full) {
        H.clear(gg);
        const w = rg[2], hh = rg[3];
        el('rect', { x: 0, y: 0, width: w, height: hh, fill: '#fff' }, gg);
        const ax0 = 24, aw = w * 0.5, top = 22, ah = hh - top - 24;
        text(gg, ax0 + aw / 2, 9, 'Histogram of the orange cell', { 'font-size': 9.5 });
        const ym = Math.max(...full) * 1.05 || 1;
        el('line', { x1: ax0, x2: ax0 + aw, y1: top + ah, y2: top + ah, stroke: '#000', 'stroke-width': 0.8 }, gg);
        el('line', { x1: ax0, x2: ax0, y1: top, y2: top + ah, stroke: '#000', 'stroke-width': 0.8 }, gg);
        for (let j = 0; j < 9; j++) {
          const X = ax0 + (j + 0.12) * aw / 9, bh = h[j] / ym * ah;
          el('rect', { x: X, y: top + ah - bh, width: aw / 9 * 0.76, height: bh, fill: ACCENT }, gg);
        }
        text(gg, ax0 + aw / 2, hh - 9, 'bin centre θⱼ (°)', { 'font-size': 8.5 });
        const gx = ax0 + aw + 20, gs = Math.min(w - gx - 6, hh - 30), gy = top + 2;
        text(gg, gx + gs / 2, 9, 'Glyph: one line per bin', { 'font-size': 9.5 });
        el('rect', { x: gx, y: gy, width: gs, height: gs, fill: '#000' }, gg);
        const mxh = Math.max(...h) || 1;
        for (let j = 0; j < 9; j++) {
          const v = h[j] / mxh, t = (CENT[j] + 90) * Math.PI / 180, L = gs * 0.45;
          if (v <= 0) continue;
          const c = Math.round(v * 255);
          el('line', { x1: gx + gs / 2 - L * Math.cos(t), y1: gy + gs / 2 - L * Math.sin(t), x2: gx + gs / 2 + L * Math.cos(t),
            y2: gy + gs / 2 + L * Math.sin(t), stroke: `rgb(${c},${c},${c})`, 'stroke-width': 0.6 + 2.6 * v, 'stroke-linecap': 'round' }, gg);
        }
      }
      // clip transport
      function tick(now) {
        if (!playing) return;
        acc += (now - last) / 1000 * pps(); last = now;
        let changed = false;
        while (acc >= 1 && k < 64) { acc -= 1; k++; changed = true; }
        if (k >= 64) { playing = false; }
        if (changed || !playing) draw();
        if (playing) raf = requestAnimationFrame(tick);
      }
      function play() {
        if (!clip || k >= 64) { clip = true; k = 0; }
        playing = true; acc = 1; last = performance.now();
        raf = requestAnimationFrame(tick);
        draw();
      }
      function pause() { playing = false; cancelAnimationFrame(raf); draw(); }
      function stop(resetView) { playing = false; cancelAnimationFrame(raf); if (resetView) { clip = false; k = 0; } }
      ctrl.addEventListener('click', e => {
        const a = e.target.dataset.a;
        if (a === 'play') { playing ? pause() : play(); }
        else if (a === 'step') { if (playing) pause(); if (!clip || k >= 64) { clip = true; k = 0; } k++; draw(); }
        else if (a === 'reset') { stop(true); draw(); }
        else if (a === 'red') { showRed = !showRed; draw(); }
      });
      H.on(() => { if (!playing) draw(); });
      this.key = e => {
        if (e.key === 'p' || e.key === 'P') { playing ? pause() : play(); return true; }
        if ((e.key === 'r' || e.key === 'R') && !clip) { showRed = !showRed; draw(); return true; }
        return false;
      };
      this.leave = () => { if (playing) pause(); };
      if (H.query.get('clip')) { clip = true; k = Math.max(1, Math.min(64, +H.query.get('clip'))); }
      draw();
    },
  };

  // =================================================================== 3.5 block normalization
  LIVE.block = {
    init(layer) {
      const rg = R['block.grid'], rc = R['block.contrast'];
      const G = H.box(layer, rg, 'panel-white'), C = H.box(layer, rc, 'panel-white');
      const gA = el('g', {}, G.svg), gB = el('g', {}, C.svg);
      const P1 = [10, 46, 201, 402], P2 = [254, 46, 201, 402];
      // contrast change of the "dark" copy: linear  I' = k I  (cancelled exactly by the L2-norm)
      // or gamma  I' = 255 (I / 255)^γ  (not a pure scaling: the normalized vectors differ a little)
      const CH = { mode: 'k', k: 0.4, g: 2.2 };
      if (H.query.get('gamma')) { CH.mode = 'g'; CH.g = +H.query.get('gamma') || 2.2; }   // debug: ?gamma=2.2
      const SL = { k: { min: 0.1, max: 1, step: 0.05 }, g: { min: 0.3, max: 3, step: 0.1 } };
      let gd, darkURL;
      const normURL = H.imageURL(null, 64, 128, { gray: Wn.gray });
      const fk = () => H.fmt(CH.k, 2), fg = () => H.fmt(CH.g, 1);
      const darkLab = () => CH.mode === 'k' ? `dark (× ${fk()})` : `gamma (γ = ${fg()})`;
      function remake() {
        const f = CH.mode === 'k' ? (v => v * CH.k) : (v => 255 * Math.pow(v / 255, CH.g));
        const dark = Float64Array.from(Wn.gray, f);
        gd = H.gradients(dark, 64, 128);
        darkURL = H.imageURL(null, 64, 128, { gray: dark });
      }
      remake();
      const blocks = [BLUE, RED, GREEN, PURPLE];
      // static parts of the two window panels
      [[P1, 'Two neighbouring blocks', 'stride 8 px = 1 cell'], [P2, 'One cell (orange) is in', '']].forEach(([p, t1]) => {
        text(G.svg, p[0] + p[2] / 2, 12, t1, { 'font-size': 15 });
      });
      const t2a = text(G.svg, P1[0] + P1[2] / 2, 31, 'stride 8 px = 1 cell', { 'font-size': 15 });
      const t2b = text(G.svg, P2[0] + P2[2] / 2, 31, '4 blocks', { 'font-size': 15 });
      void t2a;
      const panel = (p, onPick) => {
        const grp = el('g', { class: 'pick' }, G.svg);
        el('image', Object.assign({ href: winFade, x: p[0], y: p[1], width: p[2], height: p[3] }, pixelated), grp);
        const cs = p[2] / 8;
        for (let k = 0; k <= 8; k++) el('line', { x1: p[0] + k * cs, x2: p[0] + k * cs, y1: p[1], y2: p[1] + p[3], stroke: '#fff', 'stroke-width': 1 }, grp);
        for (let k = 0; k <= 16; k++) el('line', { y1: p[1] + k * cs, y2: p[1] + k * cs, x1: p[0], x2: p[0] + p[2], stroke: '#fff', 'stroke-width': 1 }, grp);
        const over = el('g', { 'pointer-events': 'none' }, grp);
        const hov = el('rect', { fill: 'none', stroke: '#fff', 'stroke-width': 2.5, opacity: 0, 'pointer-events': 'none' }, grp);
        const hit = el('rect', { x: p[0], y: p[1], width: p[2], height: p[3], fill: 'transparent' }, grp);
        const posAt = e => { const q = H.local(G.svg, e); return [(q.y - p[1]) / cs, (q.x - p[0]) / cs]; };
        hit.addEventListener('pointermove', e => onPick(posAt(e), hov, cs, false));
        hit.addEventListener('pointerleave', () => hov.setAttribute('opacity', 0));
        hit.addEventListener('click', e => onPick(posAt(e), hov, cs, true));
        return { over, cs };
      };
      const clampB = (v, n) => Math.max(0, Math.min(n, v));
      const pa = panel(P1, ([fy, fx], hov, cs, click) => {
        const by = clampB(Math.round(fy - 1), 14), bx = clampB(Math.round(fx - 1), 6);
        if (click) { H.set({ by, bx }); return; }
        Object.entries({ x: P1[0] + bx * cs, y: P1[1] + by * cs, width: 2 * cs, height: 2 * cs, opacity: 0.9 }).forEach(([a, v]) => hov.setAttribute(a, v));
      });
      const pb = panel(P2, ([fy, fx], hov, cs, click) => {
        const qy = clampB(Math.floor(fy), 15), qx = clampB(Math.floor(fx), 7);
        if (click) { H.set({ qy, qx }); return; }
        Object.entries({ x: P2[0] + qx * cs, y: P2[1] + qy * cs, width: cs, height: cs, opacity: 0.9 }).forEach(([a, v]) => hov.setAttribute(a, v));
      });
      // dark / normal thumbnails (click: pick the block too)
      const TH = [19, 226, 76, 152];
      const thLab = text(C.svg, TH[0] + TH[2] / 2, TH[1] - 12, '', { 'font-size': 16 });
      text(C.svg, TH[0] + TH[2] * 1.5 + 5, TH[1] - 12, 'normal', { 'font-size': 16 });
      const thg = el('g', { class: 'pick' }, C.svg);
      const darkImg = el('image', Object.assign({ href: darkURL, x: TH[0], y: TH[1], width: TH[2], height: TH[3] }, pixelated), thg);
      el('image', Object.assign({ href: normURL, x: TH[0] + TH[2] + 5, y: TH[1], width: TH[2], height: TH[3] }, pixelated), thg);
      const thBox = [el('rect', { fill: 'none', stroke: BLUE, 'stroke-width': 2.2, 'pointer-events': 'none' }, C.svg),
        el('rect', { fill: 'none', stroke: BLUE, 'stroke-width': 2.2, 'pointer-events': 'none' }, C.svg)];
      thg.addEventListener('click', e => {
        const q = H.local(C.svg, e);
        let x = q.x - TH[0]; if (x > TH[2]) x -= TH[2] + 5;
        const s = TH[2] / 64;
        H.set({ by: clampB(Math.round((q.y - TH[1]) / s / 8 - 1), 14), bx: clampB(Math.round(x / s / 8 - 1), 6) });
      });

      // controls under the thumbnails: linear factor k or gamma γ
      const ctl = document.createElement('div');
      ctl.className = 'dkctl';
      Object.assign(ctl.style, { left: TH[0] + 'px', top: (TH[1] + TH[3] + 22) + 'px', width: (2 * TH[2] + 5) + 'px' });
      ctl.innerHTML = '<div class="seg"><button data-m="k">× k</button><button data-m="g">gamma γ</button></div>' +
        '<div class="dkrow"><input type="range"><span class="v"></span></div><div class="dkf"></div><div class="dkd"></div>';
      C.div.appendChild(ctl);
      const rng = ctl.querySelector('input'), rv = ctl.querySelector('.v'), dkf = ctl.querySelector('.dkf'),
        dkd = ctl.querySelector('.dkd'), segB = Array.from(ctl.querySelectorAll('.seg button'));
      function syncCtl() {
        segB.forEach(b => b.classList.toggle('on', b.dataset.m === CH.mode));
        Object.assign(rng, SL[CH.mode]); rng.value = CH[CH.mode];
        rv.textContent = CH.mode === 'k' ? fk() : fg();
        dkf.innerHTML = CH.mode === 'k' ? '<i>I</i>′ = <i>k</i> · <i>I</i>'
          : '<i>I</i>′ = 255 (<i>I</i> / 255)<sup><i>γ</i></sup>';
        thLab.textContent = CH.mode === 'k' ? `dark (× ${fk()})` : `γ = ${fg()}`;
        darkImg.setAttribute('href', darkURL);
        note.innerHTML = CH.mode === 'k'
          ? `<p><span class="n">(1)</span>at normal contrast and darkened × ${fk()}</p><p><span class="n">(2)</span>after normalization both give the same vector</p>`
          : `<p><span class="n">(1)</span>at normal contrast and with gamma γ = ${fg()}</p><p><span class="n">(2)</span>after normalization the vectors still differ</p>`;
      }
      segB.forEach(b => b.addEventListener('click', () => { CH.mode = b.dataset.m; b.blur(); remake(); syncCtl(); draw(); }));
      rng.addEventListener('input', () => { CH[CH.mode] = +rng.value; remake(); syncCtl(); draw(); });
      // the "(1) … (2) …" note under the charts (TextBox 579 of the PPTX) follows the setting
      const note = document.createElement('div');
      note.className = 'note579';
      const rn = R['block.note'];
      Object.assign(note.style, { left: rn[0] + 'px', top: rn[1] + 'px', width: rn[2] + 'px' });
      layer.appendChild(note);

      function vecs() {
        const cell = (gr, cy, cx) => Array.from(H.cellHist(gr.mag, gr.ang, 64, cy, cx));
        const cells = [[S.by, S.bx], [S.by, S.bx + 1], [S.by + 1, S.bx], [S.by + 1, S.bx + 1]];
        const d = [].concat(...cells.map(([a, b]) => cell(gd, a, b)));
        const n = [].concat(...cells.map(([a, b]) => cell(Wn, a, b)));
        return { d, n };
      }
      function chart(g, top, h, title, ymax, draw, legend) {
        const X0 = 217, W0 = 936;
        const tk = H.niceTicks(0, ymax, 3);
        const ax = H.axes(g, X0, top, W0, h, { xlim: [-1, 36], ylim: [0, ymax], yticks: tk.ticks.filter(v => v <= ymax * 1.001),
          xticks: [[4, 'cell 1'], [13, 'cell 2'], [22, 'cell 3'], [31, 'cell 4']], fs: 16, noxtickmarks: true });
        [9, 18, 27].forEach(k => el('line', { x1: ax.sx(k - 0.5), x2: ax.sx(k - 0.5), y1: top, y2: top + h, stroke: '#CCCCCC' }, g));
        text(g, X0 + W0 / 2, top - 20, title, { 'font-size': 17 });
        draw(ax);
        if (legend) legend(ax);
        return ax;
      }
      function legendRow(g, x, y, items) {
        let X = x;
        items.forEach(([kind, col, lab]) => {
          if (kind === 'bar') el('rect', { x: X, y: y - 6, width: 30, height: 11, fill: col }, g);
          else el('circle', { cx: X + 12, cy: y, r: 4.5, fill: col }, g);
          const t = text(g, X + 40, y, lab, { 'font-size': 15, 'text-anchor': 'start' });
          X += 52 + t.getComputedTextLength();
        });
      }
      function draw() {
        // window panels
        H.clear(pa.over); H.clear(pb.over);
        const cs = pa.cs;
        el('rect', { x: P1[0] + S.bx * cs, y: P1[1] + S.by * cs, width: 2 * cs, height: 2 * cs, fill: 'none', stroke: BLUE, 'stroke-width': 3 }, pa.over);
        if (S.bx + 1 <= 6) el('rect', { x: P1[0] + (S.bx + 1) * cs + 2, y: P1[1] + S.by * cs + 2, width: 2 * cs - 4, height: 2 * cs - 4,
          fill: 'none', stroke: ORANGE, 'stroke-width': 3, 'stroke-dasharray': '7 4' }, pa.over);
        el('rect', { x: P2[0] + S.qx * cs, y: P2[1] + S.qy * cs, width: cs, height: cs, fill: ORANGE, opacity: 0.7 }, pb.over);
        let nb = 0;
        [[-1, -1], [-1, 0], [0, -1], [0, 0]].forEach(([dy, dx], k) => {
          const by = S.qy + dy, bx = S.qx + dx;
          if (by < 0 || by > 14 || bx < 0 || bx > 6) return;
          const ins = 2.2 * nb;
          el('rect', { x: P2[0] + bx * cs + ins, y: P2[1] + by * cs + ins, width: 2 * cs - 2 * ins, height: 2 * cs - 2 * ins,
            fill: 'none', stroke: blocks[k], 'stroke-width': 2.4 }, pb.over);
          nb++;
        });
        t2b.textContent = `${nb} block${nb > 1 ? 's' : ''}` + (nb < 4 ? ' (window border)' : '');
        const s = TH[2] / 64;
        thBox.forEach((b, i) => Object.entries({ x: TH[0] + i * (TH[2] + 5) + S.bx * 8 * s, y: TH[1] + S.by * 8 * s, width: 16 * s, height: 16 * s })
          .forEach(([a, v]) => b.setAttribute(a, v)));
        // charts
        H.clear(gB);
        const { d, n } = vecs();
        const l2d = H.l2(d), l2n = H.l2(n), hys = H.l2hys(n);
        const x = [...Array(36).keys()];
        const m1 = Math.max(...d, ...n) * 1.3 || 1;
        chart(gB, 40, 135, `1. Raw block vector v (36 values): scales with the contrast`, m1, ax => {
          const bw = ax.sx(0.4) - ax.sx(0);
          x.forEach(i => {
            el('rect', { x: ax.sx(i - 0.4), y: ax.sy(d[i]), width: bw, height: ax.sy(0) - ax.sy(d[i]), fill: '#4A4A4A' }, gB);
            el('rect', { x: ax.sx(i), y: ax.sy(n[i]), width: bw, height: ax.sy(0) - ax.sy(n[i]), fill: '#B0B0B0' }, gB);
          });
        }, () => legendRow(gB, 235, 52, [['bar', '#4A4A4A', darkLab()], ['bar', '#B0B0B0', 'normal']]));
        const m2 = Math.max(0.3, Math.max(...l2n, ...l2d) * 1.32);
        const dmax = Math.max(...l2d.map((v, i) => Math.abs(v - l2n[i])));
        dkd.innerHTML = `max |Δ| after L2-norm:<br><b class="${dmax > 5e-4 ? 'bad' : ''}">${dmax.toFixed(3)}</b>` +
          (CH.mode === 'k' ? ' (k cancels)' : dmax <= 5e-4 ? ' (γ = 1: no change)' : ' (not cancelled)');
        const t2 = CH.mode === 'k' ? 'dark and normal give the same vector' : 'gamma is not a scaling, the vectors differ';
        chart(gB, 258, 139, `2. After L2-norm  v / √(‖v‖² + ε²): ${t2}`, m2, ax => {
          const bw = ax.sx(0.8) - ax.sx(0);
          x.forEach(i => el('rect', { x: ax.sx(i - 0.4), y: ax.sy(l2n[i]), width: bw, height: ax.sy(0) - ax.sy(l2n[i]), fill: ACCENT }, gB));
          x.forEach(i => el('circle', { cx: ax.sx(i), cy: ax.sy(l2d[i]), r: 4, fill: ORANGE }, gB));
          el('line', { x1: ax.sx(-1), x2: ax.sx(36), y1: ax.sy(0.2), y2: ax.sy(0.2), stroke: RED, 'stroke-width': 1.5, 'stroke-dasharray': '6 4' }, gB);
          text(gB, ax.sx(35.6), ax.sy(0.2) - 10, '0.2', { 'font-size': 15, fill: RED, 'text-anchor': 'end', stroke: '#fff', 'stroke-width': 4, 'paint-order': 'stroke' });
        }, () => legendRow(gB, 235, 272, [['dot', ORANGE, CH.mode === 'k' ? 'dark' : 'gamma'], ['bar', ACCENT, 'normal']]));
        const m3 = Math.max(0.38, Math.max(...hys) * 1.35);
        chart(gB, 480, 139, '3. L2-Hys: clip at 0.2, then L2-normalize again (no single edge dominates)', m3, ax => {
          const bw = ax.sx(0.8) - ax.sx(0), bw2 = ax.sx(0.4) - ax.sx(0);
          x.forEach(i => { const v = Math.min(l2n[i], 0.2); el('rect', { x: ax.sx(i - 0.4), y: ax.sy(v), width: bw, height: ax.sy(0) - ax.sy(v), fill: '#C9D3E6' }, gB); });
          x.forEach(i => el('rect', { x: ax.sx(i - 0.2), y: ax.sy(hys[i]), width: bw2, height: ax.sy(0) - ax.sy(hys[i]), fill: ACCENT }, gB));
        }, () => legendRow(gB, 820, 494, [['bar', '#C9D3E6', 'clipped at 0.2'], ['bar', ACCENT, 'renormalized']]));
      }
      H.on(draw);
      syncCtl();
      draw();
    },
  };

  // =================================================================== 3.6 HOG descriptor vector
  // 105 blocks (7 x 15, scanned row by row) x 36 values after L2-Hys = 3780. Pick a block on the window or in the
  // vector: the block and the next two are coloured; the picked block is drawn on top (shared with slide 3.5).
  LIVE.vector = {
    init(layer) {
      const r = R['vector.vec'], B = H.box(layer, r, 'panel-white'), svg = B.svg;
      const NBX = 7, NBY = 15, NB = NBX * NBY, L = 36;
      // cell histograms once, then every block vector (same maths as slides 3.4 and 3.5)
      const ch = [];
      for (let cy = 0; cy < 16; cy++) for (let cx = 0; cx < 8; cx++) ch.push(Array.from(H.cellHist(Wn.mag, Wn.ang, 64, cy, cx)));
      const vec = [];
      for (let by = 0; by < NBY; by++) for (let bx = 0; bx < NBX; bx++) {
        const v = [].concat(ch[by * 8 + bx], ch[by * 8 + bx + 1], ch[(by + 1) * 8 + bx], ch[(by + 1) * 8 + bx + 1]);
        vec.push(...H.l2hys(v));
      }
      const vmax = Math.max(...vec);
      const COLS = [BLUE, ORANGE, GREEN];
      const mix = (hex, t) => { const c = [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16)); return `rgb(${c.map(v => ri(v + (255 - v) * t)).join(',')})`; };
      const ACC = '#156082';                                   // theme accent1: brace and arrow of the PPTX
      // ---- layout (box-local px; matches the PPTX figure)
      const IM = [12, 89, 202, 404], cs = IM[2] / 8;
      const TA = [282, 40, 852, 212], BA = [282, 364, 852, 176];
      text(svg, IM[0] + IM[2] / 2, 50, '7 × 15 = 105 blocks,', { 'font-size': 17 });
      text(svg, IM[0] + IM[2] / 2, 71, 'scanned row by row', { 'font-size': 17 });
      const defs = el('defs', {}, svg);
      const head = H.arrowHead(defs, 'vecArrow', ACC, 11);
      // window panel (click / hover: a block = 2 x 2 cells)
      const wg = el('g', { class: 'pick' }, svg);
      el('image', Object.assign({ href: winFade, x: IM[0], y: IM[1], width: IM[2], height: IM[3] }, pixelated), wg);
      for (let k = 0; k <= 8; k++) el('line', { x1: IM[0] + k * cs, x2: IM[0] + k * cs, y1: IM[1], y2: IM[1] + IM[3], stroke: '#fff', 'stroke-width': 1 }, wg);
      for (let k = 0; k <= 16; k++) el('line', { y1: IM[1] + k * cs, y2: IM[1] + k * cs, x1: IM[0], x2: IM[0] + IM[2], stroke: '#fff', 'stroke-width': 1 }, wg);
      const wOver = el('g', { 'pointer-events': 'none' }, wg);
      const wHov = el('rect', { width: 2 * cs, height: 2 * cs, fill: 'none', stroke: '#fff', 'stroke-width': 2.5, opacity: 0, 'pointer-events': 'none' }, wg);
      const wHit = el('rect', { x: IM[0], y: IM[1], width: IM[2], height: IM[3], fill: 'transparent' }, wg);
      const blockAtWin = e => {
        const q = H.local(svg, e);
        return [Math.max(0, Math.min(NBY - 1, ri((q.y - IM[1]) / cs - 1))), Math.max(0, Math.min(NBX - 1, ri((q.x - IM[0]) / cs - 1)))];
      };
      wHit.addEventListener('pointermove', e => {
        const [by, bx] = blockAtWin(e);
        wHov.setAttribute('x', IM[0] + bx * cs); wHov.setAttribute('y', IM[1] + by * cs); wHov.setAttribute('opacity', 0.95);
      });
      wHit.addEventListener('pointerleave', () => wHov.setAttribute('opacity', 0));
      wHit.addEventListener('click', e => { const [by, bx] = blockAtWin(e); H.set({ by, bx }); });
      const wInfo = text(svg, IM[0] + IM[2] / 2, IM[1] + IM[3] + 22, '', { 'font-size': 16 });
      // dynamic layers: top chart, brace + arrow, vector chart
      const gTop = el('g', {}, svg), gVec = el('g', {}, svg), gArr = el('g', { 'pointer-events': 'none' }, svg);
      // vector chart: static grey stems + axes, drawn once
      const vtk = H.niceTicks(0, vmax * 1.08, 3);
      const vy1 = Math.max(vmax * 1.08, vtk.ticks[vtk.ticks.length - 1]);
      const vax = H.axes(gVec, BA[0], BA[1], BA[2], BA[3], { xlim: [-10, NB * L + 10], ylim: [0, vy1], yticks: vtk.ticks,
        xticks: [0, 1000, 2000, 3000, NB * L], fs: 15 });
      const stems = (from, to) => { let d = ''; for (let i = from; i < to; i++) d += `M${vax.sx(i).toFixed(2)} ${vax.sy(0)}V${vax.sy(vec[i]).toFixed(2)}`; return d; };
      el('path', { d: stems(0, NB * L), stroke: '#B8B8B8', 'stroke-width': 0.6, fill: 'none' }, gVec);
      const vBand = el('rect', { y: BA[1], height: BA[3], fill: 'rgba(31,78,154,.10)', opacity: 0 }, gVec);
      const vSel = el('g', {}, gVec);
      const vTip = text(gVec, 0, BA[1] - 6, '', { 'font-size': 14, fill: '#333', stroke: '#fff', 'stroke-width': 4, 'paint-order': 'stroke', opacity: 0 });
      const vTitle = text(svg, BA[0] + BA[2] / 2, BA[1] - 23, '', { 'font-size': 17, stroke: '#fff', 'stroke-width': 5, 'paint-order': 'stroke' });
      const vHit = el('rect', { x: BA[0], y: BA[1] - 14, width: BA[2], height: BA[3] + 14, fill: 'transparent', class: 'pick', style: 'cursor:pointer' }, svg);
      const blockAtVec = e => {
        const q = H.local(svg, e);
        const i = (q.x - BA[0]) / BA[2] * (NB * L + 20) - 10;
        return Math.max(0, Math.min(NB - 1, Math.floor(i / L)));
      };
      const pickVec = b => H.set({ by: Math.floor(b / NBX), bx: b % NBX });
      vHit.addEventListener('pointermove', e => {
        const b = blockAtVec(e);
        vBand.setAttribute('x', vax.sx(b * L - 0.5)); vBand.setAttribute('width', vax.sx(L) - vax.sx(0)); vBand.setAttribute('opacity', 1);
        vTip.textContent = `block ${b + 1} (row ${Math.floor(b / NBX) + 1}, col ${b % NBX + 1})`;
        vTip.setAttribute('x', Math.max(BA[0] + 110, Math.min(BA[0] + BA[2] - 110, vax.sx(b * L + 18))));
        vTip.setAttribute('opacity', 1);
        if (e.buttons & 1) pickVec(b);
      });
      vHit.addEventListener('pointerleave', () => { vBand.setAttribute('opacity', 0); vTip.setAttribute('opacity', 0); });
      vHit.addEventListener('pointerdown', e => pickVec(blockAtVec(e)));

      // brace of the PPTX (rotated left brace): its box in slide px -> box-local, horizontal, tip down
      const rb = R['vector.brace'];
      const bcx = rb[0] + rb[2] / 2 - r[0], bcy = rb[1] + rb[3] / 2 - r[1];
      const BR = { x0: bcx - rb[3] / 2, x1: bcx + rb[3] / 2, y0: bcy - rb[2] / 2, y1: bcy + rb[2] / 2 };

      function draw() {
        const b = S.by * NBX + S.bx, s = Math.min(b, NB - 3), slot = b - s, col = COLS[slot];
        // window: the three blocks (inset so they stay visible where they overlap), picked one thicker
        H.clear(wOver);
        for (let k = 0; k < 3; k++) {
          const bb = s + k, by = Math.floor(bb / NBX), bx = bb % NBX, ins = 2.2 * k;
          el('rect', { x: IM[0] + bx * cs + ins, y: IM[1] + by * cs + ins, width: 2 * cs - 2 * ins, height: 2 * cs - 2 * ins,
            fill: bb === b ? mix(COLS[k], 0.75) : 'none', 'fill-opacity': 0.45, stroke: COLS[k], 'stroke-width': bb === b ? 3.2 : 2.4 }, wOver);
        }
        wInfo.textContent = `block ${b + 1}: row ${S.by + 1}, column ${S.bx + 1}`;
        // top chart: the picked block, 4 cells x 9 bins, shades of its colour
        H.clear(gTop);
        const bv = vec.slice(b * L, b * L + L), bmax = Math.max(...bv);
        const y1 = Math.max(0.25, bmax * 1.22), tk = H.niceTicks(0, y1, 3);
        const ax = H.axes(gTop, TA[0], TA[1], TA[2], TA[3], { xlim: [-1, 36], ylim: [0, y1], yticks: tk.ticks.filter(v => v <= y1 + 1e-9),
          xticks: [0, 9, 18, 27, 35], fs: 15 });
        const bw = ax.sx(0.8) - ax.sx(0);
        for (let k = 0; k < 4; k++) {
          const c = mix(col, [0, 0.3, 0.55, 0.72][k]);
          for (let j = 0; j < 9; j++) {
            const i = k * 9 + j;
            el('rect', { x: ax.sx(i - 0.4), y: ax.sy(bv[i]), width: bw, height: ax.sy(0) - ax.sy(bv[i]), fill: c }, gTop);
          }
          text(gTop, ax.sx(k * 9 + 4), ax.sy(y1) + 14, `cell ${k + 1}: 9 bins`, { 'font-size': 15 });
        }
        text(gTop, TA[0] + TA[2] / 2, TA[1] - 21, `Block ${b + 1} after L2-Hys = 2 × 2 cells × 9 bins = 36 values`, { 'font-size': 17, fill: col });
        // vector: coloured stems of the three blocks
        H.clear(vSel);
        for (let k = 0; k < 3; k++) {
          const bb = s + k;
          el('path', { d: stems(bb * L, bb * L + L), stroke: COLS[k], 'stroke-width': bb === b ? 1.6 : 1.1, fill: 'none' }, vSel);
        }
        vTitle.textContent = `HOG vector x: 105 blocks × 36 = 3780 values (blocks ${s + 1}, ${s + 2}, ${s + 3} coloured)`;
        // brace under the block chart, its tip moved towards the picked block; arrow down to it in the vector
        H.clear(gArr);
        const tx = vax.sx(b * L + 18), segTop = Math.min(...bv.map(v => vax.sy(v)));
        const rr = (BR.y1 - BR.y0) / 2, m = (BR.y0 + BR.y1) / 2;
        const xt = Math.max(BR.x0 + 2 * rr + 6, Math.min(BR.x1 - 2 * rr - 6, tx));
        el('path', { d: `M${BR.x0} ${BR.y0}Q${BR.x0} ${m} ${BR.x0 + rr} ${m}L${xt - rr} ${m}Q${xt} ${m} ${xt} ${BR.y1}` +
          `Q${xt} ${m} ${xt + rr} ${m}L${BR.x1 - rr} ${m}Q${BR.x1} ${m} ${BR.x1} ${BR.y0}`, fill: 'none', stroke: ACC, 'stroke-width': 1.5 }, gArr);
        el('line', { x1: xt, y1: BR.y1 + 2, x2: tx, y2: Math.max(BR.y1 + 20, segTop - 5), stroke: ACC, 'stroke-width': 1.5, 'marker-end': head }, gArr);
        svg.appendChild(vTitle); svg.appendChild(vHit);           // title over the arrow, hit area on top
      }
      H.on(draw);
      draw();
    },
  };
})();
