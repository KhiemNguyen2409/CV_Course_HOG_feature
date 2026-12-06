// Demo slide: HOG explorer (any photo, adjustable cell size and bin count) and a pedestrian detector.
// The detector re-implements OpenCV's HOGDescriptor (64x128 window, 8x8 cells, 2x2 blocks, 9 bins,
// sqrt gamma, Gaussian block weights, L2-Hys) and uses OpenCV's default INRIA-trained linear SVM
// (cv2.HOGDescriptor_getDefaultPeopleDetector, exported by build_html.py), then an image pyramid
// (scale step 1.05), a sliding window (stride 8 px) and non-maximum suppression (IoU 0.4).
(function () {
  const H = window.HOG, D = window.DATA;
  const LIVE = window.LIVE_SLIDES = window.LIVE_SLIDES || {};
  const ORANGE = '#E36C0A', BLUE = '#2F5FB3';

  // ======================================================== OpenCV-compatible HOG
  const OCV = {};
  const SQ = new Float32Array(256).map((_, i) => Math.sqrt(i));
  const refl = (i, n) => { if (n === 1) return 0; while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i; return i; };
  // per pixel of a 16x16 block: Gaussian weight (sigma 4) x bilinear weights of the 4 cells (column-major cells)
  const BW = new Float32Array(256 * 4);
  for (let i = 0; i < 16; i++) for (let j = 0; j < 16; j++) {
    const gw = Math.exp(-((i - 8) ** 2 + (j - 8) ** 2) / 32);
    const cx = (j + 0.5) / 8 - 0.5, cy = (i + 0.5) / 8 - 0.5;
    for (let kx = 0; kx < 2; kx++) for (let ky = 0; ky < 2; ky++) {
      const w = Math.max(0, 1 - Math.abs(cx - kx)) * Math.max(0, 1 - Math.abs(cy - ky));
      BW[(i * 16 + j) * 4 + kx * 2 + ky] = gw * w;
    }
  }
  // gradient of an RGBA image on a padded grid (reflect-101 border), strongest colour channel
  OCV.gradient = function (px, w, h, pad) {
    const Wp = w + 2 * pad, Hp = h + 2 * pad, n = Wp * Hp;
    const m0 = new Float32Array(n), m1 = new Float32Array(n), q0 = new Uint8Array(n), q1 = new Uint8Array(n);
    const xm = new Int32Array(Wp + 2);
    for (let x = -1; x <= Wp; x++) xm[x + 1] = refl(x - pad, w) * 4;
    const scale = 9 / Math.PI;
    for (let y = 0; y < Hp; y++) {
      const r = refl(y - pad, h) * w * 4, up = refl(y - 1 - pad, h) * w * 4, dn = refl(y + 1 - pad, h) * w * 4;
      for (let x = 0; x < Wp; x++) {
        const xl = xm[x], xr = xm[x + 2], xc = xm[x + 1];
        let bdx = 0, bdy = 0, bm = -1;
        for (const c of [0, 1, 2]) {          // R, G, B (OpenCV tests R first, then G, then B)
          const dx = SQ[px[r + xr + c]] - SQ[px[r + xl + c]];
          const dy = SQ[px[dn + xc + c]] - SQ[px[up + xc + c]];
          const m = dx * dx + dy * dy;
          if (m > bm) { bm = m; bdx = dx; bdy = dy; }
        }
        const mag = Math.sqrt(bm);
        let a = Math.atan2(bdy, bdx); if (a < 0) a += 2 * Math.PI;
        a = a * scale - 0.5;
        let hi = Math.floor(a); a -= hi;
        const i = y * Wp + x;
        m0[i] = mag * (1 - a); m1[i] = mag * a;
        if (hi < 0) hi += 9; else if (hi >= 9) hi -= 9;
        q0[i] = hi; hi++; q1[i] = hi < 9 ? hi : 0;
      }
    }
    return { Wp, Hp, m0, m1, q0, q1 };
  };
  // all 16x16 blocks on the 8 px grid, normalised with OpenCV's L2-Hys
  OCV.blocks = function (G) {
    const nbx = Math.floor((G.Wp - 16) / 8) + 1, nby = Math.floor((G.Hp - 16) / 8) + 1;
    const B = new Float32Array(nbx * nby * 36), h = new Float32Array(36);
    for (let by = 0; by < nby; by++) for (let bx = 0; bx < nbx; bx++) {
      h.fill(0);
      for (let i = 0; i < 16; i++) {
        const row = (by * 8 + i) * G.Wp + bx * 8;
        for (let j = 0; j < 16; j++) {
          const p = row + j, a0 = G.m0[p], a1 = G.m1[p];
          if (a0 === 0 && a1 === 0) continue;
          const b0 = G.q0[p], b1 = G.q1[p], o = (i * 16 + j) * 4;
          for (let k = 0; k < 4; k++) {
            const w = BW[o + k];
            if (w === 0) continue;
            h[k * 9 + b0] += a0 * w; h[k * 9 + b1] += a1 * w;
          }
        }
      }
      let s = 0; for (let k = 0; k < 36; k++) s += h[k] * h[k];
      let sc = 1 / (Math.sqrt(s) + 3.6); s = 0;
      for (let k = 0; k < 36; k++) { h[k] = Math.min(h[k] * sc, 0.2); s += h[k] * h[k]; }
      sc = 1 / (Math.sqrt(s) + 1e-3);
      const o = (by * nbx + bx) * 36;
      for (let k = 0; k < 36; k++) B[o + k] = h[k] * sc;
    }
    return { B, nbx, nby };
  };
  // 3780-D descriptor of a 64x128 RGBA image (as cv2.HOGDescriptor().compute, no padding)
  OCV.descriptor = function (px) {
    const { B, nbx } = OCV.blocks(OCV.gradient(px, 64, 128, 0));
    const d = new Float32Array(3780);
    for (let j = 0; j < 7; j++) for (let i = 0; i < 15; i++) d.set(B.subarray((i * nbx + j) * 36, (i * nbx + j) * 36 + 36), (j * 15 + i) * 36);
    return d;
  };
  const SVM = Float32Array.from(D.svm), RHO = D.svm[3780];
  OCV.score = d => { let s = RHO; for (let k = 0; k < 3780; k++) s += d[k] * SVM[k]; return s; };
  // windows of one pyramid level (stride 8, padding 16); returns windows with f(x) >= 0
  OCV.detectLevel = function (px, w, h) {
    const pad = 16;
    const G = OCV.gradient(px, w, h, pad), { B, nbx, nby } = OCV.blocks(G);
    const nwx = Math.floor((G.Wp - 64) / 8) + 1, nwy = Math.floor((G.Hp - 128) / 8) + 1, hits = [];
    for (let wy = 0; wy < nwy; wy++) for (let wx = 0; wx < nwx; wx++) {
      let s = RHO;
      for (let j = 0; j < 7; j++) for (let i = 0; i < 15; i++) {
        const o = ((wy + i) * nbx + wx + j) * 36, v = (j * 15 + i) * 36;
        for (let k = 0; k < 36; k++) s += B[o + k] * SVM[v + k];
      }
      if (s >= 0) hits.push({ x: wx * 8 - pad, y: wy * 8 - pad, s });
    }
    return { hits, n: nwx * nwy, nby };
  };
  // cv::resize INTER_LINEAR (half-pixel centres) on RGBA
  OCV.resize = function (px, w, h, W2, H2) {
    const out = new Uint8ClampedArray(W2 * H2 * 4), sx = w / W2, sy = h / H2;
    const X0 = new Int32Array(W2), X1 = new Int32Array(W2), FX = new Float32Array(W2);
    for (let x = 0; x < W2; x++) {
      let f = (x + 0.5) * sx - 0.5, i = Math.floor(f); f -= i;
      if (i < 0) { i = 0; f = 0; } if (i >= w - 1) { i = w - 1; f = 0; }
      X0[x] = i * 4; X1[x] = Math.min(i + 1, w - 1) * 4; FX[x] = f;
    }
    for (let y = 0; y < H2; y++) {
      let f = (y + 0.5) * sy - 0.5, j = Math.floor(f); f -= j;
      if (j < 0) { j = 0; f = 0; } if (j >= h - 1) { j = h - 1; f = 0; }
      const r0 = j * w * 4, r1 = Math.min(j + 1, h - 1) * w * 4, o = y * W2 * 4;
      for (let x = 0; x < W2; x++) {
        const a = FX[x];
        for (let c = 0; c < 3; c++) {
          const t = px[r0 + X0[x] + c] * (1 - a) + px[r0 + X1[x] + c] * a;
          const b = px[r1 + X0[x] + c] * (1 - a) + px[r1 + X1[x] + c] * a;
          out[o + x * 4 + c] = Math.round(t * (1 - f) + b * f);
        }
        out[o + x * 4 + 3] = 255;
      }
    }
    return out;
  };
  // detectMultiScale(winStride 8, padding 16, scale 1.05, groupThreshold 0), async per level
  OCV.detectMultiScale = async function (px, w, h, step, onLevel) {
    const scales = [];
    for (let s = 1, k = 0; k < 64; k++) {
      if (Math.round(w / s) < 64 || Math.round(h / s) < 128) break;
      scales.push(s); s *= step;
    }
    const all = []; let nwin = 0;
    for (let k = 0; k < scales.length; k++) {
      const s = scales[k], W2 = Math.round(w / s), H2 = Math.round(h / s);
      const img = s === 1 ? px : OCV.resize(px, w, h, W2, H2);
      const r = OCV.detectLevel(img, W2, H2);
      nwin += r.n;
      // window rectangle in the original image, clipped to the image (as OpenCV returns it)
      r.hits.forEach(p => {
        const x0 = Math.round(p.x * s), y0 = Math.round(p.y * s);
        const x = Math.max(0, x0), y = Math.max(0, y0);
        const x1 = Math.min(w, x0 + Math.round(64 * s)), y1 = Math.min(h, y0 + Math.round(128 * s));
        if (x1 > x && y1 > y) all.push({ x, y, w: x1 - x, h: y1 - y, s: p.s });
      });
      if (onLevel && (await onLevel(k + 1, scales.length)) === false) return null;
    }
    return { hits: all, levels: scales.length, nwin };
  };
  // cv::dnn::NMSBoxes(score_threshold, nms_threshold = IoU)
  OCV.nms = function (boxes, thr, iou) {
    const idx = boxes.map((b, i) => i).filter(i => boxes[i].s > thr).sort((a, b) => boxes[b].s - boxes[a].s);
    const keep = [];
    const area = b => b.w * b.h;
    for (const i of idx) {
      const a = boxes[i];
      let ok = true;
      for (const j of keep) {
        const b = boxes[j];
        const iw = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x), ih = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
        const inter = iw > 0 && ih > 0 ? iw * ih : 0;
        if (inter / (area(a) + area(b) - inter) > iou) { ok = false; break; }
      }
      if (ok) keep.push(i);
    }
    return keep;
  };
  window.OCV = OCV;

  // ======================================================== explorer HOG (as in the slides: no Gaussian, no block)
  function cellGlyphs(px, w, h, cell, nb) {
    const ny = Math.floor(h / cell), nx = Math.floor(w / cell), hist = new Float32Array(nx * ny * nb);
    const mag = new Float32Array(w * h);
    const bw = 180 / nb;
    for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
      const i = (y * w + x) * 4;
      let bdx = 0, bdy = 0, bm = -1;
      for (let c = 0; c < 3; c++) {
        const dx = px[i + 4 + c] - px[i - 4 + c], dy = px[i + 4 * w + c] - px[i - 4 * w + c], m = dx * dx + dy * dy;
        if (m > bm) { bm = m; bdx = dx; bdy = dy; }
      }
      const m = Math.sqrt(bm); mag[y * w + x] = m;
      const cy = Math.floor(y / cell), cx = Math.floor(x / cell);
      if (cy >= ny || cx >= nx || m === 0) continue;
      let a = Math.atan2(bdy, bdx) * 180 / Math.PI; a = ((a % 180) + 180) % 180;
      const pos = a / bw - 0.5, lo = Math.floor(pos), f = pos - lo, o = (cy * nx + cx) * nb;
      hist[o + ((lo % nb) + nb) % nb] += m * (1 - f);
      hist[o + (lo + 1) % nb] += m * f;
    }
    return { hist, nx, ny, mag };
  }
  function pct(arr, p) {
    const a = Array.from(arr).filter(v => v > 0).sort((x, y) => x - y);
    return a.length ? a[Math.min(a.length - 1, Math.floor(p * a.length))] : 1;
  }

  // ======================================================== the slide
  LIVE.demo = {
    init(layer) {
      const VR = [70, 230, 1220, 752];
      const view = document.createElement('div');
      view.className = 'demo-view';
      Object.assign(view.style, { left: VR[0] + 'px', top: VR[1] + 'px', width: VR[2] + 'px', height: VR[3] + 'px' });
      view.innerHTML = '<canvas></canvas><svg class="boxes"></svg><div class="busy"><i></i></div><div class="drop">Drop a photo here</div>';
      layer.appendChild(view);
      const cv = view.querySelector('canvas'), ctx = cv.getContext('2d');
      const ov = view.querySelector('svg.boxes'), bar = view.querySelector('.busy i');
      Object.assign(ov.style, { position: 'absolute', left: 0, top: 0 });
      ov.setAttribute('width', VR[2]); ov.setAttribute('height', VR[3]);
      const DPR = 2;
      cv.width = VR[2] * DPR; cv.height = VR[3] * DPR;
      Object.assign(cv.style, { width: VR[2] + 'px', height: VR[3] + 'px' });

      const side = document.createElement('div');
      side.className = 'demo-side';
      Object.assign(side.style, { left: '1325px', top: '232px', width: '540px' });
      side.innerHTML = `
        <div class="sec"><h4>Image</h4><div class="thumbs"></div>
          <input type="file" accept="image/*" hidden></div>
        <div class="sec"><h4>View</h4>
          <div class="seg" data-g="view"><button data-v="photo" class="on">Photo</button><button data-v="grad">|∇I|</button><button data-v="hog">HOG</button><button data-v="both">Photo + HOG</button></div>
          <div class="row"><label>Cell size</label><input type="range" data-k="cell" min="4" max="16" step="2" value="8"><span class="v"></span></div>
          <div class="row"><label>Orientation bins</label><input type="range" data-k="bins" min="3" max="18" step="1" value="9"><span class="v"></span></div>
        </div>
        <div class="sec"><h4>Pedestrian detection: HOG + linear SVM</h4>
          <div class="row"><label>Upscale photo</label><div class="seg" data-g="up"><button data-v="1" class="on">×1</button><button data-v="1.5">×1.5</button><button data-v="2">×2</button></div></div>
          <div class="row"><label>Score threshold</label><input type="range" data-k="thr" min="-0.5" max="2.5" step="0.05" value="0.3"><span class="v"></span></div>
          <label class="chk"><input type="checkbox" data-k="raw"> show all windows with f(x) &gt; 0 (before NMS)</label>
          <div class="stat"></div>
        </div>
        <div class="sec"><h4>Window</h4><div class="inspect"><canvas width="96" height="192"></canvas><canvas width="96" height="192"></canvas>
          <div class="stat ins">Click a detection to see its 64×128 window and HOG.</div></div></div>`;
      layer.appendChild(side);
      const note = document.createElement('div');
      note.className = 'hint';
      Object.assign(note.style, { left: '1325px', top: '948px', width: '350px', whiteSpace: 'normal', fontSize: '13px', lineHeight: '1.35' });
      note.textContent = 'SVM: OpenCV default people detector, trained on INRIA [Dalal & Triggs, 2005]. ' +
        'Runs in the browser; uploaded photos stay on this computer.';
      layer.appendChild(note);

      const $ = s => side.querySelector(s);
      const thumbs = $('.thumbs'), file = $('input[type=file]'), stat = side.querySelector('.sec:nth-child(3) .stat');
      const [cA, cB] = side.querySelectorAll('.inspect canvas'), ins = $('.ins');
      const st = { view: 'photo', cell: 8, bins: 9, up: 1, thr: 0.3, raw: false };
      let img = null, det = null, glyph = null, runId = 0, fit = null, selBox = -1;

      // ---------- images
      const list = (window.DEMO_IMAGES || []).slice();
      function thumbsUI() {
        thumbs.innerHTML = '';
        list.forEach((im, i) => {
          const t = document.createElement('div');
          t.className = 't' + (img && img.src === im.src ? ' on' : '');
          t.style.backgroundImage = `url(${im.src})`;
          t.title = im.name;
          t.onclick = () => load(im);
          thumbs.appendChild(t);
        });
        const u = document.createElement('div');
        u.className = 't up'; u.innerHTML = 'Upload<br>or drop a photo';
        u.onclick = () => file.click();
        thumbs.appendChild(u);
      }
      function fromFile(f) {
        if (!f || !/^image\//.test(f.type)) return;
        const rd = new FileReader();
        rd.onload = () => { const im = { name: f.name, src: rd.result }; list.push(im); load(im); };
        rd.readAsDataURL(f);
      }
      file.onchange = () => fromFile(file.files[0]);
      view.addEventListener('dragover', e => { e.preventDefault(); view.classList.add('dragover'); });
      view.addEventListener('dragleave', () => view.classList.remove('dragover'));
      view.addEventListener('drop', e => { e.preventDefault(); view.classList.remove('dragover'); fromFile(e.dataTransfer.files[0]); });

      function load(entry) {
        const im = new Image();
        im.onload = () => {
          let w = im.naturalWidth, h = im.naturalHeight;
          const k = Math.min(1, 1280 / Math.max(w, h)); w = Math.round(w * k); h = Math.round(h * k);
          const c = document.createElement('canvas'); c.width = w; c.height = h;
          const x = c.getContext('2d'); x.drawImage(im, 0, 0, w, h);
          img = { src: entry.src, name: entry.name, w, h, canvas: c, px: x.getImageData(0, 0, w, h).data };
          const s = Math.min(VR[2] / w, VR[3] / h);
          fit = { s, x: (VR[2] - w * s) / 2, y: (VR[3] - h * s) / 2 };
          det = null; glyph = null; selBox = -1;
          thumbsUI(); clearInspector(); paint(); runDetect();
        };
        im.src = entry.src;
      }

      // ---------- drawing
      function paint() {
        if (!img) return;
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.fillStyle = '#0f1115'; ctx.fillRect(0, 0, cv.width, cv.height);
        ctx.setTransform(DPR * fit.s, 0, 0, DPR * fit.s, DPR * fit.x, DPR * fit.y);
        if (st.view !== 'photo' && !glyph) glyph = cellGlyphs(img.px, img.w, img.h, st.cell, st.bins);
        if (st.view === 'photo' || st.view === 'both') {
          ctx.imageSmoothingEnabled = true;
          ctx.drawImage(img.canvas, 0, 0);
          if (st.view === 'both') { ctx.fillStyle = 'rgba(0,0,0,.55)'; ctx.fillRect(0, 0, img.w, img.h); }
        }
        if (st.view === 'grad') {
          const p = pct(glyph.mag, 0.99), c = document.createElement('canvas'); c.width = img.w; c.height = img.h;
          const x = c.getContext('2d'), d = x.createImageData(img.w, img.h);
          for (let i = 0; i < img.w * img.h; i++) { const v = Math.min(255, glyph.mag[i] / p * 255); d.data[4 * i] = d.data[4 * i + 1] = d.data[4 * i + 2] = v; d.data[4 * i + 3] = 255; }
          x.putImageData(d, 0, 0); ctx.drawImage(c, 0, 0);
        }
        if (st.view === 'hog' || st.view === 'both') {
          if (st.view === 'hog') { ctx.fillStyle = '#000'; ctx.fillRect(0, 0, img.w, img.h); }
          const { hist, nx, ny } = glyph, nb = st.bins, c = st.cell, p = pct(hist, 0.995);
          ctx.lineCap = 'round';
          ctx.lineWidth = Math.max(0.6, c * 0.09);
          const dirs = Array.from({ length: nb }, (_, j) => { const t = ((j + 0.5) * 180 / nb + 90) * Math.PI / 180; return [Math.cos(t), Math.sin(t)]; });
          // group strokes by brightness level (fast)
          const L = 12, paths = Array.from({ length: L }, () => new Path2D());
          for (let cy = 0; cy < ny; cy++) for (let cx = 0; cx < nx; cx++) {
            const o = (cy * nx + cx) * nb, X = (cx + 0.5) * c, Y = (cy + 0.5) * c, R = c * 0.48;
            for (let j = 0; j < nb; j++) {
              const v = Math.min(1, hist[o + j] / p);
              if (v < 0.06) continue;
              const q = Math.min(L - 1, Math.floor(v * L)), [dx, dy] = dirs[j];
              paths[q].moveTo(X - dx * R, Y - dy * R); paths[q].lineTo(X + dx * R, Y + dy * R);
            }
          }
          paths.forEach((pth, q) => {
            const a = (q + 1) / L;
            ctx.strokeStyle = st.view === 'hog' ? `rgba(255,255,255,${a})` : `rgba(255,170,90,${a})`;
            ctx.stroke(pth);
          });
        }
        drawBoxes();
      }
      const el = H.el;
      function drawBoxes() {
        H.clear(ov);
        if (!det || !img) return;
        const f = st.up, T = b => [fit.x + b.x / f * fit.s, fit.y + b.y / f * fit.s, b.w / f * fit.s, b.h / f * fit.s];
        if (st.raw) det.hits.forEach(b => { const [x, y, w, h] = T(b); el('rect', { x, y, width: w, height: h, fill: 'none', stroke: '#FFB066', 'stroke-width': 1, opacity: 0.55, 'pointer-events': 'none' }, ov); });
        det.keep.forEach((i, n) => {
          const b = det.hits[i], [x, y, w, h] = T(b), on = i === selBox;
          const g = el('g', { style: 'cursor:pointer' }, ov);
          el('rect', { x, y, width: w, height: h, fill: on ? 'rgba(227,108,10,.12)' : 'transparent', stroke: on ? '#FFD23F' : ORANGE, 'stroke-width': on ? 4 : 3 }, g);
          const lab = `f(x) = ${b.s.toFixed(2)}`;
          const lw = 8 + lab.length * 8.2, lx = Math.min(x, VR[2] - lw), ly = y - 22 < 0 ? y : y - 22;
          el('rect', { x: lx, y: ly, width: lw, height: 22, fill: on ? '#FFD23F' : ORANGE }, g);
          H.text(g, lx + 5, ly + 11, lab, { 'text-anchor': 'start', 'font-size': 14, 'font-weight': 700, fill: on ? '#000' : '#fff' });
          g.addEventListener('click', () => inspect(i));
        });
      }
      function clearInspector() {
        [cA, cB].forEach(c => { const x = c.getContext('2d'); x.fillStyle = '#eef1f6'; x.fillRect(0, 0, c.width, c.height); });
        ins.innerHTML = 'Click a detection to see its 64×128 window and HOG.';
      }
      function inspect(i) {
        selBox = i; drawBoxes();
        const b = det.hits[i], f = st.up;
        const c = document.createElement('canvas'); c.width = 64; c.height = 128;
        const x = c.getContext('2d'); x.imageSmoothingEnabled = true;
        x.drawImage(img.canvas, b.x / f, b.y / f, b.w / f, b.h / f, 0, 0, 64, 128);
        const a = cA.getContext('2d'); a.imageSmoothingEnabled = false; a.drawImage(c, 0, 0, 96, 192);
        const px = x.getImageData(0, 0, 64, 128).data, gl = cellGlyphs(px, 64, 128, 8, 9), p = pct(gl.hist, 0.995);
        const g = cB.getContext('2d'); g.fillStyle = '#000'; g.fillRect(0, 0, 96, 192); g.lineCap = 'round';
        for (let cy = 0; cy < 16; cy++) for (let cx = 0; cx < 8; cx++) for (let j = 0; j < 9; j++) {
          const v = Math.min(1, gl.hist[(cy * 8 + cx) * 9 + j] / p); if (v < 0.05) continue;
          const t = ((j + 0.5) * 20 + 90) * Math.PI / 180, X = (cx + 0.5) * 12, Y = (cy + 0.5) * 12, R = 5.8;
          g.strokeStyle = `rgba(255,255,255,${v})`; g.lineWidth = 1.2;
          g.beginPath(); g.moveTo(X - Math.cos(t) * R, Y - Math.sin(t) * R); g.lineTo(X + Math.cos(t) * R, Y + Math.sin(t) * R); g.stroke();
        }
        ins.innerHTML = `<b>f(x) = wᵀx + b = ${b.s.toFixed(3)}</b><br>window ${Math.round(b.w / f)}×${Math.round(b.h / f)} px at (${Math.round(b.x / f)}, ${Math.round(b.y / f)}),<br>resized to 64×128<br><span style="color:#777">left: window, right: cell histograms (8×8, 9 bins)</span>`;
      }

      // ---------- detection
      async function runDetect() {
        if (!img) return;
        const id = ++runId, f = st.up;
        let px = img.px, w = img.w, h = img.h;
        if (f !== 1) { const W2 = Math.round(w * f), H2 = Math.round(h * f); px = OCV.resize(px, w, h, W2, H2); w = W2; h = H2; }
        stat.innerHTML = 'Scanning the image pyramid…';
        const t0 = performance.now();
        const r = await OCV.detectMultiScale(px, w, h, 1.05, async (k, n) => {
          bar.style.width = (100 * k / n) + '%';
          await new Promise(res => setTimeout(res, 0));
          return id === runId;
        });
        if (!r || id !== runId) return;
        bar.style.width = '0';
        det = { hits: r.hits, levels: r.levels, nwin: r.nwin, ms: performance.now() - t0, keep: [] };
        applyNMS();
      }
      function applyNMS() {
        if (!det) return;
        det.keep = OCV.nms(det.hits, st.thr, 0.4);
        selBox = -1; clearInspector();
        stat.innerHTML = `${det.levels} pyramid levels, <b>${det.nwin.toLocaleString('en-US')}</b> windows scored in ${(det.ms / 1000).toFixed(1)} s<br>` +
          `f(x) &gt; 0: <b>${det.hits.length}</b> windows → after NMS (f(x) &gt; ${st.thr.toFixed(2)}, IoU 0.4): <b>${det.keep.length}</b> ${det.keep.length === 1 ? 'person' : 'people'}`;
        drawBoxes();
      }

      // ---------- controls
      side.querySelectorAll('.seg').forEach(seg => seg.addEventListener('click', e => {
        const b = e.target.closest('button'); if (!b) return;
        seg.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
        if (seg.dataset.g === 'view') { st.view = b.dataset.v; paint(); }
        else { st.up = +b.dataset.v; det = null; drawBoxes(); runDetect(); }
      }));
      side.querySelectorAll('input[type=range]').forEach(inp => {
        const show = () => { inp.nextElementSibling.textContent = inp.dataset.k === 'cell' ? inp.value + ' px' : inp.dataset.k === 'thr' ? (+inp.value).toFixed(2) : inp.value; };
        show();
        inp.addEventListener('input', () => {
          show();
          const k = inp.dataset.k;
          if (k === 'thr') { st.thr = +inp.value; applyNMS(); }
          else { st[k] = +inp.value; glyph = null; if (st.view === 'photo') { st.view = 'both'; side.querySelectorAll('[data-g=view] button').forEach(x => x.classList.toggle('on', x.dataset.v === 'both')); } paint(); }
        });
      });
      $('input[data-k=raw]').addEventListener('change', e => { st.raw = e.target.checked; drawBoxes(); });

      // optional start view from the URL (index.html?view=both#19)
      const v0 = H.query.get('view');
      if (v0) { st.view = v0; side.querySelectorAll('[data-g=view] button').forEach(x => x.classList.toggle('on', x.dataset.v === v0)); }
      thumbsUI(); clearInspector();
      this.enter = () => { if (!img && list.length) load(list[0]); };
    },
  };
})();
