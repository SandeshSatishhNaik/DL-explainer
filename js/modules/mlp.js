import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { MLP, makeSpiral, makeMoons, makeCircles, makeBlobs, fmt, clamp } from '../core/math.js';
import { text, rr } from '../core/canvas.js';

const SETS = {
  spiral: { name: 'Spirals', make: () => makeSpiral(280, 2, 0.12), classes: 2 },
  moons: { name: 'Two Moons', make: () => makeMoons(280, 0.11), classes: 2 },
  circles: { name: 'Circles', make: () => makeCircles(280, 0.09), classes: 2 },
  blobs: { name: '3 Blobs', make: () => makeBlobs(300, 0.22), classes: 3 },
};
const CLS = ['#c9f24d', '#5ee0ff', '#ff6b8a', '#a78bfa'];
const CLS_RGB = [[201, 242, 77], [94, 224, 255], [255, 107, 138], [167, 139, 250]];

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = {
      set: 'spiral', h1: 12, h2: 12, layers: 2, act: 'relu', lr: 0.09, running: false, view: 'map',
      net: null, data: null, epoch: 0, loss: 0, acc: 0, hist: [], tick: 0,
    };

    const setSel = ui.select({ label: 'dataset', options: Object.entries(SETS).map(([k, v]) => ({ value: k, label: v.name })), value: 'spiral', onChange: v => { st.set = v; reset(); } });
    const laySel = ui.segmented({ label: 'hidden layers', value: '2', options: [{ value: '1', label: '1' }, { value: '2', label: '2' }, { value: '3', label: '3' }], onChange: v => { st.layers = +v; st.h1 = +v === 1 ? 16 : 12; reset(); } });
    const hSlider = ui.slider({ label: 'units per layer', min: 2, max: 24, step: 1, value: 12, format: v => v + '', onInput: v => { st.h1 = st.h2 = v; rebuild(); } });
    const actSel = ui.select({ label: 'activation', options: ['relu', 'tanh', 'sigmoid'], value: 'relu', onChange: v => { st.act = v; rebuild(); } });
    const lrSlider = ui.slider({ label: 'learning rate', min: 0.005, max: 0.5, step: 0.005, value: 0.09, format: v => v.toFixed(3), onInput: v => { st.lr = v; } });
    const viewSeg = ui.segmented({ label: 'view', value: 'map', options: [{ value: 'map', label: 'Boundary' }, { value: 'net', label: '3D network' }], onChange: v => { st.view = v; } });
    const btnRun = ui.button({ label: '▶ Train', variant: '', onClick: () => { st.running = !st.running; btnRun.el.textContent = st.running ? '❚❚ Pause' : '▶ Train'; } });
    const btnReset = ui.button({ label: 'Re-initialise', onClick: reset });
    const bb = ui.toggle({ label: 'show decision boundary', value: true });

    const reads = ui.reads([
      { key: 'ep', label: 'epoch', tone: '' },
      { key: 'loss', label: 'loss (CE)', tone: 'plasma' },
      { key: 'acc', label: 'train accuracy', tone: 'acid' },
      { key: 'par', label: 'parameters', tone: '' },
    ]);

    s.side.append(
      ui.group('Data', setSel.el),
      ui.group('Architecture', laySel.el, hSlider.el, actSel.el, viewSeg.el),
      ui.group('Training', lrSlider.el, btnRun.el, btnReset.el, bb.el),
      ui.group('Live metrics', reads.el),
    );

    function build() {
      const sizes = [2];
      for (let i = 0; i < st.layers; i++) sizes.push(i === 0 ? st.h1 : st.h2);
      sizes.push(SETS[st.set].classes);
      return new MLP(sizes, { act: st.act, seed: 42 });
    }
    function rebuild() { st.net = build(); st.epoch = 0; st.hist = []; }
    function reset() { st.data = SETS[st.set].make(); rebuild(); st.running = false; btnRun.el.textContent = '▶ Train'; }

    function trainStep() {
      const X = st.data.X.map(p => [p[0], p[1]]);
      const Y = st.data.Y.map(c => {
        const v = new Float64Array(st.data.classes); v[c] = 1; return v;
      });
      const idx = X.map((_, i) => i);
      // mini-batch of 32
      for (let b = 0; b < 4; b++) {
        const batchX = [], batchY = [];
        for (let k = 0; k < 32; k++) {
          const j = Math.floor(Math.random() * X.length);
          batchX.push(X[j]); batchY.push(Y[j]);
        }
        st.loss = st.net.trainBatch(batchX, batchY, st.lr, 'adam');
      }
      st.epoch++;
      let correct = 0;
      for (let i = 0; i < X.length; i++) {
        const { A } = st.net.forward(X[i]);
        const out = A[A.length - 1];
        let best = 0; for (let c = 1; c < out.length; c++) if (out[c] > out[best]) best = c;
        if (best === st.data.Y[i]) correct++;
      }
      st.acc = correct / X.length;
      st.hist.push({ e: st.epoch, l: st.loss, a: st.acc });
      if (st.hist.length > 600) st.hist.shift();
    }

    // boundary cache
    let bCache = null, bKey = '';
    function boundary() {
      const key = st.epoch + '|' + st.set + '|' + st.layers + '|' + st.h1;
      if (bKey === key && bCache) return bCache;
      const N = 46;
      const px = new Uint8ClampedArray(N * N * 3);
      for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
        const x = -1.15 + (i + .5) / N * 2.3;
        const y = 1.15 - (j + .5) / N * 2.3;
        const { A } = st.net.forward([x, y]);
        const p = A[A.length - 1];
        let r = 0, g = 0, b = 0;
        for (let c = 0; c < p.length && c < 3; c++) { r += CLS_RGB[c][0] * p[c]; g += CLS_RGB[c][1] * p[c]; b += CLS_RGB[c][2] * p[c]; }
        const o = (j * N + i) * 3;
        px[o] = r; px[o + 1] = g; px[o + 2] = b;
      }
      bCache = { N, px }; bKey = key;
      return bCache;
    }

    const { Orbit, net3d } = kit.viz3d;
    const orbit = new Orbit(s.canvas, { yaw: -0.72, pitch: 0.40, dist: 9, zoom: 1, autospin: 0.2 });

    function drawNet(dt) {
      const { ctx, w: W, h: H } = s;
      orbit.tick(dt);
      orbit.resize(W, H, Math.min(W, H) * 0.315);
      orbit.cy = H * 0.50;
      (kit.bg || kit.canvas.bg)(ctx, W, H);
      orbit.shadow(ctx, 0, -1.02, 0, 1.15, 2.0, 0.4);
      const sample = st.data.X[0];
      const { A } = st.net.forward(sample);
      const sizes = st.net.sizes;
      const colors = sizes.map((_, i) => i === 0 ? '#5ee0ff' : i === sizes.length - 1 ? '#ff9d5c' : '#c9f24d');
      net3d(ctx, orbit, { sizes, W: st.net.W, act: A, colors, radius: 0.72, spacing: 1.35, nodeR: 8.4 });
      text(ctx, `MLP ${sizes.join(' → ')}`, 18, 24, { size: 11, mono: true, color: '#eef1f7', weight: 600 });
      text(ctx, 'drag to orbit  ·  scroll to zoom', W - 18, 24, { size: 9.5, mono: true, color: '#5d6779', align: 'right' });
      // weight legend
      ctx.save();
      ctx.strokeStyle = '#c9f24d'; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(18, H - 20); ctx.lineTo(38, H - 20); ctx.stroke();
      ctx.strokeStyle = '#ff6b8a'; ctx.beginPath(); ctx.moveTo(160, H - 20); ctx.lineTo(180, H - 20); ctx.stroke();
      ctx.restore();
      text(ctx, 'positive weight', 44, H - 16, { size: 9.5, mono: true, color: '#8b95a8' });
      text(ctx, 'negative weight', 186, H - 16, { size: 9.5, mono: true, color: '#8b95a8' });
      text(ctx, `epoch ${st.epoch}`, W - 18, H - 16, { size: 9.5, mono: true, color: '#5d6779', align: 'right' });
      reads.set('ep', st.epoch);
      reads.set('loss', st.loss.toFixed(4));
      reads.set('acc', (st.acc * 100).toFixed(1) + '%');
      reads.set('par', fmt(st.net.paramCount));
    }

    function draw(dt) {
      if (st.running) { trainStep(); }
      if (st.view === 'net') { drawNet(dt); return; }
      const { ctx, w: W, h: H } = s;
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      const pad = 26;
      const sz = Math.min(W - pad * 2, H - pad * 2 - 46);
      const ox = (W - sz) / 2, oy = pad + 8;
      const X = v => ox + ((v + 1.15) / 2.3) * sz;
      const Y = v => oy + sz - ((v + 1.15) / 2.3) * sz;

      // boundary
      if (bb.value) {
        const B = boundary();
        const off = document.createElement('canvas');
        off.width = B.N; off.height = B.N;
        const octx = off.getContext('2d');
        const img = octx.createImageData(B.N, B.N);
        for (let i = 0; i < B.N * B.N; i++) {
          img.data[i * 4] = B.px[i * 3];
          img.data[i * 4 + 1] = B.px[i * 3 + 1];
          img.data[i * 4 + 2] = B.px[i * 3 + 2];
          img.data[i * 4 + 3] = 255;
        }
        octx.putImageData(img, 0, 0);
        ctx.save();
        ctx.globalAlpha = 0.32;
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(off, ox, oy, sz, sz);
        ctx.restore();
      }

      // frame
      ctx.save(); ctx.strokeStyle = '#1d222d'; ctx.lineWidth = 1;
      ctx.strokeRect(ox + .5, oy + .5, sz, sz);
      ctx.strokeStyle = '#161b24';
      for (let i = 1; i < 6; i++) {
        ctx.beginPath(); ctx.moveTo(ox + sz * i / 6, oy); ctx.lineTo(ox + sz * i / 6, oy + sz); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(ox, oy + sz * i / 6); ctx.lineTo(ox + sz, oy + sz * i / 6); ctx.stroke();
      }
      ctx.restore();

      // points
      st.data.X.forEach((p, i) => {
        const c = st.data.Y[i];
        ctx.save();
        ctx.fillStyle = CLS[c];
        ctx.strokeStyle = '#0b0d12'; ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 4.1, 0, Math.PI * 2);
        ctx.fill(); ctx.stroke();
        ctx.restore();
      });

      // network schematic strip at the bottom
      const sy = oy + sz + 22;
      const sizes = st.net.sizes;
      const nx0 = 60, nx1 = W - 60;
      const cols = sizes.map((_, i) => nx0 + (nx1 - nx0) * (i / (sizes.length - 1)));
      sizes.forEach((n, li) => {
        const show = Math.min(n, 8);
        for (let k = 0; k < show; k++) {
          const yy = sy + (k - (show - 1) / 2) * 9;
          ctx.save();
          ctx.fillStyle = li === 0 ? '#5ee0ff' : li === sizes.length - 1 ? '#c9f24d' : '#3d4553';
          ctx.globalAlpha = li === 0 ? 0.7 : 0.85;
          ctx.beginPath(); ctx.arc(cols[li], yy, 2.4, 0, Math.PI * 2); ctx.fill();
          ctx.restore();
        }
        if (n > 8) text(ctx, '⋮', cols[li], sy + 40, { size: 10, color: '#3d4553', align: 'center' });
        text(ctx, n, cols[li], sy + 52, { size: 9, mono: true, color: '#596375', align: 'center' });
      });
      text(ctx, `MLP ${sizes.join(' → ')}`, W / 2, H - 10, { size: 10, mono: true, color: '#596375', align: 'center' });

      // loss sparkline top-right
      if (st.hist.length > 3) {
        const lw = 108, lh = 44, lx = W - lw - 16, ly = 14;
        ctx.save();
        rr(ctx, lx - 6, ly - 6, lw + 12, lh + 12, 6);
        ctx.fillStyle = 'rgba(11,13,18,.82)'; ctx.fill();
        ctx.strokeStyle = '#1d222d'; ctx.stroke();
        ctx.restore();
        const hs = st.hist.slice(-160);
        const mx = Math.max(...hs.map(h => h.l), 0.2);
        ctx.save();
        ctx.strokeStyle = '#5ee0ff'; ctx.lineWidth = 1.4;
        ctx.beginPath();
        hs.forEach((h, i) => {
          const px = lx + (i / Math.max(1, hs.length - 1)) * lw;
          const py = ly + lh - clamp(h.l / mx, 0, 1) * lh;
          i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
        });
        ctx.stroke();
        ctx.restore();
        text(ctx, 'loss', lx, ly - 9, { size: 8.5, mono: true, color: '#596375' });
        text(ctx, st.loss.toFixed(3), lx + lw, ly - 9, { size: 8.5, mono: true, color: '#5ee0ff', align: 'right' });
      }

      reads.set('ep', st.epoch);
      reads.set('loss', st.loss.toFixed(4));
      reads.set('acc', (st.acc * 100).toFixed(1) + '%');
      reads.set('par', fmt(st.net.paramCount));
    }

    reset();
    kit.loop(draw);

    section(root, null,
      ui.h('p', { html: 'This is a <strong>real network being trained right now</strong>. Every frame runs four mini-batches of 32 points through forward and backward passes with Adam, then repaints the decision surface by forwarding a 46×46 grid through the same weights. Nothing is precomputed or faked.' }),
      ui.h('p', { html: '<strong>Try this sequence.</strong> Pick Spiral with 2 layers and 12 units — it will solve it in a few hundred epochs. Then drop to 1 hidden layer with 3 units and watch it fail: spirals are not linearly separable, and a nearly-linear model cannot bend enough. Then add the third layer and it snaps back. That single experiment is the entire argument for depth.' }),
      ui.h('p', { html: '<strong>What to watch in the metrics.</strong> Loss falls first, accuracy follows. If loss keeps dropping while accuracy plateaus, the model is memorising. If both stall high, it is underfitting — add units or layers. If the boundary gets wildly squiggly around individual points, it is overfitting — cut units or add regularisation.' }),
      ui.callout('<b>Exam (Q10, Q12).</b> Q12 is forward vs backward: forward computes <b>ŷ</b> and the loss; backward applies the chain rule to get <b>∂L/∂W</b>; the optimiser then updates <b>W ← W − η∂L/∂W</b>. Notice the network strip at the bottom of the canvas: that is exactly the shape list you should write in the exam.')
    );
  },
};
