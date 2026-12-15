import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { conv2d, clamp, mulberry32 } from '../core/math.js';
import { text, cmap, rr } from '../core/canvas.js';

const KERNELS = {
  'Vertical edges': [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]],
  'Horizontal edges': [[-1, -1, -1], [0, 0, 0], [1, 1, 1]],
  'Sobel X': [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
  'Sobel Y': [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
  'Sharpen': [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
  'Laplacian': [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
  'Blur (box)': [[1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9]],
};

const N = 16;

function presetInput(kind) {
  const a = new Float64Array(N * N);
  const rnd = mulberry32(17);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    let v = 0;
    if (kind === 'edges') v = (x >= 5 && x <= 10 && y >= 5 && y <= 10) ? 0.95 : 0.06;
    else if (kind === 'corner') v = (x >= 8 && y >= 8) ? 0.92 : 0.08;
    else if (kind === 'diagonal') v = Math.abs(x - y) <= 1 ? 0.95 : 0.07;
    else if (kind === 'gradient') v = x / (N - 1);
    else if (kind === 'noise') v = rnd() * 0.85 + 0.08;
    else if (kind === 'circle') {
      const dx = x - 7.5, dy = y - 7.5;
      v = Math.hypot(dx, dy) < 5.4 ? 0.94 : 0.06;
    }
    a[y * N + x] = v;
  }
  return a;
}

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = {
      input: presetInput('circle'), kernName: 'Sobel X', kern: KERNELS['Sobel X'],
      stride: 1, pad: 0, pos: 0, playing: true, speed: 1, acc: 0, hover: null,
    };

    // ---- controls ----
    const inSel = ui.select({
      label: 'input image', value: 'circle',
      options: [
        { value: 'circle', label: 'Circle' }, { value: 'edges', label: 'Square' },
        { value: 'corner', label: 'Corner' }, { value: 'diagonal', label: 'Diagonal' },
        { value: 'gradient', label: 'Gradient' }, { value: 'noise', label: 'Noise' },
        { value: 'blank', label: 'Blank (draw it)' },
      ],
      onChange: v => { st.input = v === 'blank' ? new Float64Array(N * N) : presetInput(v); reset(); },
    });
    const kSel = ui.select({
      label: 'kernel (filter)', value: 'Sobel X',
      options: [...Object.keys(KERNELS), 'Random'],
      onChange: v => {
        if (v === 'Random') {
          const r = mulberry32((Date.now() & 0xffff));
          st.kern = [[0, 0, 0], [0, 0, 0], [0, 0, 0]].map(row => row.map(() => +(r() * 2 - 1).toFixed(2)));
        } else st.kern = KERNELS[v];
        st.kernName = v; reset();
      },
    });
    const stS = ui.segmented({ label: 'stride', value: '1', options: [{ value: '1', label: '1' }, { value: '2', label: '2' }], onChange: v => { st.stride = +v; reset(); } });
    const pdS = ui.segmented({ label: 'padding', value: '0', options: [{ value: '0', label: '0 (valid)' }, { value: '1', label: '1 (same)' }], onChange: v => { st.pad = +v; reset(); } });
    const spS = ui.slider({ label: 'speed', min: 0.25, max: 4, step: 0.25, value: 1, format: v => v.toFixed(2) + '×', onInput: v => { st.speed = v; } });
    const bPlay = ui.button({ label: '❚❚ Pause', variant: '', onClick: () => { st.playing = !st.playing; bPlay.el.textContent = st.playing ? '❚❚ Pause' : '▶ Play'; } });
    const bReplay = ui.button({ label: '↺ Replay', onClick: () => { st.pos = 0; st.playing = true; bPlay.el.textContent = '❚❚ Pause'; } });

    const reads = ui.reads([
      { key: 'shape', label: 'input shape', tone: '' },
      { key: 'out', label: 'output shape', tone: 'acid' },
      { key: 'macs', label: 'multiply-adds', tone: 'plasma' },
      { key: 'calc', label: 'current window', tone: 'ember' },
      { key: 'params', label: 'parameters', tone: '' },
    ]);
    const noteEl = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' }, html: 'The kernel slides across the image. At each stop it multiplies the 3×3 patch element-wise and sums the nine products into one number — that number becomes one pixel of the feature map.' });

    s.side.append(
      ui.group('Input', inSel.el, ui.h('p', { style: { fontSize: '10.5px', color: '#596375', margin: 0 }, html: 'Drag on the image to paint. Shift-drag to erase.' })),
      ui.group('Kernel', kSel.el),
      ui.group('Geometry', stS.el, pdS.el),
      ui.group('Playback', spS.el, bPlay.el, bReplay.el),
      ui.group('Live numbers', reads.el),
      ui.group('What is happening', noteEl)
    );

    function outDims() {
      const outW = Math.floor((N + 2 * st.pad - 3) / st.stride) + 1;
      return { outW, outH: outW };
    }
    let outCache = null;
    function recompute() {
      outCache = conv2d(st.input, N, N, st.kern, { stride: st.stride, pad: st.pad });
    }
    function reset() { st.pos = 0; st.acc = 0; recompute(); }
    reset();

    // ---- painting ----
    const cv = s.canvas;
    let geom = null;
    function paint(e) {
      if (!geom) return;
      const r = cv.getBoundingClientRect();
      const mx = e.clientX - r.left, my = e.clientY - r.top;
      const g = geom;
      const ix = Math.floor((mx - g.px) / g.cs), iy = Math.floor((my - g.py) / g.cs);
      if (ix < 0 || ix >= N || iy < 0 || iy >= N) return;
      const erase = e.shiftKey || e.buttons === 2;
      st.input[iy * N + ix] = erase ? 0 : 1;
      recompute();
    }
    let painting = false;
    cv.addEventListener('pointerdown', (e) => {
      const r = cv.getBoundingClientRect();
      const mx = e.clientX - r.left, my = e.clientY - r.top;
      if (geom && mx > geom.px && mx < geom.px + N * geom.cs && my > geom.py && my < geom.py + N * geom.cs) {
        painting = true; cv.setPointerCapture(e.pointerId); paint(e);
      }
    });
    cv.addEventListener('pointermove', (e) => { if (painting) paint(e); });
    cv.addEventListener('pointerup', (e) => { painting = false; try { cv.releasePointerCapture(e.pointerId); } catch (_) { } });
    cv.addEventListener('contextmenu', (e) => e.preventDefault());

    function draw(dt) {
      const { ctx, w: W, h: H } = s;
      const { outW } = outDims();
      const total = outW * outW;
      if (st.playing && total > 0) {
        st.acc += dt;
        const per = 0.10 / st.speed;
        while (st.acc > per) {
          st.acc -= per;
          if (st.pos < total - 1) st.pos++;
          else { st.playing = false; bPlay.el.textContent = '▶ Play'; break; }
        }
      }
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      const padN = N + 2 * st.pad;
      const cells = padN + 3 + outW;
      const cs = Math.max(7, Math.min(18, (W - 190) / cells));
      const gridH = padN * cs;
      const top = Math.max(66, (H - gridH) / 2 - 12);

      const ix = 42, iy = top;
      const kx = ix + padN * cs + 44, ky = top + (gridH - 3 * cs) / 2;
      const ox = kx + 3 * cs + 44, oy = top;
      geom = { px: ix + st.pad * cs, py: iy + st.pad * cs, cs };

      // ---------- padded input ----------
      for (let y = 0; y < padN; y++) {
        for (let x = 0; x < padN; x++) {
          const rx = x - st.pad, ry = y - st.pad;
          const inside = rx >= 0 && rx < N && ry >= 0 && ry < N;
          const v = inside ? st.input[ry * N + rx] : 0;
          const g = Math.round(v * 245 + 8);
          ctx.fillStyle = inside ? `rgb(${g},${g},${g})` : '#10141a';
          ctx.fillRect(ix + x * cs, iy + y * cs, cs - 1, cs - 1);
        }
      }
      ctx.save();
      ctx.strokeStyle = '#1d222d'; ctx.lineWidth = 1;
      ctx.strokeRect(ix + .5, iy + .5, padN * cs - 1, padN * cs - 1);
      if (st.pad) {
        ctx.strokeStyle = '#2c3a18'; ctx.setLineDash([3, 3]);
        ctx.strokeRect(ix + st.pad * cs + .5, iy + st.pad * cs + .5, N * cs - 1, N * cs - 1);
        ctx.setLineDash([]);
      }
      ctx.restore();
      text(ctx, st.pad ? `padded ${padN}×${padN}` : `input ${N}×${N}`, ix, iy - 10, { size: 9.5, mono: true, color: '#596375' });
      if (st.pad) text(ctx, 'zero padding', ix, iy + padN * cs + 14, { size: 9, mono: true, color: '#3a4a1e' });

      // current window
      const oyy = Math.floor(st.pos / outW), oxx = st.pos % outW;
      const winX = ix + (oxx * st.stride) * cs, winY = iy + (oyy * st.stride) * cs;
      ctx.save();
      ctx.strokeStyle = '#c9f24d'; ctx.lineWidth = 2;
      ctx.shadowColor = '#c9f24d'; ctx.shadowBlur = 12;
      ctx.strokeRect(winX + 1, winY + 1, 3 * cs - 2, 3 * cs - 2);
      ctx.restore();

      // ---------- kernel ----------
      for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) {
        const v = st.kern[j][i];
        const t = clamp((v + 2) / 4, 0, 1);
        ctx.fillStyle = v === 0 ? '#141821' : cmap(t, 'coolwarm', 0.9);
        const x = kx + i * cs, y = ky + j * cs;
        ctx.fillRect(x, y, cs - 1, cs - 1);
        const s2 = String(Math.abs(v) < 0.001 ? '0' : v.toFixed(v % 1 === 0 ? 0 : 2));
        if (cs >= 12) text(ctx, s2, x + cs / 2, y + cs / 2 + 3, { size: Math.min(9, cs * 0.55), mono: true, color: '#e9edf5', align: 'center' });
      }
      ctx.save();
      ctx.strokeStyle = '#2b3340'; ctx.lineWidth = 1; ctx.strokeRect(kx + .5, ky + .5, 3 * cs - 1, 3 * cs - 1);
      ctx.restore();
      text(ctx, '3×3 kernel', kx, ky - 10, { size: 9.5, mono: true, color: '#596375' });

      // ---------- output ----------
      for (let j = 0; j < outW; j++) for (let i = 0; i < outW; i++) {
        const x = ox + i * cs, y = oy + j * cs;
        const idx = j * outW + i;
        if (idx > st.pos) {
          ctx.fillStyle = '#0f1319';
          ctx.fillRect(x, y, cs - 1, cs - 1);
        } else {
          const v = outCache.data[idx];
          const t = clamp(v, -1.6, 1.6);
          const c = t >= 0 ? (t / 1.6) : -(t / 1.6);
          ctx.fillStyle = t >= 0 ? cmap(c, 'acid', 0.28 + 0.7 * c) : cmap(c, 'magma', 0.28 + 0.7 * c);
          ctx.fillRect(x, y, cs - 1, cs - 1);
        }
      }
      ctx.save();
      ctx.strokeStyle = '#1d222d'; ctx.lineWidth = 1;
      ctx.strokeRect(ox + .5, oy + .5, outW * cs - 1, outW * cs - 1);
      ctx.strokeStyle = '#c9f24d'; ctx.globalAlpha = 0.9; ctx.lineWidth = 1.5;
      ctx.strokeRect(ox + oxx * cs + 1, oy + oyy * cs + 1, cs - 2, cs - 2);
      ctx.restore();
      text(ctx, `feature map ${outW}×${outW}`, ox, oy - 10, { size: 9.5, mono: true, color: '#c9f24d' });

      // ---------- arithmetic ----------
      let sum = 0;
      const terms = [];
      for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) {
        const py = oyy * st.stride + j - st.pad, px = oxx * st.stride + i - st.pad;
        const pv = (py >= 0 && py < N && px >= 0 && px < N) ? st.input[py * N + px] : 0;
        const kv = st.kern[j][i];
        sum += pv * kv;
        terms.push(`${(pv * kv).toFixed(2)}`);
      }
      const ay = H - 46;
      ctx.save();
      rr(ctx, 20, ay - 20, W - 40, 42, 8);
      ctx.fillStyle = 'rgba(10,12,17,.9)'; ctx.fill();
      ctx.strokeStyle = '#1d222d'; ctx.stroke();
      ctx.restore();
      const line = `Σ = ${terms.slice(0, 4).join(' + ')} + … = ${sum.toFixed(3)}`;
      text(ctx, line, 34, ay + 5, { size: 11, mono: true, color: '#e9edf5' });
      text(ctx, `→ output[${oyy},${oxx}] = ${sum.toFixed(3)}`, W - 34, ay + 5, { size: 11, mono: true, color: '#c9f24d', align: 'right' });

      // ---------- reads ----------
      reads.set('shape', `16×16×1`);
      reads.set('out', `${outW}×${outW}×1`);
      reads.set('macs', `${(outW * outW * 9).toLocaleString()}`);
      reads.set('calc', sum.toFixed(3));
      reads.set('params', `${9 + 1} (w + b)`);
    }

    kit.onCleanup(() => { });
    kit.loop(draw);

    section(root, null,
      ui.formula('S(i,j) = Σ<sub>m</sub> Σ<sub>n</sub> I(i·s + m − p, j·s + n − p) · K(m,n) &nbsp;&nbsp;&nbsp; out = ⌊(W − K + 2p)/s⌋ + 1'),
      ui.h('p', { html: 'A convolution is a small kernel dragged across an image. At every position it does nine multiplications and adds them into one number. That single number says <em>"how much does this patch look like my kernel?"</em> A vertical-edge kernel returns a large value wherever the image has a vertical edge and near-zero where it is flat.' }),
      ui.h('p', { html: '<strong>Do the experiment properly.</strong> Set the input to Square and the kernel to Sobel X. The feature map lights up only on the left and right walls of the square — the kernel is blind to horizontal edges. Switch to Sobel Y and the highlights jump to the top and bottom walls. That is what your notes mean by "each filter learns a specific feature".' }),
      ui.h('p', { html: '<strong>Watch the shapes change.</strong> Stride 1 with no padding shrinks 16 → 14. Padding 1 restores it to 16 (hence "<em>same</em>" padding). Stride 2 halves it to 8. The formula at the top of this section is the one to memorise — every layer-size calculation in the exam comes from it, including inside VGG16 and ResNet.' }),
      ui.h('p', { html: '<strong>The parameter trick.</strong> This whole layer has 10 parameters: 9 kernel weights plus 1 bias. The same 9 weights are reused at all 196 positions. A fully-connected layer over the same 16×16 input to the same 14×14 output would need 50,176 weights. That reuse is <em>weight sharing</em>, and it is the reason CNNs scale to images at all.' }),
      ui.callout('<b>Exam (Q1).</b> Define convolution, then give the output-size formula with a worked example: 32×32 input, 5×5 kernel, stride 1, no padding → (32 − 5)/1 + 1 = 28, so 28×28. Then state the two properties: parameter sharing and local connectivity.')
    );
  },
};
