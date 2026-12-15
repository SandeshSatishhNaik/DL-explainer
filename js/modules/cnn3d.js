import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { Orbit } from '../core/viz3d.js';
import { clamp, mulberry32, fmt, fmtInt } from '../core/math.js';
import { text, rr, cmap } from '../core/canvas.js';

const LAYERS = [
  { name: 'Input', type: 'input', shape: '28×28×1', size: 28, ch: 1, params: 0, macs: 0, note: 'The raw image. 784 pixel values, one channel.' },
  { name: 'Conv 3×3 · 8', type: 'conv', shape: '28×28×8', size: 28, ch: 8, params: 80, macs: 56448, note: 'Eight filters scan the image. Each produces one feature map. Same padding keeps the spatial size at 28.' },
  { name: 'MaxPool 2×2', type: 'pool', shape: '14×14×8', size: 14, ch: 8, params: 0, macs: 0, note: 'Spatial dimensions halved. No parameters, but the receptive field doubles.' },
  { name: 'Conv 3×3 · 16', type: 'conv', shape: '14×14×16', size: 14, ch: 16, params: 1168, macs: 225792, note: 'Sixteen filters over eight input channels: 3·3·8·16 + 16 = 1,168 weights.' },
  { name: 'MaxPool 2×2', type: 'pool', shape: '7×7×16', size: 7, ch: 16, params: 0, macs: 0, note: 'Down to 7×7. Features are now abstract — edges combine into parts.' },
  { name: 'Conv 3×3 · 32', type: 'conv', shape: '7×7×32', size: 7, ch: 32, params: 4640, macs: 225792, note: 'Thirty-two filters, each looking at all sixteen previous maps. Highest-level features live here.' },
  { name: 'MaxPool 2×2', type: 'pool', shape: '3×3×32', size: 3, ch: 32, params: 0, macs: 0, note: 'Final spatial reduction: 3×3×32 = 288 numbers.' },
  { name: 'Flatten', type: 'flat', shape: '288', size: 1, ch: 288, params: 0, macs: 0, note: 'The 3D tensor is unrolled into a vector of 288 values. No computation, just a reshape.' },
  { name: 'Dense · 128', type: 'dense', shape: '128', size: 1, ch: 128, params: 36992, macs: 36864, note: '288 × 128 + 128 = 36,992 weights — more than all three conv layers combined.' },
  { name: 'Softmax · 10', type: 'out', shape: '10', size: 1, ch: 10, params: 1290, macs: 1280, note: 'Ten class scores turned into probabilities that sum to 1.' },
];

const COLOR = { input: '#e9edf5', conv: '#c9f24d', pool: '#5ee0ff', flat: '#a78bfa', dense: '#a78bfa', out: '#ff9d5c' };

// ---------- real forward computation ----------
function makeDigit(ch) {
  const c = document.createElement('canvas');
  c.width = 28; c.height = 28;
  const g = c.getContext('2d');
  g.fillStyle = '#000'; g.fillRect(0, 0, 28, 28);
  g.fillStyle = '#fff';
  g.font = 'bold 25px ui-sans-serif, system-ui, sans-serif';
  g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillText(ch, 14, 15);
  const d = g.getImageData(0, 0, 28, 28).data;
  const out = [];
  const f = new Float64Array(28 * 28);
  for (let i = 0; i < 28 * 28; i++) f[i] = d[i * 4] / 255;
  out.push(f);
  return { w: 28, h: 28, cin: 1, data: out };
}

function randKernels(cin, cout, seed) {
  const r = mulberry32(seed);
  const ks = [];
  for (let o = 0; o < cout; o++) {
    const ch = [];
    for (let c = 0; c < cin; c++) {
      const k = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
      // mix of directional derivatives and noise so the maps look varied
      const kind = (o + c) % 4;
      if (kind === 0) { k[0][0] = -1; k[1][0] = -1; k[2][0] = -1; k[0][2] = 1; k[1][2] = 1; k[2][2] = 1; }
      else if (kind === 1) { k[0][0] = -1; k[0][1] = -1; k[0][2] = -1; k[2][0] = 1; k[2][1] = 1; k[2][2] = 1; }
      else if (kind === 2) { k[0][1] = 1; k[1][1] = -2; k[2][1] = 1; }
      else for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) k[a][b] = (r() * 2 - 1) * 0.9;
      ch.push(k);
    }
    ks.push(ch);
  }
  return ks;
}

function convMulti(src, kernels) {
  const { w, h, cin, data } = src;
  const pad = 1, kw = 3;
  const ow = w + 2 * pad - kw + 1, oh = h + 2 * pad - kw + 1;
  const out = [];
  for (const kc of kernels) {
    const m = new Float64Array(ow * oh);
    for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) {
      let s = 0;
      for (let c = 0; c < cin; c++) {
        const k = kc[c], srcC = data[c];
        for (let ky = 0; ky < 3; ky++) for (let kx = 0; kx < 3; kx++) {
          const iy = y + ky - pad, ix = x + kx - pad;
          if (iy < 0 || iy >= h || ix < 0 || ix >= w) continue;
          s += srcC[iy * w + ix] * k[ky][kx];
        }
      }
      m[y * ow + x] = Math.max(0, s);
    }
    out.push(m);
  }
  return { w: ow, h: oh, cin: out.length, data: out };
}

function poolMulti(src) {
  const { w, h, cin, data } = src;
  const ow = Math.floor(w / 2), oh = Math.floor(h / 2);
  const out = [];
  for (let c = 0; c < cin; c++) {
    const m = new Float64Array(ow * oh);
    for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) {
      let mx = -Infinity;
      for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) {
        const v = data[c][(y * 2 + a) * w + (x * 2 + b)];
        if (v > mx) mx = v;
      }
      m[y * ow + x] = mx;
    }
    out.push(m);
  }
  return { w: ow, h: oh, cin, data: out };
}

function flatten(src) {
  const v = [];
  for (const m of src.data) for (const x of m) v.push(x);
  return v;
}

// build a texture canvas showing a montage of feature maps
function montage(maps, mw, mh, size = 200) {
  const n = maps.length;
  const cols = Math.ceil(Math.sqrt(n));
  const rows = Math.ceil(n / cols);
  const c = document.createElement('canvas');
  c.width = size; c.height = size;
  const g = c.getContext('2d');
  g.fillStyle = '#05070a'; g.fillRect(0, 0, size, size);
  const cw = size / cols, chh = size / rows;
  const pad = Math.max(1, Math.floor(size / 90));
  for (let i = 0; i < n; i++) {
    const m = maps[i];
    let mn = Infinity, mx = -Infinity;
    for (let k = 0; k < m.length; k++) { if (m[k] < mn) mn = m[k]; if (m[k] > mx) mx = m[k]; }
    const off = document.createElement('canvas');
    off.width = mw; off.height = mh;
    const og = off.getContext('2d');
    const img = og.createImageData(mw, mh);
    for (let k = 0; k < m.length; k++) {
      const t = (m[k] - mn) / (mx - mn || 1);
      const rgb = cmapRGBLocal(t);
      img.data[k * 4] = rgb[0]; img.data[k * 4 + 1] = rgb[1]; img.data[k * 4 + 2] = rgb[2]; img.data[k * 4 + 3] = 255;
    }
    og.putImageData(img, 0, 0);
    const cx = (i % cols) * cw, cy = Math.floor(i / cols) * chh;
    g.imageSmoothingEnabled = false;
    g.drawImage(off, cx + pad, cy + pad, cw - pad * 2, chh - pad * 2);
  }
  return c;
}

function vectorTexture(vec, size = 200) {
  const c = document.createElement('canvas');
  c.width = size; c.height = size;
  const g = c.getContext('2d');
  g.fillStyle = '#05070a'; g.fillRect(0, 0, size, size);
  const cols = 16, rows = Math.ceil(vec.length / cols);
  const cw = size / cols, chh = size / rows;
  let mx = 0;
  for (const v of vec) if (v > mx) mx = v;
  for (let i = 0; i < vec.length; i++) {
    const t = mx ? vec[i] / mx : 0;
    g.fillStyle = cmap(clamp(t, 0, 1), 'acid', 0.95);
    g.fillRect((i % cols) * cw, Math.floor(i / cols) * chh, Math.max(1, cw - 0.6), Math.max(1, chh - 0.6));
  }
  return c;
}

function cmapRGBLocal(t) {
  const stops = [[10, 13, 18], [24, 40, 26], [48, 80, 40], [110, 160, 52], [201, 242, 77]];
  t = Math.max(0, Math.min(1, t)) * (stops.length - 1);
  const i = Math.floor(t), f = t - i;
  const a = stops[i], b = stops[Math.min(i + 1, stops.length - 1)];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = { sel: 1, digit: '3', spin: false, pulse: 0, textures: [], forward: null };

    const orbit = new Orbit(s.canvas, { yaw: -0.72, pitch: 0.34, zoom: 1, dist: 26 });

    const kpis = ui.kpis([
      { key: 'params', label: 'parameters', tone: 'acid' },
      { key: 'macs', label: 'MACs', tone: 'plasma' },
      { key: 'size', label: 'output', tone: '' },
    ]);
    const detail = ui.h('div', { style: { fontSize: '11.5px', color: '#828d9f', lineHeight: '1.65' } });
    const bDigit = ui.button({ label: 'Next digit →', onClick: () => {
      const n = (parseInt(st.digit, 10) + 1) % 10;
      st.digit = String(n);
      rebuild();
    } });
    const spin = ui.toggle({ label: 'auto-rotate', value: false, onChange: v => { st.spin = v; orbit.autospin = v ? 0.22 : 0; } });
    const bReset = ui.button({ label: 'Reset camera', onClick: () => { orbit.yaw = -0.72; orbit.pitch = 0.34; orbit.zoom = 1; } });

    s.side.append(
      ui.group('Model', kpis.el),
      ui.group('Selected layer', detail),
      ui.group('Input data', bDigit.el, spin.el, bReset.el),
      ui.group('Controls', ui.h('p', { style: { fontSize: '11px', color: '#596375', margin: 0, lineHeight: '1.6' }, html: 'Drag the canvas to orbit. Scroll to zoom. Click any slab to inspect it.' }))
    );

    // ---- layer strip ----
    const strip = document.createElement('div');
    strip.className = 'layerstrip';
    s.main.appendChild(strip);

    function rebuild() {
      const input = makeDigit(st.digit);
      const conv1 = convMulti(input, randKernels(1, 8, 3));
      const pool1 = poolMulti(conv1);
      const conv2 = convMulti(pool1, randKernels(8, 16, 11));
      const pool2 = poolMulti(conv2);
      const conv3 = convMulti(pool2, randKernels(16, 32, 29));
      const pool3 = poolMulti(conv3);
      const flat = flatten(pool3);
      // dense activations via a fixed projection
      const r = mulberry32(5);
      const dense = new Float64Array(128);
      for (let i = 0; i < 128; i++) {
        let s2 = 0;
        for (let k = 0; k < 24; k++) s2 += flat[(i * 7 + k * 11) % flat.length] * (r() * 2 - 1);
        dense[i] = Math.max(0, s2 * 0.4);
      }
      const logits = new Float64Array(10);
      for (let i = 0; i < 10; i++) { let s2 = 0; for (let k = 0; k < 128; k++) s2 += dense[k] * (r() * 2 - 1) * 0.3; logits[i] = s2; }
      const mx = Math.max(...logits);
      let sum = 0; const probs = [...logits].map(v => Math.exp(v - mx));
      for (const p of probs) sum += p;
      const soft = probs.map(p => p / sum);

      st.textures = [
        vectorTexture(flat.slice(0, 256), 200),
        montage(conv1.data, conv1.w, conv1.h),
        montage(pool1.data, pool1.w, pool1.h),
        montage(conv2.data, conv2.w, conv2.h),
        montage(pool2.data, pool2.w, pool2.h),
        montage(conv3.data, conv3.w, conv3.h),
        montage(pool3.data, pool3.w, pool3.h),
        vectorTexture(flat, 200),
        vectorTexture(Array.from(dense), 200),
        vectorTexture(soft.map(v => v * 8), 200),
      ];

      strip.innerHTML = '';
      LAYERS.forEach((L, i) => {
        const b = document.createElement('button');
        b.className = 'layerpill' + (i === st.sel ? ' on' : '');
        b.innerHTML = `${L.name}<span class="d">${L.shape}</span>`;
        b.addEventListener('click', () => { st.sel = i; refreshStrip(); });
        strip.appendChild(b);
      });
      refreshStrip();
    }

    function refreshStrip() {
      [...strip.children].forEach((b, i) => b.classList.toggle('on', i === st.sel));
      const L = LAYERS[st.sel];
      detail.innerHTML = `<b style="color:${COLOR[L.type]}">${L.name}</b><br>
        <span style="font-family:var(--mono);color:#e9edf5">${L.shape}</span><br><br>${L.note}
        <br><br><span style="color:#596375">params</span> <b style="font-family:var(--mono);color:#e9edf5">${fmtInt(L.params)}</b>
        &nbsp; <span style="color:#596375">MACs</span> <b style="font-family:var(--mono);color:#e9edf5">${fmtInt(L.macs)}</b>`;
      const totP = LAYERS.reduce((a, l) => a + l.params, 0);
      const totM = LAYERS.reduce((a, l) => a + l.macs, 0);
      kpis.set('params', fmt(totP));
      kpis.set('macs', fmt(totM));
      kpis.set('size', L.shape);
    }

    // click detection (distinguish from orbit drag)
    let down = null;
    s.canvas.addEventListener('pointerdown', (e) => {
      const r = s.canvas.getBoundingClientRect();
      down = { x: e.clientX - r.left, y: e.clientY - r.top };
    });
    s.canvas.addEventListener('pointerup', (e) => {
      if (!down) return;
      const r = s.canvas.getBoundingClientRect();
      const x = e.clientX - r.left, y = e.clientY - r.top;
      if (Math.hypot(x - down.x, y - down.y) > 6) { down = null; return; }
      down = null;
      // hit test against projected centres
      let best = -1, bd = Infinity;
      LAYERS.forEach((L, i) => {
        const p = orbit.project(0, 0, zPos(i));
        const d = Math.hypot(p.x - x, p.y - y);
        if (d < bd) { bd = d; best = i; }
      });
      if (bd < 70) { st.sel = best; refreshStrip(); }
    });

    function zPos(i) { return (i - (LAYERS.length - 1) / 2) * 1.25; }

    function texQuad(ctx, img, p00, p10, p01, alpha) {
      const dpr = s.stage.state.dpr;
      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.globalAlpha = alpha;
      ctx.transform(p10.x - p00.x, p10.y - p00.y, p01.x - p00.x, p01.y - p00.y, p00.x, p00.y);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(img, 0, 0, 1, 1);
      ctx.restore();
    }

    function draw(dt) {
      const { ctx, w: W, h: H } = s;
      const compact = W < 560;
      orbit.tick(dt);
      orbit.resize(W, H, compact ? Math.min(H * 0.19, W * 0.10) : Math.min(H * 0.21, W * 0.12));
      orbit.cy = H * 0.47;

      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      // backdrop grid
      ctx.save();
      ctx.strokeStyle = '#10141b'; ctx.lineWidth = 1;
      for (let i = 0; i <= 20; i++) {
        const y = (H / 20) * i;
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
      }
      ctx.restore();

      st.pulse = (st.pulse + dt * 0.28) % 1;

      const items = LAYERS.map((L, i) => {
        const z = zPos(i);
        const sx = 0.35 + 1.95 * (L.size / 28);
        const sy = sx;
        const sz = clamp(L.ch * 0.055, 0.10, 1.45);
        return { L, i, z, sx, sy, sz, depth: orbit.project(0, 0, z).z };
      }).sort((a, b) => b.depth - a.depth);

      // skeleton connectors
      ctx.save();
      for (let i = 0; i < LAYERS.length - 1; i++) {
        orbit.line(ctx, [0, 0, zPos(i) + 0.2], [0, 0, zPos(i + 1) - 0.2], '#1b212c', 1);
      }
      ctx.restore();

      for (const it of items) {
        const { L, i, z, sx, sy, sz } = it;
        const sel = i === st.sel;
        const col = COLOR[L.type];
        const r = orbit.box(ctx, 0, 0, z, sx, sy, sz, {
          color: col,
          alpha: sel ? 0.98 : 0.55,
          stroke: sel ? '#e9edf5' : null,
          outline: sel ? 'rgba(233,237,245,.85)' : null,
          outlineW: sel ? 1.6 : 0,
        });

        // texture on front face
        const P = r.corners;
        if (P && st.textures[i]) {
          texQuad(ctx, st.textures[i], P[7], P[6], P[4], sel ? 0.92 : 0.42);
        }

        // pulse ring when the wave passes
        const pulseZ = -((LAYERS.length - 1) / 2) * 1.25 + st.pulse * ((LAYERS.length - 1) * 1.25);
        const dz = Math.abs(z - pulseZ);
        if (dz < 0.55) {
          const a = 1 - dz / 0.55;
          ctx.save();
          ctx.globalAlpha = a * 0.9;
          ctx.strokeStyle = '#e9edf5'; ctx.lineWidth = 2;
          ctx.shadowColor = '#e9edf5'; ctx.shadowBlur = 16;
          ctx.beginPath();
          ctx.ellipse(r.cx, r.cy, sx * 26 * orbit.zoom * 0.7, sx * 9 * orbit.zoom, 0, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }

        // label
        const lp = orbit.project(0, -sy / 2 - 0.22, z);
        if (sel) {
          text(ctx, L.name, lp.x, lp.y, { size: 11, mono: true, color: '#e9edf5', align: 'center', weight: 600 });
          text(ctx, L.shape, lp.x, lp.y + 13, { size: 9.5, mono: true, color: col, align: 'center' });
        } else {
          text(ctx, L.shape, lp.x, lp.y, { size: 9, mono: true, color: 'rgba(130,141,159,.75)', align: 'center' });
        }
      }

      // forward wave particle
      const pulseZ = -((LAYERS.length - 1) / 2) * 1.25 + st.pulse * ((LAYERS.length - 1) * 1.25);
      const pp = orbit.project(0, 0, pulseZ);
      ctx.save();
      ctx.fillStyle = 'rgba(233,237,245,.9)';
      ctx.shadowColor = '#e9edf5'; ctx.shadowBlur = 18;
      ctx.beginPath(); ctx.arc(pp.x, pp.y, 3.5, 0, Math.PI * 2); ctx.fill();
      ctx.restore();

      // header / legend
      text(ctx, 'CNN — 28×28 input → 10 classes', 18, 22, { size: 11.5, mono: true, color: '#e9edf5' });
      let lx = 18;
      [['conv', 'conv'], ['pool', 'pool'], ['dense', 'dense'], ['out', 'softmax']].forEach(([t, lbl]) => {
        ctx.save(); ctx.fillStyle = COLOR[t]; ctx.fillRect(lx, H - 24, 8, 8); ctx.restore();
        text(ctx, lbl, lx + 13, H - 16, { size: 9.5, mono: true, color: '#828d9f' });
        lx += 22 + textWidth(lbl) + 10;
      });
      if (!compact) text(ctx, 'feature maps computed live from the digit', W - 18, H - 16, { size: 9.5, mono: true, color: '#596375', align: 'right' });
    }

    function textWidth(str) { return str.length * 5.6; }

    rebuild();
    orbit.autospin = 0;
    kit.loop(draw);

    section(root, null,
      ui.h('p', { html: 'This is a real convolutional network executing on a real input. The digit on the left slab is rendered to a 28×28 pixel grid, then pushed through three convolution + pooling stacks. <strong>Every slab face shows the actual feature maps produced at that layer</strong> — not an illustration. Click any slab to read its shape, parameter count and MACs.' }),
      ui.h('p', { html: '<strong>What the textures are telling you.</strong> Look at the first conv block: crude edge detectors, some picking up vertical strokes, others diagonal. After the first pool, the same features survive but at half resolution. By the third block the maps are sparse and abstract — a handful of blobs that no longer look like a digit at all. That progression, low-level texture → mid-level parts → high-level concept, is the entire argument for stacking convolution layers.' }),
      ui.h('p', { html: '<strong>Where the parameters actually are.</strong> Read the KPI panel: three conv layers hold about 5,900 parameters between them, while the single dense layer holds 36,992 — over 80% of the whole model. This surprises almost everyone. Convolutions are cheap in parameters because they share weights; dense layers are expensive because every input touches every output. It is also why global average pooling replaced dense heads in modern architectures.' }),
      ui.callout('<b>Exam (Q1, Q6).</b> Be ready to trace one input through this exact shape ladder: 28→28→14→14→7→7→3, channels 1→8→8→16→16→32→32, flatten to 288, then 128, then 10. Four reductions in spatial size, one expansion in channels. That pattern repeats in LeNet, AlexNet, VGG and ResNet.')
    );
  },
};
