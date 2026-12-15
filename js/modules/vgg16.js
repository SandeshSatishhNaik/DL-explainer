import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { clamp, fmt, fmtInt, mulberry32, outSize } from '../core/math.js';
import { text, rr, cmap } from '../core/canvas.js';

const VGG = [
  { b: 1, n: 'conv1_1', t: 'conv', k: 3, cin: 3, cout: 64 },
  { b: 1, n: 'conv1_2', t: 'conv', k: 3, cin: 64, cout: 64 },
  { b: 1, n: 'pool1', t: 'pool' },
  { b: 2, n: 'conv2_1', t: 'conv', k: 3, cin: 64, cout: 128 },
  { b: 2, n: 'conv2_2', t: 'conv', k: 3, cin: 128, cout: 128 },
  { b: 2, n: 'pool2', t: 'pool' },
  { b: 3, n: 'conv3_1', t: 'conv', k: 3, cin: 128, cout: 256 },
  { b: 3, n: 'conv3_2', t: 'conv', k: 3, cin: 256, cout: 256 },
  { b: 3, n: 'conv3_3', t: 'conv', k: 3, cin: 256, cout: 256 },
  { b: 3, n: 'pool3', t: 'pool' },
  { b: 4, n: 'conv4_1', t: 'conv', k: 3, cin: 256, cout: 512 },
  { b: 4, n: 'conv4_2', t: 'conv', k: 3, cin: 512, cout: 512 },
  { b: 4, n: 'conv4_3', t: 'conv', k: 3, cin: 512, cout: 512 },
  { b: 4, n: 'pool4', t: 'pool' },
  { b: 5, n: 'conv5_1', t: 'conv', k: 3, cin: 512, cout: 512 },
  { b: 5, n: 'conv5_2', t: 'conv', k: 3, cin: 512, cout: 512 },
  { b: 5, n: 'conv5_3', t: 'conv', k: 3, cin: 512, cout: 512 },
  { b: 5, n: 'pool5', t: 'pool' },
];

function computeModel(inSize) {
  let w = inSize, h = inSize, c = 3;
  const rows = [{ n: 'input', t: 'in', w, h, c, params: 0, macs: 0, b: 0 }];
  for (const L of VGG) {
    if (L.t === 'conv') {
      const ow = outSize(w, L.k, 1, 1), oh = outSize(h, L.k, 1, 1);
      const params = L.k * L.k * L.cin * L.cout + L.cout;
      const macs = ow * oh * L.cout * L.k * L.k * L.cin;
      rows.push({ ...L, w: ow, h: oh, c: L.cout, params, macs });
      w = ow; h = oh; c = L.cout;
    } else {
      const ow = outSize(w, 2, 2, 0), oh = outSize(h, 2, 2, 0);
      rows.push({ ...L, w: ow, h: oh, c, params: 0, macs: 0 });
      w = ow; h = oh;
    }
  }
  const flat = w * h * c;
  rows.push({ n: 'flatten', t: 'flat', w: 1, h: 1, c: flat, params: 0, macs: 0, b: 0 });
  const f = [
    { n: 'fc6', t: 'fc', cin: flat, cout: 4096 },
    { n: 'fc7', t: 'fc', cin: 4096, cout: 4096 },
    { n: 'fc8', t: 'fc', cin: 4096, cout: 1000 },
  ];
  for (const L of f) {
    rows.push({ ...L, w: 1, h: 1, c: L.cout, params: L.cin * L.cout + L.cout, macs: L.cin * L.cout, b: 6 });
  }
  return { rows, flat, inSize, spatial: w };
}

const TYPE_COLOR = { in: '#e9edf5', conv: '#c9f24d', pool: '#5ee0ff', flat: '#596375', fc: '#a78bfa' };

// ---- a real synthetic "photo" for the live feature-map demo ----
function makeScene(size = 32) {
  const c = document.createElement('canvas');
  c.width = size; c.height = size;
  const g = c.getContext('2d');
  const sky = g.createLinearGradient(0, 0, 0, size);
  sky.addColorStop(0, '#20304a');
  sky.addColorStop(0.55, '#4a5f7a');
  sky.addColorStop(1, '#1a2118');
  g.fillStyle = sky; g.fillRect(0, 0, size, size);
  g.fillStyle = '#e8d68a';
  g.beginPath(); g.arc(size * 0.74, size * 0.26, size * 0.13, 0, Math.PI * 2); g.fill();
  g.fillStyle = '#0d1109';
  g.fillRect(0, size * 0.66, size, size * 0.34);
  g.fillStyle = '#6b7f52';
  g.beginPath();
  g.moveTo(size * 0.08, size * 0.70);
  g.lineTo(size * 0.30, size * 0.30);
  g.lineTo(size * 0.52, size * 0.70);
  g.closePath(); g.fill();
  g.fillStyle = '#3f4d30';
  g.beginPath();
  g.moveTo(size * 0.38, size * 0.70);
  g.lineTo(size * 0.62, size * 0.40);
  g.lineTo(size * 0.86, size * 0.70);
  g.closePath(); g.fill();
  const d = g.getImageData(0, 0, size, size).data;
  return { size, px: d, canvas: c };
}

function kernels(cout, cin, seed) {
  const r = mulberry32(seed);
  const K = [];
  for (let o = 0; o < cout; o++) {
    const ch = [];
    for (let c = 0; c < cin; c++) {
      const kind = (o + c) % 5;
      const k = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
      if (kind === 0) { k[0][0] = -1; k[1][0] = -1; k[2][0] = -1; k[0][2] = 1; k[1][2] = 1; k[2][2] = 1; }
      else if (kind === 1) { k[0][0] = 1; k[0][1] = 1; k[0][2] = 1; k[2][0] = -1; k[2][1] = -1; k[2][2] = -1; }
      else if (kind === 2) { k[1][0] = 1; k[1][1] = -2; k[1][2] = 1; }
      else if (kind === 3) { k[0][1] = -1; k[1][0] = -1; k[1][1] = 4; k[1][2] = -1; k[2][1] = -1; }
      else for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) k[a][b] = (r() * 2 - 1);
      ch.push(k);
    }
    K.push(ch);
  }
  return K;
}

function convRGB(scene, K, coutShown) {
  const { size, px } = scene;
  const cin = 3;
  const ow = size, oh = size; // same padding
  const maps = [];
  for (let o = 0; o < K.length; o++) {
    const m = new Float64Array(ow * oh);
    for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) {
      let s = 0;
      for (let c = 0; c < cin; c++) {
        const k = K[o][c];
        for (let ky = 0; ky < 3; ky++) for (let kx = 0; kx < 3; kx++) {
          const iy = y + ky - 1, ix = x + kx - 1;
          if (iy < 0 || iy >= size || ix < 0 || ix >= size) continue;
          s += (px[(iy * size + ix) * 4 + c] / 255) * k[ky][kx];
        }
      }
      m[y * ow + x] = Math.max(0, s);
    }
    maps.push(m);
  }
  return { w: ow, h: oh, maps };
}

function montageCanvas(maps, mw, mh, size = 260) {
  const n = maps.length;
  const cols = Math.ceil(Math.sqrt(n)), rows = Math.ceil(n / cols);
  const c = document.createElement('canvas');
  c.width = size; c.height = size;
  const g = c.getContext('2d');
  g.fillStyle = '#05070a'; g.fillRect(0, 0, size, size);
  const cw = size / cols, chh = size / rows, pad = 2;
  for (let i = 0; i < n; i++) {
    const m = maps[i];
    let mn = Infinity, mx = -Infinity;
    for (let k = 0; k < m.length; k++) { if (m[k] < mn) mn = m[k]; if (m[k] > mx) mx = m[k]; }
    const off = document.createElement('canvas'); off.width = mw; off.height = mh;
    const og = off.getContext('2d');
    const img = og.createImageData(mw, mh);
    for (let k = 0; k < m.length; k++) {
      const t = (m[k] - mn) / (mx - mn || 1);
      const rgb = ramp(t);
      img.data[k * 4] = rgb[0]; img.data[k * 4 + 1] = rgb[1]; img.data[k * 4 + 2] = rgb[2]; img.data[k * 4 + 3] = 255;
    }
    og.putImageData(img, 0, 0);
    g.imageSmoothingEnabled = false;
    g.drawImage(off, (i % cols) * cw + pad, Math.floor(i / cols) * chh + pad, cw - pad * 2, chh - pad * 2);
  }
  return c;
}
function ramp(t) {
  const s = [[8, 10, 14], [30, 52, 62], [70, 130, 120], [170, 220, 140], [235, 250, 210]];
  t = Math.max(0, Math.min(1, t)) * (s.length - 1);
  const i = Math.floor(t), f = t - i;
  const a = s[i], b = s[Math.min(i + 1, s.length - 1)];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = {
      inSize: 224, model: computeModel(224), selBlock: 1, view: 'params',
      tex: null, texKey: '',
    };

    const sizeSel = ui.segmented({
      label: 'input resolution', value: '224',
      options: [{ value: '224', label: '224' }, { value: '192', label: '192' }, { value: '160', label: '160' }, { value: '128', label: '128' }],
      onChange: v => { st.inSize = +v; st.model = computeModel(st.inSize); refresh(); },
    });
    const viewSel = ui.segmented({
      label: 'lower panel', value: 'params',
      options: [{ value: 'params', label: 'Parameters' }, { value: 'features', label: 'Live feature maps' }],
      onChange: v => { st.view = v; },
    });

    const kpis = ui.kpis([
      { key: 'p', label: 'parameters', tone: 'acid' },
      { key: 'm', label: 'MACs', tone: 'plasma' },
      { key: 'f', label: 'flatten', tone: '' },
    ]);
    const detail = ui.h('div', { style: { fontSize: '11.5px', color: '#828d9f', lineHeight: '1.65' } });

    s.side.append(
      ui.group('Configuration', sizeSel.el, viewSel.el),
      ui.group('Totals', kpis.el),
      ui.group('Selected block', detail)
    );

    const BLOCK_NOTES = {
      1: 'Two 3×3 convolutions at full resolution, 64 channels. Learns edges, colour blobs and simple gradients. Memory cost is highest here because the spatial size is largest.',
      2: 'Two convolutions at 128 channels. Combines edges into corners and simple textures. Parameter count jumps to 221K.',
      3: 'Three convolutions at 256 channels. The deepest block, and the point where feature maps stop being human-readable.',
      4: 'Three convolutions at 512 channels. Learns object parts. Together with block 5 this is where transfer learning gets its power.',
      5: 'Three convolutions at 512 channels, now at only 7×7 spatial resolution. Each "pixel" here responds to almost the entire image — this is the semantic layer.',
      6: 'The classifier head. fc6 alone holds 102.8M parameters, about 75% of the entire model.',
    };

    function refresh() {
      const { rows } = st.model;
      const tp = rows.reduce((a, r) => a + r.params, 0);
      const tm = rows.reduce((a, r) => a + r.macs, 0);
      kpis.set('p', fmt(tp));
      kpis.set('m', fmt(tm));
      kpis.set('f', fmtInt(st.model.flat));
      const b = st.selBlock;
      // gather block info
      let note = BLOCK_NOTES[b];
      if (b === 6) {
        const fc = rows.filter(r => r.t === 'fc');
        note += `<br><br><span style="font-family:var(--mono);color:#e9edf5">${fc.map(r => `${r.n}: ${fmtInt(r.params)}`).join('<br>')}</span>`;
      }
      detail.innerHTML = `<b style="color:#c9f24d">${b <= 5 ? 'Block ' + b : 'Classifier head'}</b><br><br>${note}`;
    }

    function blockStats() {
      const { rows } = st.model;
      const out = [];
      for (let b = 1; b <= 5; b++) {
        const rs = rows.filter(r => r.b === b);
        const convs = rs.filter(r => r.t === 'conv');
        out.push({
          b, convs,
          params: rs.reduce((a, r) => a + r.params, 0),
          inShape: convs[0] ? `${convs[0].w}×${convs[0].h}×${convs[0].cin}` : '',
          outShape: rs.length ? `${rs[rs.length - 1].w}×${rs[rs.length - 1].h}×${rs[rs.length - 1].c}` : '',
          ch: convs[0] ? convs[0].cout : 0,
        });
      }
      out.push({
        b: 6, convs: [],
        params: rows.filter(r => r.t === 'fc').reduce((a, r) => a + r.params, 0),
        inShape: `${st.model.flat}`, outShape: '1000', ch: 4096,
      });
      return out;
    }

    function ensureTexture() {
      const key = String(st.inSize) + st.view;
      if (st.view !== 'features') return null;
      if (st.texKey === key && st.tex) return st.tex;
      const scene = makeScene(32);
      const K = kernels(24, 3, 41);
      const conv = convRGB(scene, K);
      st.tex = { montage: montageCanvas(conv.maps, conv.w, conv.h, 300), scene };
      st.texKey = key;
      return st.tex;
    }

    let boxes = [];
    function draw() {
      const { ctx, w: W, h: H } = s;
      const compact = W < 560;
      const wantH = compact ? (st.view === 'params' ? 700 : 620) : null;
      if (compact !== st.tall || (compact && st.wantH !== wantH)) { st.tall = compact; st.wantH = wantH; s.setHeight(wantH); }
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      const cards = blockStats();
      const topH = H * 0.56;
      const padX = 16;
      const gap = 8;
      const cols = compact ? 3 : 6;
      const cw = compact ? (W - padX * 2 - gap * 2) / 3 : (W - padX * 2 - gap * 5) / 6;
      const cardTop0 = compact ? 88 : 54;
      const hgt = compact ? 126 : topH - cardTop0 - 22;
      const rowStride = hgt + 30;

      // title
      text(ctx, 'VGG16', 18, 26, { size: 20, color: '#e9edf5', weight: 660 });
      if (compact) {
        text(ctx, '13 conv + 3 dense · 138M params · ILSVRC 2014 runner-up', 18, 43, { size: 9.5, mono: true, color: '#596375' });
        text(ctx, `${st.inSize}×${st.inSize}×3 in`, W - 18, 26, { size: 10, mono: true, color: '#5ee0ff', align: 'right' });
        text(ctx, `7×7×512 → flatten ${st.model.flat}`, 18, 58, { size: 9.5, mono: true, color: '#596375' });
      } else {
        text(ctx, '13 conv + 3 dense · 138M params · ILSVRC 2014 runner-up, then the standard backbone', 18, 44, { size: 10, mono: true, color: '#596375' });
        text(ctx, `${st.inSize}×${st.inSize}×3 in`, W - 18, 26, { size: 10, mono: true, color: '#5ee0ff', align: 'right' });
        text(ctx, `7×7×512 → flatten ${st.model.flat}`, W - 18, 42, { size: 10, mono: true, color: '#596375', align: 'right' });
      }

      boxes = [];
      cards.forEach((c, i) => {
        const x = padX + (i % cols) * (cw + gap);
        const cardTop = cardTop0 + Math.floor(i / cols) * rowStride;
        const sel = c.b === st.selBlock;
        ctx.save();
        rr(ctx, x, cardTop, cw, hgt, 8);
        ctx.fillStyle = sel ? '#12160f' : '#0e1117';
        ctx.fill();
        ctx.strokeStyle = sel ? '#c9f24d' : '#1d222d';
        ctx.lineWidth = sel ? 1.6 : 1;
        if (sel) { ctx.shadowColor = 'rgba(201,242,77,.5)'; ctx.shadowBlur = 14; }
        ctx.stroke();
        ctx.restore();

        text(ctx, c.b <= 5 ? `BLOCK ${c.b}` : 'HEAD', x + 9, cardTop + 17, {
          size: 8.5, mono: true, color: sel ? '#c9f24d' : '#596375',
        });
        text(ctx, `${c.ch}ch`, x + cw - 9, cardTop + 17, { size: 8.5, mono: true, color: '#3d4553', align: 'right' });

        let ly = cardTop + 36;
        if (c.b <= 5) {
          c.convs.forEach((cv, j) => {
            ctx.save();
            rr(ctx, x + 8, ly - 9, cw - 16, 15, 3);
            ctx.fillStyle = '#171d12'; ctx.fill();
            ctx.strokeStyle = '#2c3a18'; ctx.stroke();
            ctx.restore();
            text(ctx, cv.n, x + 13, ly + 2, { size: 8, mono: true, color: '#a9bd6a' });
            ly += 17;
          });
          ctx.save();
          rr(ctx, x + 8, ly - 9, cw - 16, 14, 3);
          ctx.fillStyle = '#0d1a22'; ctx.fill();
          ctx.strokeStyle = '#1d4152'; ctx.stroke();
          ctx.restore();
          text(ctx, 'maxpool /2', x + 13, ly + 1, { size: 8, mono: true, color: '#5ee0ff' });
          ly += 20;
        } else {
          ['fc6 4096', 'fc7 4096', 'fc8 1000'].forEach(n => {
            ctx.save();
            rr(ctx, x + 8, ly - 9, cw - 16, 15, 3);
            ctx.fillStyle = '#17131f'; ctx.fill();
            ctx.strokeStyle = '#382f52'; ctx.stroke();
            ctx.restore();
            text(ctx, n, x + 13, ly + 2, { size: 8, mono: true, color: '#b6a6e8' });
            ly += 17;
          });
          ly += 4;
        }

        // shapes
        text(ctx, c.inShape, x + 9, cardTop + hgt - 26, { size: 7.5, mono: true, color: '#3d4553' });
        text(ctx, '↓', x + 9, cardTop + hgt - 16, { size: 8, mono: true, color: '#2b3340' });
        text(ctx, c.outShape, x + 9, cardTop + hgt - 5, { size: 7.5, mono: true, color: sel ? '#c9f24d' : '#596375' });

        // param badge
        ctx.save();
        rr(ctx, x + 6, cardTop + hgt + 4, cw - 12, 16, 3);
        ctx.fillStyle = c.b === 6 ? '#1a1208' : '#10141b';
        ctx.fill();
        ctx.strokeStyle = c.b === 6 ? '#4a3220' : '#1d222d';
        ctx.stroke();
        ctx.restore();
        text(ctx, fmt(c.params), x + cw / 2, cardTop + hgt + 15, {
          size: 8, mono: true, color: c.b === 6 ? '#ff9d5c' : '#828d9f', align: 'center',
        });

        boxes.push({ b: c.b, x, y: cardTop, w: cw, h: hgt + 22 });
      });

      // ---------- lower panel ----------
      const ly0 = compact ? cardTop0 + rowStride + hgt + 34 : topH + 26;
      const lh = H - ly0 - 16;

      if (st.view === 'params') {
        const rows = st.model.rows.filter(r => r.params > 0);
        const maxP = Math.max(...rows.map(r => r.params));
        const bx = compact ? 104 : 150, bw = W - bx - 90;
        let y = ly0 + 4;
        const step = Math.min(17, (lh - 10) / rows.length);
        rows.forEach(r => {
          const frac = r.params / maxP;
          const isBig = r.params > 2e7;
          ctx.save();
          ctx.fillStyle = isBig ? '#ff9d5c' : TYPE_COLOR[r.t];
          ctx.globalAlpha = 0.85;
          rr(ctx, bx, y, Math.max(2, bw * frac), step - 4, 2);
          ctx.fill();
          ctx.restore();
          text(ctx, r.n, bx - 10, y + step - 8, { size: 8.5, mono: true, color: '#596375', align: 'right' });
          text(ctx, fmtInt(r.params), bx + Math.max(2, bw * frac) + 8, y + step - 8, { size: 8.5, mono: true, color: isBig ? '#ff9d5c' : '#828d9f' });
          y += step;
        });
        text(ctx, 'fc6 alone is 102.8M — about 75% of all weights in VGG16', W - 18, H - 8, { size: 9.5, mono: true, color: '#ff9d5c', align: 'right' });
      } else {
        const T = ensureTexture();
        if (T) {
          // left: the input scene
          const sc = 132;
          ctx.save();
          ctx.imageSmoothingEnabled = false;
          ctx.drawImage(T.scene.canvas, 24, ly0 + 12, sc, sc);
          ctx.strokeStyle = '#1d222d'; ctx.strokeRect(24.5, ly0 + 12.5, sc, sc);
          ctx.restore();
          text(ctx, 'input 32×32×3', 24, ly0 + 6, { size: 9, mono: true, color: '#5ee0ff' });
          text(ctx, '↓ conv 3×3 × 24', 24, ly0 + sc + 30, { size: 9, mono: true, color: '#596375' });

          const ms = Math.min(lh - 6, W - 24 - sc - 60);
          ctx.save();
          ctx.drawImage(T.montage, 24 + sc + 26, ly0 + 8, ms, ms);
          ctx.strokeStyle = '#1d222d'; ctx.strokeRect(24 + sc + 26.5, ly0 + 8.5, ms, ms);
          ctx.restore();
          text(ctx, '24 real feature maps — computed from the scene on the left, not drawn', 24 + sc + 26, ly0 + 2, { size: 9, mono: true, color: '#c9f24d' });
          text(ctx, 'VGG uses 64 filters in this layer; 24 are shown', 24 + sc + 26, ly0 + 8 + ms + 13, { size: 9, mono: true, color: '#596375' });
        } else {
          text(ctx, 'preparing…', W / 2, ly0 + 40, { size: 11, mono: true, color: '#596375', align: 'center' });
        }
      }

      // annotations on block cards
      text(ctx, 'click a block', W / 2, cardTop0 - 8, { size: 8.5, mono: true, color: '#3d4553', align: 'center' });
    }

    s.canvas.addEventListener('pointerup', (e) => {
      const r = s.canvas.getBoundingClientRect();
      const x = e.clientX - r.left, y = e.clientY - r.top;
      const hit = boxes.find(b => x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h);
      if (hit) { st.selBlock = hit.b; refresh(); }
    });

    refresh();
    kit.loop(draw);

    section(root, null,
      ui.h('p', { html: '<strong>VGG16 is what happens when you make one decision and refuse to revisit it.</strong> The 2014 Oxford team asked: what if every convolution is exactly 3×3, stride 1, same padding, and every pooling is 2×2? The result is sixteen weight layers in five blocks, and a network so uniform you can describe it in one sentence: <em>block one has two convs, every later block has three, and each block ends in a pool.</em>' }),
      ui.formula('params<sub>conv</sub> = k² · C<sub>in</sub> · C<sub>out</sub> + C<sub>out</sub> &nbsp;&nbsp;&nbsp; params<sub>fc</sub> = n<sub>in</sub> · n<sub>out</sub> + n<sub>out</sub> &nbsp;&nbsp;&nbsp; total ≈ 138M'),
      ui.h('p', { html: '<strong>Why two 3×3 convolutions beat one 5×5.</strong> A stack of two 3×3 layers has the same 5×5 receptive field as a single 5×5 layer, but only 2·9 = 18 weights per channel pair instead of 25, and it inserts an extra ReLU between them. Fewer parameters, more non-linearity. Three 3×3 layers give a 7×7 receptive field for 27 weights versus 49. This is the whole justification for the VGG design, and it is a common exam question.' }),
      ui.h('p', { html: '<strong>The parameter shock.</strong> Switch the lower panel to Parameters. The convolutions — for all their visual complexity — total only about 15M weights. The classifier head holds 123M. <em>fc6 by itself is 102.8M parameters</em>, a single 25,088 × 4,096 matrix. That is roughly 75% of the model sitting in one layer that sees a flattened 7×7×512 vector. It is also why later architectures replaced dense heads with global average pooling: a 512-dimensional average needs zero parameters.' }),
      ui.h('p', { html: '<strong>Why VGG16 is still everywhere in transfer learning.</strong> Those 102.8M dense parameters are also its weakness — VGG16 weights are ~528 MB in FP32, ten times ResNet50 for slightly worse accuracy. But its uniform, well-understood feature hierarchy made it the default pretrained backbone for years, and its block structure means you can cut it cleanly: freeze blocks 1–3 and fine-tune 4–5 for a new task with very little data. That is exactly the experiment in the Transfer Learning module.' }),
      ui.callout('<b>Exam (Q15, Q19).</b> Be able to write out all five blocks with shapes: 224→224→112→56→28→14→7, with channels 64, 128, 256, 512, 512. Then state the three facts that earn marks: 13 conv + 3 FC = 16 weight layers; ~138M parameters; and small 3×3 kernels stacked to build large receptive fields cheaply.')
    );
  },
};
