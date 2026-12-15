import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { outSize, fmtInt, fmt } from '../core/math.js';
import { text, rr, cmap } from '../core/canvas.js';

const SPECS = {
  lenet: {
    name: 'LeNet-5',
    year: 1998,
    input: { w: 32, h: 32, c: 1 },
    intro: 'Yann LeCun\\u2019s handwritten-digit classifier. 61,706 parameters, trained on 32×32 grayscale digits. It established the conv → pool → conv → pool → dense template that every CNN still follows.',
    layers: [
      { name: 'Input', type: 'in', w: 32, h: 32, c: 1, note: 'Grayscale digit, 32×32. LeNet padded MNIST\\u2019s 28×28 images to 32×32 so the 5×5 kernels could shrink them cleanly.' },
      { name: 'C1 · Conv 5×5', type: 'conv', k: 5, cin: 1, cout: 6, stride: 1, pad: 0, note: 'Six 5×5 filters. Each learns a different low-level stroke detector. 156 parameters.' },
      { name: 'S2 · AvgPool 2×2', type: 'pool', k: 2, stride: 2, note: 'Subsampling. Halves the resolution. In 1998 this layer used a learnable average plus a bias — modern implementations use plain average or max pooling.' },
      { name: 'C3 · Conv 5×5', type: 'conv', k: 5, cin: 6, cout: 16, stride: 1, pad: 0, note: 'Sixteen filters combine the six previous maps into more complex stroke arrangements. 2,416 parameters.' },
      { name: 'S4 · AvgPool 2×2', type: 'pool', k: 2, stride: 2, note: 'Second subsampling. Feature maps are now 5×5 with 16 channels.' },
      { name: 'C5 · Conv 5×5', type: 'conv', k: 5, cin: 16, cout: 120, stride: 1, pad: 0, note: 'A 5×5 kernel on a 5×5 map gives exactly 1×1 — this layer is mathematically a dense layer wearing a convolution costume. 48,120 parameters.' },
      { name: 'F6 · Dense', type: 'fc', cin: 120, cout: 84, note: '84 units. The number was chosen to match the 7×12 bitmap used in the original character-recognition hardware — a historical accident, not a design principle.' },
      { name: 'Output · Dense', type: 'fc', cin: 84, cout: 10, note: 'Ten digits. Originally RBF units; modern versions use softmax.' },
    ],
  },
  alexnet: {
    name: 'AlexNet',
    year: 2012,
    input: { w: 227, h: 227, c: 3 },
    intro: 'Alex Krizhevsky, Ilya Sutskever and Geoffrey Hinton\\u2019s ImageNet winner. 62.4 million parameters, 8 layers, trained on two GTX 580 GPUs for six days. It beat the runner-up by 10.9 percentage points and restarted the deep learning era.',
    layers: [
      { name: 'Input', type: 'in', w: 227, h: 227, c: 3, note: 'RGB image, 227×227. The paper says 224; the 227 figure is what the arithmetic actually requires for the 11×11 stride-4 first layer to produce 55×55.' },
      { name: 'Conv1 · 11×11, 96, s4', type: 'conv', k: 11, cin: 3, cout: 96, stride: 4, pad: 0, note: 'Huge 11×11 kernels with stride 4. Only 34,944 parameters despite the size, because the channel count is still 3. ReLU follows — the first network to make ReLU the default.' },
      { name: 'MaxPool 3×3, s2', type: 'pool', k: 3, stride: 2, note: 'Overlapping pooling (window 3, stride 2) — slightly unusual, and it reduces 55 → 27.' },
      { name: 'Conv2 · 5×5, 256, p2', type: 'conv', k: 5, cin: 96, cout: 256, stride: 1, pad: 2, note: '614,656 parameters. Padding 2 keeps the spatial size at 27.' },
      { name: 'MaxPool 3×3, s2', type: 'pool', k: 3, stride: 2, note: '27 → 13.' },
      { name: 'Conv3 · 3×3, 384, p1', type: 'conv', k: 3, cin: 256, cout: 384, stride: 1, pad: 1, note: '885,120 parameters. Three 3×3 convs in a row with no pooling between them — the first hint that stacking small kernels works well.' },
      { name: 'Conv4 · 3×3, 384, p1', type: 'conv', k: 3, cin: 384, cout: 384, stride: 1, pad: 1, note: '1,327,488 parameters. The largest convolution in the network.' },
      { name: 'Conv5 · 3×3, 256, p1', type: 'conv', k: 3, cin: 384, cout: 256, stride: 1, pad: 1, note: '884,992 parameters. Channels come back down to 256.' },
      { name: 'MaxPool 3×3, s2', type: 'pool', k: 3, stride: 2, note: '13 → 6. Flatten gives 6×6×256 = 9,216 values.' },
      { name: 'FC6 · Dense 4096', type: 'fc', cin: 9216, cout: 4096, note: '37.75 million parameters in one layer — 60% of the entire model. Dropout 0.5 was used here, which is where dropout became famous.' },
      { name: 'FC7 · Dense 4096', type: 'fc', cin: 4096, cout: 4096, note: '16.78 million parameters. Together FC6 and FC7 are 87% of AlexNet.' },
      { name: 'FC8 · Dense 1000', type: 'fc', cin: 4096, cout: 1000, note: '4.1 million parameters. Softmax over the 1,000 ImageNet classes.' },
    ],
  },
};

function build(spec) {
  let w = spec.input.w, h = spec.input.h, c = spec.input.c;
  const out = [];
  out.push({ ...spec.layers[0], w, h, c, params: 0, macs: 0 });
  for (let i = 1; i < spec.layers.length; i++) {
    const L = spec.layers[i];
    if (L.type === 'conv') {
      const ow = outSize(w, L.k, L.stride, L.pad), oh = outSize(h, L.k, L.stride, L.pad);
      const params = L.k * L.k * L.cin * L.cout + L.cout;
      const macs = ow * oh * L.cout * L.k * L.k * L.cin;
      out.push({ ...L, w: ow, h: oh, c: L.cout, params, macs });
      w = ow; h = oh; c = L.cout;
    } else if (L.type === 'pool') {
      const ow = outSize(w, L.k, L.stride, 0), oh = outSize(h, L.k, L.stride, 0);
      out.push({ ...L, w: ow, h: oh, c, params: 0, macs: 0 });
      w = ow; h = oh;
    } else if (L.type === 'fc') {
      const params = L.cin * L.cout + L.cout;
      out.push({ ...L, w: 1, h: 1, c: L.cout, params, macs: L.cin * L.cout });
    }
  }
  return out;
}

const TCOL = { in: '#e9edf5', conv: '#c9f24d', pool: '#5ee0ff', fc: '#a78bfa' };

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = { which: 'lenet', sel: 1, layers: build(SPECS.lenet) };

    const tabBar = ui.tabs([{ label: 'LeNet-5 · 1998', value: 'lenet' }, { label: 'AlexNet · 2012', value: 'alexnet' }], (v) => {
      st.which = v; st.layers = build(SPECS[v]); st.sel = 1; refresh();
    });

    const kpis = ui.kpis([
      { key: 'p', label: 'parameters', tone: 'acid' },
      { key: 'm', label: 'MACs', tone: 'plasma' },
      { key: 'l', label: 'layers', tone: '' },
    ]);
    const detail = ui.h('div', { style: { fontSize: '11.5px', color: '#828d9f', lineHeight: '1.65' } });
    const intro = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' } });

    s.side.append(
      ui.group('Network', tabBar.el),
      ui.group('Scale', kpis.el),
      ui.group('Selected layer', detail),
      ui.group('About', intro)
    );

    // tab bar must live in the main column above the stage for readability
    s.main.insertBefore(tabBar.el, s.main.firstChild);

    function refresh() {
      const L = st.layers[st.sel];
      const spec = SPECS[st.which];
      intro.innerHTML = spec.intro;
      detail.innerHTML = `<b style="color:${TCOL[L.type]}">${L.name}</b><br>
        <span style="font-family:var(--mono);color:#e9edf5">${L.w}×${L.h}×${L.c}</span><br><br>${L.note}
        <br><br><span style="color:#596375">params</span> <b style="font-family:var(--mono)">${fmtInt(L.params)}</b>
        &nbsp;<span style="color:#596375">MACs</span> <b style="font-family:var(--mono)">${fmtInt(L.macs)}</b>`;
      const tp = st.layers.reduce((a, l) => a + l.params, 0);
      const tm = st.layers.reduce((a, l) => a + l.macs, 0);
      kpis.set('p', fmt(tp));
      kpis.set('m', fmt(tm));
      kpis.set('l', st.layers.filter(l => l.type !== 'in').length);
    }

    function hit(x, y) {
      return st.hitboxes ? st.hitboxes.find(b => x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h) : null;
    }
    s.canvas.addEventListener('pointerup', (e) => {
      const r = s.canvas.getBoundingClientRect();
      const b = hit(e.clientX - r.left, e.clientY - r.top);
      if (b) { st.sel = b.idx; refresh(); }
    });

    function draw() {
      const { ctx, w: W, h: H } = s;
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      const n = st.layers.length;
      const gap = Math.min(30, (W - 60) / n);
      const compact = W < 560;
      const startX = (W - gap * (n - 1)) / 2;
      const maxS = Math.max(...st.layers.map(l => Math.max(l.w, l.h)));
      const baseY = compact ? H * 0.52 : H * 0.58;
      st.hitboxes = [];

      // connecting baseline
      ctx.save();
      ctx.strokeStyle = '#1b212c'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(20, baseY); ctx.lineTo(W - 20, baseY); ctx.stroke();
      ctx.restore();

      st.layers.forEach((L, i) => {
        const x = startX + i * gap;
        const rel = Math.sqrt(Math.max(L.w, L.h) / maxS);
        const sz = 18 + 108 * rel;
        const col = TCOL[L.type];
        const sel = i === st.sel;
        const top = baseY - sz;

        // block
        ctx.save();
        const grad = ctx.createLinearGradient(0, top, 0, baseY);
        grad.addColorStop(0, col + (sel ? 'cc' : '55'));
        grad.addColorStop(1, col + (sel ? '33' : '11'));
        ctx.fillStyle = grad;
        rr(ctx, x - Math.max(11, gap * 0.34), top, Math.max(22, gap * 0.68), sz, 5);
        ctx.fill();
        ctx.strokeStyle = sel ? '#e9edf5' : '#2b3340';
        ctx.lineWidth = sel ? 1.6 : 1;
        ctx.stroke();
        if (sel) {
          ctx.shadowColor = col; ctx.shadowBlur = 14;
          ctx.strokeStyle = col; ctx.stroke();
        }
        ctx.restore();

        // channel hint: small ticks
        const ticks = Math.min(6, Math.max(1, Math.round(L.c / 80)));
        for (let t = 0; t < ticks; t++) {
          ctx.save();
          ctx.fillStyle = col; ctx.globalAlpha = 0.35;
          ctx.fillRect(x - Math.max(11, gap * 0.34) + 3 + t * 4, baseY - 6, 2, 4);
          ctx.restore();
        }

        // labels (staggered in two rows on phones so neighbours never collide)
        const short = compact ? L.name.split(' · ')[0].split(' ')[0] : L.name.split(' · ')[0];
        const ly = compact ? baseY + (i % 2 ? 32 : 16) : baseY + 18;
        text(ctx, short, x, ly, { size: compact ? 8.5 : 9, mono: true, color: sel ? '#e9edf5' : '#828d9f', align: 'center' });
        text(ctx, `${L.w}×${L.h}×${L.c}`, x, ly + (compact ? 11 : 13), { size: compact ? 8 : 8.5, mono: true, color: sel ? col : '#596375', align: 'center' });

        st.hitboxes.push({ idx: i, x: x - gap / 2, y: top - 20, w: gap, h: baseY - top + 40 });
      });

      // param bar underneath
      const barY = H - 62;
      const total = st.layers.reduce((a, l) => a + l.params, 0) || 1;
      text(ctx, 'parameter distribution', 20, barY - 12, { size: 9.5, mono: true, color: '#596375' });
      let bx = 20;
      const bw = W - 40;
      st.layers.forEach((L, i) => {
        if (!L.params) return;
        const frac = L.params / total;
        const wpx = Math.max(1.5, frac * bw);
        ctx.save();
        ctx.fillStyle = TCOL[L.type]; ctx.globalAlpha = i === st.sel ? 1 : 0.55;
        ctx.fillRect(bx, barY, wpx, 12);
        ctx.restore();
        if (wpx > 34) text(ctx, Math.round(frac * 100) + '%', bx + wpx / 2, barY + 9, { size: 8.5, mono: true, color: '#0a0d05', align: 'center', alpha: 0.85 });
        bx += wpx;
      });
      ctx.save(); ctx.strokeStyle = '#1d222d'; ctx.strokeRect(20.5, barY + .5, bw, 12); ctx.restore();

      // headline
      text(ctx, SPECS[st.which].name, 20, 26, { size: 14, mono: true, color: '#e9edf5', weight: 600 });
      text(ctx, SPECS[st.which].year + '  ·  ' + fmt(total) + ' parameters', 20, 42, { size: 10.5, mono: true, color: '#596375' });
      text(ctx, 'drag nothing — click a block', W - 20, 26, { size: 9.5, mono: true, color: '#3d4553', align: 'right' });

      // insight callout for the biggest layer
      let big = st.layers[0];
      for (const L of st.layers) if (L.params > big.params) big = L;
      text(ctx, `largest layer: ${big.name.split(' · ')[0]} — ${Math.round((big.params / total) * 100)}% of all weights`,
        W - 20, H - 18, { size: 9.5, mono: true, color: '#ff9d5c', align: 'right' });
    }

    refresh();
    kit.loop(draw);

    section(root, null,
      ui.h('p', { html: 'Two networks, sixteen years apart, sharing one shape. <strong>LeNet-5</strong> proved that gradient-trained convolutions could read handwriting. <strong>AlexNet</strong> proved that the same idea, scaled up on GPUs with ReLU and dropout, could beat everything else on ImageNet. Almost every modern CNN is a descendant of the second.' }),
      ui.h('p', { html: '<strong>Read the parameter bar.</strong> In both networks the convolutions are cheap and the dense layers are enormous. LeNet puts 80% of its 61K parameters in the fully-connected tail. AlexNet puts 87% of its 62M in just two dense layers. This is the single most useful thing to notice: <em>convolutional layers see the whole image but share weights; dense layers see one vector and multiply everything.</em>' }),
      ui.h('p', { html: '<strong>The four changes AlexNet made.</strong> One — ReLU instead of tanh, which trains far faster and does not saturate. Two — dropout in the dense layers to fight overfitting on 60M parameters. Three — data augmentation (crops and horizontal flips) to synthesise more training data. Four — training on two GPUs, which forced the channel split across the two halves of the network. Only the fourth was an accident.' }),
      ui.h('p', { html: '<strong>Why VGG came next.</strong> AlexNet uses 11×11, then 5×5, then 3×3 kernels — an irregular hand-tuned ladder. VGG asked what happens if you use nothing but 3×3 convolutions stacked three deep. The answer was better accuracy with a much simpler, uniform rule, which is why VGG became the standard backbone for transfer learning.' }),
      ui.callout('<b>Exam (Q6).</b> For LeNet-5, memorise the shape ladder 32→28→14→10→5→1 and the total of ~61K parameters. For AlexNet, the three things worth stating are 8 layers, ~62M parameters, and ReLU + dropout + GPU training as the innovations that mattered.')
    );
  },
};
