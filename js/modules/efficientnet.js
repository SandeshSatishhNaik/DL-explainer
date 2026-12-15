import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { clamp, fmt, fmtInt } from '../core/math.js';
import { text, rr, cmap } from '../core/canvas.js';

// real published EfficientNet numbers (ImageNet top-1)
const REAL = [
  { n: 'B0', phi: 0, params: 5.3, flops: 0.39, acc: 77.1 },
  { n: 'B1', phi: 1, params: 7.8, flops: 0.60, acc: 79.1 },
  { n: 'B2', phi: 2, params: 9.2, flops: 1.0, acc: 80.1 },
  { n: 'B3', phi: 3, params: 12.0, flops: 1.8, acc: 81.6 },
  { n: 'B4', phi: 4, params: 19.0, flops: 4.2, acc: 82.9 },
  { n: 'B5', phi: 5, params: 30.0, flops: 9.9, acc: 83.6 },
  { n: 'B6', phi: 6, params: 43.0, flops: 19.0, acc: 84.0 },
  { n: 'B7', phi: 7, params: 66.0, flops: 37.0, acc: 84.3 },
];

const ALPHA = 1.2, BETA = 1.1, GAMMA = 1.15;

function accFromParams(p) {
  if (p <= REAL[0].params) return REAL[0].acc;
  for (let i = 1; i < REAL.length; i++) {
    if (p <= REAL[i].params) {
      const a = REAL[i - 1], b = REAL[i];
      const t = (Math.log10(p) - Math.log10(a.params)) / (Math.log10(b.params) - Math.log10(a.params));
      return a.acc + (b.acc - a.acc) * t;
    }
  }
  return REAL[REAL.length - 1].acc;
}

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = { phi: 0, mode: 'compound', grow: 0 };

    const phiS = ui.slider({
      label: 'compound coefficient φ', min: 0, max: 7, step: 1, value: 0,
      format: v => 'B' + v, onInput: v => { st.phi = v; refresh(); },
    });
    const modeSel = ui.segmented({
      label: 'scaling strategy', value: 'compound',
      options: [
        { value: 'compound', label: 'Compound' },
        { value: 'depth', label: 'Depth only' },
        { value: 'width', label: 'Width only' },
        { value: 'res', label: 'Res only' },
      ],
      onChange: v => { st.mode = v; refresh(); },
    });

    const kpis = ui.kpis([
      { key: 'p', label: 'parameters', tone: 'acid' },
      { key: 'f', label: 'FLOPs', tone: 'plasma' },
      { key: 'a', label: 'top-1 (real)', tone: 'ember' },
    ]);
    const noteEl = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' } });

    s.side.append(
      ui.group('Scale', phiS.el, modeSel.el),
      ui.group('Cost', kpis.el),
      ui.group('What this means', noteEl)
    );

    function factors() {
      const d = st.mode === 'compound' || st.mode === 'depth' ? Math.pow(ALPHA, st.phi) : 1;
      const w = st.mode === 'compound' || st.mode === 'width' ? Math.pow(BETA, st.phi) : 1;
      const r = st.mode === 'compound' || st.mode === 'res' ? Math.pow(GAMMA, st.phi) : 1;
      const params = 5.3 * w * w * d;
      const flops = 0.39 * w * w * d * r * r;
      return { d, w, r, params, flops };
    }

    function refresh() {
      const f = factors();
      kpis.set('p', f.params.toFixed(1) + 'M');
      kpis.set('f', f.flops < 1 ? f.flops.toFixed(2) + 'G' : f.flops.toFixed(1) + 'G');
      // real accuracy only valid for the compound ladder
      kpis.set('a', st.mode === 'compound' ? accFromParams(f.params).toFixed(1) + '%' : '—');
      if (st.mode === 'compound') {
        noteEl.innerHTML = st.phi === 0
          ? '<b>B0 is the baseline.</b> Depth 1.0×, width 1.0×, resolution 1.0×. 5.3M parameters for 77.1% top-1 — already strong, because the <em>baseline block</em> (MBConv with squeeze-and-excitation) was itself better than ResNet at equal cost.'
          : `All three dimensions scale together: <b>depth ×${f.d.toFixed(2)}</b>, <b>width ×${f.w.toFixed(2)}</b>, <b>resolution ×${f.r.toFixed(2)}</b>. Because α·β²·γ² ≈ 2, each step of φ roughly doubles the compute, which is what makes B0→B7 a clean ladder of budgets rather than an arbitrary grid.`;
      } else if (st.mode === 'depth') {
        noteEl.innerHTML = '<b style="color:#ff6b8a">Depth only.</b> Stacking more MBConv blocks deepens the network but leaves channels and image size alone. Accuracy saturates quickly — very deep, very thin networks are hard to train and gain little.';
      } else if (st.mode === 'width') {
        noteEl.innerHTML = '<b style="color:#ff6b8a">Width only.</b> More channels per layer. Gains are steady but shallow networks hit a ceiling: extra capacity you cannot exploit with too few layers.';
      } else {
        noteEl.innerHTML = '<b style="color:#ff6b8a">Resolution only.</b> Larger input images. Detail helps, but cost grows quadratically while accuracy gains flatten once the objects in the dataset are already well resolved.';
      }
    }

    function draw(dt) {
      const { ctx, w: W, h: H } = s;
      const compact = W < 560;
      if (compact !== st.tall) { st.tall = compact; s.setHeight(compact ? 650 : null); }
      st.grow = Math.min(1, st.grow + dt * 1.6);
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      const f = factors();
      const leftW = compact ? W : W * 0.52;

      text(ctx, 'EfficientNet — compound scaling', 20, 26, { size: 13, mono: true, color: '#e9edf5' });
      text(ctx, `φ = ${st.phi}`, W - 20, 26, { size: 13, mono: true, color: '#c9f24d', align: 'right', weight: 600 });
      text(ctx, st.mode === 'compound' ? 'depth, width and resolution scale together' : `${st.mode} only — the other two stay at 1.0×`,
        20, 44, { size: 10, mono: true, color: '#596375' });

      // ---------- gauges ----------
      const gx = compact ? 20 : 24, gw = compact ? W - 40 : leftW - 48;
      const gauges = [
        { name: 'depth', label: 'd = α^φ', val: f.d, base: 1, max: Math.pow(ALPHA, 7), color: '#c9f24d', extra: `${Math.round(f.d * 16)} blocks` },
        { name: 'width', label: 'w = β^φ', val: f.w, base: 1, max: Math.pow(BETA, 7), color: '#5ee0ff', extra: `${Math.round(f.w * 32)} channels` },
        { name: 'resolution', label: 'r = γ^φ', val: f.r, base: 1, max: Math.pow(GAMMA, 7), color: '#ff9d5c', extra: `${Math.round(f.r * 224)}px` },
      ];
      let gy = 76;
      gauges.forEach(g => {
        const active = st.mode === 'compound' || st.mode === g.name || (g.name === 'resolution' && st.mode === 'res');
        text(ctx, g.name, gx, gy, { size: 10.5, mono: true, color: active ? '#e9edf5' : '#596375' });
        text(ctx, g.label, gx + 86, gy, { size: 9, mono: true, color: '#3d4553' });
        text(ctx, '×' + g.val.toFixed(2), gx + gw, gy, {
          size: 11.5, mono: true, color: active ? g.color : '#3d4553', align: 'right', weight: 600,
        });

        const by = gy + 9, bh = 9;
        // track
        ctx.save();
        rr(ctx, gx, by, gw, bh, 4);
        ctx.fillStyle = '#12161d'; ctx.fill();
        ctx.restore();
        // base marker at 1.0
        const baseX = gx + (1 / g.max) * gw;
        ctx.save();
        ctx.strokeStyle = '#2b3340'; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(baseX + .5, by - 3); ctx.lineTo(baseX + .5, by + bh + 3); ctx.stroke();
        ctx.restore();
        // fill
        const fillW = Math.max(2, (g.val / g.max) * gw * st.grow);
        ctx.save();
        rr(ctx, gx, by, fillW, bh, 4);
        ctx.fillStyle = active ? g.color : '#242b36';
        ctx.globalAlpha = active ? 0.9 : 1;
        ctx.shadowColor = active ? g.color : 'transparent';
        ctx.shadowBlur = active ? 10 : 0;
        ctx.fill();
        ctx.restore();

        text(ctx, g.extra, gx, by + 24, { size: 9, mono: true, color: active ? '#828d9f' : '#3d4553' });
        gy += 54;
      });

      // ---------- cost block ----------
      const cy0 = gy + 4;
      text(ctx, 'parameters', gx, cy0, { size: 9.5, mono: true, color: '#596375' });
      text(ctx, f.params.toFixed(1) + 'M', gx + 90, cy0, { size: 14, mono: true, color: '#c9f24d', weight: 600 });
      text(ctx, 'FLOPs', gx + gw * 0.55, cy0, { size: 9.5, mono: true, color: '#596375' });
      text(ctx, (f.flops < 1 ? f.flops.toFixed(2) : f.flops.toFixed(1)) + 'G', gx + gw * 0.55 + 52, cy0, { size: 14, mono: true, color: '#5ee0ff', weight: 600 });
      text(ctx, `params ∝ w²·d   ·   FLOPs ∝ w²·d·r²`, gx, cy0 + 20, { size: 9, mono: true, color: '#3d4553' });

      // ---------- real ladder chart ----------
      const cx = compact ? 42 : leftW + 14, cw = compact ? W - cx - 20 : W - cx - 30;
      const cyTop = compact ? 316 : 74, chH = compact ? 280 : H - cyTop - 54;
      if (cw > 90) {
        text(ctx, 'real EfficientNet ladder', cx, cyTop - 10, { size: 9.5, mono: true, color: '#596375' });

        const pMin = Math.log10(4), pMax = Math.log10(90);
        const aMin = 76, aMax = 85.5;
        const PX = p => cx + ((Math.log10(p) - pMin) / (pMax - pMin)) * cw;
        const AY = a => cyTop + chH - ((a - aMin) / (aMax - aMin)) * chH;

        ctx.save();
        ctx.strokeStyle = '#151a23'; ctx.lineWidth = 1;
        for (let a = 77; a <= 85; a += 2) {
          const y = Math.round(AY(a)) + .5;
          ctx.beginPath(); ctx.moveTo(cx, y); ctx.lineTo(cx + cw, y); ctx.stroke();
          text(ctx, a + '%', cx - 6, y + 3, { size: 8, mono: true, color: '#3d4553', align: 'right' });
        }
        [5, 10, 20, 50].forEach(p => {
          const x = Math.round(PX(p)) + .5;
          ctx.beginPath(); ctx.moveTo(x, cyTop); ctx.lineTo(x, cyTop + chH); ctx.stroke();
          text(ctx, p + 'M', x, cyTop + chH + 14, { size: 8, mono: true, color: '#3d4553', align: 'center' });
        });
        ctx.restore();

        // connected ladder
        ctx.save();
        ctx.strokeStyle = 'rgba(201,242,77,.35)'; ctx.lineWidth = 1.4;
        ctx.beginPath();
        REAL.forEach((r, i) => {
          const x = PX(r.params), y = AY(r.acc);
          i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
        });
        ctx.stroke();
        ctx.restore();

        REAL.forEach(r => {
          const x = PX(r.params), y = AY(r.acc);
          const on = r.phi === st.phi && st.mode === 'compound';
          ctx.save();
          ctx.fillStyle = on ? '#c9f24d' : '#4a5d24';
          if (on) { ctx.shadowColor = '#c9f24d'; ctx.shadowBlur = 14; }
          ctx.beginPath(); ctx.arc(x, y, on ? 5.5 : 3.2, 0, Math.PI * 2); ctx.fill();
          ctx.restore();
          text(ctx, r.n, x, y - (on ? 11 : 8), { size: on ? 9 : 7.5, mono: true, color: on ? '#c9f24d' : '#596375', align: 'center' });
        });

        // current marker for non-compound modes
        if (st.mode !== 'compound') {
          const x = PX(clamp(f.params, 4, 90)), y = AY(accFromParams(f.params));
          ctx.save();
          ctx.strokeStyle = '#ff6b8a'; ctx.lineWidth = 1.6; ctx.setLineDash([4, 3]);
          ctx.beginPath(); ctx.arc(x, y, 7, 0, Math.PI * 2); ctx.stroke();
          ctx.restore();
          text(ctx, 'same budget,\nworse accuracy', x, Math.max(cyTop + 14, y - 22), { size: 8, mono: true, color: '#ff6b8a', align: 'center' });
        }

        text(ctx, 'parameters (log)', cx + cw / 2, cyTop + chH + 30, { size: 9, mono: true, color: '#596375', align: 'center' });
      }

      // footnote
      text(ctx, 'α=1.2 · β=1.1 · γ=1.15 with α·β²·γ² ≈ 2, so each φ step roughly doubles the compute', 20, H - 12, { size: 9, mono: true, color: '#3d4553' });
    }

    refresh();
    kit.loop(draw);

    section(root, null,
      ui.formula('depth: d = α<sup>φ</sup> &nbsp;&nbsp; width: w = β<sup>φ</sup> &nbsp;&nbsp; resolution: r = γ<sup>φ</sup> &nbsp;&nbsp; s.t. α·β²·γ² ≈ 2'),
      ui.h('p', { html: 'The EfficientNet question was simple and, until 2019, unanswered: <strong>if you have a fixed compute budget, how should you spend it?</strong> Everyone had an opinion. ResNet went deeper. WideResNet went wider. Some papers raised the input resolution. EfficientNet\'s authors ran the grid of all three and found a clean empirical law: scale all three together in a fixed ratio, and you beat scaling any one of them alone.' }),
      ui.h('p', { html: '<strong>Why the exponents are squared.</strong> Look at the cost formulas in the panel. Parameters grow as <em>w²·d</em> and FLOPs as <em>w²·d·r²</em>. Width and resolution are squared because doubling channels doubles the inputs <em>and</em> outputs of every layer; doubling the image side quadruples the number of output positions. Depth is linear — one more block, one more block of cost. This asymmetry is exactly why naive "just go deeper" scaling wastes budget.' }),
      ui.h('p', { html: '<strong>Read the ladder.</strong> B0 → B7 goes 5.3M to 66M parameters and 0.39 to 37 GFLOPs — nearly 100× compute — for 77.1% to 84.3% top-1. Notice the diminishing returns: the first 27× of compute buys 6.5 accuracy points, the last 4× buys 0.3. Also notice that B0 at 5.3M parameters beats ResNet-50 at 25.6M — the <em>block design</em> (MBConv with depthwise separable convolutions and squeeze-and-excitation) was already a 5× efficiency win before any scaling happened.' }),
      ui.h('p', { html: '<strong>Toggle the strategies to see the argument.</strong> Switch to Depth only and push φ to 7: you spend 3.6× the depth for a thin network that underperforms. Width only gives fatter but shallow. Resolution only wastes FLOPs quadratically. The compound setting reaches the best accuracy at the same cost — that is the paper\'s whole contribution, and it is why "compound scaling" is the phrase to write in an exam.' }),
      ui.callout('<b>Exam (Q13, Q19).</b> Three marks: (1) the three dimensions being scaled — depth, width, input resolution; (2) the compound rule d = α^φ, w = β^φ, r = γ^φ with α·β²·γ² ≈ 2; (3) the result — better accuracy per FLOP than scaling any single dimension, with B0 reaching ResNet-50 accuracy using about a fifth of the parameters.')
    );
  },
};
