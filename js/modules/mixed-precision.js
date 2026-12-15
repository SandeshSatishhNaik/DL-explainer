import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { clamp, mulberry32, fmt, fmtInt } from '../core/math.js';
import { text, rr } from '../core/canvas.js';

const FORMATS = [
  { name: 'FP32', bits: 32, sign: 1, exp: 8, man: 23, max: 3.4e38, minN: 1.2e-38, digits: 7.2, col: '#5ee0ff' },
  { name: 'TF32', bits: 32, sign: 1, exp: 8, man: 10, max: 3.4e38, minN: 1.2e-38, digits: 3.0, col: '#828d9f', note: '19 bits used, stored as 32' },
  { name: 'BF16', bits: 16, sign: 1, exp: 8, man: 7, max: 3.4e38, minN: 1.2e-38, digits: 2.4, col: '#c9f24d' },
  { name: 'FP16', bits: 16, sign: 1, exp: 5, man: 10, max: 65504, minN: 6.1e-5, digits: 3.3, col: '#ff9d5c' },
  { name: 'INT8', bits: 8, sign: 0, exp: 0, man: 0, max: 127, minN: 1, digits: 2.0, col: '#a78bfa', note: 'fixed point, scale per tensor' },
];

const FP16_MIN_NORMAL = 6.1e-5;
const FP16_MAX = 65504;

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = {
      params: 1.5e9, scaling: true, scale: 1024, t: 0,
      grads: null,
    };

    // 400 gradient magnitudes, log-normal over ~10 orders of magnitude
    (function makeGrads() {
      const rng = mulberry32(7731);
      const out = [];
      for (let i = 0; i < 400; i++) {
        let u = 0, v = 0;
        while (u === 0) u = rng();
        while (v === 0) v = rng();
        const z = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
        out.push(Math.pow(10, -4.2 + z * 1.9));
      }
      st.grads = out;
    })();

    const pS = ui.slider({
      label: 'model parameters', min: 6, max: 11.5, step: 0.1, value: Math.log10(1.5e9),
      format: v => fmt(Math.pow(10, v)),
      onInput: v => { st.params = Math.pow(10, v); },
    });
    const scaleT = ui.toggle({ label: 'loss scaling (×1024)', value: true, onChange: v => { st.scaling = v; } });
    const scaleS = ui.slider({
      label: 'loss scale S', min: 1, max: 65536, step: 1, value: 1024,
      format: v => v >= 1024 ? (v / 1024).toFixed(0) + 'K' : String(v),
      onInput: v => { st.scale = v; },
    });

    const kpis = ui.kpis([
      { key: 'fp32', label: 'weights FP32', tone: 'plasma' },
      { key: 'fp16', label: 'weights BF16', tone: 'acid' },
      { key: 'under', label: 'grads underflowed', tone: 'rose' },
    ]);
    const noteEl = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' } });

    s.side.append(
      ui.group('Model', pS.el),
      ui.group('Loss scaling', scaleT.el, scaleS.el),
      ui.group('Memory & gradients', kpis.el),
      ui.group('Reading it', noteEl)
    );

    function draw(dt) {
      const { ctx, w: W, h: H } = s;
      st.t += dt;
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      text(ctx, 'Mixed precision', 20, 24, { size: 13, mono: true, color: '#e9edf5' });
      text(ctx, 'same numbers, fewer bits — what each format gives up, and where it breaks',
        20, 42, { size: 9.5, mono: true, color: '#596375' });

      // ---------- bit layouts ----------
      const stripX = 88;
      const stripW = Math.min(W * 0.52, 380);
      const bitsToPx = stripW / 32;
      let y = 74;

      FORMATS.forEach(F => {
        const bw = F.bits * bitsToPx;
        const bh = 17;
        const fw = [F.sign, F.exp, F.man].map(b => b * bitsToPx);

        text(ctx, F.name, 20, y + 13, { size: 10, mono: true, color: F.col, weight: 600 });
        text(ctx, `${F.bits}-bit`, stripX + stripW + 8, y + 13, { size: 8, mono: true, color: '#3d4553' });

        if (F.name === 'INT8') {
          ctx.save();
          rr(ctx, stripX, y, bw, bh, 3);
          ctx.fillStyle = '#a78bfa'; ctx.globalAlpha = 0.55; ctx.fill();
          ctx.restore();
          text(ctx, '8-bit integer', stripX + bw / 2, y + 12, { size: 7.5, mono: true, color: '#0a0d05', align: 'center' });
        } else {
          let x = stripX;
          const fields = [
            { n: F.sign, col: '#ff6b8a' },
            { n: F.exp, col: '#5ee0ff' },
            { n: F.man, col: F.col },
          ];
          fields.forEach(f => {
            if (!f.n) return;
            const w = f.n * bitsToPx;
            ctx.save();
            rr(ctx, x, y, Math.max(1.5, w - 1), bh, 2);
            ctx.fillStyle = f.col;
            ctx.globalAlpha = F.name === 'FP16' ? 0.85 : 0.5;
            ctx.fill();
            ctx.restore();
            if (w > 18) {
              text(ctx, String(f.n), x + w / 2, y + 12, { size: 7.5, mono: true, color: '#0a0d05', align: 'center' });
            }
            x += w;
          });
        }

        // field legend under FP32 only
        if (F === FORMATS[0]) {
          ctx.save();
          ctx.fillStyle = '#ff6b8a'; ctx.fillRect(stripX, y - 8, 8, 3);
          text(ctx, 'sign', stripX + 12, y - 4, { size: 7.5, mono: true, color: '#596375' });
          ctx.fillStyle = '#5ee0ff'; ctx.fillRect(stripX + 46, y - 8, 8, 3);
          text(ctx, 'exponent', stripX + 58, y - 4, { size: 7.5, mono: true, color: '#596375' });
          ctx.fillStyle = '#c9f24d'; ctx.fillRect(stripX + 108, y - 8, 8, 3);
          text(ctx, 'mantissa', stripX + 120, y - 4, { size: 7.5, mono: true, color: '#596375' });
        }

        // numeric properties to the right
        const px2 = stripX + stripW + 46;
        if (W - px2 > 120) {
          const range = F.name === 'INT8' ? '−128 … 127' : `${F.minN.toExponential(1)} … ${F.max.toExponential(1)}`;
          text(ctx, range, px2, y + 8, { size: 8, mono: true, color: '#596375' });
          text(ctx, `${F.digits} decimal digits`, px2, y + 20, { size: 8, mono: true, color: '#3d4553' });
        }

        if (F.note) text(ctx, F.note, stripX, y + bh + 9, { size: 7.5, mono: true, color: '#3d4553' });
        y += F.note ? 40 : 30;
      });

      // ---------- dynamic range bars ----------
      const rY = y + 6;
      text(ctx, 'dynamic range (log scale, 1e−40 … 1e+40)', 20, rY, { size: 9, mono: true, color: '#596375' });
      const rX = 88, rW = Math.min(W * 0.52, 380);
      const LO = -40, HI = 40;
      const RX = v => rX + ((Math.log10(v) - LO) / (HI - LO)) * rW;
      [['FP32', 1.2e-38, 3.4e38, '#5ee0ff'], ['BF16', 1.2e-38, 3.4e38, '#c9f24d'], ['FP16', 6.1e-5, 65504, '#ff9d5c']].forEach(([n, lo, hi, col], i) => {
        const yy = rY + 12 + i * 17;
        ctx.save();
        rr(ctx, rX, yy, rW, 8, 3);
        ctx.fillStyle = '#12161d'; ctx.fill();
        rr(ctx, RX(lo), yy, Math.max(3, RX(hi) - RX(lo)), 8, 3);
        ctx.fillStyle = col; ctx.globalAlpha = 0.8; ctx.fill();
        ctx.restore();
        text(ctx, n, 20, yy + 8, { size: 8, mono: true, color: col });
      });
      const rEndY = rY + 12 + 3 * 17;

      // ---------- memory ----------
      const colW = (W - 60) / 2;
      const my = rEndY + 22;
      if (my + 90 < H) {
        text(ctx, 'memory for the weights', 20, my, { size: 9, mono: true, color: '#596375' });
        const opts = [
          { n: 'FP32', b: 4, col: '#5ee0ff' },
          { n: 'BF16', b: 2, col: '#c9f24d' },
          { n: 'INT8', b: 1, col: '#a78bfa' },
          { n: 'INT4', b: 0.5, col: '#ff9d5c' },
        ];
        const maxB = 4;
        const bwMax = colW - 60;
        opts.forEach((o, i) => {
          const yy = my + 16 + i * 22;
          const bytes = st.params * o.b;
          text(ctx, o.n, 20, yy + 9, { size: 8.5, mono: true, color: o.col });
          ctx.save();
          rr(ctx, 62, yy + 2, bwMax, 11, 3);
          ctx.fillStyle = '#12161d'; ctx.fill();
          rr(ctx, 62, yy + 2, Math.max(2, bwMax * (o.b / maxB)), 11, 3);
          ctx.fillStyle = o.col; ctx.globalAlpha = 0.8; ctx.fill();
          ctx.restore();
          text(ctx, bytes > 1e9 ? (bytes / 1e9).toFixed(1) + ' GB' : (bytes / 1e6).toFixed(1) + ' MB',
            62 + bwMax + 8, yy + 9, { size: 8.5, mono: true, color: '#e9edf5' });
        });
      }

      // ---------- gradient window ----------
      const gx = W * 0.52 + 20;
      const gw = W - gx - 30;
      if (gw > 120) {
        const gy = rEndY + 22;
        text(ctx, 'why loss scaling exists', gx, gy, { size: 9, mono: true, color: '#596375' });

        const plotH = Math.min(86, H - gy - 70);
        if (plotH > 40) {
          const LOg = -10, HIg = 0;
          const GX = v => gx + ((Math.log10(v) - LOg) / (HIg - LOg)) * gw;
          const bins = 40;
          const counts = new Array(bins).fill(0);
          const vals = st.grads.map(g => (st.scaling ? g * st.scale : g));
          vals.forEach(v => {
            const i = Math.floor(((Math.log10(v) - LOg) / (HIg - LOg)) * bins);
            if (i >= 0 && i < bins) counts[i]++;
          });
          const mx = Math.max(...counts, 1);

          counts.forEach((c, i) => {
            const x = gx + (i / bins) * gw;
            const bh = (c / mx) * plotH;
            const belowMin = Math.pow(10, LOg + (i + 0.5) / bins * (HIg - LOg)) < FP16_MIN_NORMAL;
            ctx.save();
            ctx.fillStyle = belowMin ? '#ff6b8a' : '#c9f24d';
            ctx.globalAlpha = belowMin ? 0.5 : 0.75;
            ctx.fillRect(x + 0.5, gy + 14 + plotH - bh, gw / bins - 1, bh);
            ctx.restore();
          });

          const underflowY = gy + 14;
          ctx.save();
          ctx.strokeStyle = '#ff6b8a'; ctx.lineWidth = 1.4; ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.moveTo(GX(FP16_MIN_NORMAL), underflowY);
          ctx.lineTo(GX(FP16_MIN_NORMAL), underflowY + plotH);
          ctx.stroke();
          ctx.strokeStyle = '#ff9d5c';
          ctx.beginPath();
          ctx.moveTo(GX(FP16_MAX), underflowY);
          ctx.lineTo(GX(FP16_MAX), underflowY + plotH);
          ctx.stroke();
          ctx.restore();
          text(ctx, 'FP16 min normal', GX(FP16_MIN_NORMAL), underflowY - 4,
            { size: 7.5, mono: true, color: '#ff6b8a', align: 'center' });
          text(ctx, 'FP16 max', GX(FP16_MAX), underflowY - 4,
            { size: 7.5, mono: true, color: '#ff9d5c', align: 'center' });

          const under = vals.filter(v => v < FP16_MIN_NORMAL).length;
          const over = vals.filter(v => v > FP16_MAX).length;
          text(ctx, `${under} of 400 gradients fall below the FP16 floor → become 0`,
            gx, gy + 14 + plotH + 16, { size: 8.5, mono: true, color: under > 60 ? '#ff6b8a' : '#828d9f' });
          text(ctx, over > 0 ? `${over} overflow above FP16 max → become inf` : 'none overflow',
            gx, gy + 14 + plotH + 29, { size: 8.5, mono: true, color: over > 0 ? '#ff9d5c' : '#3d4553' });

          kpis.set('under', `${under}/400`);
        }
      }

      // reads
      kpis.set('fp32', (st.params * 4 / 1e9).toFixed(1) + ' GB');
      kpis.set('fp16', (st.params * 2 / 1e9).toFixed(1) + ' GB');

      // note
      if (!st.scaling) {
        noteEl.innerHTML = '<b style="color:#ff6b8a">Loss scaling off.</b> Gradients live across ten orders of magnitude, and FP16\'s smallest normal number is 6.1e-5. Everything to the left of the dashed line flushes to zero — those weights silently stop learning. This is not slow or approximate; it is <em>wrong</em>, and it is invisible unless you plot it.';
      } else if (st.scale > 8192) {
        noteEl.innerHTML = '<b style="color:#ff9d5c">Scale too large.</b> Multiplying by S pushes small gradients into FP16\'s representable window, but it also pushes the <em>large</em> ones past 65,504, where they become infinity. That is why real implementations use dynamic loss scaling: start high, and halve S automatically whenever an inf appears.';
      } else {
        noteEl.innerHTML = `<b style="color:#4ade80">Loss scaling on, S = ${st.scale}.</b> Gradients are multiplied by ${st.scale} before the FP16 cast and divided by ${st.scale} after. The whole distribution shifts right into the representable window, so the small gradients survive the cast instead of flushing to zero. The division happens in FP32, so the scale itself never loses precision.`;
      }
    }

    kit.loop(draw);

    section(root, null,
      ui.formula('FP32: 1 + 8 + 23 = 32 &nbsp; FP16: 1 + 5 + 10 = 16 &nbsp; BF16: 1 + 8 + 7 = 16<br>x<sub>fp16</sub> ≈ (−1)<sup>s</sup> · 2<sup>e−15</sup> · (1 + m/1024) &nbsp;&nbsp; x<sub>bf16</sub> ≈ (−1)<sup>s</sup> · 2<sup>e−127</sup> · (1 + m/128)'),
      ui.h('p', { html: 'A floating-point number is three fields: a <strong>sign</strong>, an <strong>exponent</strong> that sets the magnitude range, and a <strong>mantissa</strong> that sets the precision. Every reduced-precision format trades bits between those two. FP16 takes the most from the exponent and keeps a decent mantissa; BF16 does the opposite. That single choice explains everything about when each one breaks.' }),
      ui.h('p', { html: '<strong>FP16: 5 exponent bits, 10 mantissa bits.</strong> Same precision as a 3-decimal-digit number (about 3.3 digits), but the exponent range collapses to roughly 6e-5 … 65,504. Numerically it behaves well in the normal range and fails catastrophically at the edges: small gradients underflow to zero, large activations overflow to infinity. It is fast and well-supported everywhere.' }),
      ui.h('p', { html: '<strong>BF16: 8 exponent bits, 7 mantissa bits.</strong> Identical range to FP32 — the same exponent width — with only 2.4 decimal digits of precision. It cannot represent 1.0001 accurately, but it can represent 1e-30 and 1e30. That makes it a drop-in replacement for FP32 that never needs loss scaling, which is why it won: BF16 is the default on TPUs and on A100-and-later GPUs. The 8-bit exponent is the whole reason.' }),
      ui.h('p', { html: '<strong>What mixed precision actually means.</strong> You do not run everything in half precision. The pattern is: store <em>master weights</em> in FP32, cast to BF16/FP16 for the forward and backward matmuls, accumulate the matrix products in FP32, and apply the optimiser update in FP32. The expensive part — the convolutions and matmuls — runs on the tensor cores at 2–8× throughput, while the numerically delicate parts stay in full precision. Memory for weights halves; activation memory halves too, which is often the bigger win.' }),
      ui.h('p', { html: '<strong>Why INT8 needs a scale.</strong> Integer formats have no exponent at all — the spacing is uniform. So you pick a scale and zero-point per tensor, map [min, max] onto [−128, 127], and accept that everything outside the observed range clips. That is fine for inference, where you can calibrate on real data, and it is how a 2 GB model becomes 500 MB with under 1% accuracy loss.' }),
      ui.callout('<b>Exam (Q28).</b> Define mixed precision: use FP16/BF16 for compute while keeping FP32 master weights and FP32 accumulation. Give the memory numbers — weights halve (or quarter with INT8). Explain loss scaling: FP16\'s minimum normal is 6.1e-5, so small gradients underflow; multiply the loss by S before backward and divide after. Then the key comparison: BF16 has FP32\'s range with less precision and needs no scaling, while FP16 has more precision and a much narrower range and does.')
    );
  },
};
