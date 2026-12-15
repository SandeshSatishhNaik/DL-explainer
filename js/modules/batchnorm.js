import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { mulberry32, clamp } from '../core/math.js';
import { text, rr } from '../core/canvas.js';

const AC = { acid: '#c9f24d', plasma: '#5ee0ff', rose: '#ff6b8a', ember: '#ff9d5c', violet: '#a78bfa', dim: '#828d9f', dimmer: '#596375', ink: '#e8edf5' };
const N = 300, EPS = 1e-5;

function gauss(rnd) { const u = Math.max(1e-9, rnd()), v = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
// base feature = N(0,1) + 0.5·N(0,1) + 0.9, plus a quadratic n1² term so the distribution is visibly right-skewed
function skewBase(seed) {
  const r = mulberry32(seed), a = new Float64Array(N);
  for (let i = 0; i < N; i++) { const n1 = gauss(r), n2 = gauss(r); a[i] = 0.9 + n1 + 0.5 * n2 + 0.35 * (n1 * n1 - 1); }
  return a;
}
const B1 = skewBase(8);
const FEATS = [
  { name: 'f1', base: B1, shift: 2.0, scale: 1.4 },
  { name: 'f2', base: skewBase(21), shift: -3.6, scale: 0.7 },
  { name: 'f3', base: skewBase(34), shift: 1.8, scale: 2.3 },
  { name: 'f4', base: skewBase(47), shift: 5.2, scale: 0.9 },
];
function stats(z) {
  let m = 0; for (let i = 0; i < z.length; i++) m += z[i]; m /= z.length;
  let v = 0; for (let i = 0; i < z.length; i++) { const d = z[i] - m; v += d * d; } v /= z.length;
  return { mean: m, varr: v, std: Math.sqrt(v) };
}

const note = (html) => ui.h('p', { html, style: { margin: '0', fontSize: '11px', lineHeight: '1.55', color: '#828d9f' } });
const tick = (v, span) => (span < 2 ? v.toFixed(2) : v.toFixed(1));

function tag(ctx, str, cx, topY, color, x0, x1) {
  ctx.save(); ctx.font = '600 9px ui-monospace,Consolas,monospace';
  const tw = ctx.measureText(str).width + 10, left = clamp(cx - tw / 2, x0, Math.max(x0, x1 - tw));
  rr(ctx, left, topY, tw, 13, 4); ctx.fillStyle = 'rgba(11,13,18,.92)'; ctx.fill(); ctx.strokeStyle = '#1d2530'; ctx.lineWidth = 1; ctx.stroke();
  ctx.fillStyle = color; ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic'; ctx.fillText(str, left + 5, topY + 9.5);
  ctx.restore();
}
function formula(ctx, cx, cy, parts) {
  ctx.save(); ctx.font = '500 13px ui-monospace,Consolas,monospace'; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
  const ws = parts.map((p) => ctx.measureText(p[0]).width), total = ws.reduce((a, b) => a + b, 0);
  let x = cx - total / 2;
  parts.forEach((p, i) => { ctx.fillStyle = p[1]; ctx.fillText(p[0], x, cy); x += ws[i]; });
  ctx.restore();
}

function histPanel(ctx, x, y, w, h, vals, stt, o) {
  const stacked = w < 420;
  rr(ctx, x, y, w, h, 10); ctx.fillStyle = '#0e1118'; ctx.fill(); ctx.strokeStyle = '#1a202c'; ctx.lineWidth = 1; ctx.stroke();
  text(ctx, o.title, x + 12, y + 17, { size: stacked ? 10.5 : 11, weight: 600, color: o.color });
  if (stacked) text(ctx, `μ = ${stt.mean.toFixed(3)}   σ = ${stt.std.toFixed(3)}   σ² = ${stt.varr.toFixed(3)}`, x + 12, y + 32, { size: 9.5, mono: true, color: AC.dim });
  else text(ctx, `μ = ${stt.mean.toFixed(3)}   σ = ${stt.std.toFixed(3)}   σ² = ${stt.varr.toFixed(3)}`, x + w - 12, y + 17, { size: 10, mono: true, color: AC.dim, align: 'right' });
  const px = x + 14, pw = w - 28, py = y + (stacked ? 46 : 30), ph = h - (stacked ? 66 : 50), yBase = py + ph;
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < vals.length; i++) { const v = vals[i]; if (v < mn) mn = v; if (v > mx) mx = v; }
  const span = Math.max(1e-6, mx - mn), padv = Math.max(span * 0.07, 0.15), lo = mn - padv, hi = mx + padv;
  const BINS = 28, bwv = (hi - lo) / BINS, dens = new Float64Array(BINS);
  for (let i = 0; i < vals.length; i++) dens[clamp(Math.floor((vals[i] - lo) / bwv), 0, BINS - 1)]++;
  let dmax = 0;
  for (let i = 0; i < BINS; i++) { dens[i] /= vals.length * bwv; if (dens[i] > dmax) dmax = dens[i]; }
  const X = (v) => px + ((v - lo) / (hi - lo)) * pw, Y = (d) => yBase - clamp(d / (dmax * 1.25), 0, 1) * ph;
  ctx.save(); ctx.globalAlpha = 0.62; ctx.fillStyle = o.color;
  const barW = pw / BINS;
  for (let i = 0; i < BINS; i++) if (dens[i] > 0) { const topY = Y(dens[i]); rr(ctx, px + i * barW + 0.5, topY, Math.max(1, barW - 1), yBase - topY, Math.min(2, barW / 2)); ctx.fill(); }
  ctx.restore();
  ctx.save(); ctx.strokeStyle = '#273040'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(px, yBase + 0.5); ctx.lineTo(px + pw, yBase + 0.5); ctx.stroke(); ctx.restore();
  // mean and ±σ markers
  const xm = X(stt.mean), xs = (stt.std / (hi - lo)) * pw;
  ctx.save();
  ctx.setLineDash([4, 4]); ctx.strokeStyle = '#9aa5b6'; ctx.globalAlpha = 0.8; ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.moveTo(xm - xs, py + 2); ctx.lineTo(xm - xs, yBase); ctx.moveTo(xm + xs, py + 2); ctx.lineTo(xm + xs, yBase); ctx.stroke();
  ctx.setLineDash([]); ctx.globalAlpha = 1; ctx.strokeStyle = '#f4f7ff'; ctx.lineWidth = 1.8;
  ctx.beginPath(); ctx.moveTo(xm, py + 2); ctx.lineTo(xm, yBase); ctx.stroke();
  ctx.strokeStyle = '#9aa5b6'; ctx.lineWidth = 1.2; const by = py + 22;
  ctx.beginPath(); ctx.moveTo(xm - xs, by - 4); ctx.lineTo(xm - xs, by); ctx.lineTo(xm + xs, by); ctx.lineTo(xm + xs, by - 4); ctx.stroke();
  ctx.restore();
  tag(ctx, 'μ', xm, py + 1, '#f4f7ff', px, px + pw);
  tag(ctx, `μ ± σ = ${stt.mean.toFixed(2)} ± ${stt.std.toFixed(2)}`, xm, py + 16, '#c3cad6', px, px + pw);
  // x ticks
  const ly = yBase + 12;
  text(ctx, tick(lo, span), px, ly, { size: 8.5, mono: true, color: AC.dimmer });
  text(ctx, tick((lo + hi) / 2, span), px + pw / 2, ly, { size: 8.5, mono: true, color: AC.dimmer, align: 'center' });
  text(ctx, tick(hi, span), px + pw, ly, { size: 8.5, mono: true, color: AC.dimmer, align: 'right' });
}

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = { shift: 2.0, scale: 1.4, gamma: 1.0, beta: 0.0 };

    const slShift = ui.slider({ label: 'input shift — adds a constant', min: -6, max: 6, step: 0.1, value: st.shift, format: (v) => v.toFixed(1), onInput: (v) => { st.shift = v; } });
    const slScale = ui.slider({ label: 'input scale — multiplies spread', min: 0.3, max: 3, step: 0.05, value: st.scale, format: (v) => v.toFixed(2), onInput: (v) => { st.scale = v; } });
    const slG = ui.slider({ label: 'γ — learnable scale', min: 0, max: 2, step: 0.05, value: st.gamma, format: (v) => v.toFixed(2), onInput: (v) => { st.gamma = v; } });
    const slB = ui.slider({ label: 'β — learnable shift', min: -2, max: 2, step: 0.05, value: st.beta, format: (v) => v.toFixed(2), onInput: (v) => { st.beta = v; } });
    const rd = ui.reads([
      { key: 'mu', label: 'batch mean μ', tone: 'plasma' },
      { key: 'sd', label: 'batch std σ', tone: 'rose' },
      { key: 'va', label: 'batch variance σ²', tone: 'ember' },
      { key: 'eps', label: 'epsilon ε (fixed)', tone: '' },
      { key: 'g', label: 'gamma γ', tone: 'acid' },
      { key: 'b', label: 'beta β', tone: 'acid' },
      { key: 'om', label: 'output mean (measured)', tone: 'acid' },
      { key: 'os', label: 'output std (measured)', tone: 'acid' },
    ]);
    s.side.append(
      ui.group('Input distribution (covariate shift)', slShift.el, slScale.el, note('z = scale · base + shift. This is the shift BN is meant to absorb.')),
      ui.group('Learnable scale & shift', slG.el, slB.el, note('γ and β are trained by backprop. γ = 1, β = 0 at initialisation gives pure normalisation; other values let the layer restore any mean and spread it needs.')),
      ui.group('Measured · batch statistics', rd.el),
    );
    rd.set('eps', '1e-5');

    kit.loop(() => {
      const ctx = s.ctx, W = s.w, H = s.h;
      const compact = W < 560;
      if (compact !== st.tall) { st.tall = compact; s.setHeight(compact ? 520 : null); }
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }
      const pad = clamp(Math.min(W, H) * 0.045, 14, 24);
      // raw pre-activations for 4 features (feature 1 follows the shift / scale sliders)
      const raws = FEATS.map((F, k) => {
        const sh = k === 0 ? st.shift : F.shift, sc = k === 0 ? st.scale : F.scale, a = new Float64Array(N);
        for (let i = 0; i < N; i++) a[i] = sc * F.base[i] + sh;
        return a;
      });
      const z = raws[0], sRaw = stats(z), den = Math.sqrt(sRaw.varr + EPS), hat = new Float64Array(N);
      for (let i = 0; i < N; i++) hat[i] = st.gamma * (z[i] - sRaw.mean) / den + st.beta;
      const sHat = stats(hat);

      // header
      if (compact) {
        text(ctx, 'Batch Normalization — one feature, 300 samples', pad, pad + 13, { size: 12.5, weight: 600, color: AC.ink });
        text(ctx, 'train mode · batch statistics', pad, pad + 28, { size: 9.5, mono: true, color: AC.dim });
        text(ctx, 'Drag shift or scale: raw z moves — normalised ẑ stays put.', pad, pad + 43, { size: 9.5, mono: true, color: AC.dim });
      } else {
        text(ctx, 'Batch Normalization — one feature, 300 samples', pad, pad + 13, { size: 13, weight: 600, color: AC.ink });
        text(ctx, 'train mode · batch statistics', W - pad, pad + 13, { size: 9.5, mono: true, color: AC.dim, align: 'right' });
        text(ctx, 'Drag shift or scale: raw z moves — normalised ẑ stays put.', pad, pad + 31, { size: 10, mono: true, color: AC.dim });
      }

      const top = pad + (compact ? 56 : 44), bot = H - pad, featH = compact ? 132 : clamp(H * 0.18, 64, 96), formH = 42;
      const histH = Math.max(40, (bot - top - featH - formH - 8) / 2);
      histPanel(ctx, pad, top, W - 2 * pad, histH, z, sRaw, { title: 'Raw pre-activation z — before BN', color: AC.rose });
      const fy = top + histH + formH / 2;
      ctx.save(); ctx.fillStyle = 'rgba(17,21,29,.7)'; ctx.fillRect(pad, fy - formH / 2 + 2, W - 2 * pad, formH - 4); ctx.restore();
      formula(ctx, W / 2, fy - 5, [['ẑ = ', AC.ink], ['γ', AC.acid], [' · (z − μ) / √(σ² + ε) + ', AC.ink], ['β', AC.acid]]);
      text(ctx, 'μ, σ² are computed from the batch  ·  γ, β are learned (γ = 1, β = 0 at init)', W / 2, fy + 12, { size: 9, color: AC.dimmer, align: 'center' });
      const ny = top + histH + formH;
      histPanel(ctx, pad, ny, W - 2 * pad, histH, hat, sHat, { title: 'Normalised ẑ = γ·(z − μ)/√(σ² + ε) + β — after BN', color: AC.acid });

      // per-feature strip
      const y = bot - featH, cellsW = compact ? W - 2 * pad - 16 - 18 : W - 2 * pad - 20 - 24, cw = cellsW / 4;
      const cy0 = compact ? y + 32 : y + 20, ch = compact ? 0 : featH - 26;
      rr(ctx, pad, y, W - 2 * pad, featH, 10); ctx.fillStyle = '#0e1118'; ctx.fill(); ctx.strokeStyle = '#1a202c'; ctx.lineWidth = 1; ctx.stroke();
      text(ctx, 'Per-feature view · same layer, 4 features', pad + 10, y + 14, { size: 10, weight: 600, color: AC.ink });
      if (compact) text(ctx, 'each feature uses its own μ, σ · rose = raw z, acid = ẑ', pad + 10, y + 27, { size: 8.5, color: AC.dim });
      else text(ctx, 'each feature uses its own μ, σ · raw z (rose, top) → ẑ (acid, bottom)', W - pad - 10, y + 13, { size: 8.5, color: AC.dim, align: 'right' });
      for (let k = 0; k < 4; k++) {
        const fx = compact ? pad + 8 + k * (cw + 6) : pad + 10 + k * (cw + 8), rv = raws[k], sR = stats(rv), dR = Math.sqrt(sR.varr + EPS), hv = new Float64Array(N);
        for (let i = 0; i < N; i++) hv[i] = st.gamma * (rv[i] - sR.mean) / dR + st.beta;
        const sH = stats(hv);
        if (compact) {
          text(ctx, FEATS[k].name, fx, cy0 + 8, { size: 9.5, weight: 600, color: AC.ink });
          text(ctx, `μ ${sR.mean.toFixed(1)} σ ${sR.std.toFixed(1)}`, fx, cy0 + 19, { size: 7.5, mono: true, color: AC.rose });
          text(ctx, `→ ${sH.mean.toFixed(1)}, ${sH.std.toFixed(1)}`, fx, cy0 + 29, { size: 7.5, mono: true, color: AC.acid });
        } else {
          text(ctx, FEATS[k].name, fx, cy0 + 8, { size: 10, weight: 600, color: AC.ink });
          text(ctx, `μ ${sR.mean.toFixed(1)} σ ${sR.std.toFixed(1)} → ${sH.mean.toFixed(1)}, ${sH.std.toFixed(1)}`, fx + 18, cy0 + 8, { size: 8, mono: true, color: AC.dim });
        }
        let mn = Infinity, mx = -Infinity;
        for (let i = 0; i < N; i++) { const a = rv[i], b = hv[i]; if (a < mn) mn = a; if (b < mn) mn = b; if (a > mx) mx = a; if (b > mx) mx = b; }
        const span = Math.max(1e-6, mx - mn), lo = mn - span * 0.03, hi = mx + span * 0.03, NB = 16;
        const c1 = new Float64Array(NB), c2 = new Float64Array(NB);
        for (let i = 0; i < N; i++) { c1[clamp(Math.floor((rv[i] - lo) / (hi - lo) * NB), 0, NB - 1)]++; c2[clamp(Math.floor((hv[i] - lo) / (hi - lo) * NB), 0, NB - 1)]++; }
        let m1 = 1, m2 = 1; for (let i = 0; i < NB; i++) { if (c1[i] > m1) m1 = c1[i]; if (c2[i] > m2) m2 = c2[i]; }
        const rowsTop = compact ? cy0 + 35 : cy0 + 15, avail = compact ? (y + featH - 8) - rowsTop : ch - 17, rowH = (avail - 4) / 2, b1 = rowsTop + rowH, t2 = b1 + 4, b2 = t2 + rowH, bw = cw / NB;
        if (lo < 0 && hi > 0) {
          const x0 = fx + (-lo) / (hi - lo) * cw;
          ctx.save(); ctx.setLineDash([3, 3]); ctx.strokeStyle = '#2f3a4c'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, rowsTop); ctx.lineTo(x0, b2); ctx.stroke(); ctx.restore();
        }
        ctx.save(); ctx.fillStyle = AC.rose; ctx.globalAlpha = 0.8;
        for (let i = 0; i < NB; i++) if (c1[i] > 0) { const bh = Math.max(1, c1[i] / m1 * rowH); ctx.fillRect(fx + i * bw + 0.5, b1 - bh, Math.max(1, bw - 1), bh); }
        ctx.fillStyle = AC.acid;
        for (let i = 0; i < NB; i++) if (c2[i] > 0) { const bh = Math.max(1, c2[i] / m2 * rowH); ctx.fillRect(fx + i * bw + 0.5, b2 - bh, Math.max(1, bw - 1), bh); }
        ctx.restore();
      }

      rd.set('mu', sRaw.mean.toFixed(3)); rd.set('sd', sRaw.std.toFixed(3));
      rd.set('va', sRaw.varr.toFixed(3)); rd.set('g', st.gamma.toFixed(2)); rd.set('b', st.beta.toFixed(2));
      rd.set('om', sHat.mean.toFixed(3)); rd.set('os', sHat.std.toFixed(3));
    });

    section(root, 'What batch normalization does',
      ui.h('p', { html: 'Batch normalization (Ioffe &amp; Szegedy, 2015) sits between a layer’s linear/convolutional transform and its activation. For each feature (each channel) independently, it takes the <strong>m pre-activations z₁…zₘ of the current mini-batch</strong>, computes their batch mean and variance, normalises them to zero mean and unit variance, and then applies two <strong>learnable</strong> parameters γ and β. In the canvas, drag <em>shift</em> or <em>scale</em>: the raw histogram slides and stretches, yet the normalised histogram does not move at all, because μ and σ are recomputed from the same batch.' }),
      ui.formula('μ<span class="v">B</span> = (1/m) Σ<span class="v">ᵢ</span> z<span class="v">ᵢ</span> &nbsp;&nbsp;&nbsp; σ<span class="v">B</span>² = (1/m) Σ<span class="v">ᵢ</span> (z<span class="v">ᵢ</span> − μ<span class="v">B</span>)²<br>ẑ<span class="v">ᵢ</span> = (z<span class="v">ᵢ</span> − μ<span class="v">B</span>) / √(σ<span class="v">B</span>² + ε) &nbsp;&nbsp;&nbsp; y<span class="v">ᵢ</span> = <span class="m">γ</span> · ẑ<span class="v">ᵢ</span> + <span class="m">β</span> &nbsp;&nbsp;<span class="lbl">// ε ≈ 1e-5 keeps the division safe</span>'),
      ui.h('p', { html: '<strong>Step by step:</strong> (1) compute the batch mean μ<sub>B</sub>; (2) compute the batch variance σ<sub>B</sub>²; (3) normalise each pre-activation, ẑ = (z − μ<sub>B</sub>)/√(σ<sub>B</sub>² + ε); (4) scale and shift with the learnable γ and β, y = γẑ + β. One μ, σ, γ, β pair exists <em>per feature / channel</em>, which is why each of the four features in the bottom strip is normalised with its own statistics.' })
    );

    section(root, 'Train mode vs inference mode',
      ui.h('p', { html: 'During <strong>training</strong> (PyTorch <code>model.train()</code>, Keras <code>training=True</code>), μ and σ² are the statistics of the current mini-batch, and each forward pass also updates a pair of running averages: μ<sub>run</sub> ← (1−ρ)μ<sub>run</sub> + ρμ<sub>B</sub>, σ<sub>run</sub>² ← (1−ρ)σ<sub>run</sub>² + ρσ<sub>B</sub>², with momentum ρ (typically 0.1). During <strong>inference</strong> (PyTorch <code>model.eval()</code>, Keras <code>training=False</code>) the layer drops the batch dependence and uses the frozen running statistics: ŷ = γ·(x − μ<sub>run</sub>)/√(σ<sub>run</sub>² + ε) + β. Predictions must not change when one image is evaluated alone versus inside a batch of 64 — with batch statistics they would. If you forget to switch to eval mode, the same input produces a slightly different output each run, and the noise hurts accuracy.' })
    );

    section(root, 'Why it stabilises and accelerates training — and the caveat',
      ui.h('p', { html: 'By re-centring and re-scaling every layer’s input, BN keeps the distribution arriving at each activation roughly fixed while the earlier layers update. The original paper called this reducing <em>internal covariate shift</em>; later work (Santurkar et al., 2018) showed the main benefit is a <strong>smoother, better-behaved loss landscape</strong>, which makes gradients more predictable. Practically this lets you use much <strong>higher learning rates</strong>, makes training far less sensitive to weight initialisation, lets deep networks converge faster, and adds a mild regularising effect because batch statistics are noisy.' }),
      ui.h('p', { html: '<strong>Why γ and β matter.</strong> Normalisation alone would force every layer’s pre-activations to have mean 0 and variance 1 for ever. That is too restrictive: for a sigmoid, inputs pinned near 0 sit in the linear region and lose nonlinearity; sometimes the next layer wants a wider or shifted distribution. Because y = γẑ + β is differentiable, the network can learn any mean and standard deviation it needs — and can even undo BN completely by setting γ = √(σ² + ε) and β = μ. Watch the canvas: γ changes the width of the acid histogram (std ≈ γ), β moves its centre (mean = β).' }),
      ui.callout('<b>Caveat — it depends on batch size.</b> μ and σ are only good estimates of the true statistics when the batch is reasonably large (roughly ≥ 32). With tiny batches the normalised outputs are noisy and training can destabilise; with batch size 1 the variance is zero and BN cannot work. That is why small-batch, sequence and style-transfer settings prefer batch-independent alternatives: <b>LayerNorm</b> (normalise over features per example), <b>InstanceNorm</b> (per example, per channel) or <b>GroupNorm</b> (per example, over channel groups).', 'warn'));

    section(root, null,
      ui.callout('<b>Exam answer (Q8) — full marks in five sentences.</b> Batch normalization normalises each layer’s pre-activations across the mini-batch before the nonlinearity: compute the batch mean μ = (1/m)Σz, the batch variance σ² = (1/m)Σ(z − μ)², normalise ẑ = (z − μ)/√(σ² + ε), then scale and shift with learnable γ and β, y = γẑ + β. γ and β are needed because forcing every layer to zero-mean, unit-variance output is too restrictive; they restore representational power and let the layer recover any distribution it needs (γ = √(σ²+ε), β = μ gives back the identity). In training mode the batch statistics are used and exponential moving averages are accumulated; in inference mode the layer uses the fixed running mean and variance, so outputs are deterministic. It stabilises and accelerates training by keeping activation distributions consistent, which allows higher learning rates, reduces sensitivity to initialisation, and smooths the loss surface. Its main limitation is batch-size dependence — noisy statistics for small batches — which motivates LayerNorm and GroupNorm.')
    );
  },
};
