import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { clamp, mulberry32, fmt } from '../core/math.js';
import { text, rr, arrow } from '../core/canvas.js';

const TOKENS = ['the', 'cat', 'sat', 'on', 'the', 'mat'];
const D = 4;

// ---------- tiny matrix helpers ----------
function genMatrix(n, m, seed, scale) {
  const r = mulberry32(seed);
  return Array.from({ length: n }, () => Array.from({ length: m }, () => (r() * 2 - 1) * scale));
}
function mulVec(W, v) {
  return W.map(row => row.reduce((a, x, i) => a + x * v[i], 0));
}
function mulTVec(W, u) {
  const n = W[0].length;
  const out = new Array(n).fill(0);
  for (let i = 0; i < W.length; i++) for (let j = 0; j < n; j++) out[j] += W[i][j] * u[i];
  return out;
}
function spectralNorm(W) {
  const n = W[0].length;
  let v = Array.from({ length: n }, (_, i) => Math.sin(i * 1.7 + 1));
  let nn = Math.hypot(...v); v = v.map(x => x / nn);
  let sigma = 0;
  for (let it = 0; it < 60; it++) {
    const u = mulVec(W, v);
    sigma = Math.hypot(...u);
    const w = mulTVec(W, u);
    nn = Math.hypot(...w) || 1;
    v = w.map(x => x / nn);
  }
  return sigma || 1;
}

const BASE_Wh = genMatrix(D, D, 71, 0.8);
const BASE_Wx = genMatrix(D, D, 137, 1.1);
const BASE_b = genMatrix(1, D, 211, 0.25)[0];
const BASE_v = genMatrix(1, D, 307, 1.0)[0];
const SIGMA0 = spectralNorm(BASE_Wh);

// token embeddings — deterministic, unit-ish
const EMB = TOKENS.map((_, i) => {
  const r = mulberry32(1000 + i * 37);
  const e = Array.from({ length: D }, () => r() * 2 - 1);
  const n = Math.hypot(...e);
  return e.map(x => x / n);
});

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = { rho: 0.9, sel: 5, t: 0, playing: true, showBack: true };

    const rhoS = ui.slider({
      label: '‖W_h‖ spectral radius', min: 0.2, max: 1.4, step: 0.02, value: 0.9,
      format: v => v.toFixed(2), onInput: v => { st.rho = v; },
    });
    const bPlay = ui.button({ label: '❚❚ Pause', variant: '', onClick: () => { st.playing = !st.playing; bPlay.el.textContent = st.playing ? '❚❚ Pause' : '▶ Play'; } });
    const backT = ui.toggle({ label: 'show backward gradient', value: true, onChange: v => { st.showBack = v; } });

    const kpis = ui.kpis([
      { key: 'norm', label: '‖h₆‖', tone: 'acid' },
      { key: 'g', label: '‖∂L/∂h₀‖', tone: 'rose' },
      { key: 'decay', label: 'per-step decay', tone: 'ember' },
    ]);
    const noteEl = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' } });

    s.side.append(
      ui.group('Weight scale', rhoS.el),
      ui.group('Playback', bPlay.el, backT.el),
      ui.group('Live numbers', kpis.el),
      ui.group('Diagnosis', noteEl)
    );

    function Wh() {
      const k = st.rho / SIGMA0;
      return BASE_Wh.map(r => r.map(x => x * k));
    }

    function forward() {
      const W = Wh();
      const hs = [];
      let h = new Array(D).fill(0);
      for (let t = 0; t < TOKENS.length; t++) {
        const wx = mulVec(BASE_Wx, EMB[t]);
        const wh = mulVec(W, h);
        h = h.map((_, i) => Math.tanh(wh[i] + wx[i] + BASE_b[i]));
        hs.push(h.slice());
      }
      return hs;
    }

    function backward(hs) {
      const W = Wh();
      // gradient of a scalar loss w.r.t. the final hidden state
      let g = BASE_v.map(x => x * 2.0);
      const norms = new Array(hs.length).fill(0);
      norms[hs.length - 1] = Math.hypot(...g);
      for (let t = hs.length - 1; t > 0; t--) {
        const up = mulTVec(W, g);
        const hprev = hs[t - 1];
        g = up.map((x, i) => x * (1 - hprev[i] * hprev[i]));
        norms[t - 1] = Math.hypot(...g);
      }
      return norms;
    }

    function draw(dt) {
      const { ctx, w: W, h: H } = s;
      if (st.playing) st.t = (st.t + dt * 0.55) % (TOKENS.length + 1.4);
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      const hs = forward();
      const norms = backward(hs);
      const finalH = Math.hypot(...hs[hs.length - 1]);
      const g0 = norms[0];

      text(ctx, 'Recurrent network, unrolled over 6 time steps', 20, 24, { size: 12.5, mono: true, color: '#e9edf5' });
      text(ctx, 'hₜ = tanh( W_h · hₜ₋₁ + W_x · xₜ + b )', 20, 42, { size: 10, mono: true, color: '#596375' });

      // ---------- chain ----------
      const n = TOKENS.length;
      const gapX = 14;
      const cw = Math.min(104, (W - 48 - gapX * (n - 1)) / n);
      const totalW = cw * n + gapX * (n - 1);
      const startX = (W - totalW) / 2;
      const cy = H * 0.30;
      const chH = Math.min(96, H * 0.24);

      // recurrent weight badge above
      text(ctx, 'the same W_h is reused at every step  →  weight sharing in time', W / 2, cy - chH / 2 - 26,
        { size: 9.5, mono: true, color: '#3d4553', align: 'center' });

      TOKENS.forEach((tok, t) => {
        const x = startX + t * (cw + gapX);
        const active = t <= st.t;
        const selected = t === st.sel;
        const col = selected ? '#e9edf5' : active ? '#c9f24d' : '#2b3340';

        // recurrent arrow from previous
        if (t > 0) {
          arrow(ctx, x - gapX + 1, cy, x - 3, cy, t <= st.t ? '#3f5222' : '#1b212c', 1.6, 6);
        }

        // cell
        ctx.save();
        rr(ctx, x, cy - chH / 2, cw, chH, 8);
        ctx.fillStyle = selected ? '#12160f' : '#0e1117';
        ctx.fill();
        ctx.strokeStyle = col;
        ctx.lineWidth = selected ? 1.8 : 1;
        if (active && !selected) ctx.globalAlpha = 0.9;
        ctx.stroke();
        ctx.restore();

        // hidden state as 4 mini bars
        const bx = x + 12, bw = cw - 24;
        const barTop = cy - 6, barMax = chH / 2 - 26;
        hs[t].forEach((v, i) => {
          const bh = Math.max(2, Math.abs(v) * barMax);
          const by = v >= 0 ? barTop - bh : barTop;
          ctx.save();
          ctx.fillStyle = v >= 0 ? '#c9f24d' : '#ff6b8a';
          ctx.globalAlpha = active ? 0.9 : 0.22;
          rr(ctx, bx + i * (bw / D) + 1, by, bw / D - 3, bh, 2);
          ctx.fill();
          ctx.restore();
        });
        // zero line
        ctx.save();
        ctx.strokeStyle = '#242b36'; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(bx, barTop + .5); ctx.lineTo(bx + bw, barTop + .5); ctx.stroke();
        ctx.restore();

        text(ctx, `h${['₁', '₂', '₃', '₄', '₅', '₆'][t]}`, x + cw / 2, cy - chH / 2 + 13,
          { size: 9.5, mono: true, color: active ? '#828d9f' : '#3d4553', align: 'center' });
        text(ctx, `‖h‖ ${Math.hypot(...hs[t]).toFixed(2)}`, x + cw / 2, cy + chH / 2 - 8,
          { size: 8, mono: true, color: active ? '#596375' : '#2b3340', align: 'center' });

        // input token below
        text(ctx, tok, x + cw / 2, cy + chH / 2 + 22, { size: 10.5, mono: true, color: active ? '#5ee0ff' : '#2b3340', align: 'center' });
        text(ctx, 'x' + 'ₜ', x + cw / 2, cy + chH / 2 + 36, { size: 8.5, mono: true, color: '#3d4553', align: 'center' });

        // output arrow above
        if (st.showBack) {
          const g = norms[t];
          const gh = clamp((Math.log10(g) + 20) / 25, 0, 1);
          ctx.save();
          ctx.fillStyle = '#ff6b8a';
          ctx.globalAlpha = 0.25 + gh * 0.6;
          ctx.fillRect(x + cw / 2 - 1, cy - chH / 2 - 18 - gh * 26, 2, gh * 26);
          ctx.restore();
        }

        // click region
        st['box' + t] = { x, w: cw };
      });

      // selected marker
      const sx = startX + st.sel * (cw + gapX);
      ctx.save();
      ctx.strokeStyle = '#5ee0ff'; ctx.lineWidth = 1.5; ctx.setLineDash([3, 3]);
      ctx.strokeRect(sx - 5, cy - chH / 2 - 5, cw + 10, chH + 10);
      ctx.restore();

      // animate forward dot
      const fpos = clamp(st.t, 0, n - 1);
      const fx = startX + fpos * (cw + gapX) + cw / 2;
      ctx.save();
      ctx.fillStyle = '#5ee0ff';
      ctx.shadowColor = '#5ee0ff'; ctx.shadowBlur = 16;
      ctx.beginPath(); ctx.arc(fx, cy, 4, 0, Math.PI * 2); ctx.fill();
      ctx.restore();

      // ---------- gradient magnitude panel ----------
      const py = H * 0.60;
      const ph = H - py - 46;
      text(ctx, 'backward gradient magnitude at each step', 20, py - 12, { size: 10, mono: true, color: '#596375' });
      text(ctx, 'log scale', 20 + 250, py - 12, { size: 9, mono: true, color: '#3d4553' });

      text(ctx, '1', 20, py + 8, { size: 8, mono: true, color: '#3d4553' });
      text(ctx, '1e-10', 20, py + ph * 0.6, { size: 8, mono: true, color: '#3d4553' });
      text(ctx, '1e-20', 20, py + ph - 4, { size: 8, mono: true, color: '#3d4553' });

      const chartX = 64, chartW = W - chartX - 24;
      const bw2 = chartW / n - 8;
      TOKENS.forEach((_, t) => {
        const x = chartX + (t / n) * chartW + 4;
        const g = norms[t];
        const frac = clamp((Math.log10(g) + 20) / 25, 0, 1);
        const bh = Math.max(2, frac * ph);
        ctx.save();
        const grd = ctx.createLinearGradient(0, py + ph - bh, 0, py + ph);
        const risky = st.rho > 1.02;
        grd.addColorStop(0, risky ? '#ff9d5c' : '#ff6b8a');
        grd.addColorStop(1, risky ? '#ff9d5c33' : '#ff6b8a22');
        ctx.fillStyle = grd;
        rr(ctx, x, py + ph - bh, bw2, bh, 3);
        ctx.fill();
        ctx.restore();
        text(ctx, g >= 0.01 ? g.toFixed(2) : g.toExponential(1), x + bw2 / 2, py + ph - bh - 6,
          { size: 8, mono: true, color: '#828d9f', align: 'center' });
        text(ctx, 't=' + (t + 1), x + bw2 / 2, py + ph + 14, { size: 8.5, mono: true, color: '#3d4553', align: 'center' });
      });

      // threshold line at 1e-5
      const thY = py + ph - clamp((Math.log10(1e-5) + 20) / 25, 0, 1) * ph;
      ctx.save();
      ctx.strokeStyle = 'rgba(255,107,138,.35)'; ctx.setLineDash([4, 4]); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(chartX, thY); ctx.lineTo(W - 24, thY); ctx.stroke();
      ctx.restore();
      text(ctx, 'vanished', W - 26, thY - 5, { size: 8.5, mono: true, color: 'rgba(255,107,138,.7)', align: 'right' });

      // reads
      kpis.set('norm', finalH.toFixed(3));
      kpis.set('g', g0 >= 0.001 ? g0.toFixed(4) : g0.toExponential(2));
      const ratio = Math.pow(norms[norms.length - 1] > 0 ? g0 / norms[norms.length - 1] : 0, 1 / (n - 1));
      kpis.set('decay', isFinite(ratio) ? ratio.toFixed(3) + '×' : '—');

      if (st.rho < 0.85) {
        noteEl.innerHTML = `<b style="color:#ff6b8a">Vanishing gradient.</b> ‖W_h‖ = ${st.rho.toFixed(2)} &lt; 1, so every backward step multiplies the gradient by roughly ${st.rho.toFixed(2)}. Over 6 steps that is ${Math.pow(st.rho, 5).toExponential(1)}. At 100 steps it would be indistinguishable from zero — <b>the early timesteps receive no learning signal at all</b>.`;
      } else if (st.rho > 1.03) {
        noteEl.innerHTML = `<b style="color:#ff9d5c">Exploding gradient.</b> ‖W_h‖ = ${st.rho.toFixed(2)} &gt; 1, so the gradient <em>grows</em> as it travels back: ${Math.pow(st.rho, 5).toExponential(1)} after 6 steps. Training becomes unstable and NaNs follow. The standard fix is gradient clipping, not a different architecture.`;
      } else {
        noteEl.innerHTML = `<b style="color:#4ade80">Borderline stable.</b> At ‖W_h‖ ≈ 1 the gradient neither dies nor explodes over short sequences — but tanh saturation shrinks it anyway. This knife-edge is exactly why plain RNNs cannot learn long-range dependencies, and why the gated cells (LSTM, GRU) were invented.`;
      }
    }

    s.canvas.addEventListener('pointerup', (e) => {
      const r = s.canvas.getBoundingClientRect();
      const x = e.clientX - r.left, y = e.clientY - r.top;
      for (let t = 0; t < TOKENS.length; t++) {
        const b = st['box' + t];
        if (b && x >= b.x && x <= b.x + b.w && y > 40) { st.sel = t; break; }
      }
    });

    kit.loop(draw);

    section(root, null,
      ui.formula('h<sub>t</sub> = tanh(W<sub>h</sub> h<sub>t−1</sub> + W<sub>x</sub> x<sub>t</sub> + b) &nbsp;&nbsp;&nbsp; ∂h<sub>t</sub>/∂h<sub>t−1</sub> = W<sub>h</sub><sup>T</sup> ⊙ (1 − h<sub>t−1</sub><sup>2</sup>)'),
      ui.h('p', { html: 'An RNN is one function applied repeatedly. The same W<sub>h</sub>, W<sub>x</sub> and b are used at every time step — that is weight sharing along the time axis, and it is why the parameter count does not grow with sequence length. Drag the spectral-radius slider and watch the unrolled chain respond.' }),
      ui.h('p', { html: '<strong>The vanishing gradient, precisely.</strong> To compute ∂L/∂h<sub>0</sub> you multiply the Jacobian ∂h<sub>t</sub>/∂h<sub>t−1</sub> once per step. Each Jacobian contains W<sub>h</sub><sup>T</sup> times the tanh derivative, and tanh′ ≤ 1 always. So the product is bounded by ‖W<sub>h</sub>‖<sup>T</sup>. If that norm is 0.9, after 50 steps you have 0.9<sup>50</sup> ≈ 0.005; after 100 steps, 0.000026. The early timesteps are effectively disconnected from the loss.' }),
      ui.h('p', { html: '<strong>Set the slider above 1.0 to see the mirror problem.</strong> The gradient now grows geometrically, gradients overflow, and the loss becomes NaN. Both failure modes come from the same multiplication. This is the single most important thing to understand about plain RNNs: <em>they are unstable because the backward pass is a long product of matrices.</em>' }),
      ui.h('p', { html: '<strong>Why this motivates LSTM and GRU.</strong> The fix cannot be "just initialise W<sub>h</sub> better" — the product is over the sequence length, and long-range dependencies are exactly the ones that need many steps. Instead, the gated architectures add an <em>additive</em> path for the cell state, so the backward gradient becomes a sum rather than a product. If the forget gate stays near 1, ∂C<sub>t</sub>/∂C<sub>t−1</sub> ≈ 1 and the gradient travels a hundred steps without decaying. That is the entire idea.' }),
      ui.callout('<b>Exam (Q11, Q27).</b> For "why do plain RNNs fail on long sequences", state: the gradient is a product of T Jacobians; each has spectral norm ≤ ‖W<sub>h</sub>‖; if < 1 it vanishes exponentially, if > 1 it explodes. Then contrast: LSTM and GRU use gating and an additive cell-state path so the gradient does not have to pass through repeated multiplications. Mention gradient clipping for the exploding case.')
    );
  },
};
