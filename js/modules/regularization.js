import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { clamp, fmt, mulberry32 } from '../core/math.js';
import { text, rr, cmap } from '../core/canvas.js';

const MAXD = 14;

function makeData(seed, noise, n = 20) {
  const r = mulberry32(seed);
  const pts = [];
  for (let i = 0; i < n; i++) {
    const x = -1 + (2 * i) / (n - 1);
    const y = Math.sin(x * Math.PI * 1.6) * 0.85 + (r() * 2 - 1) * noise;
    pts.push([x, y]);
  }
  return pts;
}

const truth = x => Math.sin(x * Math.PI * 1.6) * 0.85;

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = {
      mode: 'l2', lambda: 0.003, degree: 9, noise: 0.16, seed: 7,
      w: new Array(MAXD + 1).fill(0), iters: 0, data: null, testMSE: 0, trainMSE: 0,
    };

    const modeSel = ui.segmented({
      label: 'penalty', value: 'l2',
      options: [{ value: 'none', label: 'None' }, { value: 'l1', label: 'L1' }, { value: 'l2', label: 'L2' }],
      onChange: v => { st.mode = v; reset(); },
    });
    const lamS = ui.slider({
      label: 'λ (strength)', min: 0, max: 1, step: 0.005, value: 0.42,
      format: v => Math.pow(10, -5 + v * 4) < 0.001 ? Math.pow(10, -5 + v * 4).toExponential(1) : Math.pow(10, -5 + v * 4).toFixed(4),
      onInput: v => { st.lambda = Math.pow(10, -5 + v * 4); reset(); },
    });
    const degS = ui.slider({ label: 'polynomial degree', min: 1, max: MAXD, step: 1, value: 9, format: v => v, onInput: v => { st.degree = v; reset(); } });
    const noiseS = ui.slider({ label: 'noise in the data', min: 0, max: 0.4, step: 0.01, value: 0.16, format: v => v.toFixed(2), onInput: v => { st.noise = v; reset(); } });
    const bNew = ui.button({ label: 'New dataset', onClick: () => { st.seed = (st.seed * 7 + 13) % 997; reset(); } });

    const kpis = ui.kpis([
      { key: 'train', label: 'train MSE', tone: '' },
      { key: 'test', label: 'true-function MSE', tone: 'acid' },
      { key: 'nz', label: 'non-zero w', tone: 'plasma' },
      { key: 'nrm', label: '‖w‖₁', tone: 'ember' },
    ]);
    const noteEl = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' } });

    s.side.append(
      ui.group('Penalty', modeSel.el, lamS.el),
      ui.group('Model', degS.el),
      ui.group('Data', noiseS.el, bNew.el),
      ui.group('Error', kpis.el),
      ui.group('Reading it', noteEl)
    );

    function reset() {
      st.data = makeData(st.seed, st.noise);
      st.w = new Array(MAXD + 1).fill(0);
      st.iters = 0;
    }
    reset();

    function feature(x, j) { return Math.pow(x, j); }

    function gradientStep() {
      const D = st.degree;
      const w = st.w;
      const pts = st.data;
      const g = new Array(MAXD + 1).fill(0);
      for (const [x, y] of pts) {
        let pred = 0;
        for (let j = 0; j <= D; j++) pred += w[j] * feature(x, j);
        const r = pred - y;
        for (let j = 0; j <= D; j++) g[j] += (2 / pts.length) * r * feature(x, j);
      }
      const lr = 0.18;
      for (let j = 0; j <= D; j++) {
        if (j === 0 && st.mode !== 'none') {
          // do not penalise the intercept
        }
        let nw = w[j] - lr * g[j];
        if (j > 0) {
          if (st.mode === 'l2') nw -= lr * st.lambda * w[j];
          else if (st.mode === 'l1') {
            const t = lr * st.lambda * 4;
            nw = Math.sign(nw) * Math.max(0, Math.abs(nw) - t);
          }
        }
        w[j] = nw;
      }
      // keep un-used degrees at zero
      for (let j = D + 1; j <= MAXD; j++) w[j] = 0;
      st.iters++;
    }

    function evaluate() {
      const D = st.degree;
      let tr = 0;
      for (const [x, y] of st.data) {
        let p = 0;
        for (let j = 0; j <= D; j++) p += st.w[j] * feature(x, j);
        tr += (p - y) ** 2;
      }
      st.trainMSE = tr / st.data.length;
      let te = 0;
      const N = 200;
      for (let i = 0; i < N; i++) {
        const x = -1 + (2 * i) / (N - 1);
        let p = 0;
        for (let j = 0; j <= D; j++) p += st.w[j] * feature(x, j);
        te += (p - truth(x)) ** 2;
      }
      st.testMSE = te / N;
    }

    function draw() {
      const { ctx, w: W, h: H } = s;
      // run a few iterations per frame so the fit visibly settles
      if (st.iters < 900) { for (let k = 0; k < 14; k++) gradientStep(); }
      evaluate();

      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      const plotH = H * 0.58;
      const box = { x: 56, y: 56, w: W - 96, h: plotH - 56 };
      const xmin = -1.15, xmax = 1.15, ymin = -1.6, ymax = 1.6;
      const PX = x => box.x + ((x - xmin) / (xmax - xmin)) * box.w;
      const PY = y => box.y + box.h - ((y - ymin) / (ymax - ymin)) * box.h;

      text(ctx, 'Fit a 9th-degree polynomial to 20 noisy points', 20, 24, { size: 12, mono: true, color: '#e9edf5' });
      const penLabel = st.mode === 'none' ? 'no penalty — the curve chases every point' : st.mode === 'l2' ? 'L2 / ridge — weights shrink smoothly' : 'L1 / lasso — weights snap to exactly zero';
      text(ctx, penLabel, 20, 41, { size: 9.5, mono: true, color: st.mode === 'l1' ? '#5ee0ff' : st.mode === 'l2' ? '#c9f24d' : '#ff6b8a' });

      // axes
      ctx.save();
      ctx.strokeStyle = '#151a23'; ctx.lineWidth = 1;
      for (let v = -1.5; v <= 1.5; v += 0.5) {
        const y = Math.round(PY(v)) + .5;
        ctx.beginPath(); ctx.moveTo(box.x, y); ctx.lineTo(box.x + box.w, y); ctx.stroke();
      }
      ctx.beginPath(); ctx.moveTo(box.x, Math.round(PY(0)) + .5); ctx.lineTo(box.x + box.w, Math.round(PY(0)) + .5); ctx.stroke();
      ctx.strokeStyle = '#1d222d';
      ctx.strokeRect(box.x + .5, box.y + .5, box.w, box.h);
      ctx.restore();
      text(ctx, '+1', box.x - 8, PY(1) + 3, { size: 8, mono: true, color: '#3d4553', align: 'right' });
      text(ctx, '0', box.x - 8, PY(0) + 3, { size: 8, mono: true, color: '#3d4553', align: 'right' });
      text(ctx, '−1', box.x - 8, PY(-1) + 3, { size: 8, mono: true, color: '#3d4553', align: 'right' });

      // truth
      ctx.save();
      ctx.strokeStyle = 'rgba(94,224,255,.45)'; ctx.lineWidth = 1.6; ctx.setLineDash([5, 4]);
      ctx.beginPath();
      for (let i = 0; i <= 200; i++) {
        const x = -1 + (2 * i) / 200;
        const y = truth(x);
        i ? ctx.lineTo(PX(x), PY(y)) : ctx.moveTo(PX(x), PY(y));
      }
      ctx.stroke();
      ctx.restore();
      text(ctx, 'true function', box.x + box.w - 4, box.y + 14, { size: 8.5, mono: true, color: 'rgba(94,224,255,.7)', align: 'right' });

      // fitted curve
      const D = st.degree;
      ctx.save();
      ctx.strokeStyle = st.mode === 'none' ? '#ff6b8a' : '#c9f24d';
      ctx.lineWidth = 2.2;
      ctx.shadowColor = ctx.strokeStyle; ctx.shadowBlur = 10;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i <= 260; i++) {
        const x = -1.15 + (2.3 * i) / 260;
        let y = 0;
        for (let j = 0; j <= D; j++) y += st.w[j] * feature(x, j);
        if (!isFinite(y)) continue;
        const cy = clamp(y, -3, 3);
        started ? ctx.lineTo(PX(x), PY(cy)) : (ctx.moveTo(PX(x), PY(cy)), started = true);
      }
      ctx.stroke();
      ctx.restore();

      // data points
      for (const [x, y] of st.data) {
        ctx.save();
        ctx.fillStyle = '#e9edf5'; ctx.globalAlpha = 0.85;
        ctx.beginPath(); ctx.arc(PX(x), PY(y), 3.2, 0, Math.PI * 2); ctx.fill();
        ctx.restore();
      }

      // ---------- coefficient panel ----------
      const cy0 = plotH + 34;
      text(ctx, 'learned coefficients', 20, cy0 - 10, { size: 9.5, mono: true, color: '#596375' });
      const cw = (W - 60) / (MAXD + 1);
      const zero = cy0 + 46;
      const scaleBar = 34;
      for (let j = 0; j <= MAXD; j++) {
        const x = 30 + j * cw;
        const v = st.w[j];
        const active = j <= D;
        const isZero = Math.abs(v) < 1e-6;
        const bh = clamp(Math.abs(v) / 2.2, 0, 1) * scaleBar;
        ctx.save();
        if (active) {
          ctx.fillStyle = isZero ? '#1b212c' : (v >= 0 ? '#c9f24d' : '#ff6b8a');
          ctx.globalAlpha = isZero ? 1 : 0.85;
          if (v >= 0) ctx.fillRect(x + 2, zero - bh, cw - 6, bh);
          else ctx.fillRect(x + 2, zero, cw - 6, bh);
        } else {
          ctx.fillStyle = '#12161d';
          ctx.fillRect(x + 2, zero - 1, cw - 6, 2);
        }
        ctx.restore();
        text(ctx, j === 0 ? '1' : 'x' + (j === 1 ? '' : j), x + cw / 2, zero + scaleBar + 14,
          { size: 7.5, mono: true, color: active ? '#596375' : '#242b36', align: 'center' });
        if (active && cw > 26) {
          text(ctx, isZero ? '0' : v.toFixed(2), x + cw / 2, v >= 0 ? zero - bh - 4 : zero + bh + 9,
            { size: 7.5, mono: true, color: isZero ? '#3d4553' : '#828d9f', align: 'center' });
        }
      }
      // zero line
      ctx.save();
      ctx.strokeStyle = '#242b36'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(30, zero + .5); ctx.lineTo(W - 30, zero + .5); ctx.stroke();
      ctx.restore();

      // reads
      const nz = st.w.slice(0, D + 1).filter(v => Math.abs(v) > 1e-6).length;
      const l1 = st.w.slice(0, D + 1).reduce((a, v) => a + Math.abs(v), 0);
      kpis.set('train', st.trainMSE.toFixed(4));
      kpis.set('test', st.testMSE.toFixed(4));
      kpis.set('nz', `${nz} / ${D + 1}`);
      kpis.set('nrm', l1.toFixed(3));

      // overfit warning
      if (st.testMSE > st.trainMSE * 4 && st.trainMSE < 0.05) {
        text(ctx, 'overfitting: train error is tiny but the curve is wrong between the points', W / 2, H - 12,
          { size: 9.5, mono: true, color: '#ff6b8a', align: 'center' });
      }

      if (st.mode === 'l1') noteEl.innerHTML = `<b style="color:#5ee0ff">L1 pushes weights to exactly zero.</b> ${MAXD + 1 - nz} of ${D + 1} coefficients are now dead. That is feature selection happening automatically: the penalty is a diamond whose corners sit on the axes, so the optimum lands on a corner. Watch the dead coefficients stay at exactly 0, not just small.`;
      else if (st.mode === 'l2') noteEl.innerHTML = `<b style="color:#c9f24d">L2 shrinks everything but zeroes nothing.</b> All ${D + 1} coefficients are still alive — just smaller. The penalty is a sphere, so the optimum can land anywhere on a smooth surface. That is why L2 gives you small weights and L1 gives you a sparse model.`;
      else noteEl.innerHTML = `<b style="color:#ff6b8a">No penalty.</b> With 20 points and 10 coefficients the curve is free to wiggle through every single observation. Train error is ${st.trainMSE.toFixed(4)} — nearly zero — but between the points it swings wildly. Add λ to see that swing disappear.`;
    }

    kit.loop(draw);

    section(root, null,
      ui.formula('L2: L = MSE + λ Σ w<sub>j</sub><sup>2</sup> &nbsp;&nbsp;&nbsp; L1: L = MSE + λ Σ |w<sub>j</sub>| &nbsp;&nbsp;&nbsp; ∂L/∂w<sub>j</sub> = ∂MSE/∂w<sub>j</sub> + λ·sign(w<sub>j</sub>)'),
      ui.h('p', { html: 'Regularization is a tax on complexity. You add a penalty for large weights to the loss, so the optimiser has to trade accuracy against simplicity. Slide λ from 0 upward and watch an over-flexible polynomial relax into a smooth curve that is closer to the truth <em>even though it fits the training points worse</em>. That trade is the whole point.' }),
      ui.h('p', { html: '<strong>Switch between L1 and L2 with the same λ and watch the coefficients.</strong> L2 shrinks all of them a little, uniformly — none reach zero. L1 shrinks them unevenly and <em>several snap to exactly zero</em>. This is not a numerical accident; it is geometry. L2\'s constraint region is a circle, which touches the loss contours at a generic point. L1\'s is a diamond with sharp corners on the axes, and those corners are where the solution lands.' }),
      ui.h('p', { html: '<strong>Why that matters practically.</strong> A zero coefficient means that feature is deleted from the model. So L1 performs automatic feature selection: with 14 candidate powers, L1 will often keep three or four and discard the rest, giving a model you can actually read. L2 keeps every feature but reduces each influence. If you have thousands of features and suspect most are useless, L1. If you believe all of them contribute a little, L2.' }),
      ui.h('p', { html: '<strong>Watch the error readout, not just the curve.</strong> With no penalty the training MSE drops to almost nothing while the true-function MSE stays high — the classic overfitting signature. Turn λ up and training error rises while true error falls. Push λ too far and both get bad: the model has been shrunk into uselessness. There is an optimum, and it is not at zero.' }),
      ui.callout('<b>Exam (Q3).</b> Define regularization as any technique that reduces test error without necessarily reducing training error. Then L2 / ridge: penalty λ‖w‖², shrinks weights, never exactly zero, handles correlated features gracefully. L1 / lasso: penalty λ‖w‖₁, produces sparse weights, acts as feature selection, non-differentiable at 0. Mention that weight decay is L2 applied through the optimiser, and that dropout and early stopping are other forms of the same idea.')
    );
  },
};
