import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { mulberry32, clamp, fmtInt } from '../core/math.js';
import { text, rr } from '../core/canvas.js';

const AC = { acid: '#c9f24d', plasma: '#5ee0ff', rose: '#ff6b8a', ember: '#ff9d5c', violet: '#a78bfa', dim: '#828d9f', dimmer: '#596375', ink: '#e8edf5' };
const LX = [6, 8, 4], NAMES = ['input', 'hidden', 'output'], COL = [AC.plasma, AC.acid, AC.ember];
const TOT_U = LX[0] + LX[1] + LX[2], TOT_E = LX[0] * LX[1] + LX[1] * LX[2], SUB = 2 ** TOT_U, PERIOD = 0.6;
const ACT = [0.8, 1.2, 0.5, 1.5, 0.3, 0.9, 1.1, 0.7]; // example hidden-layer activations (post-ReLU)
const ASUM = ACT.reduce((a, b) => a + b, 0);

const note = (html) => ui.h('p', { html, style: { margin: '0', fontSize: '11px', lineHeight: '1.55', color: '#828d9f' } });

function hbar(ctx, x, yBase, w, frac, color, tickFrac) {
  rr(ctx, x, yBase - 7, w, 7, 3.5); ctx.fillStyle = '#171c26'; ctx.fill();
  if (frac > 0) { rr(ctx, x, yBase - 7, Math.max(2, w * clamp(frac, 0, 1)), 7, 3.5); ctx.fillStyle = color; ctx.fill(); }
  if (tickFrac != null) {
    const tx = x + w * clamp(tickFrac, 0, 1);
    ctx.save(); ctx.strokeStyle = '#e8edf5'; ctx.globalAlpha = 0.65; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(tx, yBase - 10); ctx.lineTo(tx, yBase + 1); ctx.stroke(); ctx.restore();
  }
}

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = { p: 0.5, auto: true, pass: 0, seed: 4200, acc: 0, m: LX.map((n) => new Uint8Array(n).fill(1)), act: [0, 0, 0], surv: 0 };

    function resample() {
      st.seed++;
      const rnd = mulberry32(st.seed * 2654435761);
      for (let l = 0; l < LX.length; l++) {
        let a = 0;
        for (let j = 0; j < LX[l]; j++) { const keep = rnd() >= st.p ? 1 : 0; st.m[l][j] = keep; a += keep; }
        st.act[l] = a;
      }
      st.surv = st.act[0] * st.act[1] + st.act[1] * st.act[2];
      st.pass++;
    }

    const pSlider = ui.slider({ label: 'dropout probability p', min: 0, max: 0.8, step: 0.05, value: st.p, format: (v) => v.toFixed(2), onInput: (v) => { st.p = v; st.acc = 0; resample(); } });
    const autoTog = ui.toggle({ label: 'auto re-sample every 0.6 s', value: true, onChange: (v) => { st.auto = v; st.acc = 0; } });
    const btn = ui.button({ label: '⟳ Re-sample mask', variant: '', wide: true, onClick: () => { resample(); st.acc = 0; } });
    const rd = ui.reads([
      { key: 'p', label: 'p (drop probability)', tone: 'plasma' },
      { key: 'q', label: 'keep probability q = 1 − p', tone: 'plasma' },
      { key: 'act', label: 'active units · in / h / out', tone: 'acid' },
      { key: 'units', label: 'active units (total)', tone: 'acid' },
      { key: 'edges', label: 'surviving edges', tone: 'acid' },
      { key: 'exp', label: 'expected edges (1 − p)²', tone: 'ember' },
      { key: 'sub', label: 'possible sub-networks 2^18', tone: 'rose' },
      { key: 'sum', label: 'Σ activations · train / test', tone: 'acid' },
    ]);
    s.side.append(
      ui.group('Dropout mask', pSlider.el, autoTog.el, btn.el, note('Each unit is kept with probability q = 1 − p, independently, on every forward pass. Dropped units output 0 and their edges vanish.')),
      ui.group('Measured · this forward pass', rd.el),
    );

    resample();

    kit.loop((dt) => {
      if (st.auto) { st.acc += dt; if (st.acc >= PERIOD) { st.acc -= PERIOD; resample(); } } else st.acc = 0;
      const ctx = s.ctx, W = s.w, H = s.h, p = st.p, q = 1 - p;
      const compact = W < 560;
      if (compact !== st.tall) { st.tall = compact; s.setHeight(compact ? 620 : null); }
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }
      const pad = clamp(Math.min(W, H) * 0.045, 14, 22);

      // header
      if (compact) {
        text(ctx, `Dropout · forward pass #${st.pass}`, pad, pad + 13, { size: 12.5, weight: 600, color: AC.ink });
        text(ctx, `p = ${p.toFixed(2)} · q = ${q.toFixed(2)}`, W - pad, pad + 13, { size: 10.5, mono: true, weight: 600, color: AC.acid, align: 'right' });
        text(ctx, 'Each unit survives with probability q = 1 − p.', pad, pad + 30, { size: 10, mono: true, color: AC.dim });
        text(ctx, st.auto ? 'auto · re-sample every 0.6 s' : 'manual · press Re-sample', pad, pad + 45, { size: 9.5, mono: true, color: st.auto ? AC.acid : AC.dimmer });
      } else {
        text(ctx, `Dropout · forward pass #${st.pass}`, pad, pad + 13, { size: 13, weight: 600, color: AC.ink });
        text(ctx, `p = ${p.toFixed(2)}   keep q = 1 − p = ${q.toFixed(2)}`, W - pad, pad + 13, { size: 11, mono: true, weight: 600, color: AC.acid, align: 'right' });
        text(ctx, 'Every unit survives independently with probability q = 1 − p.', pad, pad + 31, { size: 10, mono: true, color: AC.dim });
        text(ctx, st.auto ? 'auto · re-sample every 0.6 s' : 'manual · press Re-sample', W - pad, pad + 31, { size: 9.5, mono: true, color: st.auto ? AC.acid : AC.dimmer, align: 'right' });
      }

      const top = compact ? pad + 58 : pad + 46;
      const hh = H - pad - top, lw = compact ? W - 2 * pad : W * 0.56;
      const rx = compact ? pad : pad + lw + 16, rw = compact ? W - 2 * pad : W - pad - rx;

      // ---------- network ----------
      const netTop = top + 26, netH = compact ? 196 : hh - 26, dy = clamp((netH - 34) / 7, 10, 46), r = clamp(dy * 0.34, 5.5, 14);
      const cy = netTop + netH / 2, xs = LX.map((_, i) => pad + lw * (0.11 + 0.78 * i / 2));
      const ys = LX.map((n) => Array.from({ length: n }, (_, k) => cy - (k - (n - 1) / 2) * dy));
      for (let l = 0; l < 3; l++) text(ctx, `${NAMES[l]} · ${LX[l]}`, xs[l], top + 8, { size: 9.5, color: AC.dimmer, align: 'center' });
      // edges incident to a dropped unit: dimmed
      ctx.save(); ctx.lineWidth = 1; ctx.strokeStyle = 'rgba(74,85,104,0.30)';
      for (let l = 0; l < 2; l++) for (let i = 0; i < LX[l]; i++) for (let j = 0; j < LX[l + 1]; j++) {
        if (st.m[l][i] && st.m[l + 1][j]) continue;
        ctx.beginPath(); ctx.moveTo(xs[l], ys[l][i]); ctx.lineTo(xs[l + 1], ys[l + 1][j]); ctx.stroke();
      }
      // surviving paths: acid
      ctx.lineWidth = 1.5; ctx.strokeStyle = AC.acid; ctx.globalAlpha = 0.55; ctx.beginPath();
      for (let l = 0; l < 2; l++) for (let i = 0; i < LX[l]; i++) { if (!st.m[l][i]) continue; for (let j = 0; j < LX[l + 1]; j++) { if (!st.m[l + 1][j]) continue; ctx.moveTo(xs[l], ys[l][i]); ctx.lineTo(xs[l + 1], ys[l + 1][j]); } }
      ctx.stroke(); ctx.restore();
      // nodes
      for (let l = 0; l < 3; l++) for (let j = 0; j < LX[l]; j++) {
        const x = xs[l], y = ys[l][j];
        if (st.m[l][j]) {
          ctx.save(); ctx.fillStyle = COL[l]; ctx.shadowColor = COL[l]; ctx.shadowBlur = r * 0.9; ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill(); ctx.restore();
          ctx.save(); ctx.strokeStyle = '#0b0d12'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.stroke(); ctx.restore();
          if (r >= 7.5) text(ctx, String(j + 1), x, y + 0.5, { size: clamp(r * 0.95, 6.5, 11), mono: true, weight: 600, color: '#0b0d12', align: 'center', base: 'middle' });
        } else {
          ctx.save(); ctx.setLineDash([3, 3]); ctx.fillStyle = 'rgba(13,16,22,0.9)'; ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
          ctx.strokeStyle = '#4a5568'; ctx.lineWidth = 1.4; ctx.stroke(); ctx.restore();
        }
      }
      // ---------- right column: this pass ----------
      const hA = 146, yA = compact ? top + 26 + netH + 14 : top;
      rr(ctx, rx, yA, rw, hA, 10); ctx.fillStyle = '#0e1118'; ctx.fill(); ctx.strokeStyle = '#1a202c'; ctx.lineWidth = 1; ctx.stroke();
      text(ctx, 'THIS FORWARD PASS', rx + 12, yA + 16, { size: 9, weight: 600, color: AC.dimmer });
      text(ctx, 'white tick = expected value', rx + rw - 12, yA + 16, { size: 8.5, color: AC.dimmer, align: 'right' });
      const bx0 = rx + 12 + 78, bx1 = rx + rw - 12 - 46;
      for (let l = 0; l < 3; l++) {
        const yr = yA + 40 + l * 24;
        text(ctx, `${NAMES[l]} · ${LX[l]}`, rx + 12, yr, { size: 10, color: AC.dim });
        hbar(ctx, bx0, yr + 1, bx1 - bx0, st.act[l] / LX[l], COL[l], q);
        text(ctx, `${st.act[l]} / ${LX[l]}`, rx + rw - 12, yr, { size: 10.5, mono: true, weight: 600, color: AC.ink, align: 'right' });
      }
      const ye = yA + 40 + 3 * 24;
      text(ctx, 'edges', rx + 12, ye, { size: 10, color: AC.dim });
      hbar(ctx, bx0, ye + 1, bx1 - bx0, st.surv / TOT_E, AC.acid, q * q);
      text(ctx, `${st.surv} / ${TOT_E}`, rx + rw - 12, ye, { size: 10.5, mono: true, weight: 600, color: AC.ink, align: 'right' });
      text(ctx, 'possible sub-networks', rx + 12, yA + 132, { size: 9.5, color: AC.dimmer });
      text(ctx, `2^${TOT_U} = ${fmtInt(SUB)}`, rx + rw - 12, yA + 132, { size: 10.5, mono: true, weight: 600, color: AC.rose, align: 'right' });

      // ---------- right column: inference-time scaling ----------
      const yC = compact ? yA + hA + 12 : top + hA + 8, hC = compact ? 150 : hh - hA - 8, trainSum = ACT.reduce((a, v, j) => a + v * st.m[1][j], 0), testScaled = q * ASUM;
      rr(ctx, rx, yC, rw, hC, 10); ctx.fillStyle = '#0e1118'; ctx.fill(); ctx.strokeStyle = '#1a202c'; ctx.lineWidth = 1; ctx.stroke();
      text(ctx, 'Inference-time scaling · hidden layer', rx + 12, yC + 17, { size: 11, weight: 600, color: AC.ink });
      text(ctx, `test activations × (1 − p) = ${q.toFixed(2)} — matches E[train]`, rx + 12, yC + 32, { size: 9, color: AC.dim });
      const cap = hC >= 176, cw = rw - 28, cx0 = rx + 14, chartTop = yC + 58;
      const labelsBase = yC + hC - (cap ? 46 : 13), baseline = labelsBase - 13, barH = Math.max(10, baseline - chartTop);
      const barW = Math.min(54, (cw - 28) / 3), gap = (cw - 3 * barW) / 2, yV = (v) => baseline - clamp(v / ASUM, 0, 1) * barH;
      // expected training magnitude reference
      ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = '#e8edf5'; ctx.globalAlpha = 0.3; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(cx0, yV(testScaled) + 0.5); ctx.lineTo(cx0 + cw, yV(testScaled) + 0.5); ctx.stroke(); ctx.restore();
      const bars = [{ v: trainSum, c: AC.plasma, l1: 'train pass', l2: 'Σ a·m', tc: AC.plasma }, { v: ASUM, c: '#4a5568', l1: 'test', l2: 'unscaled', tc: AC.dim }, { v: testScaled, c: AC.acid, l1: 'test ×(1−p)', l2: `× ${q.toFixed(2)}`, tc: AC.acid }];
      bars.forEach((b, i) => {
        const x = cx0 + i * (barW + gap), topB = yV(b.v);
        rr(ctx, x, topB, barW, Math.max(1, baseline - topB), 4); ctx.fillStyle = b.c; ctx.fill();
        text(ctx, b.v.toFixed(2), x + barW / 2, Math.max(chartTop - 6, topB - 6), { size: 10, mono: true, weight: 600, color: b.tc, align: 'center' });
        ctx.save(); ctx.strokeStyle = '#2b3340'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, baseline + 0.5); ctx.lineTo(x + barW, baseline + 0.5); ctx.stroke(); ctx.restore();
        text(ctx, b.l1, x + barW / 2, labelsBase + 1, { size: 9, color: AC.dim, align: 'center' });
        text(ctx, b.l2, x + barW / 2, labelsBase + 12, { size: 8.5, mono: true, color: AC.dimmer, align: 'center' });
      });
      if (cap) {
        text(ctx, 'a = [0.8, 1.2, 0.5, 1.5, 0.3, 0.9, 1.1, 0.7]  (hidden units)', rx + 12, yC + hC - 56, { size: 8, mono: true, color: AC.dimmer });
        text(ctx, 'Inverted dropout (PyTorch): survivors × 1/(1−p) in training,', rx + 12, yC + hC - 28, { size: 8.5, color: AC.dimmer });
        text(ctx, 'so at test time all units are used unscaled — no (1 − p) factor.', rx + 12, yC + hC - 15, { size: 8.5, color: AC.dimmer });
      }

      // auto re-sample progress
      const py = H - pad * 0.45;
      ctx.save(); ctx.fillStyle = '#171c26'; ctx.fillRect(pad, py, W - 2 * pad, 2);
      if (st.auto) { ctx.fillStyle = AC.acid; ctx.globalAlpha = 0.85; ctx.fillRect(pad, py, (W - 2 * pad) * clamp(st.acc / PERIOD, 0, 1), 2); }
      ctx.restore();

      rd.set('p', p.toFixed(2)); rd.set('q', q.toFixed(2));
      rd.set('act', `${st.act[0]} / ${st.act[1]} / ${st.act[2]}`);
      rd.set('units', `${st.act[0] + st.act[1] + st.act[2]} / ${TOT_U}`);
      rd.set('edges', `${st.surv} / ${TOT_E} · ${(st.surv / TOT_E * 100).toFixed(1)}%`);
      rd.set('exp', `${((q * q) * 100).toFixed(1)}% · ${(q * q * TOT_E).toFixed(1)} edges`);
      rd.set('sub', fmtInt(SUB));
      rd.set('sum', `${trainSum.toFixed(2)} / ${testScaled.toFixed(2)}`);
    });

    section(root, 'What dropout does',
      ui.h('p', { html: 'Dropout (Srivastava et al., 2014) is a regulariser for neural networks. On <strong>every forward pass during training</strong>, each unit is independently kept with probability q = 1 − p or temporarily “dropped” with probability p: a dropped unit outputs 0, and all of its incoming and outgoing edges disappear for that pass. The mask is <em>re-sampled on every pass</em>, so the network never sees the same thinned architecture twice. In the canvas, raise p and watch the surviving sub-network shrink — at p = 0.5 about half of the 18 units and roughly a quarter of the 80 edges remain (each edge survives only if both endpoints do, probability (1 − p)²).' }),
      ui.formula('train: &nbsp; r<span class="v">ⱼ</span> ~ Bernoulli(1 − p) &nbsp;&nbsp;&nbsp; ỹ<span class="v">ⱼ</span> = r<span class="v">ⱼ</span> · y<span class="v">ⱼ</span> &nbsp;&nbsp;&nbsp; <span class="lbl">(vanilla dropout, no scaling)</span><br>inverted dropout: &nbsp; ỹ<span class="v">ⱼ</span> = r<span class="v">ⱼ</span> · y<span class="v">ⱼ</span> / (1 − p) &nbsp;&nbsp;&nbsp; test: &nbsp; ỹ<span class="v">ⱼ</span> = y<span class="v">ⱼ</span>'),
      ui.h('p', { html: '<strong>Why p = 0.5 for hidden layers?</strong> At p = 0.5 each unit is kept exactly half the time, which gives the largest number of distinct thinned architectures and the strongest noise — the standard choice for fully connected hidden layers. For input layers a smaller p (0.1–0.2) is usual, because dropping input features (pixels, tokens) throws away raw information; for large layers p is sometimes lowered slightly. The extremes are useless: p = 0 disables dropout, and p = 1 drops everything so the network cannot learn.' })
    );

    section(root, 'Why it prevents co-adaptation — and why it acts like an ensemble',
      ui.h('p', { html: '<strong>No co-adaptation.</strong> Without dropout, hidden units can learn to rely on specific other units being present — fragile “co-adapted” partnerships that fit the training set but do not generalise. Because any unit can vanish on the next pass, a unit cannot count on a particular neighbour; it has to learn features that are useful in many different random contexts. The effect is like training a very large number of thinned sub-networks that share weights, each seeing different data and different architectures, and then averaging their predictions at test time. For a network with n droppable units there are <strong>2ⁿ possible sub-networks</strong> — here 2¹⁸ = 262,144 — and the full network at test time approximates their geometric-mean ensemble without explicitly evaluating any of them.' }),
      ui.h('p', { html: '<strong>In the canvas</strong>, the first bar of the test-time panel sums the 8 example hidden activations over the units that happen to survive this pass, Σ a·m. It jumps around from pass to pass, but on average equals the keep probability times the full sum, E[Σ a·m] = (1 − p)·Σ a. The test-time bars make the matching explicit: the unscaled full sum Σ a is larger, and multiplying it by (1 − p) lands exactly on that expected training magnitude.' })
    );

    section(root, 'Training vs inference: call model.eval() and get the scaling right',
      ui.h('p', { html: '<strong>Disable dropout at inference.</strong> At test time we want a deterministic prediction and we want to use the whole network, not a random half of it. In PyTorch call <code>model.eval()</code> (and <code>torch.no_grad()</code>); in Keras pass <code>training=False</code> (or call <code>model(x, training=False)</code>); in Flax use <code>deterministic=True</code>. If you forget, predictions become noisy, change every run, and average accuracy drops — the classic bug of evaluating while dropout is still active. Dropout layers are automatically skipped in eval mode.' }),
      ui.h('p', { html: '<strong>Two equivalent conventions for keeping the scale right.</strong> (1) <em>Vanilla dropout</em>, as drawn above: during training keep units unscaled, so the expected sum of a layer’s outputs is only (1 − p) times the full sum; at test time, when nothing is dropped, multiply the activations by (1 − p) (equivalently scale the weights by (1 − p)) so the two magnitudes match. (2) <em>Inverted dropout</em>, what modern frameworks implement: during training multiply each surviving activation by <strong>1/(1 − p)</strong> — at p = 0.5, double it. The expected output is then already the full-network output, so at test time all units are used as-is with no scaling and no extra cost. Both give the same expected function; inverted dropout simply moves the correction into training, which is why you never see a (1 − p) factor in PyTorch or TensorFlow inference code.' })
    );

    section(root, null,
      ui.callout('<b>Exam answer (Q3) — dropout.</b> Dropout randomly sets each unit’s activation to zero with probability p (keep probability q = 1 − p) on every training forward pass; masks are re-sampled each pass. It regularises by preventing units from co-adapting: a unit cannot rely on specific neighbours being present, so each learns robust, independently useful features. It can be viewed as training an ensemble of exponentially many (2ⁿ) thinned sub-networks with shared weights and averaging them at test time. p = 0.5 is typical for hidden layers because it maximises the diversity of thinned networks and the noise; smaller p (0.1–0.2) is used for inputs. At inference dropout must be turned off (<code>model.eval()</code> / <code>training=False</code>) so all units are used deterministically. To keep activation magnitudes consistent, vanilla dropout multiplies test-time activations by (1 − p), while inverted dropout instead scales surviving units by 1/(1 − p) during training so no test-time scaling is needed — the convention used by PyTorch and TensorFlow.')
    );
  },
};
