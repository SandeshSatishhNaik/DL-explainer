import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { axes, plotFn, text, pointMarker } from '../core/canvas.js';

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = { mode: 'bce', p: 0.9, y: 1 };

    const mode = ui.segmented({
      label: 'loss function', value: 'bce',
      options: [{ value: 'mse', label: 'MSE' }, { value: 'bce', label: 'BCE' }, { value: 'cce', label: 'CCE' }],
      onChange: v => { st.mode = v; refresh(); },
    });
    const pS = ui.slider({ label: 'predicted probability for the true class  p', min: 0.005, max: 0.995, step: 0.005, value: st.p, format: v => v.toFixed(3), onInput: v => { st.p = v; refresh(); } });
    const yT = ui.toggle({ label: 'true label = 1 (uncheck → 0)', value: true, onChange: v => { st.y = v ? 1 : 0; refresh(); } });

    const reads = ui.reads([
      { key: 'l', label: 'loss L', tone: 'rose' },
      { key: 'g', label: 'dL/dp', tone: 'plasma' },
      { key: 'verdict', label: 'verdict', tone: '' },
    ]);

    const note = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' } });
    s.side.append(ui.group('Setup', mode.el, pS.el, yT.el), ui.group('At this prediction', reads.el), ui.group('Reading', note));

    const cap = (v) => Math.max(0.005, Math.min(0.995, v));
    function loss(p) {
      p = cap(p);
      if (st.mode === 'mse') return (p - st.y) ** 2;
      if (st.mode === 'bce') return -(st.y * Math.log(p) + (1 - st.y) * Math.log(1 - p));
      return -Math.log(p); // cce with one-hot target on the true class
    }
    function grad(p) {
      p = cap(p);
      if (st.mode === 'mse') return 2 * (p - st.y);
      if (st.mode === 'bce') return -(st.y / p) + (1 - st.y) / (1 - p);
      return -1 / p;
    }
    const STYLE = {
      mse: { color: '#ff9d5c', name: 'Mean Squared Error', f: '(ŷ − y)²', note: 'Bounded, gentle gradient. On a probability output, MSE has a <b>vanishing gradient when the model is confidently wrong</b> — exactly when you most want a big correction.' },
      bce: { color: '#5ee0ff', name: 'Binary Cross-Entropy', f: '−[y·log p + (1−y)·log(1−p)]', note: 'Blows up as p → 0, so a confident wrong answer gets a <b>huge gradient</b>. Combined with sigmoid the derivative collapses to the clean form (p − y). This is why every binary classifier uses it.' },
      cce: { color: '#c9f24d', name: 'Categorical Cross-Entropy', f: '−Σ yᵢ·log pᵢ', note: 'For one-hot targets this reduces to −log p<sub>true</sub>. Only the true-class probability matters — the other classes enter only through the softmax constraint that everything sums to 1.' },
    };

    function refresh() {
      const L = loss(st.p), G = grad(st.p), S = STYLE[st.mode];
      reads.set('l', L.toFixed(4));
      reads.set('g', G.toFixed(4));
      reads.set('verdict', L > 2 ? 'catastrophic' : L > 0.7 ? 'bad' : L > 0.2 ? 'ok' : 'confident ✓');
      note.innerHTML = S.note;
    }

    function draw() {
      const { ctx, w: W, h: H } = s;
      const compact = W < 560;
      if (compact !== st.tall) { st.tall = compact; s.setHeight(compact ? 600 : null); }
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }
      const S = STYLE[st.mode];
      const splitX = W * 0.56;

      // ---- loss curve ----
      const b1 = compact ? { x: 54, y: 136, w: W - 72, h: 176 } : { x: 58, y: 56, w: splitX - 92, h: H - 132 };
      const o1 = { xmin: 0, xmax: 1, ymin: 0, ymax: st.mode === 'mse' ? 1.05 : 5 };
      const ax1 = axes(ctx, b1, { ...o1, gx: 5, gy: 5 });
      ctx.save(); ctx.beginPath(); ctx.rect(b1.x, b1.y, b1.w, b1.h); ctx.clip();
      plotFn(ctx, b1, loss, { ...o1, color: S.color, lw: 2.4 });
      ctx.restore();
      text(ctx, S.name, 20, 22, { size: 11.5, mono: true, color: S.color });
      text(ctx, S.f, 20, 40, { size: 10.5, mono: true, color: '#596375' });
      text(ctx, 'p  (probability of true class)', b1.x + b1.w / 2, compact ? b1.y + b1.h + 34 : H - 34, { size: 10, color: '#596375', align: 'center' });
      text(ctx, 'loss', b1.x - 10, b1.y + 10, { size: 9.5, mono: true, color: '#596375', align: 'right' });
      [0, 0.5, 1].forEach(v => text(ctx, v.toFixed(1), ax1.X(v), b1.y + b1.h + 15, { size: 9, mono: true, color: '#3d4553', align: 'center' }));

      pointMarker(ctx, b1, st.p, Math.min(loss(st.p), o1.ymax), { ...o1, color: S.color, r: 5 });

      // ---- derivative panel ----
      const b2 = compact ? { x: 54, y: 384, w: W - 72, h: 120 } : { x: splitX + 24, y: 56, w: W - splitX - 70, h: H - 132 };
      const o2 = { xmin: 0, xmax: 1, ymin: -6, ymax: 2 };
      const ax2 = axes(ctx, b2, { ...o2, gx: 3, gy: 4 });
      ctx.save(); ctx.beginPath(); ctx.rect(b2.x, b2.y, b2.w, b2.h); ctx.clip();
      plotFn(ctx, b2, grad, { ...o2, color: '#5ee0ff', lw: 2 });
      ctx.restore();
      text(ctx, 'dL/dp   (gradient strength)', compact ? 20 : splitX + 24, compact ? 372 : 22, { size: 10.5, mono: true, color: '#5ee0ff' });
      const gv = Math.max(o2.ymin, Math.min(o2.ymax, grad(st.p)));
      pointMarker(ctx, b2, st.p, gv, { ...o2, color: '#5ee0ff', r: 4.5 });
      [0, 0.5, 1].forEach(v => text(ctx, v.toFixed(1), ax2.X(v), b2.y + b2.h + 15, { size: 9, mono: true, color: '#3d4553', align: 'center' }));

      // ---- big numeric readout ----
      if (compact) {
        const x2 = W * 0.5;
        text(ctx, `p = ${st.p.toFixed(3)}`, 20, 548, { size: 12.5, mono: true, color: '#e9edf5' });
        text(ctx, `y = ${st.y}`, x2, 548, { size: 12.5, mono: true, color: '#828d9f' });
        text(ctx, `L = ${loss(st.p).toFixed(4)}`, 20, 574, { size: 12.5, mono: true, color: S.color });
        text(ctx, `∂L/∂p = ${grad(st.p).toFixed(3)}`, x2, 574, { size: 12.5, mono: true, color: '#5ee0ff' });
      } else {
        const by = H - 16;
        text(ctx, `p = ${st.p.toFixed(3)}`, 24, by, { size: 13, mono: true, color: '#e9edf5' });
        text(ctx, `y = ${st.y}`, 24 + 130, by, { size: 13, mono: true, color: '#828d9f' });
        text(ctx, `L = ${loss(st.p).toFixed(4)}`, 24 + 210, by, { size: 13, mono: true, color: S.color });
        text(ctx, `∂L/∂p = ${grad(st.p).toFixed(3)}`, 24 + 360, by, { size: 13, mono: true, color: '#5ee0ff' });
      }
    }
    refresh();
    kit.loop(draw);

    section(root, null,
      ui.formula('MSE: L = ½Σ(ŷ−y)² &nbsp;·&nbsp; BCE: L = −[y·log p + (1−y)·log(1−p)] &nbsp;·&nbsp; CCE: L = −<span class="v">Σ yᵢ log pᵢ</span>'),
      ui.h('p', { html: 'A loss function is the only signal a network ever gets about whether it is right. It compresses "how wrong am I?" into a single number, and the gradient of that number is what backpropagation ships backward. Pick the wrong loss and the gradients lie to you.' }),
      ui.h('p', { html: '<strong>The key experiment.</strong> Set p = 0.01 with y = 1 — confidently wrong. Now toggle between MSE and BCE. Under MSE the loss is a tame 0.98 with gradient ≈ −1.98. Under BCE the loss explodes past 4.6 and the gradient is ≈ −100. Cross-entropy is telling the network: <em>this mistake is severe, fix it fast</em>. MSE cannot express that, because squaring caps how upset it can get.' }),
      ui.h('p', { html: '<strong>Why CCE looks like BCE.</strong> With a one-hot target, only one term of −Σyᵢlog pᵢ survives, giving −log p<sub>true</sub>. The softmax guarantees the other probabilities squeeze down as p<sub>true</sub> rises, so the constraint is enforced structurally rather than through extra terms.' }),
      ui.callout('<b>Exam (Q3, Q12).</b> Match the loss to the task: <b>MSE</b> → regression, <b>BCE</b> → binary (Pass/Fail, Spam/Not Spam), <b>CCE</b> → multi-class (digits 0–9). A loss answer with the wrong pairing loses the mark even if the formula is right.')
    );
  },
};
