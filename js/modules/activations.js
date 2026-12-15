import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { ACT_FN, ACT_DERIV, sigmoid, tanh, relu, leaky, gelu, softmax, clamp } from '../core/math.js';
import { axes, plotFn, text } from '../core/canvas.js';

const FNS = {
  sigmoid: { name: 'Sigmoid', f: sigmoid, fn: x => sigmoid(x), d: x => { const y = sigmoid(x); return y * (1 - y); }, rng: '(0, 1)', maxd: 0.25, color: '#5ee0ff', note: 'Saturates hard. Derivative peaks at 0.25 and vanishes for |x| > 4 — the classic vanishing-gradient culprit.' },
  tanh: { name: 'Tanh', f: tanh, fn: x => tanh(x), d: x => 1 - tanh(x) ** 2, rng: '(−1, 1)', maxd: 1, color: '#c9f24d', note: 'Zero-centred, derivative peaks at 1.0. Still saturates, but far healthier than sigmoid for hidden layers.' },
  relu: { name: 'ReLU', f: relu, fn: x => relu(x), d: x => (x > 0 ? 1 : 0), rng: '[0, ∞)', maxd: 1, color: '#ff9d5c', note: 'Constant gradient of 1 on the positive side — no saturation. But it dies: any unit stuck negative receives zero gradient forever.' },
  leaky: { name: 'Leaky ReLU', f: x => leaky(x), fn: x => leaky(x), d: x => (x > 0 ? 1 : 0.01), rng: '(−∞, ∞)', maxd: 1, color: '#a78bfa', note: 'Same as ReLU but a 0.01 slope below zero, so dead units can still recover.' },
  gelu: { name: 'GELU', f: gelu, fn: x => gelu(x), d: x => { const t = tanh(0.7978845608 * (x + 0.044715 * x ** 3)); return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * 0.7978845608 * (1 + 3 * 0.044715 * x * x); }, rng: '≈(−0.17, ∞)', maxd: 1.1, color: '#4ade80', note: 'Smooth ReLU. Default in BERT and GPT — differentiable everywhere, which helps optimisation.' },
};

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = { sel: 'relu', x: 1.5, showDeriv: true, compare: false };

    const opts = Object.entries(FNS).map(([k, v]) => ({ value: k, label: v.name }));
    const pick = ui.select({ label: 'function', options: opts, value: st.sel, onChange: v => { st.sel = v; info(); } });
    const xSlider = ui.slider({ label: 'input x', min: -6, max: 6, step: 0.05, value: st.x, format: v => v.toFixed(2), onInput: v => { st.x = v; } });
    const dv = ui.toggle({ label: 'show derivative', value: true, onChange: v => { st.showDeriv = v; } });
    const cmp = ui.toggle({ label: 'compare all five', value: false, onChange: v => { st.compare = v; } });

    const reads = ui.reads([
      { key: 'f', label: 'f(x)', tone: 'acid' },
      { key: 'd', label: "f'(x)", tone: 'plasma' },
      { key: 'rng', label: 'range', tone: '' },
      { key: 'sat', label: 'gradient health', tone: '' },
    ]);
    const info = () => {
      const F = FNS[st.sel];
      reads.set('f', F.fn(st.x).toFixed(4));
      reads.set('d', F.d(st.x).toFixed(4));
      reads.set('rng', F.rng);
      const g = F.d(st.x);
      reads.set('sat', Math.abs(g) < 0.02 ? 'saturated ✕' : Math.abs(g) < 0.15 ? 'weak' : 'healthy ✓');
      noteEl.innerHTML = F.note;
    };
    const noteEl = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' } });

    s.side.append(
      ui.group('Controls', pick.el, xSlider.el, dv.el, cmp.el),
      ui.group('At this x', reads.el),
      ui.group('Why it matters', noteEl)
    );
    info();

    function draw() {
      const { ctx, w: W, h: H } = s;
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }
      const box = { x: 56, y: 46, w: W - 92, h: H - 108 };
      const o = { xmin: -6, xmax: 6, ymin: -1.5, ymax: 2.6 };
      const ax = axes(ctx, box, { ...o, gx: 12, gy: 8 });

      if (st.compare) {
        Object.entries(FNS).forEach(([k, F]) => {
          plotFn(ctx, box, F.fn, { ...o, color: F.color, lw: 1.8 });
          text(ctx, F.name, W - 20, 24 + Object.keys(FNS).indexOf(k) * 0, { size: 1, color: '#000' });
        });
        let ly = 22;
        Object.entries(FNS).forEach(([k, F]) => {
          text(ctx, F.name, 20, ly, { size: 10, color: F.color, mono: true });
          ly += 14;
        });
      } else {
        const F = FNS[st.sel];
        plotFn(ctx, box, F.fn, { ...o, color: F.color, lw: 2.4 });
        if (st.showDeriv) plotFn(ctx, box, F.d, { ...o, color: '#5ee0ff', lw: 1.6, dash: [5, 4] });

        const px = ax.X(st.x), py = ax.Y(F.fn(st.x));
        ctx.save();
        ctx.setLineDash([3, 3]); ctx.strokeStyle = '#33404f'; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(px, box.y + box.h); ctx.lineTo(px, py); ctx.stroke();
        ctx.restore();
        ctx.save();
        ctx.fillStyle = F.color; ctx.shadowColor = F.color; ctx.shadowBlur = 14;
        ctx.beginPath(); ctx.arc(px, py, 5.5, 0, Math.PI * 2); ctx.fill();
        ctx.restore();
        if (st.showDeriv) {
          const dpy = ax.Y(clamp(F.d(st.x), o.ymin, o.ymax));
          ctx.save();
          ctx.fillStyle = '#5ee0ff'; ctx.shadowColor = '#5ee0ff'; ctx.shadowBlur = 10;
          ctx.beginPath(); ctx.arc(px, dpy, 3.6, 0, Math.PI * 2); ctx.fill();
          ctx.restore();
        }
        text(ctx, `x = ${st.x.toFixed(2)}`, px + 10, box.y + box.h - 6, { size: 10, mono: true, color: '#828d9f' });
        text(ctx, `f(x) = ${F.fn(st.x).toFixed(3)}`, px + 10, py - 10, { size: 10, mono: true, color: F.color });
      }

      // axis labels
      text(ctx, 'x', box.x + box.w + 8, ax.Y(0) + 4, { size: 11, mono: true, color: '#596375' });
      text(ctx, 'f(x)', box.x - 10, box.y + 12, { size: 10, mono: true, color: '#596375', align: 'right' });
      text(ctx, '−6', ax.X(-6), box.y + box.h + 16, { size: 9, mono: true, color: '#3d4553', align: 'center' });
      text(ctx, '0', ax.X(0), box.y + box.h + 16, { size: 9, mono: true, color: '#3d4553', align: 'center' });
      text(ctx, '6', ax.X(6), box.y + box.h + 16, { size: 9, mono: true, color: '#3d4553', align: 'center' });
      if (st.showDeriv) text(ctx, '- -  derivative', box.x + box.w - 4, box.y - 12, { size: 9.5, mono: true, color: '#5ee0ff', align: 'right' });
    }
    kit.loop(draw);

    section(root, null,
      ui.formula('σ(x) = 1/(1+e<sup>−x</sup>)&nbsp;&nbsp;·&nbsp;&nbsp;tanh(x) = (e<sup>x</sup>−e<sup>−x</sup>)/(e<sup>x</sup>+e<sup>−x</sup>)&nbsp;&nbsp;·&nbsp;&nbsp;ReLU(x) = max(0, x)'),
      ui.h('p', { html: 'An activation function exists to break linearity. Without one, <em>W₂(W₁x) = (W₂W₁)x</em> — the whole network is a single matrix, no matter how deep. The activation is what lets a network bend its decision boundary into a spiral instead of a straight line.' }),
      ui.h('p', { html: '<strong>The distinguishing property is the derivative, not the shape.</strong> Drag <em>x</em> out to ±5 and watch the dashed derivative curve. Sigmoid peaks at 0.25 and tanh at 1.0, then both fall to zero — that is saturation, and it is exactly what causes vanishing gradients in deep stacks. ReLU holds a constant 1.0 for every positive input, which is why it trains cleanly in depth.' }),
      ui.callout('<b>Exam (Q2).</b> The three-column table is: function → output range → main use. Then add: sigmoid/tanh saturate and vanish; ReLU is cheap and fast; ReLU can die. That last sentence is what earns the extra mark.', 'warn'),
      ui.h('p', { html: '<strong>Softmax</strong> is a different animal — it is not applied elementwise but across a whole vector, turning raw logits into a probability distribution that sums to 1. Its job is the output layer of a multi-class classifier, not the hidden layer.' }),
      ui.h('p', { html: '<b>Q7 worked by hand.</b> Logits <span style="font-family:var(--mono)">z = [2.0, 1.0, 0.1]</span>. Step 1, exponentiate: e<sup>2.0</sup> = 7.389, e<sup>1.0</sup> = 2.718, e<sup>0.1</sup> = 1.105. Step 2, sum: 7.389 + 2.718 + 1.105 = <b>11.212</b>. Step 3, divide each by the sum: 7.389/11.212 = <b>0.659</b>, 2.718/11.212 = <b>0.242</b>, 1.105/11.212 = <b>0.099</b>. The three probabilities sum to 1.000 and the first class wins — nothing was lost, only rescaled into a distribution. Note the ordering is preserved: softmax is monotonic, so argmax(softmax(z)) = argmax(z), which is why accuracy can be computed from logits without ever applying it.' }),
      ui.h('p', { html: '<strong>Why subtract the max (the numerical detail that earns marks).</strong> Naively computing e<sup>z</sup> overflows for logits above ~88 in float32. The standard implementation computes e<sup>z−max(z)</sup> and divides by the sum of those — algebraically identical, because the e<sup>max</sup> cancels top and bottom, but numerically safe. Combined with the cross-entropy loss it simplifies to logsumexp(z) − z<sub>y</sub>, which is why frameworks fuse softmax with the loss and never expose the intermediate probabilities.' })
    );
  },
};
