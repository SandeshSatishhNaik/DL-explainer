import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { tanh, sigmoid, clamp } from '../core/math.js';
import { text, arrow, rr } from '../core/canvas.js';

const STEPS = [
  { k: 'idle', label: 'Ready', desc: 'Press Next to run a forward pass, then a backward pass.' },
  { k: 'z1', label: 'z hidden', desc: 'First the hidden layer computes its weighted sums z = W₁x + b₁.' },
  { k: 'h', label: 'h = tanh(z)', desc: 'The non-linearity is applied: h = tanh(z). This is the activation of the hidden layer.' },
  { k: 'y', label: 'y = σ(z₂)', desc: 'The output layer sums W₂h + b₂ and squashes it with a sigmoid into a probability.' },
  { k: 'loss', label: 'loss', desc: 'Loss compares the prediction to the target: L = ½(y − t)².' },
  { k: 'dout', label: 'δ output', desc: 'Backward begins at the output: δ = (y − t)·y(1−y). The chain rule multiplies the loss slope by the sigmoid slope.' },
  { k: 'dhid', label: 'δ hidden', desc: 'Each hidden unit receives δ from every output it feeds, scaled by that weight and its own tanh slope: δⱼ = Σ δ·W₂ⱼ·(1−hⱼ²).' },
  { k: 'grad', label: 'gradients', desc: 'Finally every weight gradient: ∂L/∂w = δ · (input to that weight). These are exactly what the optimiser subtracts.' },
];

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = {
      x: [1.0, 0.5], t: 1, step: 0, auto: false, acc: 0,
      W1: [[0.5, -0.4], [0.3, 0.8]], b1: [0.1, -0.1],
      W2: [0.6, -0.7], b2: 0.05,
    };

    const x1 = ui.slider({ label: 'input x₁', min: -2, max: 2, step: 0.1, value: st.x[0], format: v => v.toFixed(1), onInput: v => { st.x[0] = v; st.step = 0; } });
    const x2 = ui.slider({ label: 'input x₂', min: -2, max: 2, step: 0.1, value: st.x[1], format: v => v.toFixed(1), onInput: v => { st.x[1] = v; st.step = 0; } });
    const tS = ui.slider({ label: 'target t', min: 0, max: 1, step: 1, value: 1, format: v => v, onInput: v => { st.t = v; st.step = 0; } });
    const bNext = ui.button({ label: 'Next step →', variant: '', onClick: () => { st.step = Math.min(STEPS.length - 1, st.step + 1); } });
    const bPrev = ui.button({ label: '← Back', onClick: () => { st.step = Math.max(0, st.step - 1); } });
    const bAuto = ui.button({ label: '▶ Auto walk', onClick: () => { st.auto = !st.auto; if (st.step >= STEPS.length - 1) st.step = 0; bAuto.el.textContent = st.auto ? '❚❚ Stop' : '▶ Auto walk'; } });
    const bReset = ui.button({ label: 'Reset', onClick: () => { st.step = 0; st.auto = false; bAuto.el.textContent = '▶ Auto walk'; shake(); } });

    const reads = ui.reads([
      { key: 'z1', label: 'z₁, z₂', tone: '' },
      { key: 'h', label: 'h₁, h₂', tone: '' },
      { key: 'y', label: 'output y', tone: 'acid' },
      { key: 'L', label: 'loss L', tone: 'rose' },
      { key: 'dout', label: 'δ output', tone: 'ember' },
      { key: 'dhid', label: 'δ hidden', tone: 'ember' },
    ]);

    const noteEl = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' } });
    s.side.append(
      ui.group('Inputs', x1.el, x2.el, tS.el),
      ui.group('Walk the pass', bNext.el, bPrev.el, bAuto.el, bReset.el),
      ui.group('Values', reads.el),
      ui.group('This step', noteEl)
    );

    function shake() {
      const r = () => Math.random() * 0.6 - 0.3;
      st.W1 = [[0.5 + r(), -0.4 + r()], [0.3 + r(), 0.8 + r()]];
      st.W2 = [0.6 + r(), -0.7 + r()];
      st.b1 = [0.1 + r(), -0.1 + r()]; st.b2 = 0.05 + r();
    }

    function compute() {
      const [a, b] = st.x;
      const z1 = [
        st.W1[0][0] * a + st.W1[0][1] * b + st.b1[0],
        st.W1[1][0] * a + st.W1[1][1] * b + st.b1[1],
      ];
      const h = z1.map(tanh);
      const zo = st.W2[0] * h[0] + st.W2[1] * h[1] + st.b2;
      const y = sigmoid(zo);
      const L = 0.5 * (y - st.t) ** 2;
      const dOut = (y - st.t) * y * (1 - y);
      const dW2 = [dOut * h[0], dOut * h[1]];
      const dh = [
        dOut * st.W2[0] * (1 - h[0] ** 2),
        dOut * st.W2[1] * (1 - h[1] ** 2),
      ];
      const dW1 = [
        [dh[0] * a, dh[0] * b],
        [dh[1] * a, dh[1] * b],
      ];
      return { z1, h, zo, y, L, dOut, dW2, dh, dW1 };
    }

    function draw(dt) {
      const { ctx, w: W, h: H } = s;
      if (st.auto) {
        st.acc += dt;
        if (st.acc > 1.5) { st.acc = 0; if (st.step < STEPS.length - 1) st.step++; else { st.auto = false; bAuto.el.textContent = '▶ Auto walk'; } }
      }
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      const D = compute();
      const PH = st.step;
      const topH = H - 92;

      const inX = W * 0.13, hidX = W * 0.5, outX = W * 0.87;
      const yA = topH * 0.3, yB = topH * 0.7, yO = topH * 0.5;
      const R = 34;

      const showH = PH >= 2, showY = PH >= 3, showLoss = PH >= 4;
      const showDout = PH >= 5, showDhid = PH >= 6, showGrad = PH >= 7;

      // ---- edges in -> hidden ----
      for (let j = 0; j < 2; j++) {
        for (let i = 0; i < 2; i++) {
          const w = st.W1[j][i];
          const g = D.dW1[j][i];
          const back = showGrad;
          const col = back ? (g >= 0 ? '#4ade80' : '#ff6b8a') : (w >= 0 ? '#c9f24d' : '#ff6b8a');
          const mag = back ? Math.min(1, Math.abs(g) / 0.1) : Math.min(1, Math.abs(w) / 1.2);
          ctx.save();
          ctx.strokeStyle = col;
          ctx.globalAlpha = PH >= 1 ? 0.28 + mag * 0.62 : 0.12;
          ctx.lineWidth = 1 + mag * 5;
          ctx.beginPath();
          const sy = i === 0 ? yA : yB, dy = j === 0 ? yA : yB;
          ctx.moveTo(inX + 26, sy); ctx.lineTo(hidX - R - 4, dy); ctx.stroke();
          ctx.restore();
          const mx = (inX + 26 + hidX - R - 4) / 2, my = (sy + dy) / 2;
          text(ctx, back ? g.toFixed(3) : w.toFixed(2), mx, my - 6,
            { size: 9.5, mono: true, color: col, align: 'center', alpha: PH >= 1 ? 1 : 0.35 });
        }
      }
      // ---- edges hidden -> out ----
      for (let j = 0; j < 2; j++) {
        const w = st.W2[j], g = D.dW2[j];
        const back = showGrad;
        const col = back ? (g >= 0 ? '#4ade80' : '#ff6b8a') : (w >= 0 ? '#c9f24d' : '#ff6b8a');
        const mag = back ? Math.min(1, Math.abs(g) / 0.1) : Math.min(1, Math.abs(w) / 1.2);
        ctx.save();
        ctx.strokeStyle = col;
        ctx.globalAlpha = showY ? 0.28 + mag * 0.62 : 0.12;
        ctx.lineWidth = 1 + mag * 5;
        ctx.beginPath();
        const sy = j === 0 ? yA : yB;
        ctx.moveTo(hidX + R + 4, sy); ctx.lineTo(outX - R - 4, yO); ctx.stroke();
        ctx.restore();
        const mx = (hidX + R + 4 + outX - R - 4) / 2, my = (sy + yO) / 2;
        text(ctx, back ? g.toFixed(3) : w.toFixed(2), mx, my - 6,
          { size: 9.5, mono: true, color: col, align: 'center', alpha: showY ? 1 : 0.35 });
      }

      // ---- nodes ----
      function node(x, y, val, lbl, active, col) {
        ctx.save();
        ctx.fillStyle = active ? 'rgba(201,242,77,.10)' : '#151a23';
        ctx.strokeStyle = active ? (col || '#c9f24d') : '#2b3340';
        ctx.lineWidth = active ? 2 : 1.4;
        ctx.beginPath(); ctx.arc(x, y, R, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.restore();
        if (val != null) text(ctx, val, x, y + 5, { size: 13, mono: true, color: active ? '#e9edf5' : '#596375', align: 'center', weight: 600 });
        text(ctx, lbl, x, y + R + 16, { size: 10, mono: true, color: active ? '#828d9f' : '#3d4553', align: 'center' });
      }

      node(inX, yA, st.x[0].toFixed(1), 'x₁', true, '#5ee0ff');
      node(inX, yB, st.x[1].toFixed(1), 'x₂', true, '#5ee0ff');
      node(hidX, yA, showH ? D.h[0].toFixed(3) : '?', 'h₁', showH, '#c9f24d');
      node(hidX, yB, showH ? D.h[1].toFixed(3) : '?', 'h₂', showH, '#c9f24d');
      node(outX, yO, showY ? D.y.toFixed(3) : '?', 'ŷ', showY, '#c9f24d');

      // z labels under hidden
      if (PH >= 1) {
        text(ctx, `z=${D.z1[0].toFixed(2)}`, hidX - 54, yA - 6, { size: 9.5, mono: true, color: '#5ee0ff', align: 'right' });
        text(ctx, `z=${D.z1[1].toFixed(2)}`, hidX - 54, yB - 6, { size: 9.5, mono: true, color: '#5ee0ff', align: 'right' });
      }

      // delta badges
      if (showDhid) {
        text(ctx, `δ=${D.dh[0].toFixed(3)}`, hidX, yA - R - 12, { size: 10, mono: true, color: '#ff9d5c', align: 'center' });
        text(ctx, `δ=${D.dh[1].toFixed(3)}`, hidX, yB - R - 12, { size: 10, mono: true, color: '#ff9d5c', align: 'center' });
      }
      if (showDout) {
        text(ctx, `δ=${D.dOut.toFixed(3)}`, outX, yO - R - 12, { size: 10, mono: true, color: '#ff9d5c', align: 'center' });
      }

      // loss badge
      if (showLoss) {
        ctx.save();
        rr(ctx, outX + R + 12, yO - 30, 108, 60, 8);
        ctx.fillStyle = '#160f08'; ctx.fill();
        ctx.strokeStyle = '#4a3220'; ctx.stroke();
        ctx.restore();
        text(ctx, 'target t = ' + st.t, outX + R + 24, yO - 12, { size: 9.5, mono: true, color: '#828d9f' });
        text(ctx, 'L = ' + D.L.toFixed(4), outX + R + 24, yO + 8, { size: 12, mono: true, color: '#ff6b8a' });
        arrow(ctx, outX + R + 4, yO, outX + R + 12, yO, '#4a3220', 1.5);
      }

      // ---- step strip ----
      const sy = H - 62;
      const n = STEPS.length;
      const gap = Math.min(78, (W - 60) / n);
      const startX = Math.max(24, (W - gap * n) / 2);
      STEPS.forEach((S, i) => {
        const x = startX + i * gap;
        const on = i === PH, done = i < PH;
        ctx.save();
        ctx.fillStyle = on ? '#c9f24d' : done ? '#3a4a1e' : '#151a23';
        ctx.beginPath(); ctx.arc(x + 10, sy, on ? 5 : 4, 0, Math.PI * 2); ctx.fill();
        if (i < n - 1) {
          ctx.strokeStyle = done ? '#3a4a1e' : '#1d222d'; ctx.lineWidth = 1.5;
          ctx.beginPath(); ctx.moveTo(x + 16, sy); ctx.lineTo(x + gap - 2, sy); ctx.stroke();
        }
        ctx.restore();
        if (on) text(ctx, S.label, x + 10, sy + 20, { size: 9.5, color: '#c9f24d', align: 'center', mono: true });
      });
      text(ctx, STEPS[PH].label, 20, H - 20, { size: 11.5, mono: true, color: '#e9edf5' });
      noteEl.innerHTML = STEPS[PH].desc;

      reads.set('z1', PH >= 1 ? `${D.z1[0].toFixed(2)}, ${D.z1[1].toFixed(2)}` : '—');
      reads.set('h', showH ? `${D.h[0].toFixed(3)}, ${D.h[1].toFixed(3)}` : '—');
      reads.set('y', showY ? D.y.toFixed(4) : '—');
      reads.set('L', showLoss ? D.L.toFixed(4) : '—');
      reads.set('dout', showDout ? D.dOut.toFixed(4) : '—');
      reads.set('dhid', showDhid ? `${D.dh[0].toFixed(3)}, ${D.dh[1].toFixed(3)}` : '—');
    }

    kit.loop(draw);

    section(root, null,
      ui.formula('δ<sub>out</sub> = (y − t)·<span class="m">y(1−y)</span> &nbsp;·&nbsp; δ<sub>j</sub> = Σ<sub>k</sub> δ<sub>k</sub>·W<sub>k,j</sub>·<span class="m">(1 − h<sub>j</sub>²)</span> &nbsp;·&nbsp; ∂L/∂w<sub>j,i</sub> = δ<sub>j</sub>·x<sub>i</sub>'),
      ui.h('p', { html: 'Backpropagation is the chain rule applied mechanically, one layer at a time, from the output backwards. Step through it above and watch the <strong>deltas propagate leftward</strong>: each edge label switches from its weight to its gradient at the last step.' }),
      ui.h('p', { html: '<strong>The two factors on every δ.</strong> Going backwards through a neuron multiplies two things: the <em>incoming delta</em> and the <em>local derivative of the activation</em>. For the output that is y(1−y); for tanh it is (1−h²). This is why activation choice matters so much — if that local derivative is near zero, the delta is near zero and the weight stops learning. Set a hidden pre-activation large and watch its δ collapse: that is a dead or saturated unit.' }),
      ui.h('p', { html: '<strong>Why we never compute gradients one weight at a time.</strong> Notice δ<sub>j</sub> is computed once per neuron and then reused for every weight feeding into it. That sharing is the whole efficiency argument: one backward pass costs about the same as one forward pass, no matter how many parameters there are. A network with 100 million weights still needs roughly one forward and one backward pass per batch.' }),
      ui.callout('<b>Exam (Q12).</b> Be able to write the four equations in order: forward output, output delta, hidden delta, weight gradient. Then state the update <b>w ← w − η∂L/∂w</b>. If the question asks "why not just use numerical gradients", the answer is cost: numerical differentiation needs one full forward pass per parameter, so 138M parameters would mean 138M passes per step.')
    );
  },
};
