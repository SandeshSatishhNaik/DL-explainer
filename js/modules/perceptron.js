import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { mulberry32 } from '../core/math.js';
import { text } from '../core/canvas.js';

const DATA = {
  AND: { pts: [[-0.7, -0.7, -1], [-0.7, 0.7, -1], [0.7, -0.7, -1], [0.7, 0.7, 1]], label: 'AND' },
  OR: { pts: [[-0.7, -0.7, -1], [-0.7, 0.7, 1], [0.7, -0.7, 1], [0.7, 0.7, 1]], label: 'OR' },
  NAND: { pts: [[-0.7, -0.7, 1], [-0.7, 0.7, 1], [0.7, -0.7, 1], [0.7, 0.7, -1]], label: 'NAND' },
  XOR: { pts: [[-0.7, -0.7, -1], [-0.7, 0.7, 1], [0.7, -0.7, 1], [0.7, 0.7, -1]], label: 'XOR ✕' },
};

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = { set: 'AND', w: [0.3, -0.4], b: 0.1, lr: 0.15, epoch: 0, errs: 0, running: false, acc: 0 };

    const setSel = ui.segmented({
      label: 'dataset',
      value: 'AND',
      options: Object.keys(DATA).map(k => ({ value: k, label: k })),
      onChange: v => { st.set = v; reset(); },
    });
    const lr = ui.slider({ label: 'learning rate', min: 0.01, max: 0.5, step: 0.01, value: st.lr, format: v => v.toFixed(2), onInput: v => { st.lr = v; } });
    const btnRun = ui.button({ label: '▶ Train', variant: '', onClick: () => { st.running = !st.running; btnRun.el.textContent = st.running ? '❚❚ Pause' : '▶ Train'; } });
    const btnStep = ui.button({ label: 'Step 1 epoch', onClick: () => { trainEpoch(); } });
    const btnReset = ui.button({ label: 'Reset weights', onClick: reset });

    const reads = ui.reads([
      { key: 'w1', label: 'w₁', tone: '' },
      { key: 'w2', label: 'w₂', tone: '' },
      { key: 'b', label: 'bias b', tone: 'plasma' },
      { key: 'ep', label: 'epoch', tone: '' },
      { key: 'err', label: 'errors', tone: 'rose' },
      { key: 'acc', label: 'accuracy', tone: 'acid' },
    ]);

    s.side.append(
      ui.group('Dataset', setSel.el, lr.el),
      ui.group('Training', btnRun.el, btnStep.el, btnReset.el),
      ui.group('State', reads.el),
      ui.group('Why XOR fails', ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' }, html: 'A single perceptron can only draw <b style="color:#e9edf5">one straight line</b>. XOR needs two. Switch to XOR and press Train: the errors never reach zero because no line exists that separates it. That failure is exactly why hidden layers were invented.' }))
    );

    function reset() {
      const r = mulberry32(Date.now() & 0xffff);
      st.w = [(r() * 2 - 1) * 0.5, (r() * 2 - 1) * 0.5]; st.b = (r() * 2 - 1) * 0.3;
      st.epoch = 0; st.errs = 0; st.running = false;
      btnRun.el.textContent = '▶ Train';
    }

    function trainEpoch() {
      const pts = DATA[st.set].pts;
      let errs = 0;
      for (const [x1, x2, y] of pts) {
        const z = st.w[0] * x1 + st.w[1] * x2 + st.b;
        const p = z >= 0 ? 1 : -1;
        if (p !== y) {
          errs++;
          st.w[0] += st.lr * y * x1;
          st.w[1] += st.lr * y * x2;
          st.b += st.lr * y;
        }
      }
      st.epoch++;
      st.errs = errs;
      const correct = pts.filter(([x1, x2, y]) => ((st.w[0] * x1 + st.w[1] * x2 + st.b >= 0 ? 1 : -1) === y)).length;
      st.acc = correct / pts.length;
    }

    function draw(dt) {
      const { ctx, w: W, h: H } = s;
      if (st.running) {
        if (st.epoch % 2 === 0 || true) trainEpoch();
        if (st.errs === 0 && st.epoch > 1) { st.running = false; btnRun.el.textContent = '▶ Train'; }
      }
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      const pad = 56;
      const sz = Math.min(W - pad * 2, H - pad * 2);
      const ox = (W - sz) / 2, oy = (H - sz) / 2;
      const X = v => ox + ((v + 1.4) / 2.8) * sz;
      const Y = v => oy + sz - ((v + 1.4) / 2.8) * sz;

      // grid + axes
      ctx.save(); ctx.strokeStyle = '#141821'; ctx.lineWidth = 1;
      for (let i = 0; i <= 7; i++) {
        const t = i / 7;
        ctx.beginPath(); ctx.moveTo(ox + t * sz, oy); ctx.lineTo(ox + t * sz, oy + sz); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(ox, oy + t * sz); ctx.lineTo(ox + sz, oy + t * sz); ctx.stroke();
      }
      ctx.strokeStyle = '#2b3340';
      ctx.beginPath(); ctx.moveTo(X(0), oy); ctx.lineTo(X(0), oy + sz); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(ox, Y(0)); ctx.lineTo(ox + sz, Y(0)); ctx.stroke();
      ctx.restore();

      // shaded decision half-planes
      const [w1, w2] = st.w, b = st.b;
      ctx.save();
      ctx.beginPath(); ctx.rect(ox, oy, sz, sz); ctx.clip();
      const N = 64;
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        const xv = -1.4 + (i + .5) / N * 2.8, yv = -1.4 + (j + .5) / N * 2.8;
        const z = w1 * xv + w2 * yv + b;
        ctx.fillStyle = z >= 0 ? 'rgba(201,242,77,0.075)' : 'rgba(255,107,138,0.065)';
        ctx.fillRect(ox + i / N * sz, oy + j / N * sz, sz / N + 1, sz / N + 1);
      }
      ctx.restore();

      // decision line w1*x + w2*y + b = 0
      if (Math.abs(w2) > 1e-6) {
        const f = (xv) => (-w1 * xv - b) / w2;
        ctx.save();
        ctx.strokeStyle = '#e9edf5'; ctx.lineWidth = 2;
        ctx.shadowColor = '#e9edf5'; ctx.shadowBlur = 8;
        ctx.beginPath();
        let started = false;
        for (let i = 0; i <= 200; i++) {
          const xv = -1.4 + (2.8 * i) / 200, yv = f(xv);
          if (yv < -1.4 || yv > 1.4) { started = false; continue; }
          const px = X(xv), py = Y(yv);
          started ? ctx.lineTo(px, py) : (ctx.moveTo(px, py), started = true);
        }
        ctx.stroke();
        ctx.restore();
      } else if (Math.abs(w1) > 1e-6) {
        const xv = -b / w1;
        ctx.save(); ctx.strokeStyle = '#e9edf5'; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(X(xv), oy); ctx.lineTo(X(xv), oy + sz); ctx.stroke(); ctx.restore();
      }

      // points
      const pts = DATA[st.set].pts;
      pts.forEach(([x1, x2, y]) => {
        const z = w1 * x1 + w2 * x2 + b;
        const pred = z >= 0 ? 1 : -1;
        const wrong = pred !== y;
        const col = y === 1 ? '#c9f24d' : '#ff6b8a';
        ctx.save();
        if (wrong) {
          ctx.strokeStyle = '#ff9d5c'; ctx.lineWidth = 2;
          ctx.beginPath(); ctx.arc(X(x1), Y(x2), 15, 0, Math.PI * 2); ctx.stroke();
        }
        ctx.fillStyle = col;
        ctx.shadowColor = col; ctx.shadowBlur = 12;
        ctx.beginPath(); ctx.arc(X(x1), Y(x2), 8, 0, Math.PI * 2); ctx.fill();
        ctx.restore();
        text(ctx, `(${x1 > 0 ? 1 : 0},${x2 > 0 ? 1 : 0})`, X(x1), Y(x2) - 16, { size: 9, mono: true, color: '#596375', align: 'center' });
      });

      // labels
      text(ctx, '+ class', ox + 8, oy + 14, { size: 10, color: '#c9f24d', mono: true });
      text(ctx, '− class', ox + 8, oy + 28, { size: 10, color: '#ff6b8a', mono: true });
      text(ctx, `w₁x₁ + w₂x₂ + b = 0`, ox + sz, oy + 14, { size: 10, mono: true, color: '#828d9f', align: 'right' });

      if (DATA[st.set].pts.length <= 4) {
        text(ctx, DATA[st.set].label.replace(' ✕', '') + (st.set === 'XOR' ? '  · linearly inseparable' : '  · linearly separable'),
          W / 2, H - 14, { size: 10.5, mono: true, color: st.set === 'XOR' ? '#ff9d5c' : '#596375', align: 'center' });
      }

      reads.set('w1', st.w[0].toFixed(3));
      reads.set('w2', st.w[1].toFixed(3));
      reads.set('b', st.b.toFixed(3));
      reads.set('ep', st.epoch);
      reads.set('err', st.errs);
      reads.set('acc', (st.acc * 100).toFixed(0) + '%');
    }
    reset();
    kit.loop(draw);

    section(root, null,
      ui.formula('if y·(w·x + b) ≤ 0 &nbsp;then&nbsp; w ← w + η·y·x ,&nbsp; b ← b + η·y'),
      ui.h('p', { html: 'The perceptron learning rule is brutally simple: <strong>only update on a mistake</strong>. For every point it misclassifies, it nudges the weight vector toward the input scaled by the true label. If the prediction is right, nothing happens. Run it on AND and the boundary settles in a few epochs.' }),
      ui.h('p', { html: '<strong>The XOR problem is the important one.</strong> Switch to XOR and train. Accuracy oscillates around 50% forever. There is no single straight line that puts (0,0) and (1,1) on one side and (0,1), (1,0) on the other. This is Minsky & Papert<span style="font-size:10px">\'</span>s 1969 result, and it is the reason the field went quiet until multilayer networks and backpropagation returned.' }),
      ui.callout('<b>Exam (Q5, Q10).</b> Q5 is the bias numerical: z = Σwx + b, then step(z ≥ θ). Q10 is the AND-gate code with w₁=w₂=1, b=−1.5 — only (1,1) gives z = 0.5 ≥ 0. Mention that XOR cannot be solved this way, and you have covered both questions in one diagram.')
    );
  },
};
