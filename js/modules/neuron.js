import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { ACT_FN, sigmoid, tanh, relu, leaky, gelu, softmax } from '../core/math.js';
import { arrow, text, rr, drawField } from '../core/canvas.js';

export default {
  mount(root, kit) {
    const { math } = kit;
    const s = scaffold(root, { cls: 'tall', side: true });

    const st = {
      x: [1, 0.5, -1], w: [0.8, -0.4, 0.6], b: 0.2, act: 'relu', t: 0,
    };
    const ACTS = { relu, tanh, sigmoid, leaky, gelu };

    // ---- controls ----
    const ctl = [];
    for (let i = 0; i < 3; i++) {
      ctl.push(ui.slider({ label: `input x${i + 1}`, min: -2, max: 2, step: 0.05, value: st.x[i], format: v => v.toFixed(2), onInput: v => { st.x[i] = v; } }).el);
    }
    const wCtl = [];
    for (let i = 0; i < 3; i++) {
      wCtl.push(ui.slider({ label: `weight w${i + 1}`, min: -2, max: 2, step: 0.05, value: st.w[i], format: v => v.toFixed(2), onInput: v => { st.w[i] = v; } }).el);
    }
    const bCtl = ui.slider({ label: 'bias b', min: -2, max: 2, step: 0.05, value: st.b, format: v => v.toFixed(2), onInput: v => { st.b = v; } });
    const actSel = ui.segmented({
      label: 'activation',
      value: 'relu',
      options: [{ value: 'relu', label: 'ReLU' }, { value: 'tanh', label: 'tanh' }, { value: 'sigmoid', label: 'σ' }, { value: 'leaky', label: 'Leaky' }],
      onChange: (v) => { st.act = v; },
    });

    const reads = ui.reads([
      { key: 'z', label: 'weighted sum  z', tone: 'plasma' },
      { key: 'a', label: 'activation  a = f(z)', tone: 'acid' },
      { key: 'term', label: 'Σ w·x', tone: '' },
      { key: 'bias', label: 'bias', tone: '' },
    ]);

    s.side.append(
      ui.group('Inputs → weights', ...ctl, ...wCtl, bCtl.el, actSel.el,
        ui.button({ label: 'Randomize weights', onClick: () => { st.w = st.w.map(() => +(Math.random() * 3 - 1.5).toFixed(2)); st.b = +(Math.random() * 2 - 1).toFixed(2); rebuild(); } }).el),
      ui.group('Live output', reads.el),
      ui.group('What this is', ui.h('p', { style: { fontSize: '12px', color: '#828d9f', lineHeight: '1.6', margin: 0 }, html: 'A neuron computes <b style="color:#e9edf5">z = Σ wᵢxᵢ + b</b>, then squashes it with a non-linear activation. Thicker edges mean larger |w|. Green edges excite, red edges inhibit.' }))
    );

    function rebuild() {
      const sl = s.side.querySelectorAll('input[type=range]');
      for (let i = 0; i < 3; i++) if (sl[i]) { sl[i].value = st.x[i]; sl[i].previousElementSibling.querySelector('output').textContent = st.x[i].toFixed(2); }
      for (let i = 3; i < 6; i++) if (sl[i]) { sl[i].value = st.w[i - 3]; sl[i].previousElementSibling.querySelector('output').textContent = st.w[i - 3].toFixed(2); }
      if (sl[6]) { sl[6].value = st.b; sl[6].previousElementSibling.querySelector('output').textContent = st.b.toFixed(2); }
    }

    // ---- draw ----
    function draw(dt) {
      const { ctx, w: W, h: H } = s;
      st.t += dt;
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      const topH = Math.round(H * 0.63);
      const z = st.x.reduce((a, v, i) => a + v * st.w[i], 0) + st.b;
      const a = ACTS[st.act](z);

      const inX = W * 0.17, neuX = W * 0.5, outX = W * 0.85;
      const ys = [topH * 0.24, topH * 0.5, topH * 0.76];
      const ny = topH * 0.5, nr = Math.min(44, W * 0.055);

      // edges
      st.w.forEach((wt, i) => {
        const mag = Math.min(1, Math.abs(wt) / 2);
        const col = wt >= 0 ? '#c9f24d' : '#ff6b8a';
        ctx.save();
        ctx.strokeStyle = col;
        ctx.globalAlpha = 0.25 + mag * 0.65;
        ctx.lineWidth = 1 + mag * 7;
        ctx.lineCap = 'round';
        const x1 = inX + 22, y1 = ys[i], x2 = neuX - nr * 0.92, y2 = ny;
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
        // flow pulse
        const ph = (st.t * 0.8 + i * 0.33) % 1;
        const px = x1 + (x2 - x1) * ph, py = y1 + (y2 - y1) * ph;
        ctx.globalAlpha = 0.9;
        ctx.fillStyle = col;
        ctx.beginPath(); ctx.arc(px, py, 2.4 + mag * 2, 0, Math.PI * 2); ctx.fill();
        ctx.restore();
        text(ctx, wt.toFixed(2), (x1 + x2) / 2, (y1 + y2) / 2 - 7, { size: 10, mono: true, color: col, align: 'center', alpha: 0.9 });
      });

      // bias edge
      ctx.save();
      ctx.strokeStyle = '#5ee0ff'; ctx.globalAlpha = 0.6; ctx.lineWidth = 1.5; ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(neuX, ny - nr - 46); ctx.lineTo(neuX, ny - nr); ctx.stroke();
      ctx.restore();
      text(ctx, `b = ${st.b.toFixed(2)}`, neuX, ny - nr - 52, { size: 10, mono: true, color: '#5ee0ff', align: 'center' });

      // input nodes
      st.x.forEach((v, i) => {
        ctx.save();
        ctx.fillStyle = '#151a23'; ctx.strokeStyle = '#2b3340'; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(inX, ys[i], 21, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.restore();
        text(ctx, v.toFixed(2), inX, ys[i] + 4, { size: 11, mono: true, color: '#e9edf5', align: 'center' });
        text(ctx, 'x' + (i + 1), inX - 32, ys[i] + 4, { size: 10, mono: true, color: '#596375', align: 'center' });
      });

      // neuron
      const grd = ctx.createRadialGradient(neuX - nr * 0.3, ny - nr * 0.3, nr * 0.1, neuX, ny, nr);
      grd.addColorStop(0, '#1e2a12');
      grd.addColorStop(1, '#0f1410');
      ctx.save();
      ctx.fillStyle = grd; ctx.strokeStyle = '#c9f24d'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(neuX, ny, nr, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.restore();
      text(ctx, z.toFixed(2), neuX, ny + 4, { size: 15, mono: true, color: '#c9f24d', align: 'center', weight: 600 });
      text(ctx, 'z', neuX, ny + nr + 15, { size: 10, mono: true, color: '#596375', align: 'center' });

      // output edge
      arrow(ctx, neuX + nr + 4, ny, outX - 30, ny, '#3d4553', 2);
      text(ctx, `f = ${st.act}`, (neuX + outX) / 2, ny - 9, { size: 10, mono: true, color: '#828d9f', align: 'center' });

      // output node
      ctx.save();
      ctx.fillStyle = a > 0 ? 'rgba(201,242,77,.14)' : 'rgba(255,107,138,.12)';
      ctx.strokeStyle = a > 0 ? '#c9f24d' : '#ff6b8a'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(outX, ny, 30, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.restore();
      text(ctx, a.toFixed(2), outX, ny + 5, { size: 15, mono: true, color: a > 0 ? '#c9f24d' : '#ff6b8a', align: 'center', weight: 600 });
      text(ctx, 'output a', outX, ny + 52, { size: 10, color: '#596375', align: 'center' });

      // ---- activation curve ----
      const cy0 = topH + 10, ch = H - cy0 - 14;
      ctx.save();
      ctx.strokeStyle = '#1d222d'; ctx.beginPath(); ctx.moveTo(18, topH + 2); ctx.lineTo(W - 18, topH + 2); ctx.stroke();
      ctx.restore();

      const box = { x: 46, y: cy0 + 16, w: W - 92, h: ch - 34 };
      const xmin = -6, xmax = 6, ymin = -1.4, ymax = 3;
      const X = v => box.x + ((v - xmin) / (xmax - xmin)) * box.w;
      const Y = v => box.y + box.h - ((v - ymin) / (ymax - ymin)) * box.h;

      ctx.save(); ctx.strokeStyle = '#161b24'; ctx.lineWidth = 1;
      for (let i = 0; i <= 12; i++) { const px = Math.round(X(xmin + (xmax - xmin) * i / 12)) + .5; ctx.beginPath(); ctx.moveTo(px, box.y); ctx.lineTo(px, box.y + box.h); ctx.stroke(); }
      ctx.strokeStyle = '#2b3340'; ctx.beginPath(); ctx.moveTo(box.x, Math.round(Y(0)) + .5); ctx.lineTo(box.x + box.w, Math.round(Y(0)) + .5); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(Math.round(X(0)) + .5, box.y); ctx.lineTo(Math.round(X(0)) + .5, box.y + box.h); ctx.stroke();
      ctx.restore();

      // curve
      ctx.save();
      ctx.strokeStyle = '#c9f24d'; ctx.lineWidth = 2; ctx.lineJoin = 'round';
      ctx.beginPath();
      for (let i = 0; i <= 400; i++) {
        const xv = xmin + (xmax - xmin) * i / 400;
        const yv = Math.max(ymin, Math.min(ymax, ACTS[st.act](xv)));
        const px = X(xv), py = Y(yv);
        i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();

      // current point
      const px = X(math.clamp(z, xmin, xmax)), py = Y(math.clamp(a, ymin, ymax));
      ctx.save();
      ctx.setLineDash([3, 3]); ctx.strokeStyle = '#5ee0ff'; ctx.globalAlpha = 0.5; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(px, Y(0)); ctx.moveTo(px, py); ctx.lineTo(box.x, py); ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
      ctx.fillStyle = '#5ee0ff'; ctx.shadowColor = '#5ee0ff'; ctx.shadowBlur = 12;
      ctx.beginPath(); ctx.arc(px, py, 5, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
      text(ctx, `z=${z.toFixed(2)}`, px + 9, py - 9, { size: 10, mono: true, color: '#5ee0ff' });

      text(ctx, 'activation curve  f(z)', 20, cy0 + 16, { size: 9.5, mono: true, color: '#596375' });

      reads.set('z', z.toFixed(3));
      reads.set('a', a.toFixed(3));
      reads.set('term', st.x.reduce((acc, v, i) => acc + v * st.w[i], 0).toFixed(2));
      reads.set('bias', st.b.toFixed(2));
    }

    s.canvas.style.cursor = 'default';
    kit.loop(draw);

    section(root, null,
      ui.formula('z = <span class="v">Σ wᵢ·xᵢ</span> + b &nbsp;&nbsp;→&nbsp;&nbsp; a = f(z)'),
      ui.h('p', { html: 'An artificial neuron does two things. First it takes a <strong>weighted sum</strong> of its inputs and adds a bias — a linear operation. Then it passes that number through a <strong>non-linear activation function</strong>. Remove the activation and a hundred stacked layers collapse into one linear map, which is why the activation is the part that makes depth meaningful.' }),
      ui.h('p', { html: '<strong>What the bias actually does.</strong> The bias shifts where the activation fires. In the diagram, the dashed cyan line is the bias entering the neuron. Slide it from −2 to +2: at large positive bias the neuron fires for almost any input (it becomes trigger-happy); at large negative bias it stays silent. That is the "threshold shift" your notes describe for the perceptron.' }),
      ui.h('p', { html: '<strong>Reading the edges.</strong> Edge thickness encodes |w| and colour encodes sign — lime means the input excites the neuron, rose means it suppresses it. Try flipping the sign of w₂ and watch the output flip side of the activation curve.' }),
      ui.callout('<b>Exam (Q4).</b> Structure = inputs x₁…xₙ, weights w₁…wₙ, bias b, summation Σwᵢxᵢ + b, activation f, output y = f(z). Draw it exactly as the large diagram above: input column → summation circle → activation → output.')
    );
  },
};
