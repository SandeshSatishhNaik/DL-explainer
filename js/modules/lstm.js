import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { clamp, fmtInt } from '../core/math.js';
import { text, rr, arrow } from '../core/canvas.js';

const sig = z => 1 / (1 + Math.exp(-z));
const tanh = Math.tanh;

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = {
      x: 1.0, hPrev: 0.5, cPrev: 0.8,
      Wf: 0.9, Uf: 0.6, bf: 0.4,
      Wi: 0.7, Ui: -0.5, bi: -0.2,
      Wg: 1.1, Ug: 0.8, bg: 0.1,
      Wo: 0.8, Uo: 0.9, bo: 0.3,
      view: 'cell', steps: 16,
    };

    const viewSel = ui.segmented({
      label: 'view', value: 'cell',
      options: [{ value: 'cell', label: 'Cell' }, { value: 'memory', label: 'Memory' }],
      onChange: v => { st.view = v; ctlCell.style.display = v === 'cell' ? '' : 'none'; ctlMem.style.display = v === 'memory' ? '' : 'none'; },
    });

    const xS = ui.slider({ label: 'input xₜ', min: -2, max: 2, step: 0.1, value: st.x, format: v => v.toFixed(1), onInput: v => { st.x = v; } });
    const hS = ui.slider({ label: 'previous hₜ₋₁', min: -1, max: 1, step: 0.05, value: st.hPrev, format: v => v.toFixed(2), onInput: v => { st.hPrev = v; } });
    const cS = ui.slider({ label: 'previous Cₜ₋₁', min: -1.5, max: 1.5, step: 0.05, value: st.cPrev, format: v => v.toFixed(2), onInput: v => { st.cPrev = v; } });
    const bfS = ui.slider({ label: 'forget bias b_f  (memory strength)', min: -2, max: 4, step: 0.1, value: st.bf, format: v => v.toFixed(1), onInput: v => { st.bf = v; } });

    const ctlCell = ui.group('Cell inputs', xS.el, hS.el, cS.el);
    const ctlMem = ui.group('Memory experiment', bfS.el, ui.h('p', { style: { fontSize: '10.5px', color: '#596375', margin: 0, lineHeight: '1.55' }, html: 'The input is a pulse: 1 for the first 4 steps, then 0. Watch how long the cell state remembers it.' }));
    ctlMem.style.display = 'none';

    const kpis = ui.kpis([
      { key: 'f', label: 'forget f', tone: 'rose' },
      { key: 'i', label: 'input i', tone: 'acid' },
      { key: 'o', label: 'output o', tone: 'plasma' },
      { key: 'C', label: 'Cₜ', tone: 'ember' },
      { key: 'h', label: 'hₜ', tone: '' },
    ]);
    const eqEl = ui.h('div', { style: { fontFamily: 'var(--mono)', fontSize: '10.5px', color: '#828d9f', lineHeight: '1.9' } });
    const noteEl = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' } });

    s.side.append(
      ui.group('View', viewSel.el),
      ctlCell, ctlMem,
      ui.group('Gates', kpis.el),
      ui.group('Arithmetic', eqEl),
      ui.group('Reading it', noteEl)
    );

    function gates(x = st.x, h = st.hPrev, c = st.cPrev) {
      const f = sig(st.Wf * x + st.Uf * h + st.bf);
      const i = sig(st.Wi * x + st.Ui * h + st.bi);
      const g = tanh(st.Wg * x + st.Ug * h + st.bg);
      const o = sig(st.Wo * x + st.Uo * h + st.bo);
      const C = f * c + i * g;
      const hNew = o * tanh(C);
      return { f, i, g, o, C, h: hNew };
    }

    // ---------- cell diagram ----------
    function drawCell(ctx, W, H) {
      const G = gates();
      const laneY = H * 0.24;
      const gateY = H * 0.66;
      const boxW = Math.min(126, W * 0.155);
      const boxH = 74;
      const gateX = [0, 1, 2, 3].map(k => W * 0.10 + k * (W * 0.215));
      const centers = gateX.map(x => x + boxW / 2);

      text(ctx, 'One LSTM cell', 20, 24, { size: 12.5, mono: true, color: '#e9edf5' });
      text(ctx, 'the cell state C is a highway — gates decide what to erase, write and reveal', 20, 42, { size: 9.5, mono: true, color: '#596375' });

      // ---------- cell-state lane ----------
      ctx.save();
      ctx.strokeStyle = '#ff9d5c'; ctx.lineWidth = 2; ctx.globalAlpha = 0.8;
      ctx.beginPath(); ctx.moveTo(W * 0.05, laneY); ctx.lineTo(W * 0.95, laneY); ctx.stroke();
      ctx.restore();

      text(ctx, 'Cₜ₋₁', W * 0.045, laneY - 9, { size: 10, mono: true, color: '#ff9d5c', align: 'left' });
      text(ctx, st.cPrev.toFixed(2), W * 0.045, laneY + 18, { size: 10, mono: true, color: '#e9edf5' });

      const mult1 = { x: W * 0.245, y: laneY };
      const add = { x: W * 0.575, y: laneY };
      const mult2 = { x: W * 0.845, y: laneY };

      function opNode(p, sym, col) {
        ctx.save();
        ctx.fillStyle = '#0b0d12';
        ctx.beginPath(); ctx.arc(p.x, p.y, 13, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = col; ctx.lineWidth = 1.8; ctx.stroke();
        ctx.restore();
        text(ctx, sym, p.x, p.y + 5, { size: 15, mono: true, color: col, align: 'center' });
      }
      opNode(mult1, '×', '#ff6b8a');
      opNode(add, '+', '#c9f24d');
      opNode(mult2, '×', '#5ee0ff');

      // C_t label
      text(ctx, 'Cₜ', add.x + 46, laneY - 9, { size: 10, mono: true, color: '#ff9d5c' });
      text(ctx, G.C.toFixed(3), add.x + 46, laneY + 18, { size: 11, mono: true, color: '#e9edf5' });

      // tanh node
      const tanhN = { x: W * 0.765, y: laneY };
      ctx.save();
      ctx.fillStyle = '#0b0d12';
      rr(ctx, tanhN.x - 22, tanhN.y - 12, 44, 24, 5); ctx.fill();
      ctx.strokeStyle = '#4a3220'; ctx.lineWidth = 1.4; ctx.stroke();
      ctx.restore();
      text(ctx, 'tanh', tanhN.x, tanhN.y + 4, { size: 9, mono: true, color: '#ff9d5c', align: 'center' });

      text(ctx, 'hₜ', W * 0.945, laneY - 9, { size: 10, mono: true, color: '#5ee0ff', align: 'right' });
      text(ctx, G.h.toFixed(3), W * 0.945, laneY + 18, { size: 11, mono: true, color: '#e9edf5', align: 'right' });

      // ---------- gate boxes ----------
      const names = ['forget f', 'input i', 'candidate g', 'output o'];
      const vals = [G.f, G.i, G.g, G.o];
      const cols = ['#ff6b8a', '#c9f24d', '#a78bfa', '#5ee0ff'];
      const acts = ['σ', 'σ', 'tanh', 'σ'];

      names.forEach((nm, k) => {
        const x = gateX[k];
        ctx.save();
        rr(ctx, x, gateY, boxW, boxH, 8);
        ctx.fillStyle = '#0e1117'; ctx.fill();
        ctx.strokeStyle = cols[k]; ctx.lineWidth = 1.5;
        ctx.globalAlpha = 0.92;
        ctx.stroke();
        ctx.restore();

        text(ctx, nm, x + boxW / 2, gateY + 18, { size: 9.5, mono: true, color: cols[k], align: 'center' });
        text(ctx, acts[k], x + boxW / 2, gateY + 32, { size: 8, mono: true, color: '#596375', align: 'center' });

        // value bar (0..1 for sigmoid, -1..1 for tanh)
        const v = vals[k];
        const isTanh = k === 2;
        const frac = isTanh ? (v + 1) / 2 : v;
        const bw = boxW - 24;
        ctx.save();
        rr(ctx, x + 12, gateY + 42, bw, 8, 4);
        ctx.fillStyle = '#151a23'; ctx.fill();
        rr(ctx, x + 12, gateY + 42, Math.max(1, bw * clamp(frac, 0, 1)), 8, 4);
        ctx.fillStyle = cols[k]; ctx.globalAlpha = 0.9; ctx.fill();
        ctx.restore();

        text(ctx, v.toFixed(3), x + boxW / 2, gateY + 66, { size: 11, mono: true, color: '#e9edf5', align: 'center' });
      });

      // arrows: gates up to the lane
      arrow(ctx, centers[0], gateY - 2, mult1.x, laneY + 16, '#ff6b8a', 1.5, 5);
      arrow(ctx, centers[2], gateY - 2, add.x + 4, laneY + 16, '#c9f24d', 1.5, 5);
      arrow(ctx, centers[3], gateY - 2, mult2.x, laneY + 16, '#5ee0ff', 1.5, 5);

      // i × g merge
      ctx.save();
      ctx.strokeStyle = '#a78bfa'; ctx.lineWidth = 1.4; ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(centers[1], gateY - 8);
      ctx.lineTo(centers[1], gateY - 20);
      ctx.lineTo(centers[2], gateY - 20);
      ctx.stroke();
      ctx.restore();
      ctx.save();
      ctx.fillStyle = '#0b0d12';
      ctx.beginPath(); ctx.arc((centers[1] + centers[2]) / 2, gateY - 20, 9, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#a78bfa'; ctx.lineWidth = 1.4; ctx.stroke();
      ctx.restore();
      text(ctx, '×', (centers[1] + centers[2]) / 2, gateY - 16, { size: 11, mono: true, color: '#a78bfa', align: 'center' });
      text(ctx, (G.i * G.g).toFixed(3), (centers[1] + centers[2]) / 2 + 16, gateY - 20, { size: 8.5, mono: true, color: '#828d9f' });

      // ---------- inputs feeding the gates ----------
      const inY = H - 52;
      text(ctx, 'xₜ and hₜ₋₁ enter every gate', 20, inY - 14, { size: 9.5, mono: true, color: '#596375' });
      ctx.save();
      ctx.strokeStyle = '#2b3340'; ctx.lineWidth = 1.2; ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(20, inY); ctx.lineTo(W - 20, inY); ctx.stroke();
      ctx.restore();
      arrow(ctx, 40, inY, W - 30, inY, '#3d4553', 1.2, 5);

      text(ctx, `x = ${st.x.toFixed(2)}`, 20, inY + 18, { size: 10, mono: true, color: '#5ee0ff' });
      text(ctx, `h = ${st.hPrev.toFixed(2)}`, 150, inY + 18, { size: 10, mono: true, color: '#c9f24d' });
      text(ctx, 'identical weights used at every time step', W - 20, inY + 18,
        { size: 9.5, mono: true, color: '#3d4553', align: 'right' });

      // recurrence hint
      ctx.save();
      ctx.strokeStyle = '#1d4152'; ctx.lineWidth = 1.2; ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(W * 0.945, laneY + 26);
      ctx.bezierCurveTo(W * 0.945, H * 0.62, 20, H * 0.62, 20, inY - 10);
      ctx.stroke();
      ctx.restore();

      // reads
      kpis.set('f', G.f.toFixed(3));
      kpis.set('i', G.i.toFixed(3));
      kpis.set('o', G.o.toFixed(3));
      kpis.set('C', G.C.toFixed(3));
      kpis.set('h', G.h.toFixed(3));

      eqEl.innerHTML = `
        f = σ(${st.Wf}·${st.x.toFixed(1)} + ${st.Uf}·${st.hPrev.toFixed(2)} + ${st.bf.toFixed(1)}) = <b>${G.f.toFixed(3)}</b><br>
        i = σ(${st.Wi}·${st.x.toFixed(1)} + ${st.Ui}·${st.hPrev.toFixed(2)} + ${st.bi.toFixed(1)}) = <b>${G.i.toFixed(3)}</b><br>
        g = tanh(${st.Wg}·${st.x.toFixed(1)} + ${st.Ug}·${st.hPrev.toFixed(2)} + ${st.bg.toFixed(1)}) = <b>${G.g.toFixed(3)}</b><br>
        C = ${G.f.toFixed(3)}·${st.cPrev.toFixed(2)} + ${G.i.toFixed(3)}·${G.g.toFixed(3)} = <b>${G.C.toFixed(3)}</b><br>
        h = ${G.o.toFixed(3)}·tanh(${G.C.toFixed(3)}) = <b>${G.h.toFixed(3)}</b>`;

      if (G.f > 0.9) noteEl.innerHTML = '<b style="color:#4ade80">The forget gate is nearly closed to forgetting.</b> f ≈ 1 means Cₜ ≈ Cₜ₋₁ — the cell keeps its memory almost unchanged. This is the configuration that lets an LSTM carry information across hundreds of steps, and it is exactly what a plain RNN cannot do.';
      else if (G.f < 0.4) noteEl.innerHTML = '<b style="color:#ff6b8a">Heavy forgetting.</b> f is small, so Cₜ₋₁ is mostly erased before anything new is written. The cell behaves almost like a feedforward layer with no memory.';
      else noteEl.innerHTML = '<b style="color:#ff9d5c">Partial memory.</b> Some of the old state survives and some new information is written. This mid-range is where most trained LSTMs actually operate — the gate learns per-feature how long to remember.';
    }

    // ---------- memory view ----------
    function drawMemory(ctx, W, H) {
      const N = st.steps;
      const xs = Array.from({ length: N }, (_, t) => (t < 4 ? 1 : 0));
      const Cs = [], Hs = [], Fs = [];
      let c = 0, h = 0;
      for (let t = 0; t < N; t++) {
        const G = gates(xs[t], h, c);
        Cs.push(G.C); Hs.push(G.h); Fs.push(G.f);
        c = G.C; h = G.h;
      }

      text(ctx, 'Memory over time', 20, 24, { size: 12.5, mono: true, color: '#e9edf5' });
      text(ctx, 'input pulse of 1 for 4 steps, then 0', 20, 42, { size: 9.5, mono: true, color: '#596375' });

      const box = { x: 60, y: 78, w: W - 100, h: H - 190 };
      const vmin = -0.2, vmax = 1.6;
      const X = t => box.x + (t / (N - 1)) * box.w;
      const Y = v => box.y + box.h - ((v - vmin) / (vmax - vmin)) * box.h;

      // grid
      ctx.save();
      ctx.strokeStyle = '#151a23'; ctx.lineWidth = 1;
      for (let v = 0; v <= 1.5; v += 0.25) {
        const y = Math.round(Y(v)) + .5;
        ctx.beginPath(); ctx.moveTo(box.x, y); ctx.lineTo(box.x + box.w, y); ctx.stroke();
        text(ctx, v.toFixed(2), box.x - 8, y + 3, { size: 8, mono: true, color: '#3d4553', align: 'right' });
      }
      ctx.restore();

      // input pulse strip
      xs.forEach((v, t) => {
        if (!v) return;
        ctx.save();
        ctx.fillStyle = 'rgba(94,224,255,.12)';
        ctx.fillRect(X(t) - box.w / (N - 1) / 2, box.y, box.w / (N - 1), box.h);
        ctx.restore();
      });
      text(ctx, 'input active', X(1.5), box.y + 12, { size: 8.5, mono: true, color: 'rgba(94,224,255,.7)', align: 'center' });

      function line(arr, color, lw) {
        ctx.save();
        ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.lineJoin = 'round';
        ctx.shadowColor = color; ctx.shadowBlur = 8;
        ctx.beginPath();
        arr.forEach((v, t) => { const x = X(t), y = Y(v); t ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
        ctx.stroke();
        ctx.restore();
        arr.forEach((v, t) => {
          ctx.save();
          ctx.fillStyle = color;
          ctx.beginPath(); ctx.arc(X(t), Y(v), 3, 0, Math.PI * 2); ctx.fill();
          ctx.restore();
        });
      }

      line(Cs, '#ff9d5c', 2.4);
      line(Hs, '#5ee0ff', 2);

      // legend
      ctx.save();
      ctx.fillStyle = '#ff9d5c'; ctx.fillRect(box.x + box.w - 160, 60, 12, 3);
      text(ctx, 'cell state C', box.x + box.w - 142, 64, { size: 9.5, mono: true, color: '#828d9f' });
      ctx.fillStyle = '#5ee0ff'; ctx.fillRect(box.x + box.w - 76, 60, 12, 3);
      text(ctx, 'hidden h', box.x + box.w - 58, 64, { size: 9.5, mono: true, color: '#828d9f' });
      ctx.restore();

      text(ctx, 'timestep', box.x + box.w / 2, box.y + box.h + 20, { size: 9, mono: true, color: '#596375', align: 'center' });
      for (let t = 0; t < N; t += 3) text(ctx, t, X(t), box.y + box.h + 36, { size: 8, mono: true, color: '#3d4553', align: 'center' });

      // half-life estimate
      const half = Math.log(0.5) / Math.log(Math.max(0.01, Fs[Fs.length - 1]));
      text(ctx, `forget gate ≈ ${Fs[Fs.length - 1].toFixed(3)}  ·  C decays to half in ≈ ${isFinite(half) ? half.toFixed(1) : '∞'} steps`,
        20, H - 46, { size: 10.5, mono: true, color: '#ff9d5c' });
      text(ctx, `after ${N} steps:  C = ${Cs[N - 1].toFixed(3)}   h = ${Hs[N - 1].toFixed(3)}`,
        20, H - 26, { size: 10.5, mono: true, color: '#e9edf5' });
      text(ctx, 'raise b_f and the memory outlives the input entirely', W - 20, H - 26,
        { size: 9.5, mono: true, color: '#3d4553', align: 'right' });

      kpis.set('f', Fs[Fs.length - 1].toFixed(3));
      kpis.set('i', gates(0, Hs[N - 1], Cs[N - 1]).i.toFixed(3));
      kpis.set('o', gates(0, Hs[N - 1], Cs[N - 1]).o.toFixed(3));
      kpis.set('C', Cs[N - 1].toFixed(3));
      kpis.set('h', Hs[N - 1].toFixed(3));

      eqEl.innerHTML = `C<sub>t</sub> = f⊙C<sub>t−1</sub> + i⊙g<br>
        <span style="color:#3d4553">with f = ${Fs[Fs.length - 1].toFixed(3)} the state shrinks by ${((1 - Fs[Fs.length - 1]) * 100).toFixed(0)}% per step unless new input arrives</span>`;

      noteEl.innerHTML = st.bf > 2
        ? '<b style="color:#4ade80">Long memory.</b> With a large forget bias the gate sits near 1 and the cell state barely decays. The input stopped at step 4 but C is still high at step 16 — the network is holding information in its state, which is exactly what "long short-term memory" means.'
        : st.bf < 0.2
          ? '<b style="color:#ff6b8a">Short memory.</b> A negative forget bias closes the gate toward 0, so the state is wiped each step. The cell cannot remember anything beyond the current input — it has degenerated into a feedforward layer.'
          : '<b style="color:#ff9d5c">Medium memory.</b> The state decays with a half-life of a few steps. Push the forget bias up to make it hold longer, and notice that the curve flattens into a plateau rather than continuing to fall.';
    }

    function draw() {
      const { ctx, w: W, h: H } = s;
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }
      if (st.view === 'cell') drawCell(ctx, W, H);
      else drawMemory(ctx, W, H);
    }

    kit.loop(draw);

    section(root, null,
      ui.formula('f<sub>t</sub> = σ(W<sub>f</sub>x<sub>t</sub> + U<sub>f</sub>h<sub>t−1</sub> + b<sub>f</sub>) &nbsp; i<sub>t</sub> = σ(…) &nbsp; g<sub>t</sub> = tanh(…) &nbsp; o<sub>t</sub> = σ(…)<br>C<sub>t</sub> = f<sub>t</sub> ⊙ C<sub>t−1</sub> + i<sub>t</sub> ⊙ g<sub>t</sub> &nbsp;&nbsp;&nbsp; h<sub>t</sub> = o<sub>t</sub> ⊙ tanh(C<sub>t</sub>)'),
      ui.h('p', { html: 'An LSTM replaces the RNN\'s single squashed state with two things: a <strong>cell state C</strong> that runs along the top of the diagram like a conveyor belt, and <strong>three gates</strong> that control it. The forget gate decides what to throw away, the input gate decides what to write, and the output gate decides what to expose to the rest of the network.' }),
      ui.h('p', { html: '<strong>The one line that matters is Cₜ = f·Cₜ₋₁ + i·g.</strong> It is <em>additive</em>. Differentiating it gives ∂Cₜ/∂Cₜ₋₁ = f, a single scalar, not a product of matrices. When the network learns to keep f near 1, the gradient flows backward through hundreds of steps essentially unchanged. That is the mechanism, and it is the answer to every exam question about why LSTMs beat plain RNNs on long sequences.' }),
      ui.h('p', { html: '<strong>Why four gates and not three.</strong> Each gate needs its own weight matrix over both the input and the previous hidden state, so an LSTM has 4·(n² + n·m + n) parameters where n is hidden size and m is input size. For n = m = 256 that is 4·(65,536 + 65,536 + 256) ≈ 525,000 per layer. It is roughly four times an RNN\'s cost — the price of stability, and the reason GRUs exist.' }),
      ui.h('p', { html: '<strong>Switch to the Memory view.</strong> A pulse of input arrives for four steps and then stops. Drag the forget bias up and watch the cell state plateau instead of decaying. That plateau is the network deciding, through a learned bias, that this information is still relevant. Nothing in a plain RNN can hold a value like that.' }),
      ui.h('p', { html: '<strong>Full worked case — speech classification (Q14).</strong> The pipeline is five stages, and each one is worth a line. <b>(1) Audio processing:</b> resample every clip to 16 kHz mono, trim silence, and fix a length (1 second ≈ 16,000 samples) so batches are rectangular. <b>(2) MFCC extraction:</b> cut the signal into 25 ms windows with a 10 ms hop, apply a Hamming window, take the FFT, map onto the mel scale with ~40 triangular filters, take the log, and apply a DCT to keep the first 13 coefficients — yielding roughly 98 frames × 13 features for one second of audio. Sounds that differ in timber and vocal tract shape now differ in a compact matrix. <b>(3) Sequence model:</b> feed those frames to a stacked LSTM (2 layers, 128 units) that reads left to right; the hidden state at the <em>last</em> timestep is the summary of the whole clip. <b>(4) Classification head:</b> a dense layer to the number of classes, then softmax. <b>(5) Training and evaluation:</b> cross-entropy loss, Adam, a held-out development split, then report accuracy <em>and</em> a confusion matrix with per-class precision/recall/F1 — because a class-balanced accuracy figure hides the fact that a model can be excellent on "yes"/"no" and useless on "up"/"off".' }),
      ui.h('p', { html: 'The reason LSTM/GRU fits this task is the many-to-one shape: the input is a sequence of unknown alignment (you do not know which 40 ms window contains the word) and the output is a single label. The gates let the cell keep a phoneme-relevant cue across a pause and discard the silence. A GRU does the same job with two gates and about 25% fewer parameters — the usual reason to prefer it on small speech datasets, where overfitting to speaker identity is the main enemy.' }),
      ui.callout('<b>Exam (Q10, Q11, Q14).</b> Name the four components — forget gate, input gate, cell-state candidate, output gate — write the two update equations, and give the reason: the additive cell-state path avoids the repeated multiplication that causes vanishing gradients. Also mention the trade-off: about 4× the parameters and compute of a plain RNN, and still sequential, so it cannot be parallelised across time. For Q14 lay out the five stages in order — preprocess, MFCC, LSTM many-to-one, softmax head, evaluate with a confusion matrix — and say why many-to-one is the right shape for clip-level labelling.')
    );
  },
};
