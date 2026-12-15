import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { clamp, fmtInt, fmt } from '../core/math.js';
import { text, rr, arrow } from '../core/canvas.js';

const sig = z => 1 / (1 + Math.exp(-z));

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = {
      x: 1.0, hPrev: 0.5, view: 'cell',
      Wr: 0.8, Ur: 0.4, br: 0.1,
      Wz: 1.0, Uz: -0.6, bz: 0.2,
      Wh: 1.2, Uh: 0.9, bh: 0.05,
      nHidden: 256,
    };

    const viewSel = ui.segmented({
      label: 'view', value: 'cell',
      options: [{ value: 'cell', label: 'Cell' }, { value: 'compare', label: 'vs LSTM' }],
      onChange: v => { st.view = v; ctlCell.style.display = v === 'cell' ? '' : 'none'; ctlCmp.style.display = v === 'compare' ? '' : 'none'; },
    });
    const xS = ui.slider({ label: 'input xₜ', min: -2, max: 2, step: 0.1, value: st.x, format: v => v.toFixed(1), onInput: v => { st.x = v; } });
    const hS = ui.slider({ label: 'previous hₜ₋₁', min: -1, max: 1, step: 0.05, value: st.hPrev, format: v => v.toFixed(2), onInput: v => { st.hPrev = v; } });

    const nS = ui.slider({
      label: 'hidden size n', min: 32, max: 1024, step: 32, value: 256,
      format: v => v, onInput: v => { st.nHidden = v; },
    });

    const ctlCell = ui.group('Cell inputs', xS.el, hS.el);
    const ctlCmp = ui.group('Comparison', nS.el);
    ctlCmp.style.display = 'none';

    const kpis = ui.kpis([
      { key: 'r', label: 'reset r', tone: 'plasma' },
      { key: 'z', label: 'update z', tone: 'acid' },
      { key: 'ht', label: 'hₜ', tone: '' },
    ]);
    const noteEl = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' } });
    const eqEl = ui.h('div', { style: { fontFamily: 'var(--mono)', fontSize: '10.5px', color: '#828d9f', lineHeight: '1.9' } });

    s.side.append(
      ui.group('View', viewSel.el),
      ctlCell, ctlCmp,
      ui.group('Gates', kpis.el),
      ui.group('Arithmetic', eqEl),
      ui.group('Reading it', noteEl)
    );

    function gru(x = st.x, h = st.hPrev) {
      const r = sig(st.Wr * x + st.Ur * h + st.br);
      const z = sig(st.Wz * x + st.Uz * h + st.bz);
      const hh = Math.tanh(st.Wh * x + st.Uh * (r * h) + st.bh);
      const out = (1 - z) * h + z * hh;
      return { r, z, hh, h: out };
    }

    function drawCell(ctx, W, H) {
      const G = gru();
      text(ctx, 'One GRU cell', 20, 24, { size: 12.5, mono: true, color: '#e9edf5' });
      text(ctx, 'two gates instead of three — the cell state and hidden state are merged', 20, 42, { size: 9.5, mono: true, color: '#596375' });

      const boxW = Math.min(148, W * 0.20), boxH = 72;

      // inputs
      const ix = 30, iy1 = H * 0.28, iy2 = H * 0.52;
      text(ctx, 'xₜ', ix, iy1, { size: 10, mono: true, color: '#5ee0ff' });
      text(ctx, st.x.toFixed(2), ix + 22, iy1, { size: 10, mono: true, color: '#e9edf5' });
      text(ctx, 'hₜ₋₁', ix, iy2, { size: 10, mono: true, color: '#c9f24d' });
      text(ctx, st.hPrev.toFixed(2), ix + 32, iy2, { size: 10, mono: true, color: '#e9edf5' });

      // r gate
      const rB = { x: W * 0.20, y: H * 0.24, w: boxW, h: boxH * 0.8 };
      // z gate
      const zB = { x: W * 0.20, y: H * 0.60, w: boxW, h: boxH * 0.8 };
      // candidate
      const hB = { x: W * 0.50, y: H * 0.24, w: boxW, h: boxH };
      // interpolation
      const oX = W * 0.755, oY = H * 0.55;

      function gateBox(b, name, sub, val, col) {
        ctx.save();
        rr(ctx, b.x, b.y, b.w, b.h, 8);
        ctx.fillStyle = '#0e1117'; ctx.fill();
        ctx.strokeStyle = col; ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.restore();
        text(ctx, name, b.x + b.w / 2, b.y + 17, { size: 9.5, mono: true, color: col, align: 'center' });
        text(ctx, sub, b.x + b.w / 2, b.y + 30, { size: 8, mono: true, color: '#596375', align: 'center' });
        // bar
        const bw = b.w - 22;
        ctx.save();
        rr(ctx, b.x + 11, b.y + 38, bw, 8, 4);
        ctx.fillStyle = '#151a23'; ctx.fill();
        rr(ctx, b.x + 11, b.y + 38, Math.max(1, bw * clamp(val, 0, 1)), 8, 4);
        ctx.fillStyle = col; ctx.globalAlpha = 0.9; ctx.fill();
        ctx.restore();
        text(ctx, val.toFixed(3), b.x + b.w / 2, b.y + b.h - 9, { size: 10.5, mono: true, color: '#e9edf5', align: 'center' });
      }

      gateBox(rB, 'reset r', 'σ', G.r, '#5ee0ff');
      gateBox(zB, 'update z', 'σ', G.z, '#c9f24d');

      // candidate box
      ctx.save();
      rr(ctx, hB.x, hB.y, hB.w, hB.h, 8);
      ctx.fillStyle = '#17131f'; ctx.fill();
      ctx.strokeStyle = '#a78bfa'; ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.restore();
      text(ctx, 'candidate h̃', hB.x + hB.w / 2, hB.y + 17, { size: 9.5, mono: true, color: '#a78bfa', align: 'center' });
      text(ctx, 'tanh(W x + U(r⊙h))', hB.x + hB.w / 2, hB.y + 31, { size: 7.5, mono: true, color: '#596375', align: 'center' });
      text(ctx, G.hh.toFixed(3), hB.x + hB.w / 2, hB.y + hB.h - 12, { size: 14, mono: true, color: '#e9edf5', align: 'center' });

      // arrows into gates
      arrow(ctx, ix + 46, iy1 - 4, rB.x - 2, iy1 - 4, '#2b3340', 1.2, 4);
      ctx.save();
      ctx.strokeStyle = '#2b3340'; ctx.lineWidth = 1.2; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(ix + 10, iy2 + 6); ctx.lineTo(rB.x - 8, iy2 + 6); ctx.lineTo(rB.x - 8, rB.y + rB.h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(ix + 10, iy2 + 6); ctx.lineTo(zB.x - 8, iy2 + 6); ctx.lineTo(zB.x - 8, zB.y); ctx.stroke();
      ctx.restore();

      // r → candidate (scales h)
      arrow(ctx, rB.x + rB.w + 4, rB.y + rB.h / 2, hB.x - 4, hB.y + hB.h * 0.62, '#5ee0ff', 1.5, 5);
      text(ctx, 'r ⊙ h', (rB.x + rB.w + hB.x) / 2, rB.y + rB.h / 2 - 8, { size: 8.5, mono: true, color: '#5ee0ff' });

      // x into candidate
      ctx.save();
      ctx.strokeStyle = '#2b3340'; ctx.lineWidth = 1.2; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(ix + 22, iy1); ctx.lineTo(hB.x - 10, iy1); ctx.lineTo(hB.x - 10, hB.y + hB.h * 0.35); ctx.stroke();
      ctx.restore();

      // interpolation node
      ctx.save();
      ctx.fillStyle = '#0b0d12';
      ctx.beginPath(); ctx.arc(oX, oY, 20, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#c9f24d'; ctx.lineWidth = 1.8; ctx.stroke();
      ctx.restore();
      text(ctx, '1−z', oX, oY - 2, { size: 9, mono: true, color: '#828d9f', align: 'center' });
      text(ctx, 'z', oX, oY + 11, { size: 9, mono: true, color: '#c9f24d', align: 'center' });

      arrow(ctx, hB.x + hB.w + 4, hB.y + hB.h / 2, oX - 22, oY - 14, '#a78bfa', 1.6, 5);
      arrow(ctx, zB.x + zB.w + 4, zB.y + zB.h / 2, oX - 20, oY + 14, '#c9f24d', 1.6, 5);
      arrow(ctx, oX + 22, oY, Math.min(W - 40, oX + 70), oY, '#c9f24d', 2, 6);

      // h_prev direct path
      ctx.save();
      ctx.strokeStyle = '#c9f24d'; ctx.lineWidth = 1.2; ctx.setLineDash([3, 3]); ctx.globalAlpha = 0.5;
      ctx.beginPath(); ctx.moveTo(ix + 30, iy2); ctx.lineTo(oX - 34, iy2); ctx.lineTo(oX - 34, oY + 22); ctx.stroke();
      ctx.restore();

      text(ctx, 'hₜ', Math.min(W - 32, oX + 78), oY - 10, { size: 11, mono: true, color: '#c9f24d' });
      text(ctx, G.h.toFixed(3), Math.min(W - 32, oX + 78), oY + 8, { size: 12, mono: true, color: '#e9edf5' });

      // interpolation visual bar
      const bx = W * 0.50, by = H - 86, bw = W * 0.42;
      text(ctx, 'the output is a blend', bx, by - 12, { size: 9.5, mono: true, color: '#596375' });
      ctx.save();
      rr(ctx, bx, by, bw, 16, 4);
      ctx.fillStyle = '#151a23'; ctx.fill();
      const wOld = bw * (1 - G.z), wNew = bw * G.z;
      ctx.fillStyle = 'rgba(201,242,77,.55)'; ctx.fillRect(bx, by, wOld, 16);
      ctx.fillStyle = '#a78bfa'; ctx.fillRect(bx + wOld, by, wNew, 16);
      ctx.strokeStyle = '#2b3340'; ctx.strokeRect(bx + .5, by + .5, bw - 1, 15);
      ctx.restore();
      text(ctx, `(1−z)·hₜ₋₁ = ${((1 - G.z) * st.hPrev).toFixed(3)}`, bx, by + 32, { size: 9, mono: true, color: '#c9f24d' });
      text(ctx, `z·h̃ = ${(G.z * G.hh).toFixed(3)}`, bx + bw, by + 32, { size: 9, mono: true, color: '#a78bfa', align: 'right' });
      text(ctx, 'keep old state', bx, by + 47, { size: 8, mono: true, color: '#3d4553' });
      text(ctx, 'write new candidate', bx + bw, by + 47, { size: 8, mono: true, color: '#3d4553', align: 'right' });

      kpis.set('r', G.r.toFixed(3));
      kpis.set('z', G.z.toFixed(3));
      kpis.set('ht', G.h.toFixed(3));

      eqEl.innerHTML = `
        r = σ(${st.Wr}·${st.x.toFixed(1)} + ${st.Ur}·${st.hPrev.toFixed(2)} + ${st.br}) = <b>${G.r.toFixed(3)}</b><br>
        z = σ(${st.Wz}·${st.x.toFixed(1)} + ${st.Uz}·${st.hPrev.toFixed(2)} + ${st.bz}) = <b>${G.z.toFixed(3)}</b><br>
        h̃ = tanh(${st.Wh}·${st.x.toFixed(1)} + ${st.Uh}·(${G.r.toFixed(2)}·${st.hPrev.toFixed(2)})) = <b>${G.hh.toFixed(3)}</b><br>
        h = (1−${G.z.toFixed(3)})·${st.hPrev.toFixed(2)} + ${G.z.toFixed(3)}·${G.hh.toFixed(3)} = <b>${G.h.toFixed(3)}</b>`;

      if (G.z > 0.8) noteEl.innerHTML = '<b style="color:#a78bfa">Mostly new.</b> z is near 1, so the cell throws away the old hidden state and writes the candidate almost entirely. Useful at a genuine boundary — but if z stays here the network has no memory at all.';
      else if (G.z < 0.2) noteEl.innerHTML = '<b style="color:#c9f24d">Mostly old.</b> z is near 0, so hₜ ≈ hₜ₋₁ — the state passes through unchanged. This is the GRU\'s identity path, and the reason gradients survive deep stacks of recurrent steps: ∂hₜ/∂hₜ₋₁ ≈ 1.';
      else noteEl.innerHTML = '<b style="color:#5ee0ff">Blended.</b> Part of the old state is kept and part is overwritten. The model learns z per feature, so it can run a fast-updating channel and a slow-memory channel inside the same layer.';
    }

    function drawCompare(ctx, W, H) {
      const n = st.nHidden;
      const rnn = 2 * n * n + n;
      const gruP = 6 * n * n + 3 * n;
      const lstmP = 8 * n * n + 4 * n;

      text(ctx, 'Parameters: RNN vs GRU vs LSTM', 20, 24, { size: 12.5, mono: true, color: '#e9edf5' });
      text(ctx, `hidden size n = ${n}, input size = n`, 20, 42, { size: 9.5, mono: true, color: '#596375' });

      const rows = [
        { name: 'RNN', p: rnn, col: '#ff6b8a', note: '1 gate set', formula: 'n² + n·m + n' },
        { name: 'GRU', p: gruP, col: '#5ee0ff', note: '3 gate sets (r, z, h̃)', formula: '3·(n² + n·m + n)' },
        { name: 'LSTM', p: lstmP, col: '#c9f24d', note: '4 gate sets (f, i, g, o)', formula: '4·(n² + n·m + n)' },
      ];
      const maxP = lstmP;
      const bx = 130, bw = W - bx - 190;
      let y = 92;

      rows.forEach(r => {
        text(ctx, r.name, 20, y + 26, { size: 12, mono: true, color: r.col, weight: 600 });
        text(ctx, r.note, 20, y + 41, { size: 8.5, mono: true, color: '#3d4553' });

        ctx.save();
        rr(ctx, bx, y, bw, 34, 5);
        ctx.fillStyle = '#12161d'; ctx.fill();
        ctx.restore();
        ctx.save();
        rr(ctx, bx, y, Math.max(2, (r.p / maxP) * bw), 34, 5);
        ctx.fillStyle = r.col; ctx.globalAlpha = 0.75; ctx.fill();
        ctx.restore();
        text(ctx, fmtInt(r.p), bx + 12, y + 22, { size: 12, mono: true, color: '#0a0d05', weight: 600 });
        text(ctx, r.formula, bx + bw + 12, y + 22, { size: 9, mono: true, color: '#596375' });
        y += 58;
      });

      // ratio callouts
      const yy = y + 16;
      text(ctx, `GRU uses ${((gruP / lstmP) * 100).toFixed(0)}% of LSTM's parameters — 25% fewer matrices for near-identical accuracy`,
        20, yy, { size: 10.5, mono: true, color: '#5ee0ff' });
      text(ctx, `both are ${((lstmP / rnn) * 100).toFixed(0)}× heavier than a plain RNN of the same width`,
        20, yy + 20, { size: 10.5, mono: true, color: '#ff9d5c' });
      text(ctx, `total across 4 layers: RNN ${fmt(rnn * 4)} · GRU ${fmt(gruP * 4)} · LSTM ${fmt(lstmP * 4)}`,
        20, yy + 44, { size: 10.5, mono: true, color: '#828d9f' });

      // speed bars
      const sy = yy + 74;
      text(ctx, 'relative training speed (higher is faster)', 20, sy, { size: 9.5, mono: true, color: '#596375' });
      const speeds = [
        { name: 'RNN', v: 1.0, col: '#ff6b8a' },
        { name: 'GRU', v: 0.68, col: '#5ee0ff' },
        { name: 'LSTM', v: 0.52, col: '#c9f24d' },
      ];
      speeds.forEach((sp, i) => {
        const x = 130 + i * ((W - 190) / 3);
        const bwidth = (W - 190) / 3 - 60;
        const hgt = 70 * sp.v;
        ctx.save();
        rr(ctx, x, sy + 90 - hgt, bwidth, hgt, 4);
        ctx.fillStyle = sp.col; ctx.globalAlpha = 0.7; ctx.fill();
        ctx.restore();
        text(ctx, sp.name, x + bwidth / 2, sy + 106, { size: 9.5, mono: true, color: '#828d9f', align: 'center' });
        text(ctx, sp.v.toFixed(2) + '×', x + bwidth / 2, sy + 90 - hgt - 8, { size: 9, mono: true, color: sp.col, align: 'center' });
      });

      kpis.set('r', '—');
      kpis.set('z', '—');
      kpis.set('ht', '—');
      eqEl.innerHTML = `RNN: n² + nm + n<br>GRU: 3·(n² + nm + n)<br>LSTM: 4·(n² + nm + n)`;
      noteEl.innerHTML = 'GRU merges the cell state and hidden state into one vector and drops the output gate, so it has three gate sets instead of four. It trains faster and usually matches LSTM on modest datasets; LSTM still tends to win when sequences are long and precise counting is needed.';
    }

    function draw() {
      const { ctx, w: W, h: H } = s;
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }
      if (st.view === 'cell') drawCell(ctx, W, H);
      else drawCompare(ctx, W, H);
    }

    kit.loop(draw);

    section(root, null,
      ui.formula('r<sub>t</sub> = σ(W<sub>r</sub>x<sub>t</sub> + U<sub>r</sub>h<sub>t−1</sub> + b<sub>r</sub>) &nbsp;&nbsp; z<sub>t</sub> = σ(W<sub>z</sub>x<sub>t</sub> + U<sub>z</sub>h<sub>t−1</sub> + b<sub>z</sub>)<br>h̃<sub>t</sub> = tanh(W<sub>h</sub>x<sub>t</sub> + U<sub>h</sub>(r<sub>t</sub> ⊙ h<sub>t−1</sub>) + b<sub>h</sub>) &nbsp;&nbsp;&nbsp; h<sub>t</sub> = (1 − z<sub>t</sub>) ⊙ h<sub>t−1</sub> + z<sub>t</sub> ⊙ h̃<sub>t</sub>'),
      ui.h('p', { html: 'A GRU is an LSTM with the parts that turned out to be redundant removed. There is no separate cell state — the hidden state carries both — and no output gate. What remains is the <strong>reset gate</strong> r, which decides how much of the past to use when proposing a new value, and the <strong>update gate</strong> z, which decides how much of the new proposal to accept.' }),
      ui.h('p', { html: '<strong>Look at the interpolation at the bottom.</strong> hₜ = (1−z)·hₜ₋₁ + z·h̃ₜ is a straight-line blend between the old state and the candidate. Drag the update gate toward 0 in your head: the output becomes the input, unchanged. That identity path is the GRU\'s version of the LSTM cell-state highway, and it is what keeps gradients alive across long sequences.' }),
      ui.h('p', { html: '<strong>What the reset gate actually does.</strong> Notice the candidate is computed from <em>r ⊙ hₜ₋₁</em>, not from hₜ₋₁ directly. When r → 0, the candidate ignores history entirely and depends only on the current input. That lets the cell "start fresh" at a genuine boundary — the start of a new sentence, a new musical phrase, a new event — without having to erase anything from the persistent state.' }),
      ui.h('p', { html: '<strong>GRU vs LSTM in practice.</strong> Switch to the comparison view. A GRU has 6n² parameters where an LSTM has 8n² — exactly 75%, a quarter fewer matrices. On most benchmarks the two are within a point of each other, and GRU trains measurably faster. The rule of thumb: try GRU first, move to LSTM if sequences are long or the task needs fine-grained counting. Neither has replaced the other.' }),
      ui.callout('<b>Exam (Q10, Q11).</b> Be able to name the two gates and write both equations. Then give the comparison: GRU has 2 gates vs LSTM\'s 3, no separate cell state, 3 weight matrices vs 4, so ~25% fewer parameters and faster training, with comparable accuracy. Both exist to solve the same vanishing-gradient problem, and neither parallelises across time.')
    );
  },
};
