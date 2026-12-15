import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { clamp, fmt } from '../core/math.js';
import { text, rr } from '../core/canvas.js';

const TOKENS = ['the', 'cat', 'sat', 'on', 'mat', 'it', 'was', 'tired'];

// hand-built 8-dim embeddings so the attention pattern is meaningful:
// dim 0 = determiner-ish, 1 = noun, 2 = verb, 3 = preposition,
// 4 = pronoun/anaphora, 5 = adjective, 6 = copula, 7 = state
const EMB = {
  the: [1.00, 0.05, 0.00, 0.05, 0.00, 0.00, 0.00, 0.00],
  cat: [0.15, 1.00, 0.10, 0.00, 0.25, 0.10, 0.00, 0.00],
  sat: [0.00, 0.20, 1.00, 0.15, 0.00, 0.00, 0.10, 0.00],
  on: [0.00, 0.00, 0.15, 1.00, 0.00, 0.00, 0.00, 0.00],
  mat: [0.20, 0.90, 0.00, 0.15, 0.10, 0.10, 0.00, 0.00],
  it: [0.10, 0.80, 0.05, 0.00, 0.70, 0.00, 0.00, 0.00],
  was: [0.00, 0.05, 0.15, 0.00, 0.00, 0.30, 1.00, 0.10],
  tired: [0.00, 0.00, 0.05, 0.00, 0.00, 0.95, 0.15, 1.00],
};

const VEC = TOKENS.map(t => EMB[t]);

function ramp(t) {
  const s = [[10, 12, 17], [26, 40, 22], [60, 96, 34], [140, 190, 55], [201, 242, 77]];
  t = clamp(t, 0, 1) * (s.length - 1);
  const i = Math.floor(t), f = t - i;
  const a = s[i], b = s[Math.min(i + 1, s.length - 1)];
  return `rgb(${Math.round(a[0] + (b[0] - a[0]) * f)},${Math.round(a[1] + (b[1] - a[1]) * f)},${Math.round(a[2] + (b[2] - a[2]) * f)})`;
}

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = { q: 5, causal: false, scale: true, head: 2, t: 0 };

    const causalT = ui.toggle({ label: 'causal mask (GPT-style)', value: false, onChange: v => { st.causal = v; } });
    const scaleT = ui.toggle({ label: 'divide by √d_k', value: true, onChange: v => { st.scale = v; } });
    const headSel = ui.segmented({
      label: 'which head', value: '2',
      options: [{ value: '0', label: 'h₁ (dims 1–4)' }, { value: '1', label: 'h₂ (dims 5–8)' }, { value: '2', label: 'all 8' }],
      onChange: v => { st.head = +v; },
    });

    const kpis = ui.kpis([
      { key: 'peak', label: 'top attend', tone: 'acid' },
      { key: 'w', label: 'weight', tone: '' },
      { key: 'ent', label: 'entropy', tone: 'plasma' },
    ]);
    const calcEl = ui.h('div', { style: { fontFamily: 'var(--mono)', fontSize: '10.5px', color: '#828d9f', lineHeight: '1.85' } });
    const noteEl = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' } });

    s.side.append(
      ui.group('Attention', causalT.el, scaleT.el, headSel.el),
      ui.group('This query', kpis.el),
      ui.group('One dot product', calcEl),
      ui.group('Reading it', noteEl)
    );

    // which dimensions this head uses
    function dims() {
      if (st.head === 0) return [0, 1, 2, 3];
      if (st.head === 1) return [4, 5, 6, 7];
      return [0, 1, 2, 3, 4, 5, 6, 7];
    }

    function attention() {
      const D = dims();
      const dk = D.length;
      const n = TOKENS.length;
      const scores = [], weights = [];
      for (let i = 0; i < n; i++) {
        const row = [];
        for (let j = 0; j < n; j++) {
          if (st.causal && j > i) { row.push(-Infinity); continue; }
          let dot = 0;
          for (const d of D) dot += VEC[i][d] * VEC[j][d];
          row.push(st.scale ? dot / Math.sqrt(dk) : dot);
        }
        scores.push(row);
        // softmax
        const mx = Math.max(...row.filter(v => isFinite(v)));
        const ex = row.map(v => isFinite(v) ? Math.exp(v - mx) : 0);
        const sum = ex.reduce((a, b) => a + b, 0) || 1;
        weights.push(ex.map(v => v / sum));
      }
      return { scores, weights, D, dk };
    }

    function draw(dt) {
      const { ctx, w: W, h: H } = s;
      st.t += dt;
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      const A = attention();
      const n = TOKENS.length;
      const compact = W < 560;
      if (compact !== st.tall) { st.tall = compact; s.setHeight(compact ? 690 : null); }
      const cell = compact ? 28 : clamp(Math.min((W * 0.48) / n, (H - 150) / n), 18, 36);
      const mw = cell * n;
      const x0 = compact ? 66 : 96, y0 = compact ? 100 : 104;
      const rightX = compact ? 20 : x0 + mw + 34;
      const rightW = compact ? W - 40 : W - rightX - 22;

      text(ctx, 'Self-attention', 20, 24, { size: 13, mono: true, color: '#e9edf5' });
      text(ctx, 'every token produces a query, a key and a value; the query decides which keys to look at', 20, 42,
        { size: 9.5, mono: true, color: '#596375' });

      // ---------- matrix ----------
      text(ctx, 'key  →', x0, y0 - 14, { size: 8.5, mono: true, color: '#3d4553' });
      // column labels
      TOKENS.forEach((tk, j) => {
        text(ctx, tk, x0 + j * cell + cell / 2, y0 - 4, {
          size: clamp(cell * 0.26, 6.5, 8.5), mono: true,
          color: j === st.q ? '#5ee0ff' : '#596375', align: 'center',
        });
      });
      // row labels
      TOKENS.forEach((tk, i) => {
        text(ctx, tk, x0 - 8, y0 + i * cell + cell / 2 + 3, {
          size: clamp(cell * 0.26, 6.5, 8.5), mono: true,
          color: i === st.q ? '#c9f24d' : '#596375', align: 'right',
        });
      });

      // cells
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          const x = x0 + j * cell, y = y0 + i * cell;
          const w = A.weights[i][j];
          if (!isFinite(A.scores[i][j])) {
            ctx.save();
            ctx.fillStyle = '#0c0e13';
            ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
            ctx.strokeStyle = 'rgba(255,107,138,.12)';
            ctx.beginPath();
            ctx.moveTo(x + 4, y + 4); ctx.lineTo(x + cell - 4, y + cell - 4);
            ctx.stroke();
            ctx.restore();
            continue;
          }
          ctx.save();
          ctx.fillStyle = ramp(w * 1.25);
          ctx.globalAlpha = i === st.q ? 1 : 0.72;
          ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
          ctx.restore();
          if (cell > 24 && w > 0.14) {
            text(ctx, w.toFixed(2), x + cell / 2, y + cell / 2 + 3, {
              size: clamp(cell * 0.24, 6.5, 8), mono: true,
              color: w > 0.5 ? '#0a0d05' : 'rgba(220,232,190,.8)', align: 'center',
            });
          }
        }
      }

      // frame + selected row outline
      ctx.save();
      ctx.strokeStyle = '#1d222d'; ctx.lineWidth = 1;
      ctx.strokeRect(x0 + .5, y0 + .5, mw - 1, mw - 1);
      ctx.strokeStyle = '#c9f24d'; ctx.lineWidth = 2;
      ctx.strokeRect(x0 - 1, y0 + st.q * cell - 1, mw + 2, cell + 2);
      ctx.restore();

      // row / col captions
      ctx.save();
      ctx.translate(34, y0 + mw / 2);
      ctx.rotate(-Math.PI / 2);
      text(ctx, 'query  ↓', 0, 0, { size: 8.5, mono: true, color: '#3d4553', align: 'center' });
      ctx.restore();

      text(ctx, 'click a row to pick that query', x0, y0 + mw + (compact ? 18 : 16), { size: 9, mono: true, color: '#3d4553' });

      // ---------- right panel (below the matrix on phones) ----------
      if (compact || rightW > 120) {
        const qTok = TOKENS[st.q];
        const hy = compact ? y0 + mw + 46 : y0 - 14;
        text(ctx, `query: "${qTok}"`, rightX, hy, { size: 10.5, mono: true, color: '#c9f24d' });
        text(ctx, `d_k = ${A.dk}`, rightX + rightW, hy, { size: 9, mono: true, color: '#596375', align: 'right' });

        const row = A.weights[st.q];
        const mx = Math.max(...row.filter(v => isFinite(v)));
        const barTop = compact ? hy + 10 : y0 + 6;
        const rowH = Math.min(22, (mw - 10) / n);

        row.forEach((w, j) => {
          const y = barTop + j * rowH;
          const bw = rightW - 62;
          ctx.save();
          rr(ctx, rightX + 40, y + 2, bw, rowH - 6, 3);
          ctx.fillStyle = '#12161d'; ctx.fill();
          if (isFinite(w) && w > 0.001) {
            rr(ctx, rightX + 40, y + 2, Math.max(1.5, bw * (w / (mx || 1))), rowH - 6, 3);
            ctx.fillStyle = j === argmax(row) ? '#c9f24d' : '#5a7431';
            ctx.fill();
          }
          ctx.restore();
          text(ctx, TOKENS[j], rightX + 34, y + rowH / 2 + 2.5, { size: 8.5, mono: true, color: '#828d9f', align: 'right' });
          text(ctx, isFinite(w) ? w.toFixed(3) : 'masked', rightX + rightW, y + rowH / 2 + 2.5, {
            size: 8.5, mono: true, color: isFinite(w) ? '#e9edf5' : '#ff6b8a', align: 'right',
          });
        });

        // output vector
        const oy = barTop + n * rowH + 18;
        if (oy + 60 < H) {
          text(ctx, 'attention output', rightX, oy, { size: 9, mono: true, color: '#596375' });
          const out = new Array(8).fill(0);
          for (let j = 0; j < n; j++) {
            if (!isFinite(row[j])) continue;
            for (let d = 0; d < 8; d++) out[d] += row[j] * VEC[j][d];
          }
          const om = Math.max(...out.map(Math.abs), 0.01);
          const oh = 44;
          out.forEach((v, d) => {
            const bx = rightX + d * ((rightW) / 8);
            const bh = (Math.abs(v) / om) * oh;
            ctx.save();
            ctx.fillStyle = v >= 0 ? '#a78bfa' : '#ff6b8a';
            ctx.globalAlpha = 0.85;
            ctx.fillRect(bx + 2, oy + 10 + oh - bh, rightW / 8 - 4, bh);
            ctx.restore();
            if (A.D.includes(d)) {
              text(ctx, '●', bx + rightW / 16, oy + 10 + oh + 12, { size: 6, color: '#596375', align: 'center' });
            }
          });
          text(ctx, 'weighted mix of value vectors', rightX, oy + 10 + oh + 22, { size: 8.5, mono: true, color: '#3d4553' });
        }
      }

      // ---------- bottom formula ----------
      const fy = H - 30;
      text(ctx, 'softmax( Q·Kᵀ / √d_k ) · V', 20, fy, { size: 11, mono: true, color: '#596375' });

      // reads
      const am = argmax(A.weights[st.q]);
      kpis.set('peak', TOKENS[am]);
      kpis.set('w', A.weights[st.q][am].toFixed(3));
      // entropy
      const ent = -A.weights[st.q].filter(v => isFinite(v) && v > 0).reduce((a, v) => a + v * Math.log2(v), 0);
      kpis.set('ent', ent.toFixed(2) + ' bits');

      // one dot product spelled out
      const D = A.D;
      const qv = VEC[st.q], kv = VEC[am];
      const terms = D.map(d => `${qv[d].toFixed(2)}·${kv[d].toFixed(2)}`);
      const raw = D.reduce((a, d) => a + qv[d] * kv[d], 0);
      calcEl.innerHTML = `q("${TOKENS[st.q]}") · k("${TOKENS[am]}")\n= ${terms.join(' + ')}\n= ${raw.toFixed(3)}`
        + (st.scale ? ` ÷ √${A.dk} = <b>${(raw / Math.sqrt(A.dk)).toFixed(3)}</b>` : ` <span style="color:#ff6b8a">(unscaled)</span>`);

      if (!st.scale) noteEl.innerHTML = '<b style="color:#ff6b8a">Without the 1/√d_k scaling</b> the dot products grow with the number of dimensions, softmax saturates into a near one-hot vector, and the gradient through it collapses to almost zero. The scaling exists to keep the scores in a range where softmax has useful gradients.';
      else if (st.causal) noteEl.innerHTML = '<b style="color:#5ee0ff">Causal mask on.</b> Row i may only look at columns ≤ i. That is the decoder in GPT: a token can attend to itself and everything before it, never after. Notice how the visible part of each row grows by exactly one each step.';
      else noteEl.innerHTML = '<b style="color:#c9f24d">Bidirectional.</b> Every token may look at every other, including later ones. This is BERT-style encoder attention. Switch the toggle to mask the future and you have a decoder instead — the only structural difference between the two architectures.';

      // click
      st.hit = { x0, y0, cell, n };
      st.argmax = am;
    }

    function argmax(arr) {
      let bi = 0, bv = -Infinity;
      arr.forEach((v, i) => { if (isFinite(v) && v > bv) { bv = v; bi = i; } });
      return bi;
    }

    s.canvas.addEventListener('pointerdown', (e) => {
      const r = s.canvas.getBoundingClientRect();
      const x = e.clientX - r.left, y = e.clientY - r.top;
      if (!st.hit) return;
      const { x0, y0, cell, n } = st.hit;
      if (x < x0 || x > x0 + cell * n) return;
      const i = Math.floor((y - y0) / cell);
      if (i >= 0 && i < n) st.q = i;
    });

    kit.loop(draw);

    section(root, null,
      ui.formula('Attention(Q,K,V) = softmax( QK<sup>T</sup> / √d<sub>k</sub> ) V<br>multi-head: head<sub>i</sub> = Attention(QW<sub>i</sub><sup>Q</sup>, KW<sub>i</sub><sup>K</sup>, VW<sub>i</sub><sup>V</sup>)'),
      ui.h('p', { html: 'Attention is a lookup table where the query is soft. Every token emits three vectors: a <strong>query</strong> ("what am I looking for"), a <strong>key</strong> ("what do I offer"), and a <strong>value</strong> ("what I will pass along if chosen"). You dot each query against every key to get a score, softmax the scores into weights, then take the weighted average of the values.' }),
      ui.h('p', { html: '<strong>Click the row for "it".</strong> Its query vector is loaded on the noun dimension, so it scores highest against "cat" and "mat" — the two noun keys — and lowest against the determiner "the". That is coreference resolution falling out of a dot product, with no rule written anywhere. Click "tired" and watch the attention jump to "was", the copula that introduced it.' }),
      ui.h('p', { html: '<strong>Why divide by √d<sub>k</sub>.</strong> Turn the scaling toggle off. Dot products of 8-dimensional vectors have variance proportional to d<sub>k</sub>, so scores spread further apart, softmax pushes all its mass onto one entry, and the output gradient approaches zero — the layer stops learning. Dividing by √d<sub>k</sub> normalises the variance back to 1, which is exactly the same reasoning as Xavier initialisation.' }),
      ui.h('p', { html: '<strong>Multi-head is just splitting the dimensions.</strong> The head selector shows this literally: head 1 uses dimensions 1–4, head 2 uses 5–8. Real transformers split a 512-dimensional model into 8 heads of 64 and run attention independently in each, then concatenate and project. Different heads specialise — one tracks syntax, another coreference, another position.' }),
      ui.h('p', { html: '<strong>The mask is the whole difference between BERT and GPT.</strong> Turn on the causal mask: row i now only sees columns ≤ i. A token can attend to itself and its past, never its future. That single triangle of −∞ entries is what turns attention from "understand the whole sentence" into "predict the next word".' }),
      ui.callout('<b>Exam (Q25, Q26).</b> Write the formula <b>Attention(Q,K,V) = softmax(QK<sup>T</sup>/√d<sub>k</sub>)V</b>, then explain each term: Q what you are looking for, K what each position offers, V the content actually mixed. State why √d<sub>k</sub> is needed. Then contrast self-attention (Q, K, V all from the same sequence) with cross-attention (Q from the decoder, K and V from the encoder).')
    );
  },
};
