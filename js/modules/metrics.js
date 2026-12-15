import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { softmax, clamp } from '../core/math.js';
import { text, rr, pointMarker } from '../core/canvas.js';

const C = { acid: '#c9f24d', plasma: '#5ee0ff', rose: '#ff6b8a', ember: '#ff9d5c', violet: '#a78bfa', text: '#e9edf5', dim: '#828d9f', dimmer: '#596375', line: '#1d222d' };

// ---------- pure metric implementations ----------
const tok = (s) => s.toLowerCase().trim().split(/\s+/).filter(Boolean).slice(0, 160);
function grams(ts, n) {
  const m = new Map();
  for (let i = 0; i + n <= ts.length; i++) { const g = ts.slice(i, i + n).join(' '); m.set(g, (m.get(g) || 0) + 1); }
  return m;
}
function bleuScore(cand, ref) {
  const Cc = tok(cand), R = tok(ref), orders = [];
  for (let n = 1; n <= 4; n++) {
    const cg = grams(Cc, n), rg = grams(R, n);
    let matched = 0, total = 0; const hits = [];
    for (const [g, c] of cg) { const m = Math.min(c, rg.get(g) || 0); if (m > 0) hits.push(c > 1 ? `${g}×${m}` : g); matched += m; total += c; }
    orders.push({ n, matched, total, p: total > 0 ? matched / total : 0, hits });
  }
  const c = Cc.length, r = R.length;
  const bp = c === 0 ? 0 : c > r ? 1 : Math.exp(1 - r / c);
  const zero = orders.some(o => o.p === 0);
  const geo = zero ? 0 : Math.exp(orders.reduce((s, o) => s + Math.log(o.p), 0) / 4);
  return { orders, c, r, bp, geo, score: bp * geo, zero, C: Cc, R, candSet: new Set(Cc), refSet: new Set(R) };
}
function lcsAlign(a, b) {
  const n = a.length, m = b.length;
  const dp = Array.from({ length: n + 1 }, () => new Int16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--)
    dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
  const seq = [], ai = new Set(), bi = new Set();
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) { seq.push(a[i]); ai.add(i); bi.add(j); i++; j++; }
    else if (dp[i + 1][j] >= dp[i][j + 1]) i++; else j++;
  }
  return { len: dp[0][0], seq, ai, bi };
}
function rougeScore(cand, ref) {
  const Cc = tok(cand), R = tok(ref), rows = [];
  for (const n of [1, 2]) {
    const cg = grams(Cc, n), rg = grams(R, n);
    let m = 0, tc = 0, tr = 0;
    for (const [g, c] of cg) { m += Math.min(c, rg.get(g) || 0); tc += c; }
    for (const v of rg.values()) tr += v;
    const P = tc ? m / tc : 0, Rr = tr ? m / tr : 0;
    rows.push({ name: 'ROUGE-' + n, P, R: Rr, F: P + Rr ? 2 * P * Rr / (P + Rr) : 0, sub: `overlap ${m} · ref ${tr}` });
  }
  const L = lcsAlign(Cc, R);
  const P = Cc.length ? L.len / Cc.length : 0, Rr = R.length ? L.len / R.length : 0;
  rows.push({ name: 'ROUGE-L', P, R: Rr, F: P + Rr ? 2 * P * Rr / (P + Rr) : 0, sub: `LCS length ${L.len}` });
  return { C: Cc, R, rows, L, candSet: new Set(Cc), refSet: new Set(R) };
}
const VOCAB = ['the', 'cat', 'sat', 'on', 'mat', 'dog'], LOGITS = [2.2, 1.4, 0.6, 0.1, -0.3, -0.9];
function pplCalc(nll, temp) {
  const p = Array.from(softmax(LOGITS.map(l => l / temp)));
  let ent = 0, top = 0;
  for (let i = 0; i < p.length; i++) { if (p[i] > 1e-12) ent -= p[i] * Math.log(p[i]); if (p[i] > p[top]) top = i; }
  return { nll, ppl: Math.exp(nll), p, ent, distPpl: Math.exp(ent), top, temp };
}
const EXAMPLES = [
  { value: 'cat', label: 'default: cat on the mat', cand: 'the cat sat on the mat', ref: 'the cat is on the mat' },
  { value: 'perfect', label: 'perfect match', cand: 'the cat is on the mat', ref: 'the cat is on the mat' },
  { value: 'short', label: 'too short (brevity penalty)', cand: 'is on the mat', ref: 'the cat is on the mat' },
  { value: 'para', label: 'loose paraphrase', cand: 'a cat rested on the rug', ref: 'the cat sat on the mat' },
  { value: 'repeat', label: 'repetition (clipping)', cand: 'the the the the the the', ref: 'the cat sat on the mat' },
];
const INPUT_ST = { background: '#0f1319', border: '1px solid #1d222d', color: '#e9edf5', padding: '7px 9px', borderRadius: '6px', width: '100%', fontFamily: 'ui-monospace, Consolas, monospace', fontSize: '12px', boxSizing: 'border-box', outline: 'none' };
const mkReads = (rows) => ui.reads(rows.map(([key, label, tone]) => ({ key, label, tone: tone || '' })));

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = { tab: 'bleu', cand: EXAMPLES[0].cand, ref: EXAMPLES[0].ref, nll: 2.1, temp: 1.0, res: null };

    // ---------- inputs (BLEU & ROUGE share the same candidate / reference) ----------
    const candEls = [], refEls = [], exSels = [];
    function bindInput(label, key, arr) {
      const input = ui.h('input', { type: 'text', value: st[key], spellcheck: 'false', autocomplete: 'off', style: INPUT_ST });
      input.addEventListener('input', () => {
        st[key] = input.value;
        arr.forEach(e => { if (e !== input) e.value = input.value; });
        exSels.forEach(sel => sel.set('')); recompute();
      });
      arr.push(input);
      return ui.h('div', { class: 'field' }, ui.h('label', { html: label, style: { fontSize: '11.5px', color: C.dim } }), input);
    }
    function applyExample(v) {
      const ex = EXAMPLES.find(e => e.value === v); if (!ex) return;
      st.cand = ex.cand; st.ref = ex.ref;
      candEls.forEach(e => { e.value = ex.cand; }); refEls.forEach(e => { e.value = ex.ref; });
      exSels.forEach(sel => sel.set(v)); recompute();
    }
    function exampleSel() {
      const sel = ui.select({ label: 'example (or type your own)', value: 'cat', options: [{ value: '', label: 'custom text…' }, ...EXAMPLES.map(e => ({ value: e.value, label: e.label }))], onChange: applyExample });
      exSels.push(sel); return sel;
    }
    const tabs = ui.tabs([{ label: 'BLEU', value: 'bleu' }, { label: 'ROUGE', value: 'rouge' }, { label: 'Perplexity', value: 'ppl' }], v => { st.tab = v; syncVis(); }, 0);
    s.main.insertBefore(ui.h('div', { style: { padding: '10px 14px 0' } }, tabs.el), s.stage.el);

    const nllS = ui.slider({ label: 'average NLL per token (nats)', min: 0.2, max: 8, step: 0.01, value: st.nll, format: v => v.toFixed(2), onInput: v => { st.nll = v; recompute(); } });
    const tempS = ui.slider({ label: 'softmax temperature T', min: 0.1, max: 2.5, step: 0.05, value: st.temp, format: v => v.toFixed(2), onInput: v => { st.temp = v; recompute(); } });

    const rBleu = mkReads([['bleu', 'BLEU-4 score', 'acid'], ['bp', 'brevity penalty BP', 'plasma'],
      ['p1', 'p₁ unigram precision'], ['p2', 'p₂ bigram precision'], ['p3', 'p₃ trigram precision'], ['p4', 'p₄ 4-gram precision']]);
    const rRouge = mkReads([['r1f', 'ROUGE-1 F1', 'acid'], ['r1r', 'ROUGE-1 recall'], ['r2f', 'ROUGE-2 F1', 'acid'], ['r2r', 'ROUGE-2 recall'],
      ['rlf', 'ROUGE-L F1', 'acid'], ['rlr', 'ROUGE-L recall'], ['lcs', 'LCS length', 'plasma']]);
    const rPpl = mkReads([['nll', 'avg NLL / token (nats)'], ['ppl', 'perplexity = e^NLL', 'acid'], ['ent', 'entropy H (nats)'],
      ['dppl', 'distribution PPL = e^H', 'plasma'], ['top', 'top next token', 'ember']]);

    const gBleu = ui.group('Candidate & reference', exampleSel().el, bindInput('candidate', 'cand', candEls), bindInput('reference', 'ref', refEls));
    const gRouge = ui.group('Candidate & reference', exampleSel().el, bindInput('candidate', 'cand', candEls), bindInput('reference', 'ref', refEls));
    const gBleuR = ui.group('BLEU breakdown', rBleu.el), gRougeR = ui.group('ROUGE breakdown', rRouge.el);
    const gPpl = ui.group('Perplexity controls', nllS.el, tempS.el), gPplR = ui.group('Perplexity readout', rPpl.el);
    s.side.append(gBleu, gBleuR, gRouge, gRougeR, gPpl, gPplR);
    function syncVis() {
      const t = st.tab;
      gBleu.style.display = gBleuR.style.display = t === 'bleu' ? '' : 'none';
      gRouge.style.display = gRougeR.style.display = t === 'rouge' ? '' : 'none';
      gPpl.style.display = gPplR.style.display = t === 'ppl' ? '' : 'none';
    }

    function recompute() {
      const B = bleuScore(st.cand, st.ref), R = rougeScore(st.cand, st.ref), P = pplCalc(st.nll, st.temp);
      st.res = { bleu: B, rouge: R, ppl: P };
      rBleu.set('bleu', B.score.toFixed(4)); rBleu.set('bp', B.bp.toFixed(4));
      B.orders.forEach((o, i) => rBleu.set('p' + (i + 1), `${o.p.toFixed(4)}  (${o.matched}/${o.total})`));
      rRouge.set('r1f', R.rows[0].F.toFixed(4)); rRouge.set('r1r', R.rows[0].R.toFixed(4)); rRouge.set('r2f', R.rows[1].F.toFixed(4)); rRouge.set('r2r', R.rows[1].R.toFixed(4));
      rRouge.set('rlf', R.rows[2].F.toFixed(4)); rRouge.set('rlr', R.rows[2].R.toFixed(4)); rRouge.set('lcs', `${R.L.len} token${R.L.len === 1 ? '' : 's'}`);
      rPpl.set('nll', P.nll.toFixed(2)); rPpl.set('ppl', P.ppl.toFixed(2)); rPpl.set('ent', P.ent.toFixed(3)); rPpl.set('dppl', P.distPpl.toFixed(2));
      rPpl.set('top', `"${VOCAB[P.top]}"  ${(P.p[P.top] * 100).toFixed(1)}%`);
    }

    // ---------- draw helpers ----------
    function fit(str, maxW, size) {
      const ctx = s.ctx; ctx.save(); ctx.font = `400 ${size}px ui-monospace,Consolas,monospace`;
      let out = str;
      if (ctx.measureText(str).width > maxW) {
        let lo = 0, hi = str.length;
        while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (ctx.measureText(str.slice(0, mid) + '…').width <= maxW) lo = mid; else hi = mid - 1; }
        out = str.slice(0, lo) + '…';
      }
      ctx.restore(); return out;
    }
    function bar(x, y, w, h, frac, color) {
      const ctx = s.ctx; rr(ctx, x, y, w, h, h / 2); ctx.fillStyle = '#161b24'; ctx.fill();
      const fw = clamp(frac, 0, 1) * w;
      if (fw > 0.5) { rr(ctx, x, y, Math.max(fw, h), h, h / 2); ctx.fillStyle = color; ctx.fill(); }
    }
    function sep(y, W) {
      const ctx = s.ctx; ctx.save(); ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(20, y + .5); ctx.lineTo(W - 20, y + .5); ctx.stroke(); ctx.restore();
    }
    function tokenRow(label, toks, y, kind, r) {
      const ctx = s.ctx, W = s.w;
      text(ctx, label, 20, y + 16, { size: 9, color: C.dimmer });
      let px = 84; ctx.save(); ctx.font = '500 12px ui-monospace,Consolas,monospace';
      for (let i = 0; i < toks.length; i++) {
        const t = toks[i], w = ctx.measureText(t).width + 16;
        if (px + w > W - 14) { ctx.restore(); text(ctx, '…', px + 2, y + 16, { size: 12, color: C.dimmer }); return; }
        let on, offCol;
        if (kind === 'candB') { on = r.refSet.has(t); offCol = C.rose; }
        else if (kind === 'ref') { on = r.candSet.has(t); offCol = C.dim; }
        else if (kind === 'candR') { on = r.L.ai.has(i); offCol = C.dim; }
        else { on = r.L.bi.has(i); offCol = C.dim; }
        rr(ctx, px, y, w, 23, 6);
        ctx.fillStyle = on ? 'rgba(201,242,77,.13)' : kind === 'candB' ? 'rgba(255,107,138,.09)' : '#10141a'; ctx.fill();
        ctx.lineWidth = 1; ctx.strokeStyle = on ? '#3a4a1e' : kind === 'candB' ? '#3b2530' : C.line; ctx.stroke();
        ctx.fillStyle = on ? C.acid : offCol; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillText(t, px + 8, y + 12.5);
        px += w + 5;
      }
      ctx.restore();
    }
    // ---------- BLEU ----------
    function drawBleu(ctx, W, H, r) {
      text(ctx, 'BLEU', 20, 25, { size: 13, weight: 700, color: C.text });
      text(ctx, 'modified n-gram precision × brevity penalty', 64, 25, { size: 10.5, color: C.dimmer });
      tokenRow('candidate', r.C, 36, 'candB', r); tokenRow('reference', r.R, 64, 'ref', r);
      const top = 98, bot = H - 90, rowH = Math.min((bot - top) / 4, 44), y0 = top + (bot - top - rowH * 4) / 2;
      const bw = clamp(W * 0.2, 70, 190);
      r.orders.forEach((o, i) => {
        const cy = y0 + i * rowH + rowH / 2, col = o.p > 0 ? C.acid : C.rose;
        text(ctx, 'n = ' + o.n, 20, cy + 4, { size: 11, mono: true, color: C.dim });
        text(ctx, `${o.matched} / ${o.total}`, 66, cy + 4, { size: 11, mono: true, color: o.matched ? C.text : C.rose });
        bar(130, cy - 4, bw, 8, o.p, col);
        text(ctx, o.p.toFixed(3), 130 + bw + 10, cy + 4, { size: 11, mono: true, color: col });
        const hx = 130 + bw + 62, avail = W - hx - 14;
        if (avail > 30) {
          const str = o.hits.length ? o.hits.join('  ') : (o.total === 0 ? `no ${o.n}-grams in candidate` : 'no match in reference');
          text(ctx, fit(str, avail, 10), hx, cy + 4, { size: 10, mono: true, color: o.hits.length ? '#8a9a5e' : C.dimmer });
        }
      });
      const by = H - 90; sep(by, W);
      text(ctx, 'BLEU-4', 20, by + 15, { size: 9.5, mono: true, color: C.dimmer });
      text(ctx, r.score.toFixed(4), 20, by + 57, { size: clamp(W * 0.05, 28, 38), weight: 700, mono: true, color: r.score > 0.05 ? C.acid : C.rose });
      const x2 = clamp(W * 0.36, 170, 330), avail = W - x2 - 16;
      let l3;
      if (r.c === 0) l3 = 'empty candidate → every pₙ = 0 → BLEU = 0';
      else if (r.zero) l3 = `${r.orders.filter(o => o.p === 0).map(o => 'p' + '₁₂₃₄'[o.n - 1]).join(', ')} = 0 → geometric mean = 0 → BLEU = 0 (no smoothing)`;
      else l3 = `exp(¼ Σ ln pₙ) = ${r.geo.toFixed(4)}  →  ${r.bp.toFixed(3)} × ${r.geo.toFixed(3)} = ${r.score.toFixed(4)}`;
      const l2 = r.c === 0 ? 'candidate is empty → BP = 0' : r.c > r.r ? `c = ${r.c} > r = ${r.r}  →  BP = 1 (no penalty)` : `c = ${r.c} ≤ r = ${r.r}  →  BP = exp(1 − ${r.r}/${r.c}) = ${r.bp.toFixed(4)}`;
      text(ctx, fit(`BP = ${r.bp.toFixed(4)}   (c = ${r.c}, r = ${r.r})`, avail, 11), x2, by + 26, { size: 11, mono: true, weight: 600, color: C.plasma });
      text(ctx, fit(l2, avail, 10.5), x2, by + 45, { size: 10.5, mono: true, color: C.dim });
      text(ctx, fit(l3, avail, 10.5), x2, by + 64, { size: 10.5, mono: true, color: r.zero ? C.rose : C.text });
    }

    // ---------- ROUGE ----------
    function drawRouge(ctx, W, H, r) {
      text(ctx, 'ROUGE', 20, 25, { size: 13, weight: 700, color: C.text });
      text(ctx, fit('recall-oriented overlap: clipped n-grams (ROUGE-N) + longest common subsequence (ROUGE-L)', W - 90, 10.5), 76, 25, { size: 10.5, color: C.dimmer });
      tokenRow('candidate', r.C, 36, 'candR', r); tokenRow('reference', r.R, 64, 'ref', r);
      const lcsLine = `LCS = ${r.L.len} token${r.L.len === 1 ? '' : 's'}` + (r.L.seq.length ? '  ▸  ' + r.L.seq.join(' ') : '  ▸  (nothing in common)');
      text(ctx, fit(lcsLine, W - 40, 11), 20, 111, { size: 11, mono: true, color: r.L.len ? C.acid : C.rose });
      const top = 134, rows0 = 146, bot = H - 90, rowH = clamp((bot - rows0) / 3, 30, 62);
      const colW = (W - 170) / 3, colX = [0, 1, 2].map(j => 150 + j * colW), bw = Math.max(36, colW - 64);
      ['precision P', 'recall R', 'F1'].forEach((s, j) => text(ctx, s, colX[j], top, { size: 9, mono: true, color: C.dimmer }));
      const cols = [C.plasma, C.acid, C.ember];
      r.rows.forEach((row, i) => {
        const cy = rows0 + i * rowH + rowH / 2;
        text(ctx, row.name, 20, cy - 1, { size: 12, weight: 650, mono: true, color: C.text });
        text(ctx, row.sub, 20, cy + 12, { size: 9, mono: true, color: C.dimmer });
        ['P', 'R', 'F'].forEach((k, j) => {
          bar(colX[j], cy - 4, bw, 8, row[k], cols[j]);
          text(ctx, row[k].toFixed(3), colX[j] + bw + 7, cy + 4, { size: 10.5, mono: true, color: cols[j] });
        });
      });
      const by = H - 90;
      text(ctx, 'ROUGE-L F1', 20, by + 15, { size: 9.5, mono: true, color: C.dimmer });
      text(ctx, r.rows[2].F.toFixed(4), 20, by + 57, { size: clamp(W * 0.05, 28, 38), weight: 700, mono: true, color: C.acid });
      const x2 = clamp(W * 0.36, 170, 330), avail = W - x2 - 16;
      text(ctx, fit(`ROUGE-1 F1 = ${r.rows[0].F.toFixed(4)}   ·   ROUGE-2 F1 = ${r.rows[1].F.toFixed(4)}`, avail, 11), x2, by + 26, { size: 11, mono: true, weight: 600, color: C.text });
      text(ctx, fit('recall = overlap / reference tokens  ·  precision = overlap / candidate tokens', avail, 10.5), x2, by + 45, { size: 10.5, mono: true, color: C.dim });
      text(ctx, fit('F1 = 2PR / (P + R)  ·  ROUGE-L: order-preserving subsequence, no contiguity needed', avail, 10.5), x2, by + 64, { size: 10.5, mono: true, color: C.dim });
    }

    // ---------- perplexity ----------
    function drawPpl(ctx, W, H, r) {
      text(ctx, 'PERPLEXITY', 20, 25, { size: 13, weight: 700, color: C.text });
      text(ctx, fit('exp(cross-entropy): the average branching factor the model faces per token', W - 130, 10.5), 118, 25, { size: 10.5, color: C.dimmer });
      const split = Math.round(W * 0.5), by = H - 90;
      const box = { x: 54, y: 60, w: split - 78, h: H - 60 - by - 36 };
      const X = v => box.x + (v - 0.2) / 7.8 * box.w, Y = l => box.y + box.h - (l / 8.01) * box.h;
      rr(ctx, box.x, box.y, box.w, box.h, 6); ctx.fillStyle = '#0a0d14'; ctx.fill(); ctx.strokeStyle = '#151a23'; ctx.lineWidth = 1; ctx.stroke();
      ctx.save(); ctx.strokeStyle = '#151a23';
      [0.2, 2, 4, 6, 8].forEach(v => { ctx.beginPath(); ctx.moveTo(X(v) + .5, box.y); ctx.lineTo(X(v) + .5, box.y + box.h); ctx.stroke(); text(ctx, String(v), X(v), box.y + box.h + 15, { size: 9, mono: true, color: C.dimmer, align: 'center' }); });
      ctx.restore();
      [[1, '1'], [10, '10'], [100, '100'], [1000, '1k'], [3000, '3k']].forEach(([v, lbl]) => {
        const py = Y(Math.log(v));
        text(ctx, lbl, box.x - 8, py + 3, { size: 9, mono: true, color: C.dimmer, align: 'right' });
        ctx.save(); ctx.strokeStyle = '#151a23'; ctx.beginPath(); ctx.moveTo(box.x, py + .5); ctx.lineTo(box.x + box.w, py + .5); ctx.stroke(); ctx.restore();
      });
      [[1, 'perfect = 1'], [6, 'uniform over 6 tokens']].forEach(([v, lbl]) => {
        const py = Y(Math.log(v));
        ctx.save(); ctx.strokeStyle = 'rgba(255,255,255,.22)'; ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(box.x, py); ctx.lineTo(box.x + box.w, py); ctx.stroke(); ctx.restore();
        text(ctx, lbl, box.x + box.w - 6, py - 5, { size: 9, color: C.dimmer, align: 'right' });
      });
      ctx.save(); ctx.strokeStyle = C.acid; ctx.lineWidth = 2.2; ctx.beginPath(); ctx.moveTo(X(0.2), Y(0.2)); ctx.lineTo(X(8), Y(8)); ctx.stroke(); ctx.restore();
      pointMarker(ctx, box, r.nll, r.nll, { xmin: 0.2, xmax: 8, ymin: 0, ymax: 8.01, color: C.ember, r: 5 });
      text(ctx, 'NLL per token → perplexity  (log y-axis)', box.x, box.y - 10, { size: 10, mono: true, color: C.plasma });
      text(ctx, 'avg negative log-likelihood per token (nats)', box.x + box.w / 2, box.y + box.h + 31, { size: 10, color: C.dimmer, align: 'center' });

      const rx = split + 6, rw = W - rx - 18;
      text(ctx, `next-token distribution · T = ${st.temp.toFixed(2)}`, rx, 25, { size: 10.5, mono: true, color: C.plasma });
      text(ctx, `softmax(logits / T) over V = ${VOCAB.length} words`, rx, 42, { size: 9.5, mono: true, color: C.dimmer });
      const rTop = 56, rBot = by - 8, rh = (rBot - rTop) / VOCAB.length;
      VOCAB.forEach((word, i) => {
        const cy = rTop + i * rh + rh / 2, on = i === r.top;
        text(ctx, word, rx, cy + 4, { size: 12, mono: true, weight: on ? 650 : 400, color: on ? C.text : C.dim });
        const bx = rx + 38, bw2 = Math.max(30, rw - 38 - 50);
        bar(bx, cy - 5, bw2, 10, r.p[i], on ? C.acid : '#3f7f93');
        text(ctx, (r.p[i] * 100).toFixed(1) + '%', bx + bw2 + 8, cy + 4, { size: 10.5, mono: true, color: on ? C.acid : C.dim });
      });

      sep(by, W);
      text(ctx, 'PERPLEXITY = e^NLL', 20, by + 15, { size: 9.5, mono: true, color: C.dimmer });
      text(ctx, r.ppl.toFixed(2), 20, by + 57, { size: clamp(W * 0.05, 28, 38), weight: 700, mono: true, color: C.acid });
      const x2 = clamp(W * 0.3, 150, 300), avail = W - x2 - 16;
      [[`NLL = ${r.nll.toFixed(2)} nats/token  →  PPL = e^${r.nll.toFixed(2)} = ${r.ppl.toFixed(2)}`, C.text],
        [`distribution: entropy H = ${r.ent.toFixed(3)} nats  →  PPL = e^H = ${r.distPpl.toFixed(2)}`, C.plasma],
        ['lower is better  ·  perfect = 1  ·  uniform over V = 6 gives PPL = 6.00', C.dim]]
        .forEach(([str, col], i) => text(ctx, fit(str, avail, 10.5), x2, by + 25 + i * 19, { size: 10.5, mono: true, color: col }));
    }

    function draw() {
      const { ctx, w: W, h: H } = s;
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }
      const r = st.res;
      if (st.tab === 'bleu') drawBleu(ctx, W, H, r.bleu);
      else if (st.tab === 'rouge') drawRouge(ctx, W, H, r.rouge);
      else drawPpl(ctx, W, H, r.ppl);
    }
    recompute(); syncVis(); kit.loop(draw);

    section(root, null,
      ui.h('p', { html: 'Every score on this page is computed from your text, live. <strong>BLEU</strong> and <strong>ROUGE</strong> both start by lower-casing and splitting on whitespace, then count overlapping n-grams between a <em>candidate</em> (system output) and a <em>reference</em> (human output). What separates them is direction: BLEU asks “how much of what the system said is correct?”, ROUGE asks “how much of the reference did the system reproduce?”' }),
      ui.formula('BLEU-4 = BP · exp( ¼ Σ<sub>n=1..4</sub> ln p<sub>n</sub> ) &nbsp;·&nbsp; BP = 1 if c &gt; r, else exp(1 − r/c)<br>p<sub>n</sub> = <span class="v">Σ<sub>g</sub> min( count<sub>cand</sub>(g), count<sub>ref</sub>(g) )</span> ⁄ total candidate n-grams &nbsp;·&nbsp; <span class="lbl">c = candidate length, r = reference length</span>'),
      ui.h('p', { html: '<strong>BLEU — precision-oriented, with a brevity penalty.</strong> Counts are <em>clipped</em> at the maximum number of times each n-gram occurs in the reference, so a system cannot inflate precision by repeating “the the the the the the” (load the repetition example: 6 occurrences of “the” count as at most 2 matches). Precisions for n = 1..4 are combined by a geometric mean, and the brevity penalty BP punishes candidates shorter than the reference — load the too-short example to see all four precisions equal 1.000 while BP = exp(1 − 6/4) = 0.607 drags BLEU down to 0.607. If any order has zero matches the unsmoothed score is 0 (try the default example: no 4-gram matches, so BLEU-4 = 0 even though p₁ = 0.833); real implementations add smoothing for short sentences. On a 0–1 scale, 0.30–0.40 is a decent machine-translation score and above 0.50 is strong; 1.0 means identical text.' }),
      ui.h('p', { html: '<strong>ROUGE — recall-oriented overlap.</strong> ROUGE-N is the same clipped n-gram overlap as BLEU, but it is reported as recall (overlap ÷ reference n-grams) because summarisation cares whether the reference’s content was covered, not whether the system was concise. The canvas also shows precision and their harmonic mean F1 = 2PR/(P+R). <strong>ROUGE-L</strong> finds the Longest Common Subsequence with dynamic programming: the longest sequence of words appearing in the same order in both texts, without needing to be contiguous. Flash that LCS in the token row. On CNN/DailyMail-style summarisation, ROUGE-1 F1 around 0.40–0.50 and ROUGE-L F1 around 0.35–0.45 is competitive; 1.0 means an exact copy of the reference.' }),
      ui.h('p', { html: '<strong>Perplexity — exp(cross-entropy), lower is better.</strong> A language model assigns a probability to each token given its context. Average the negative log-likelihood (cross-entropy) over N tokens and exponentiate: PPL = exp(−(1/N) Σ ln p(w<sub>i</sub> | w<sub>&lt;i</sub>)). A perfect model that puts probability 1 on every true token has PPL = 1; a model that spreads probability uniformly over a vocabulary of V tokens has PPL = V. So perplexity is the effective number of equally likely words the model is choosing among at each step — 8.2 means “as confused as if guessing uniformly among 8.2 words”. Typical word-level language models on Penn Treebank sit around 60–100, strong neural models go below 60, and large modern LMs reach below 20 on WikiText-103 — but numbers are only comparable across the same tokeniser and vocabulary. The right-hand panel shows a second use of the same idea: reshape six fixed logits with temperature T and take softmax; the perplexity of that distribution is exp(entropy) = e<sup>H</sup>. As T → 0 the distribution collapses onto one token and e<sup>H</sup> → 1; at high T it flattens toward uniform and e<sup>H</sup> → 6.' }),
      ui.table(['', 'BLEU', 'ROUGE', 'Perplexity'], [
        ['Measures', 'Precision of n-grams vs references', 'Recall / overlap with references', 'How uncertain a language model is'],
        ['Formula core', 'BP · exp(mean ln p<sub>n</sub>)', 'ROUGE-N overlap, ROUGE-L via LCS', 'exp(cross-entropy) = exp(−(1/N) Σ ln p)'],
        ['Direction · good', 'Higher is better · 0.30–0.50 on MT', 'Higher is better · 0.40–0.50 F1 on summarisation', 'Lower is better · near 1; uniform gives V'],
      ]),
      ui.callout('<b>Exam key point.</b> BLEU is <b>precision-oriented with a brevity penalty</b>; ROUGE is <b>recall-oriented</b> (ROUGE-L uses the longest common subsequence); perplexity is <b>exp(cross-entropy)</b> and <b>lower is better</b> — a perplexity of k means the model is as uncertain as choosing uniformly among k words.')
    );
  },
};
