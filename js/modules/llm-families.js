import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { clamp } from '../core/math.js';
import { text, rr, pointer, arrow } from '../core/canvas.js';

const C = { acid: '#c9f24d', plasma: '#5ee0ff', rose: '#ff6b8a', ember: '#ff9d5c', violet: '#a78bfa', mint: '#4ade80', text: '#e9edf5', dim: '#828d9f', dimmer: '#596375', line: '#1d222d' };
const TOK = ['the', 'cat', 'sat', 'on', 'the', 'mat', '.'];
const N = 7, MASK = 1;

const CFG = {
  bert: {
    name: 'BERT', kind: 'encoder-only', color: C.acid, size: 'BERT-base · 110M params',
    short: 'BERT-base · 12 encoder layers · 110M params', mask: 'bidirectional (full)',
    obj: 'masked LM (15% [MASK])', out: 'embeddings → classification / QA',
  },
  roberta: {
    name: 'RoBERTa', kind: 'encoder-only (BERT-style recipe)', color: C.mint, size: 'RoBERTa-base · 125M params',
    short: 'RoBERTa-base · 12 encoder layers · 125M params', mask: 'bidirectional (full)',
    obj: 'optimized masked LM · no NSP · dynamic masking', out: 'embeddings → classification / QA',
  },
  gpt: {
    name: 'GPT', kind: 'decoder-only', color: C.plasma, size: 'GPT-2 · 124M – 1.5B params',
    short: 'GPT-2 small → XL · 124M – 1.5B params', mask: 'causal (lower-triangular)',
    obj: 'next-token prediction', out: 'generated text, token by token',
  },
  t5: {
    name: 'T5', kind: 'encoder–decoder', color: C.ember, size: 'T5-base · 220M params',
    short: 'T5-base · 12 + 12 layers · 220M params', mask: 'enc full · dec causal + cross-attn',
    obj: 'text-to-text (span corruption)', out: 'target sequence → translation / summary',
  },
};

// which = 'enc' → bidirectional (every query sees every key); 'dec' → causal (key ≤ query)
const visible = (which, q, k) => (which === 'dec' ? k <= q : true);

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = { model: 'bert', selE: 3, selD: 3, nums: false, t: 0 };
    const isMlm = () => st.model === 'bert' || st.model === 'roberta';
    const labelOf = (i) => (isMlm() && i === MASK ? '[MASK]' : TOK[i]);

    const modelSel = ui.segmented({
      label: 'model family', value: 'bert',
      options: [{ value: 'bert', label: 'BERT' }, { value: 'roberta', label: 'RoBERTa' }, { value: 'gpt', label: 'GPT' }, { value: 't5', label: 'T5' }],
      onChange: v => { st.model = v; },
    });
    const numsT = ui.toggle({ label: 'show mask numbers (1 / 0)', value: false, onChange: v => { st.nums = v; } });
    const reads = ui.reads([
      { key: 'pos', label: 'selected query', tone: '' },
      { key: 'vis', label: 'visible tokens', tone: 'acid' },
      { key: 'mask', label: 'mask type', tone: 'plasma' },
      { key: 'obj', label: 'objective', tone: '' },
      { key: 'out', label: 'output / use', tone: '' },
      { key: 'size', label: 'scale', tone: '' },
    ]);
    const tip = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' }, html: 'Click any token row in the mask grid to make that position the <b>query</b>. Bright cells are keys it can attend to; dark cells are masked out. In generative models the mask is what stops a token from seeing the future.' });

    s.side.append(
      ui.group('Model family', modelSel.el, numsT.el),
      ui.group('Live readout', reads.el),
      ui.group('Legend', ui.legend([{ color: C.acid, label: 'can attend (1)' }, { color: '#26303f', label: 'masked (0)' }, { color: C.plasma, label: 'selected query' }, { color: C.ember, label: '[MASK] / cross-attention' }])),
      ui.group('How to read it', tip),
    );

    // ---------- helpers ----------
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
    function node(ctx, x, y, w, h, title, subs, color, o = {}) {
      rr(ctx, x, y, w, h, 8); ctx.fillStyle = o.fill || '#0f131a'; ctx.fill(); ctx.strokeStyle = color; ctx.lineWidth = o.lw || 1.2; ctx.stroke();
      text(ctx, title, x + 9, y + (o.tdy || 16), { size: o.ts || 10.5, weight: 650, color });
      let sy = y + (o.sdy || 30);
      for (const sb of subs || []) {
        const [str, col, wt] = Array.isArray(sb) ? sb : [sb, C.dim, 400];
        text(ctx, str, x + 9, sy, { size: o.ss || 9, color: col, mono: true, weight: wt });
        sy += (o.sg || 11.5);
      }
    }
    const hits = [];
    const ptr = pointer(s.canvas);
    s.canvas.addEventListener('pointerdown', (e) => {
      const r = s.canvas.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
      const h = hits.find(q => mx >= q.x && mx <= q.x + q.w && my >= q.y && my <= q.y + q.h);
      if (!h) return;
      if (h.which === 'dec' && st.model === 't5') st.selD = h.q; else st.selE = h.q;
    });

    // ---------- one attention-mask matrix ----------
    function drawMatrix(ctx, x, y, step, cell, which, sel, labW, rowSize, colSize) {
      const g = step - cell, total = N * step - g, bert = isMlm();
      for (let k = 0; k < N; k++) {
        const vis = visible(which, sel, k), masked = bert && k === MASK;
        ctx.save();
        ctx.translate(x + k * step + cell / 2, y - 6); ctx.rotate(-Math.PI / 4);
        ctx.font = `${vis && !masked ? 650 : 400} ${colSize}px ui-monospace,Consolas,monospace`;
        ctx.fillStyle = masked ? C.ember : vis ? C.acid : C.dimmer;
        ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillText(labelOf(k), 0, 0);
        ctx.restore();
      }
      for (let q = 0; q < N; q++) {
        const inSel = q === sel, isMask = bert && q === MASK;
        for (let k = 0; k < N; k++) {
          const cx = x + k * step, cy = y + q * step, vis = visible(which, q, k);
          rr(ctx, cx, cy, cell, cell, Math.min(3, cell * 0.2));
          if (vis) {
            if (inSel) { ctx.save(); ctx.shadowColor = C.acid; ctx.shadowBlur = 9; ctx.fillStyle = C.acid; ctx.fill(); ctx.restore(); }
            else { ctx.fillStyle = 'rgba(201,242,77,0.46)'; ctx.fill(); }
          } else {
            ctx.fillStyle = inSel ? '#1b1720' : '#10151d'; ctx.fill();
            ctx.strokeStyle = inSel ? '#3a2b33' : '#161c26'; ctx.lineWidth = 1; ctx.stroke();
          }
          if (st.nums) {
            ctx.save();
            ctx.font = `${inSel ? 700 : 500} ${clamp(cell * 0.56, 7, 11)}px ui-monospace,Consolas,monospace`;
            ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
            ctx.fillStyle = vis ? '#0b0d12' : inSel ? C.rose : C.dimmer;
            ctx.fillText(vis ? '1' : '0', cx + cell / 2, cy + cell / 2 + 0.5);
            ctx.restore();
          }
        }
        text(ctx, labelOf(q), x - 7, y + q * step + cell / 2 + rowSize * 0.35, {
          size: rowSize, mono: true, weight: inSel ? 700 : isMask ? 650 : 400, align: 'right',
          color: inSel ? C.plasma : isMask ? C.ember : C.dim,
        });
        hits.push({ x: x - labW - 4, y: y + q * step - 1, w: labW + total + 8, h: step, q, which });
      }
      ctx.save(); rr(ctx, x - 2, y + sel * step - 2, total + 4, cell + 4, 4); ctx.strokeStyle = C.plasma; ctx.lineWidth = 1.4; ctx.stroke(); ctx.restore();
      ctx.save(); ctx.fillStyle = C.acid;
      for (let k = 0; k < N; k++) if (visible(which, sel, k)) { rr(ctx, x + k * step + 1, y + total + 4, cell - 2, 2.5, 1.2); ctx.fill(); }
      ctx.restore();
    }

    // ---------- architecture block diagram (right column) ----------
    function drawArch(ctx, ax, aw, aBot, m, t, y0 = 60) {
      const av = aBot - 58, bw = Math.min(aw, 300), bx = ax + Math.max(0, (aw - bw) / 2), gap = clamp(av * 0.055, 10, 18);
      if (m === 'bert' || m === 'roberta') {
        const isR = m === 'roberta';
        const col = isR ? C.mint : C.acid;
        const y1 = y0, y2 = y1 + 34 + gap, y3 = y2 + 62 + gap;
        node(ctx, bx, y1, bw, 34, 'Input tokens', ['the [MASK] sat on the mat .'], col, { tdy: 14, sdy: 27, ts: 10, ss: 8.5, fill: '#0d1117' });
        arrow(ctx, bx + bw / 2, y1 + 34, bx + bw / 2, y2 - 1, C.dimmer, 1.3, 6);
        node(ctx, bx, y2, bw, 62, 'Encoder layer × 12', ['self-attn: bidirectional (full)', 'Add & Norm → FFN → Add & Norm', isR ? 'dynamic masking · no NSP' : 'every token sees every token'], col);
        arrow(ctx, bx + bw / 2, y2 + 62, bx + bw / 2, y3 - 1, C.dimmer, 1.3, 6);
        node(ctx, bx, y3, bw, 42, 'Task head: MLM / [CLS]', ['softmax over vocab at masked spots'], C.mint, { tdy: 15, sdy: 29, ts: 10, ss: 8.5 });
        const fy = y3 + 42 + 17;
        text(ctx, fit(isR ? 'Objective: improved MLM — dynamic masks,' : 'Objective: masked LM — hide 15% of tokens,', aw, 9.5), ax, fy, { size: 9.5, mono: true, color: C.dim });
        text(ctx, fit(isR ? 'more data, larger batches, longer training' : "predict [MASK] from both sides → 'cat'", aw, 9.5), ax, fy + 13, { size: 9.5, mono: true, color: col });
      } else if (m === 'gpt') {
        const bw2 = bw - 14, y1 = y0, y2 = y1 + 34 + gap, y3 = y2 + 62 + gap;
        node(ctx, bx, y1, bw2, 34, 'Input: tokens + causal mask', ['the cat sat on the mat .'], C.plasma, { tdy: 14, sdy: 27, ts: 10, ss: 8.5, fill: '#0d1117' });
        arrow(ctx, bx + bw2 / 2, y1 + 34, bx + bw2 / 2, y2 - 1, C.dimmer, 1.3, 6);
        node(ctx, bx, y2, bw2, 62, 'Decoder layer × 12', ['masked self-attn: causal', 'Add & Norm → FFN → Add & Norm', 'no cross-attention'], C.plasma);
        arrow(ctx, bx + bw2 / 2, y2 + 62, bx + bw2 / 2, y3 - 1, C.dimmer, 1.3, 6);
        node(ctx, bx, y3, bw2, 42, 'Linear → softmax → next token', ['p(next | tokens so far)'], C.mint, { tdy: 15, sdy: 29, ts: 10, ss: 8.5 });
        const lx = bx + bw - 5, r1 = y1 + 17, r3 = y3 + 21;
        ctx.save(); ctx.strokeStyle = 'rgba(94,224,255,.55)'; ctx.lineWidth = 1.3; ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(bx + bw2, r3); ctx.lineTo(lx, r3); ctx.lineTo(lx, r1); ctx.stroke(); ctx.restore();
        arrow(ctx, lx, r1, bx + bw2 + 1, r1, C.plasma, 1.3, 6);
        const fy = y3 + 42 + 17;
        text(ctx, fit('Objective: next-token prediction — sample a', aw, 9.5), ax, fy, { size: 9.5, mono: true, color: C.dim });
        text(ctx, fit('token, append it, run the model again (↻ loop)', aw, 9.5), ax, fy + 13, { size: 9.5, mono: true, color: C.plasma });
      } else {
        const cg = 24, cw = (aw - cg) / 2, ex = ax, dx = ax + cw + cg, gapT = 8;
        const e1 = y0, e2 = e1 + 30 + gapT, e3 = e2 + 54 + gapT;
        const oS = { tdy: 12, sdy: 24, ts: 9.5, ss: 8.2, sg: 10 };
        node(ctx, ex, e1, cw, 30, 'source tokens', ['the cat sat …'], C.ember, oS);
        arrow(ctx, ex + cw / 2, e1 + 30, ex + cw / 2, e2 - 1, C.dimmer, 1.2, 5);
        node(ctx, ex, e2, cw, 54, 'Encoder × 12', ['self-attn: full', 'bidirectional', 'FFN · Add & Norm'], C.ember, { tdy: 13, sdy: 25, ts: 9.5, ss: 8.2, sg: 10 });
        arrow(ctx, ex + cw / 2, e2 + 54, ex + cw / 2, e3 - 1, C.dimmer, 1.2, 5);
        node(ctx, ex, e3, cw, 30, 'encoder memory', ['7 × d vectors'], C.ember, oS);
        const d1 = e1, d2 = d1 + 30 + gapT, d3 = d2 + 64 + gapT;
        node(ctx, dx, d1, cw, 30, 'target (shifted)', ['<pad> …'], C.ember, oS);
        arrow(ctx, dx + cw / 2, d1 + 30, dx + cw / 2, d2 - 1, C.dimmer, 1.2, 5);
        node(ctx, dx, d2, cw, 64, 'Decoder × 12', ['self-attn: causal', ['cross-attn ← enc', C.ember, 700], 'FFN · Add & Norm'], C.ember, { tdy: 13, sdy: 25, ts: 9.5, ss: 8.2, sg: 11 });
        arrow(ctx, dx + cw / 2, d2 + 64, dx + cw / 2, d3 - 1, C.dimmer, 1.2, 5);
        node(ctx, dx, d3, cw, 30, 'output tokens', ['softmax → vocab'], C.ember, oS);
        // cross-attention link: encoder outputs → decoder cross-attention
        const cy = d2 + 25 + 11 - 3, x1 = ex + cw, x2 = dx;
        ctx.save(); ctx.strokeStyle = C.ember; ctx.lineWidth = 1.8; ctx.setLineDash([3, 2.5]); ctx.lineDashOffset = -t * 16;
        ctx.beginPath(); ctx.moveTo(x1, cy); ctx.lineTo(x2 - 5, cy); ctx.stroke(); ctx.restore();
        ctx.save(); ctx.fillStyle = C.ember; ctx.beginPath(); ctx.moveTo(x2 - 1, cy); ctx.lineTo(x2 - 7, cy - 4); ctx.lineTo(x2 - 7, cy + 4); ctx.closePath(); ctx.fill(); ctx.restore();
        text(ctx, 'K,V', (x1 + x2) / 2, cy - 6, { size: 7.5, mono: true, color: C.ember, align: 'center' });
        const fy = Math.min(aBot - 20, d3 + 30 + 17);
        text(ctx, fit('cross-attn: every decoder query sees all 7', aw, 8.5), ax, fy, { size: 8.5, mono: true, color: C.dim });
        text(ctx, fit('encoder tokens · decoder self-attn is causal', aw, 8.5), ax, fy + 12, { size: 8.5, mono: true, color: C.ember });
      }
    }

    function draw(dt) {
      st.t += dt;
      const { ctx, w: W, h: H } = s;
      const compact = W < 560;
      const wantH = compact ? (st.model === 't5' ? 560 : 665) : null;
      if (compact !== st.tall || (compact && st.wantH !== wantH)) { st.tall = compact; st.wantH = wantH; s.setHeight(wantH); }
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }
      const m = st.model, c = CFG[m], infoY = H - (compact ? 54 : 50), leftW = compact ? W - 4 : Math.round(W * 0.57);
      hits.length = 0;
      text(ctx, `${c.name} — ${c.kind}`, 20, 25, { size: 15, weight: 700, color: c.color });
      text(ctx, fit(`${c.short}  ·  objective: ${c.obj}`, W - 40, 9.8), 20, 42, { size: 9.8, mono: true, color: C.dim });

      // ---------- attention-mask matrix(es) ----------
      let visCount, visKeys;
      if (m === 't5') {
        const labW = 42, colGap = 22, maxStepW = Math.floor((leftW - 14 - 8 - 2 * labW - colGap - 6) / (2 * N));
        const step = clamp(Math.min(maxStepW, Math.floor((infoY - 8 - 102) / N)), 9, 27), cell = step - 2, mw = N * step - 2;
        const totalW = 2 * (labW + mw) + colGap, gx = 14 + Math.max(0, (leftW - 22 - totalW) / 2);
        const encX = gx + labW, decX = gx + labW + mw + colGap + labW;
        text(ctx, fit('ENCODER self-attention · full', mw + labW + colGap - 4, 9.5), encX, 64, { size: 9.5, weight: 650, color: C.acid });
        text(ctx, fit('DECODER self-attention · causal', W - decX - 20, 9.5), decX, 64, { size: 9.5, weight: 650, color: C.ember });
        drawMatrix(ctx, encX, 102, step, cell, 'enc', st.selE, labW, 9.5, 8.5);
        drawMatrix(ctx, decX, 102, step, cell, 'dec', st.selD, labW, 9.5, 8.5);
        visCount = st.selD + 1; visKeys = TOK.slice(0, visCount).join(' ');
      } else {
        const labW = 46, which = m === 'gpt' ? 'dec' : 'enc', sel = st.selE;
        const step = clamp(Math.min(Math.floor((leftW - 16 - 8 - labW - 6) / N), Math.floor((infoY - 8 - 84) / N)), 14, 34), cell = step - 2, mw = N * step - 2;
        const gx = 16 + Math.max(0, (leftW - 24 - (labW + mw)) / 2), my = compact ? 84 : 84 + Math.max(0, (infoY - 96 - mw) / 2);
        drawMatrix(ctx, gx + labW, my, step, cell, which, sel, labW, 10.5, 9.5);
        visCount = which === 'dec' ? sel + 1 : N;
        visKeys = (which === 'dec' ? TOK.slice(0, visCount) : TOK.map((_, i) => labelOf(i))).join(' ');
      }

      // ---------- architecture ----------
      const ax = compact ? 20 : leftW + 4, aw = compact ? W - 40 : W - ax - 16;
      const archTop = compact ? (m === 't5' ? 254 : 356) : 60;
      drawArch(ctx, ax, aw, infoY - 6, m, st.t, archTop);

      // ---------- hover + info strip ----------
      const hov = ptr.inside ? hits.find(q => ptr.x >= q.x && ptr.x <= q.x + q.w && ptr.y >= q.y && ptr.y <= q.y + q.h) : null;
      if (hov) {
        const selQ = hov.which === 'dec' && m === 't5' ? st.selD : st.selE;
        if (hov.q !== selQ) { ctx.save(); rr(ctx, hov.x + 2, hov.y - 1, hov.w - 4, hov.h, 5); ctx.strokeStyle = 'rgba(233,237,245,.35)'; ctx.lineWidth = 1; ctx.stroke(); ctx.restore(); }
      }
      s.canvas.style.cursor = hov ? 'pointer' : 'default';
      ctx.save(); ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(16, infoY + .5); ctx.lineTo(W - 16, infoY + .5); ctx.stroke(); ctx.restore();
      if (m === 't5') {
        const encKeys = TOK.join(' ');
        text(ctx, fit(`encoder query ${st.selE + 1} '${TOK[st.selE]}' → sees 7 / 7 keys: ${encKeys}`, W - 40, 10.5), 20, infoY + 17, { size: 10.5, mono: true, color: C.acid });
        text(ctx, fit(`decoder query ${st.selD + 1} '${TOK[st.selD]}' → sees ${visCount} / 7 keys: ${visKeys}  ·  cross-attention: all 7 encoder keys`, W - 40, 10.5), 20, infoY + 35, { size: 10.5, mono: true, color: C.ember });
      } else {
        const hidden = N - visCount, qLabel = labelOf(st.selE);
        text(ctx, fit(`query ${st.selE + 1} '${qLabel}' → sees ${visCount} of 7 tokens: ${visKeys}`, W - 40, 11), 20, infoY + 17, { size: 11, mono: true, color: c.color });
        const l2 = m === 'bert'
          ? '0 keys masked — every token sees the whole sentence both ways; the [MASK] head predicts [MASK] → "cat"'
          : m === 'roberta'
            ? 'same full bidirectional mask as BERT — RoBERTa changes the training recipe, not the Transformer block'
            : `${hidden} future token${hidden === 1 ? '' : 's'} masked — causal mask grows with position: row 1 sees 1, row 7 sees 7 (click rows to check)`;
        text(ctx, fit(l2, W - 40, 10.5), 20, infoY + 35, { size: 10.5, mono: true, color: C.dim });
      }

      // ---------- side reads ----------
      if (m === 'bert' || m === 'roberta') { reads.set('pos', `row ${st.selE + 1} · '${labelOf(st.selE)}'`); reads.set('vis', '7 / 7 · all tokens'); }
      else if (m === 'gpt') { reads.set('pos', `row ${st.selE + 1} · '${TOK[st.selE]}'`); reads.set('vis', `${visCount} / 7 · ${visKeys}`); }
      else { reads.set('pos', `enc ${st.selE + 1} · dec ${st.selD + 1}`); reads.set('vis', `enc 7/7 · dec ${visCount}/7 · ${visKeys}`); }
      reads.set('mask', c.mask); reads.set('obj', c.obj); reads.set('out', c.out); reads.set('size', c.size);
    }

    kit.loop(draw);

    section(root, null,
      ui.h('p', { html: 'BERT, GPT and T5 are all stacks of Transformer blocks built from the same parts: token embeddings, multi-head self-attention with residual connections and LayerNorm, and a feed-forward network. <strong>The structural difference that matters is the attention mask</strong> — which positions each query is allowed to look at — because the mask is what makes the training objective possible.' }),
      ui.formula('mask[q, k] = 1 (allowed) or 0 (blocked) &nbsp;·&nbsp; BERT: all pairs &nbsp;·&nbsp; GPT: k ≤ q (lower triangle) &nbsp;·&nbsp; T5: encoder all pairs, decoder k ≤ q + cross-attention to every encoder position'),
      ui.table(['Family', 'Attention mask', 'Objective', 'Best at', 'Example sizes'], [
        ['<b>BERT</b> — encoder-only', 'Full / bidirectional: every token sees every token', 'Masked LM: hide 15% of tokens and predict them from both sides', 'Understanding: classification, NER, extractive QA, embeddings', 'BERT-base ≈ 110M params (12 layers)'],
        ['<b>RoBERTa</b> — BERT-style encoder-only', 'Full / bidirectional: same mask as BERT', 'Improved MLM: dynamic masking, no NSP, more data, larger batches, longer training', 'Understanding: stronger encoder baseline for classification, NER, QA', 'RoBERTa-base ≈ 125M params; byte-level BPE'],
        ['<b>GPT</b> — decoder-only', 'Causal / lower-triangular: position i sees only keys ≤ i', 'Next-token prediction: predict token t+1 from tokens 1..t', 'Generation: free-form text, code, few-shot prompting', 'GPT-2: 124M (small) – 1.5B (XL)'],
        ['<b>T5</b> — encoder–decoder', 'Encoder full; decoder causal; decoder queries also cross-attend to every encoder position', 'Text-to-text: encode the input, generate the target (pretrained with span corruption)', 'Sequence-to-sequence: translation, summarisation, QA', 'T5-base ≈ 220M params (12 + 12 layers)'],
      ]),
      ui.h('p', { html: '<strong>BERT (encoder-only).</strong> Switch to BERT: the whole 7×7 grid lights up, because bidirectional self-attention lets every position look left and right at once. That is exactly what masked language modelling needs — 15% of input tokens are replaced with [MASK] and the model must reconstruct them from the entire sentence (in the grid the masked token is shown at position 2). The output is one contextual embedding per token: feed the [CLS] embedding to a classifier for sentiment, or each token embedding to a tagger for NER, or run an extractive QA head over them. BERT-base has 12 encoder layers, 768 hidden units, 12 heads and about <strong>110M parameters</strong>. It is a terrible text generator, because it was never trained to look at only the past.' }),
      ui.h('p', { html: '<strong>RoBERTa (a stronger BERT recipe).</strong> Switch to RoBERTa: the attention mask is exactly the same full bidirectional triangle as BERT, because RoBERTa is <em>not</em> a new Transformer architecture. It is a BERT-style encoder trained with a revised recipe. The changes: (1) <b>dynamic masking</b> — the mask pattern is generated on the fly for every sequence instead of being fixed once during preprocessing; (2) <b>Next Sentence Prediction is removed</b> — the ablation showed it was not needed and could hurt; (3) <b>more data, larger batches and longer training</b>; (4) a <b>byte-level BPE tokenizer</b> instead of WordPiece, which handles a wider range of text and vocabulary forms. The result is a stronger encoder for the same understanding tasks: classification, NER, question answering. When an exam question asks BERT vs RoBERTa, answer: same encoder-only architecture, same masked LM objective, better training recipe.' }),
      ui.h('p', { html: '<strong>GPT (decoder-only).</strong> Switch to GPT: the grid becomes a lower triangle, since position i may attend only to keys 0..i. Click row 1, 2, 3 … and watch the number of visible tokens grow 1, 2, 3, …, 7. This causal mask keeps the representation of token t free of any information about future tokens, so the same forward pass can be trained to predict the next token at every position (next-token prediction). At generation time the model produces a probability distribution over the vocabulary, we sample a token, append it to the input and run again — the loop arrow in the diagram. GPT-2 comes in 124M (small), 355M (medium), 774M (large) and 1.5B (XL) parameter versions; every GPT-style model in use today is this one stack with this one mask.' }),
      ui.h('p', { html: '<strong>T5 (encoder–decoder).</strong> Switch to T5: there are two matrices and an extra arrow. The encoder runs full bidirectional self-attention over the source, like BERT. The decoder runs causal self-attention over the target generated so far, like GPT, <em>and</em> its queries cross-attend to every encoder position (the dashed K,V link drawn from the encoder block to the decoder block) — so every target token can see the whole source sentence, in any order it likes. T5 casts every task as text-to-text: prepend a task prefix such as “translate English to German:” or “summarize:” and train the decoder to output the target text; its pretraining task is span corruption, where spans of the input are replaced by sentinel tokens and the model learns to output the missing spans. T5-base has 12 encoder + 12 decoder layers, 220M parameters and shares one vocabulary between input and output.' }),
      ui.callout('<b>Exam (Q26).</b> <b>Encoder-only (BERT, RoBERTa)</b> → bidirectional, masked LM (BERT-base also used NSP), best for understanding and classification, 110M params for BERT-base. RoBERTa = same encoder with a stronger pretraining recipe: dynamic masking, no NSP, more data, longer training, byte-level BPE. <b>Decoder-only (GPT)</b> → causal lower-triangular mask, next-token prediction, best for generation, 124M–1.5B params for GPT-2. <b>Encoder–decoder (T5)</b> → bidirectional encoder + causal decoder with cross-attention, text-to-text, best for seq2seq tasks like translation and summarisation, 220M params for T5-base. <b>Structurally they are the same Transformer; the mask is what differs</b> — full for BERT/RoBERTa, lower-triangular for GPT, and both matrices plus cross-attention for T5.')
    );
  },
};
