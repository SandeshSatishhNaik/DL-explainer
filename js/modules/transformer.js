import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { clamp } from '../core/math.js';
import { text, rr, arrow } from '../core/canvas.js';

const ENC = [
  { id: 'ein', label: 'Input Embedding', sub: 'token → 512-d vector' },
  { id: 'epe', label: '+ Positional Encoding', sub: 'adds order information' },
  { id: 'emha', label: 'Multi-Head Self-Attention', sub: '8 heads, full visibility' },
  { id: 'ean1', label: 'Add & Norm', sub: 'residual + layer norm', thin: true },
  { id: 'effn', label: 'Feed-Forward', sub: '512 → 2048 → 512' },
  { id: 'ean2', label: 'Add & Norm', sub: 'residual + layer norm', thin: true },
  { id: 'en', label: '× N = 6 layers', sub: 'stacked encoder blocks', dim: true },
];

const DEC = [
  { id: 'din', label: 'Output Embedding', sub: 'shifted right by one' },
  { id: 'dpe', label: '+ Positional Encoding', sub: 'adds order information' },
  { id: 'dmha', label: 'Masked Self-Attention', sub: 'causal — no peeking ahead' },
  { id: 'dan1', label: 'Add & Norm', sub: 'residual + layer norm', thin: true },
  { id: 'dxat', label: 'Cross-Attention', sub: 'Q from decoder, K/V from encoder' },
  { id: 'dan2', label: 'Add & Norm', sub: 'residual + layer norm', thin: true },
  { id: 'dffn', label: 'Feed-Forward', sub: '512 → 2048 → 512' },
  { id: 'dan3', label: 'Add & Norm', sub: 'residual + layer norm', thin: true },
  { id: 'dlin', label: 'Linear + Softmax', sub: 'vocabulary distribution' },
];

const DESC = {
  ein: 'Each token is mapped to a dense vector by a lookup table. 32,000 vocabulary entries × 512 dimensions = 16.4M parameters — often the single largest matrix in a translation model.',
  epe: 'Attention is permutation-invariant: shuffle the tokens and the output shuffles with them. So order has to be injected explicitly. The sinusoidal encoding is added to the embedding, not concatenated.',
  emha: 'The heart of the encoder. Every position attends to every other position — full bidirectional context. Eight heads run in parallel on 64-dimensional slices, then concatenate and project back to 512.',
  ean1: 'The residual add gives gradients a direct path around the attention block. Layer norm then re-centres and re-scales each token\'s vector. Without these two, a 6-layer stack would not train.',
  effn: 'A two-layer MLP applied identically to every position: expand 512 → 2048, ReLU, project back to 512. This is where most of the per-layer parameters live (2.1M of them) and where much of the model\'s factual knowledge is thought to reside.',
  ean2: 'Second residual + norm pair. Note the pattern: every sublayer is wrapped in "sublayer → add → norm", and there are exactly two sublayers per encoder block.',
  en: 'Six identical encoder blocks stacked. Each refines the token representations using the output of the previous one. Depth buys abstraction: early layers capture syntax, later layers semantics.',
  din: 'The decoder input is the output sequence shifted right, so at each step it sees only the tokens already generated. Training uses teacher forcing — the true previous tokens, in parallel.',
  dpe: 'Same sinusoidal encoding as the encoder. Both sides need order information independently.',
  dmha: 'Self-attention with a triangular mask: position i may only attend to positions ≤ i. Without it the model could read the answer it is trying to predict, and would learn nothing.',
  dan1: 'Residual + layer norm after the masked attention.',
  dxat: 'The bridge between encoder and decoder. Queries come from the decoder (what am I trying to produce?) while keys and values come from the encoder output (what does the source sentence say?). This is the only place the two sequences meet.',
  dan2: 'Residual + layer norm after cross-attention.',
  dffn: 'The same position-wise feed-forward network as in the encoder — independent per token.',
  dan3: 'Residual + layer norm after the feed-forward.',
  dlin: 'Project 512 dimensions onto the vocabulary (often tied to the embedding matrix) and softmax to get next-token probabilities.',
};

// real sinusoidal positional encoding
const POS = 32, DIM = 32;
function pe(pos, d) {
  const i = Math.floor(d / 2);
  const angle = pos / Math.pow(10000, (2 * i) / DIM);
  return d % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
}

function peCanvas() {
  const c = document.createElement('canvas');
  c.width = DIM; c.height = POS;
  const g = c.getContext('2d');
  const img = g.createImageData(DIM, POS);
  for (let p = 0; p < POS; p++) {
    for (let d = 0; d < DIM; d++) {
      const v = pe(p, d);
      const k = (p * DIM + d) * 4;
      const t = (v + 1) / 2; // 0..1
      // dark → teal → acid, mirrored for negative (rose)
      let r, gg, b;
      if (v >= 0) { r = 30 + 171 * t; gg = 34 + 208 * t; b = 40 + 37 * t; }
      else { const u = -v; r = 30 + 225 * u; gg = 34 + 73 * u; b = 40 + 98 * u; }
      img.data[k] = r; img.data[k + 1] = gg; img.data[k + 2] = b; img.data[k + 3] = 255;
    }
  }
  g.putImageData(img, 0, 0);
  return c;
}

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = { sel: 'emha', peImg: peCanvas(), pos: 6, dim: 0, flow: 0 };

    const kpis = ui.kpis([
      { key: 'par', label: 'params / block', tone: '' },
      { key: 'tot', label: 'total (base)', tone: 'acid' },
    ]);
    const detail = ui.h('div', { style: { fontSize: '11.5px', color: '#828d9f', lineHeight: '1.65' } });
    const posS = ui.slider({ label: 'highlight position', min: 0, max: 31, step: 1, value: 6, format: v => v, onInput: v => { st.pos = v; } });
    const dimS = ui.slider({ label: 'waveform dimension', min: 0, max: 31, step: 1, value: 0, format: v => v, onInput: v => { st.dim = v; } });

    s.side.append(
      ui.group('Selected block', detail),
      ui.group('Model size', kpis.el),
      ui.group('Positional encoding', posS.el, dimS.el)
    );
    kpis.set('par', '≈ 5.4M');
    kpis.set('tot', '65M');

    function refresh() {
      detail.innerHTML = `<b style="color:#c9f24d">${findLabel(st.sel)}</b><br><br>${DESC[st.sel] || ''}`;
    }
    function findLabel(id) {
      const e = ENC.find(x => x.id === id) || DEC.find(x => x.id === id);
      return e ? e.label : '';
    }

    let boxes = [];

    function drawStack(ctx, list, x, w, top, avail, col, tag) {
      const n = list.length;
      const gap = 6;
      const unit = (avail - gap * (n - 1)) / n;
      text(ctx, tag, x, top - 10, { size: 9, mono: true, color: col });
      list.forEach((b, i) => {
        const y = top + i * (unit + gap);
        const h = unit;
        const on = st.sel === b.id;
        const fill = b.dim ? '#0d1015' : on ? '#12160f' : '#0e1117';
        ctx.save();
        rr(ctx, x, y, w, h, 6);
        ctx.fillStyle = fill; ctx.fill();
        ctx.strokeStyle = on ? '#e9edf5' : b.dim ? '#242b36' : b.thin ? '#232a33' : '#2c3a18';
        ctx.lineWidth = on ? 1.8 : 1;
        if (on) { ctx.shadowColor = col; ctx.shadowBlur = 12; }
        ctx.stroke();
        ctx.restore();

        const fs = Math.max(7.5, Math.min(10, h * 0.42));
        text(ctx, b.label, x + 9, y + h / 2 + (b.sub ? -1 : 3), {
          size: fs, mono: true, color: on ? '#e9edf5' : b.dim ? '#3d4553' : '#b6bfcc',
        });
        if (b.sub && h > 24) {
          text(ctx, b.sub, x + 9, y + h / 2 + 11, { size: 7.5, mono: true, color: '#3d4553' });
        }
        if (i < n - 1) {
          arrow(ctx, x + w / 2, y + h + 1, x + w / 2, y + h + gap - 1, '#2b3340', 1.2, 4);
        }
        boxes.push({ id: b.id, x, y, w, h });
      });
      return top + n * (unit + gap) - gap;
    }

    function draw(dt) {
      const { ctx, w: W, h: H } = s;
      st.flow = (st.flow + dt * 0.4) % 1;
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      text(ctx, 'The Transformer', 20, 24, { size: 13, mono: true, color: '#e9edf5' });
      text(ctx, 'click any block', 20, 42, { size: 9.5, mono: true, color: '#596375' });

      const archH = H * 0.60;
      const stackW = Math.min(210, (W - 140) / 2);
      const encX = 40;
      const decX = W - 40 - stackW;
      const top = 74;

      boxes = [];
      const encBottom = drawStack(ctx, ENC, encX, stackW, top, archH - 90, '#5ee0ff', 'ENCODER');
      const decBottom = drawStack(ctx, DEC, decX, stackW, top, archH - 56, '#c9f24d', 'DECODER');

      // cross attention link
      const xat = boxes.find(b => b.id === 'dxat');
      if (xat) {
        ctx.save();
        ctx.strokeStyle = '#a78bfa'; ctx.lineWidth = 1.8;
        ctx.shadowColor = '#a78bfa'; ctx.shadowBlur = 10;
        ctx.beginPath();
        ctx.moveTo(encX + stackW, encBottom - 6);
        ctx.bezierCurveTo(encX + stackW + 40, encBottom - 6, decX - 40, xat.y + xat.h / 2, decX - 4, xat.y + xat.h / 2);
        ctx.stroke();
        ctx.restore();
        // pulse along the link
        const t = st.flow;
        const px = encX + stackW + (decX - 4 - encX - stackW) * t;
        const py = (encBottom - 6) + ((xat.y + xat.h / 2) - (encBottom - 6)) * (t * t * (3 - 2 * t));
        ctx.save();
        ctx.fillStyle = '#a78bfa';
        ctx.beginPath(); ctx.arc(px, py, 3.5, 0, Math.PI * 2); ctx.fill();
        ctx.restore();
        text(ctx, 'K, V', (encX + stackW + decX) / 2, Math.min(encBottom, xat.y + xat.h / 2) - 32,
          { size: 8.5, mono: true, color: '#a78bfa', align: 'center' });
      }

      if (W >= 470) {
        text(ctx, 'encoder output →', encX, encBottom + 18, { size: 8.5, mono: true, color: '#5ee0ff' });
        text(ctx, '→ generated tokens', decX + stackW, decBottom + 18, { size: 8.5, mono: true, color: '#c9f24d', align: 'right' });
      }

      // ---------- positional encoding ----------
      const py0 = archH + 34;
      const availH = H - py0 - 24;
      if (availH > 70) {
        text(ctx, 'Sinusoidal positional encoding', 20, py0 - 8, { size: 9.5, mono: true, color: '#596375' });
        const hmw = Math.min(W * 0.52, 400);
        const hx = 62;
        const ch = Math.min(6, (availH - 26) / POS);
        const cw = hmw / DIM;
        const hgt = ch * POS;

        ctx.save();
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(st.peImg, hx, py0, hmw, hgt);
        ctx.restore();
        ctx.save();
        ctx.strokeStyle = 'rgba(233,237,245,.7)'; ctx.lineWidth = 1;
        ctx.strokeRect(hx - .5, py0 + st.pos * ch - .5, hmw + 1, ch + 1);
        ctx.restore();

        text(ctx, 'dimension →', hx + hmw / 2, py0 + hgt + 14, { size: 8.5, mono: true, color: '#3d4553', align: 'center' });
        text(ctx, 'pos', hx - 8, py0 + 8, { size: 8, mono: true, color: '#3d4553', align: 'right' });
        text(ctx, '0', hx - 8, py0 + hgt, { size: 8, mono: true, color: '#3d4553', align: 'right' });

        // waveform for one dimension
        const wx = hx + hmw + 28;
        const ww = W - wx - 24;
        if (ww > 90) {
          text(ctx, `dim ${st.dim}`, wx, py0 - 2, { size: 8.5, mono: true, color: '#828d9f' });
          const midY = py0 + hgt / 2;
          ctx.save();
          ctx.strokeStyle = '#1b212c'; ctx.lineWidth = 1;
          ctx.beginPath(); ctx.moveTo(wx, midY); ctx.lineTo(wx + ww, midY); ctx.stroke();
          ctx.restore();
          ctx.save();
          ctx.strokeStyle = st.dim % 2 === 0 ? '#c9f24d' : '#5ee0ff'; ctx.lineWidth = 1.8;
          ctx.beginPath();
          for (let p = 0; p < POS; p++) {
            const v = pe(p, st.dim);
            const x = wx + (p / (POS - 1)) * ww;
            const y = midY - v * (hgt / 2 - 4);
            p ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
          }
          ctx.stroke();
          ctx.restore();
          // marker at highlighted position
          const v = pe(st.pos, st.dim);
          const mx = wx + (st.pos / (POS - 1)) * ww;
          const my = midY - v * (hgt / 2 - 4);
          ctx.save();
          ctx.fillStyle = '#fff';
          ctx.beginPath(); ctx.arc(mx, my, 3, 0, Math.PI * 2); ctx.fill();
          ctx.restore();
          text(ctx, 'sin', wx, py0 + hgt + 14, { size: 8, mono: true, color: '#c9f24d' });
          text(ctx, 'cos', wx + 30, py0 + hgt + 14, { size: 8, mono: true, color: '#5ee0ff' });
          text(ctx, `${st.dim % 2 === 0 ? 'sin' : 'cos'}(pos / 10000^${Math.floor(st.dim / 2) * 2 / DIM})`,
            wx + ww, py0 + hgt + 14, { size: 8, mono: true, color: '#3d4553', align: 'right' });
        }
      }
    }

    s.canvas.addEventListener('pointerup', (e) => {
      const r = s.canvas.getBoundingClientRect();
      const x = e.clientX - r.left, y = e.clientY - r.top;
      const hit = boxes.find(b => x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h);
      if (hit) { st.sel = hit.id; refresh(); }
    });

    refresh();
    kit.loop(draw);

    section(root, null,
      ui.formula('PE<sub>(pos, 2i)</sub> = sin( pos / 10000<sup>2i/d</sup> ) &nbsp;&nbsp;&nbsp; PE<sub>(pos, 2i+1)</sub> = cos( pos / 10000<sup>2i/d</sup> )'),
      ui.h('p', { html: 'The Transformer dropped recurrence entirely and replaced it with attention. That was the revolution: attention has no sequential dependency, so every position can be computed in parallel, and the whole sequence fits in one matrix multiplication. Training that used to take weeks on an RNN took hours.' }),
      ui.h('p', { html: '<strong>But attention has no sense of order.</strong> Shuffle the words of a sentence, feed them in, and the output is the same set of vectors in a shuffled order — the model literally cannot tell. Since word order carries meaning ("dog bites man"), order must be injected. The sinusoidal encoding does that by adding a unique, smoothly varying signal to each position.' }),
      ui.h('p', { html: '<strong>Read the heatmap.</strong> Low dimensions (left) oscillate fast, cycling every few positions; high dimensions (right) oscillate so slowly they barely change across 32 positions. Each row is a unique fingerprint, and the difference between two rows depends only on their distance — which is what lets the model learn relative positions. Drag the highlight and the waveform marker to watch a single dimension travel through its cycle.' }),
      ui.h('p', { html: '<strong>Why both sin and cos.</strong> Any relative offset k can be written as a linear function of the encoding at the original position: PE(pos+k) = M<sub>k</sub> · PE(pos) for a fixed rotation matrix M<sub>k</sub>. So "look 3 positions back" becomes a linear operation the attention layer can learn. Learned positional embeddings work too — but sinusoidal ones extrapolate to sequences longer than any seen in training.' }),
      ui.h('p', { html: '<strong>The encoder/decoder split.</strong> Click through the blocks. The encoder is bidirectional and builds a rich representation of the source. The decoder is causal — masked so it cannot see the future — and produces the translation one token at a time. Cross-attention is the only place the two meet: queries from the decoder, keys and values from the encoder. That is the whole architecture, and "Attention Is All You Need" is six pages of it.' }),
      ui.callout('<b>Exam (Q25, Q26).</b> Name the components in order: input embedding, positional encoding, multi-head self-attention, add & norm, feed-forward, add & norm, repeated N times. Then the three architecture families — encoder-only (BERT), decoder-only (GPT), encoder-decoder (T5) — differing only in the attention mask and what you do with the output.')
    );
  },
};
