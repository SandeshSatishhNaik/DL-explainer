import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { mulberry32, softmax, clamp } from '../core/math.js';
import { text, rr, cmap, cmapRGB, arrow } from '../core/canvas.js';

const AC = { acid: '#c9f24d', plasma: '#5ee0ff', rose: '#ff6b8a', ember: '#ff9d5c', violet: '#a78bfa', mint: '#4ade80', dim: '#828d9f', dimmer: '#596375', ink: '#e8edf5' };

// deterministic 8x8 "trained" weight matrix: normal-ish weights plus a few outliers that stretch the range
const WT = (() => {
  const rnd = mulberry32(30), a = new Float64Array(64);
  for (let i = 0; i < 64; i++) {
    const u = Math.max(1e-9, rnd()), v = rnd();
    a[i] = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v) * 0.75;
  }
  a[13] = 3.1; a[50] = -2.7; a[28] = 1.9;
  return a;
})();
const MAXABS = WT.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
const TLOG = [5.0, 2.6, 0.4, -0.6, -1.4], SLOG = [2.3, 2.9, 0.4, -0.3, -0.6];
const CLS = ['cat', 'dog', 'fox', 'truck', 'car'];
const TL = [4, 8, 8, 5], SL = [4, 3, 3, 5];
const nParams = (L) => { let n = 0; for (let i = 0; i < L.length - 1; i++) n += L[i] * L[i + 1] + L[i + 1]; return n; };

function quantize(bits) {
  const qmax = (1 << bits) - 1;
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < 64; i++) { const v = WT[i]; if (v < mn) mn = v; if (v > mx) mx = v; }
  const scale = (mx - mn) / qmax, zp = clamp(Math.round(-mn / scale), 0, qmax);
  const q = new Uint8Array(64), dq = new Float64Array(64);
  let emax = 0, esum = 0;
  for (let i = 0; i < 64; i++) {
    const qi = clamp(Math.round(WT[i] / scale) + zp, 0, qmax), d = (qi - zp) * scale, e = Math.abs(WT[i] - d);
    q[i] = qi; dq[i] = d; if (e > emax) emax = e; esum += e;
  }
  return { qmax, mn, mx, scale, zp, q, dq, emax, emean: esum / 64 };
}
function prune(thrPct) {
  const tau = (thrPct / 100) * MAXABS, mask = new Uint8Array(64);
  let kept = 0;
  for (let i = 0; i < 64; i++) if (Math.abs(WT[i]) >= tau) { mask[i] = 1; kept++; }
  return { tau, mask, kept, sparsity: 1 - kept / 64, sbytes: kept * 6 + 8 };
}
const kl = (p, q) => { let s = 0; for (let i = 0; i < p.length; i++) s += p[i] * Math.log(p[i] / Math.max(1e-12, q[i])); return s; };
const entropy = (p) => { let s = 0; for (let i = 0; i < p.length; i++) if (p[i] > 1e-12) s -= p[i] * Math.log(p[i]); return s; };

const note = (html) => ui.h('p', { html, style: { margin: '0', fontSize: '11px', lineHeight: '1.55', color: '#828d9f' } });
const pfmt = (p) => p >= 0.1 ? (p * 100).toFixed(1) + '%' : p >= 0.001 ? (p * 100).toFixed(2) + '%' : p.toFixed(4);

function statRow(ctx, x, y, w, label, value, color = AC.ink) {
  text(ctx, label, x, y, { size: 9.5, color: AC.dim });
  text(ctx, value, x + w, y, { size: 12, mono: true, weight: 600, color, align: 'right' });
  ctx.save(); ctx.strokeStyle = '#171c25'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, y + 9); ctx.lineTo(x + w, y + 9); ctx.stroke(); ctx.restore();
}
function memBar(ctx, x, y, w, label, bytes, maxBytes, color) {
  text(ctx, label, x, y, { size: 9.5, color: AC.dim });
  text(ctx, bytes + ' B', x + w, y, { size: 11, mono: true, weight: 600, color, align: 'right' });
  rr(ctx, x, y + 5, w, 8, 4); ctx.fillStyle = '#151a23'; ctx.fill();
  rr(ctx, x, y + 5, Math.max(3, w * bytes / maxBytes), 8, 4); ctx.fillStyle = color; ctx.fill();
}
function drawMatrix(ctx, ox, oy, cell, kind, Q, P) {
  const gap = Math.max(1.5, cell * 0.05), cs = cell - gap;
  for (let c = 0; c < 8; c++) text(ctx, String(c), ox + c * cell + cs / 2 + gap / 2, oy - 8, { size: 9, mono: true, color: AC.dimmer, align: 'center' });
  for (let r = 0; r < 8; r++) text(ctx, String(r), ox - 8, oy + r * cell + cs / 2 + 3, { size: 9, mono: true, color: AC.dimmer, align: 'right' });
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
    const i = r * 8 + c, x = ox + c * cell + gap / 2, y = oy + r * cell + gap / 2, w = WT[i];
    const [R, G, B] = cmapRGB(clamp(0.5 + 0.5 * w / MAXABS, 0, 1), 'coolwarm');
    const ink = (0.299 * R + 0.587 * G + 0.114 * B) / 255 > 0.58 ? '#0b0d12' : '#f4f7ff';
    const zero = kind === 'prune' && !P.mask[i];
    rr(ctx, x, y, cs, cs, Math.min(5, cs * 0.16)); ctx.fillStyle = zero ? '#0d1016' : `rgb(${R | 0},${G | 0},${B | 0})`; ctx.fill();
    if (zero) { ctx.strokeStyle = '#1c232d'; ctx.lineWidth = 1; ctx.stroke(); }
    const cx = x + cs / 2, cy = y + cs / 2;
    if (kind === 'quant') {
      const fs = clamp(cs * 0.36, 7, 15);
      text(ctx, String(Q.q[i]), cx, cs >= 30 ? cy - 2 : cy + fs * 0.36, { size: fs, mono: true, weight: 600, color: ink, align: 'center' });
      if (cs >= 30) text(ctx, Q.dq[i].toFixed(2), cx, cy + fs * 0.92, { size: Math.max(7, fs * 0.58), mono: true, color: ink, align: 'center', alpha: 0.85 });
    } else {
      const fs = clamp(cs * 0.3, 7, 14);
      text(ctx, zero ? '0' : (w >= 0 ? '+' : '') + w.toFixed(1), cx, cy + fs * 0.36, { size: fs, mono: true, weight: zero ? 400 : 600, color: zero ? '#3d4553' : ink, align: 'center' });
    }
  }
}
function colorbar(ctx, x, y, w, h) {
  const n = 48, sw = w / n;
  for (let i = 0; i < n; i++) { ctx.fillStyle = cmap(i / (n - 1), 'coolwarm'); ctx.fillRect(x + i * sw, y, sw + 0.6, h); }
  ctx.strokeStyle = '#1d222d'; ctx.lineWidth = 1; ctx.strokeRect(x + 0.5, y + 0.5, w, h);
}
function drawStack(ctx, L, x, y, w, h, color, title, sub, isTeach) {
  rr(ctx, x, y, w, h, 9); ctx.fillStyle = '#0f131b'; ctx.fill(); ctx.strokeStyle = '#222a36'; ctx.lineWidth = 1; ctx.stroke();
  text(ctx, title, x + 12, y + 17, { size: 11, weight: 600, color });
  text(ctx, sub, x + w - 12, y + 17, { size: 9.5, mono: true, color: AC.dim, align: 'right' });
  const cols = L.length, x0 = x + 22, x1 = x + w - 22, top = y + 40, bot = y + h - 14;
  const xs = L.map((_, i) => x0 + (x1 - x0) * i / (cols - 1));
  const ys = L.map((n) => Array.from({ length: n }, (_, k) => n === 1 ? (top + bot) / 2 : top + (bot - top) * k / (n - 1)));
  const r = clamp((bot - top) / 8 * 0.42, 1.8, isTeach ? 4.3 : 3.4);
  ctx.save(); ctx.lineWidth = 1; ctx.strokeStyle = color; ctx.globalAlpha = 0.22;
  for (let i = 0; i < cols - 1; i++) for (const ya of ys[i]) for (const yb of ys[i + 1]) { ctx.beginPath(); ctx.moveTo(xs[i], ya); ctx.lineTo(xs[i + 1], yb); ctx.stroke(); }
  ctx.restore();
  ctx.save(); ctx.fillStyle = color;
  for (let i = 0; i < cols; i++) for (const yy of ys[i]) { ctx.beginPath(); ctx.arc(xs[i], yy, r, 0, Math.PI * 2); ctx.fill(); }
  ctx.restore();
}
function bar(ctx, x, yBase, w, h, color) {
  rr(ctx, x, yBase - Math.max(1, h), w, Math.max(1, h), 3); ctx.fillStyle = color; ctx.fill();
}

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = { tab: 'quant', bits: 8, thr: 50, T: 3 };

    const tb = ui.tabs([{ value: 'quant', label: 'Quantization' }, { value: 'prune', label: 'Pruning' }, { value: 'distill', label: 'Distillation' }], (v) => { st.tab = v; applyTab(); });
    s.main.insertBefore(tb.el, s.stage.el);

    const bitsSeg = ui.segmented({ label: 'weight precision', value: '8', options: [{ value: '8', label: 'INT8' }, { value: '4', label: 'INT4' }, { value: '2', label: 'INT2' }], onChange: (v) => { st.bits = +v; } });
    const thrSlider = ui.slider({ label: 'magnitude threshold τ (% of max |w|)', min: 0, max: 100, step: 1, value: 50, format: (v) => v + '%', onInput: (v) => { st.thr = v; } });
    const tSlider = ui.slider({ label: 'temperature T', min: 1, max: 10, step: 0.5, value: 3, format: (v) => v.toFixed(1), onInput: (v) => { st.T = v; } });

    const rq = ui.reads([
      { key: 'scale', label: 'scale s = (max − min) / qmax', tone: 'plasma' },
      { key: 'zp', label: 'zero-point z', tone: 'plasma' },
      { key: 'emax', label: 'max |w − ŵ|', tone: 'rose' },
      { key: 'emean', label: 'mean |w − ŵ|', tone: 'ember' },
      { key: 'mem', label: 'memory · 8×8 weights', tone: 'acid' },
      { key: 'ratio', label: 'smaller than FP32 (256 B)', tone: 'acid' },
    ]);
    const rp = ui.reads([
      { key: 'tau', label: 'threshold τ', tone: 'plasma' },
      { key: 'kept', label: 'weights kept', tone: 'acid' },
      { key: 'sparse', label: 'sparsity', tone: 'ember' },
      { key: 'dense', label: 'dense FP32', tone: '' },
      { key: 'sbytes', label: 'sparse estimate', tone: 'rose' },
      { key: 'sratio', label: 'sparse ÷ dense', tone: 'acid' },
    ]);
    const rd = ui.reads([
      { key: 'T', label: 'temperature T', tone: 'plasma' },
      { key: 'Ht', label: 'teacher entropy H(p_t)', tone: 'ember' },
      { key: 'KL', label: 'KL(p_t ‖ p_s)', tone: 'rose' },
      { key: 'ptop', label: 'teacher top-1', tone: 'acid' },
      { key: 'stop', label: 'student top-1', tone: 'plasma' },
      { key: 'params', label: 'params · teacher / student', tone: 'acid' },
    ]);

    const gQ = ui.group('Quantization', bitsSeg.el, note('One scale s and zero-point z per tensor: q = clamp(round(w/s) + z, 0, 2ᵇ − 1), ŵ = (q − z)·s.'));
    const gP = ui.group('Pruning', thrSlider.el, note('Zero every weight with |w| < τ·max|w|. Unstructured pruning keeps an arbitrary sparse pattern; structured pruning deletes whole channels.'));
    const gD = ui.group('Distillation', tSlider.el, note('Soft targets p(T) = softmax(z / T). Higher T flattens the distribution and exposes the small probabilities.'));
    const gRQ = ui.group('Measured', rq.el), gRP = ui.group('Measured', rp.el), gRD = ui.group('Measured', rd.el);
    s.side.append(gQ, gRQ, gP, gRP, gD, gRD);
    function applyTab() {
      for (const [g, on] of [[gQ, 'quant'], [gRQ, 'quant'], [gP, 'prune'], [gRP, 'prune'], [gD, 'distill'], [gRD, 'distill']]) g.style.display = st.tab === on ? '' : 'none';
    }
    applyTab();

    function drawQuant(ctx, W, H, pad) {
      const Q = quantize(st.bits);
      const top = pad + 46, hh = H - pad - top, lw = W * 0.52, rx = pad + lw + 14, rw = W - pad - rx;
      const cell = Math.min((lw - 22) / 8, (hh - 66) / 8);
      const mx = pad + 22 + (lw - 22 - 8 * cell) / 2, my = top + 8 + Math.max(0, (hh - 8 * cell - 62) / 2);
      text(ctx, 'Asymmetric integer quantization', pad, pad + 13, { size: 13, weight: 600, color: AC.ink });
      text(ctx, `W 8×8 · ${st.bits}-bit · colour = w, big = q, small = ŵ`, pad, pad + 31, { size: 10, mono: true, color: AC.dim });
      drawMatrix(ctx, mx, my, cell, 'quant', Q, null);
      colorbar(ctx, mx, my + 8 * cell + 20, 8 * cell, 7);
      const ly = my + 8 * cell + 39;
      text(ctx, '−max|w|', mx, ly, { size: 9, mono: true, color: AC.dimmer });
      text(ctx, '0', mx + 4 * cell, ly, { size: 9, mono: true, color: AC.dimmer, align: 'center' });
      text(ctx, '+max|w|', mx + 8 * cell, ly, { size: 9, mono: true, color: AC.dimmer, align: 'right' });
      text(ctx, `q = clamp(round(w/s) + z, 0, ${Q.qmax}) · ŵ = (q − z)·s`, mx + 4 * cell, my + 8 * cell + 55, { size: 8.5, mono: true, color: AC.dimmer, align: 'center' });

      const rowH = clamp(hh * 0.08, 21, 33);
      text(ctx, 'MEASURED · QUANTIZATION', rx, top + 4, { size: 9, weight: 600, color: AC.dimmer });
      const rows = [
        ['weight range [min, max]', `[${Q.mn.toFixed(2)}, ${Q.mx.toFixed(2)}]`, AC.ink],
        ['scale s', Q.scale.toFixed(4), AC.plasma],
        ['zero-point z', String(Q.zp), AC.plasma],
        ['levels', `${Q.qmax + 1}  (0…${Q.qmax})`, AC.ink],
        ['max |w − ŵ|', Q.emax.toFixed(4), AC.rose],
        ['mean |w − ŵ|', Q.emean.toFixed(4), AC.ember],
      ];
      rows.forEach((r, i) => statRow(ctx, rx, top + 24 + i * rowH, rw, r[0], r[1], r[2]));
      const bytes = 64 * st.bits / 8, y0 = top + 24 + 5 * rowH + 26;
      memBar(ctx, rx, y0, rw, 'FP32 · 32 bits / weight', 256, 256, AC.dimmer);
      memBar(ctx, rx, y0 + 30, rw, `INT${st.bits} · packed ${st.bits} bits / weight`, bytes, 256, AC.acid);
      text(ctx, `${(256 / bytes).toFixed(0)}× smaller than FP32`, rx, y0 + 60, { size: 11, mono: true, weight: 600, color: AC.acid });
      text(ctx, 'ignoring ~5 B of scale + zero-point metadata', rx, y0 + 77, { size: 9, color: AC.dimmer });
      text(ctx, 'Outliers widen [min, max] → coarser step s.', rx, y0 + 95, { size: 9, color: AC.dimmer });

      rq.set('scale', Q.scale.toFixed(4)); rq.set('zp', String(Q.zp));
      rq.set('emax', Q.emax.toFixed(4)); rq.set('emean', Q.emean.toFixed(4));
      rq.set('mem', bytes + ' B'); rq.set('ratio', (256 / bytes).toFixed(0) + '×');
    }

    function drawPrune(ctx, W, H, pad) {
      const P = prune(st.thr);
      const top = pad + 46, hh = H - pad - top, lw = W * 0.53, rx = pad + lw + 14, rw = W - pad - rx;
      const cell = Math.min((lw - 22) / 8, (hh - 66) / 8);
      const mx = pad + 22 + (lw - 22 - 8 * cell) / 2, my = top + 8 + Math.max(0, (hh - 8 * cell - 62) / 2);
      text(ctx, 'Magnitude pruning', pad, pad + 13, { size: 13, weight: 600, color: AC.ink });
      text(ctx, `zero every |w| < τ = ${P.tau.toFixed(3)} (${st.thr.toFixed(0)}% of max|w| = ${MAXABS.toFixed(2)})`, pad, pad + 31, { size: 10, mono: true, color: AC.dim });
      drawMatrix(ctx, mx, my, cell, 'prune', null, P);
      colorbar(ctx, mx, my + 8 * cell + 20, 8 * cell, 7);
      const ly = my + 8 * cell + 39;
      text(ctx, '−max|w|', mx, ly, { size: 9, mono: true, color: AC.dimmer });
      text(ctx, '0', mx + 4 * cell, ly, { size: 9, mono: true, color: AC.dimmer, align: 'center' });
      text(ctx, '+max|w|', mx + 8 * cell, ly, { size: 9, mono: true, color: AC.dimmer, align: 'right' });
      text(ctx, 'black cell = pruned to 0   ·   kept weights keep their value', mx + 4 * cell, my + 8 * cell + 55, { size: 8.5, mono: true, color: AC.dimmer, align: 'center' });

      const rowH = clamp(hh * 0.08, 21, 33);
      text(ctx, 'MEASURED · PRUNING', rx, top + 4, { size: 9, weight: 600, color: AC.dimmer });
      const rows = [
        ['threshold τ', P.tau.toFixed(3), AC.plasma],
        ['weights kept', `${P.kept} / 64`, AC.acid],
        ['sparsity (zeros)', (P.sparsity * 100).toFixed(1) + '%', AC.ember],
        ['dense FP32 (64 × 4 B)', '256 B', AC.ink],
        ['sparse estimate', P.sbytes + ' B', AC.rose],
        ['sparse ÷ dense', (P.sbytes / 256).toFixed(2) + '×', AC.acid],
      ];
      rows.forEach((r, i) => statRow(ctx, rx, top + 24 + i * rowH, rw, r[0], r[1], r[2]));
      const y0 = top + 24 + 5 * rowH + 26, maxB = Math.max(256, P.sbytes);
      memBar(ctx, rx, y0, rw, 'dense · 64 × FP32', 256, maxB, AC.dimmer);
      memBar(ctx, rx, y0 + 30, rw, `sparse · ${P.kept} × 6 B + 8 B header`, P.sbytes, maxB, AC.rose);
      text(ctx, P.sbytes < 256 ? `${(256 / P.sbytes).toFixed(1)}× smaller than dense` : `sparse format is ${(P.sbytes / 256).toFixed(2)}× LARGER than dense`, rx, y0 + 60, { size: 11, mono: true, weight: 600, color: P.sbytes < 256 ? AC.acid : AC.ember });
      text(ctx, '6 B per nonzero = 2 B index + 4 B value', rx, y0 + 77, { size: 9, color: AC.dimmer });
      text(ctx, 'unstructured = sparse pattern · structured = whole channels', rx, y0 + 94, { size: 9, color: AC.dimmer });

      rp.set('tau', P.tau.toFixed(3)); rp.set('kept', `${P.kept} / 64`);
      rp.set('sparse', (P.sparsity * 100).toFixed(1) + '%'); rp.set('dense', '256 B');
      rp.set('sbytes', P.sbytes + ' B'); rp.set('sratio', (P.sbytes / 256).toFixed(2) + '×');
    }

    function drawDistill(ctx, W, H, pad) {
      const T = st.T, pt = softmax(TLOG.map((v) => v / T)), ps = softmax(SLOG.map((v) => v / T));
      const KL = kl(pt, ps), Ht = entropy(pt), Hs = entropy(ps);
      const top = pad + 46, hh = H - pad - top, lw = W * 0.4, rx = pad + lw + 18, rw = W - pad - rx;
      text(ctx, 'Knowledge distillation', pad, pad + 13, { size: 13, weight: 600, color: AC.ink });
      text(ctx, `temperature T = ${T.toFixed(1)}`, pad, pad + 31, { size: 10, mono: true, color: AC.dim });
      text(ctx, `KL(p_t ‖ p_s) = ${KL.toFixed(3)} nats`, W - pad, pad + 13, { size: 12, mono: true, weight: 600, color: AC.rose, align: 'right' });
      text(ctx, `H(p_t) = ${Ht.toFixed(3)} nats   (max ln 5 = ${Math.log(5).toFixed(3)})`, W - pad, pad + 31, { size: 10, mono: true, color: AC.dim, align: 'right' });

      const gap = Math.max(34, hh * 0.1), bh = (hh - gap) / 2, sy = top + bh + gap;
      drawStack(ctx, TL, pad, top, lw, bh, AC.violet, 'Teacher', `${nParams(TL)} params`, true);
      drawStack(ctx, SL, pad, sy, lw, bh, AC.plasma, 'Student', `${nParams(SL)} params`, false);
      const ax = pad + lw * 0.26;
      arrow(ctx, ax, top + bh + 5, ax, sy - 5, AC.acid, 1.6, 7);
      text(ctx, 'soft targets p_t(T) → KL loss', ax + 12, top + bh + gap / 2 + 3.5, { size: 9.5, color: AC.dim });

      const gw = rw - 12, barW = Math.min(46, (gw - 4 * 12) / 5), step = barW + Math.min(14, (gw - 5 * barW) / 4);
      const gx = rx + 6 + (gw - (5 * step - (step - barW))) / 2, barMax = Math.max(28, (hh - 114) / 2);
      function dist(gy, p, color, title, hval) {
        text(ctx, title, gx, gy + 11, { size: 10.5, weight: 600, color });
        text(ctx, `H = ${hval.toFixed(3)} nats`, gx + gw, gy + 11, { size: 9.5, mono: true, color: AC.dim, align: 'right' });
        const yBase = gy + 18 + 14 + barMax;
        ctx.save(); ctx.strokeStyle = '#2b3340'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(gx, yBase + 0.5); ctx.lineTo(gx + gw, yBase + 0.5); ctx.stroke(); ctx.restore();
        for (let i = 0; i < 5; i++) {
          const bx = gx + i * step, h = p[i] * barMax;
          bar(ctx, bx, yBase, barW, Math.max(1, h), color);
          text(ctx, pfmt(p[i]), bx + barW / 2, yBase - Math.max(h, 1.5) - 5, { size: 9, mono: true, color, align: 'center' });
          text(ctx, CLS[i], bx + barW / 2, yBase + 15, { size: 10, color: AC.dim, align: 'center' });
        }
      }
      dist(top, pt, AC.violet, 'Teacher  p_t = softmax(z_t / T)', Ht);
      dist(top + barMax + 51 + 16, ps, AC.plasma, 'Student  p_s = softmax(z_s / T)', Hs);

      let ti = 0, si = 0;
      for (let i = 1; i < 5; i++) { if (pt[i] > pt[ti]) ti = i; if (ps[i] > ps[si]) si = i; }
      rd.set('T', T.toFixed(1)); rd.set('Ht', Ht.toFixed(3) + ' nats'); rd.set('KL', KL.toFixed(3) + ' nats');
      rd.set('ptop', `${CLS[ti]} ${pfmt(pt[ti])}`); rd.set('stop', `${CLS[si]} ${pfmt(ps[si])}`);
      rd.set('params', `${nParams(TL)} / ${nParams(SL)}`);
    }

    kit.loop(() => {
      const ctx = s.ctx, W = s.w, H = s.h;
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }
      const pad = clamp(Math.min(W, H) * 0.045, 14, 26);
      if (st.tab === 'quant') drawQuant(ctx, W, H, pad);
      else if (st.tab === 'prune') drawPrune(ctx, W, H, pad);
      else drawDistill(ctx, W, H, pad);
    });

    section(root, 'Three levers, one goal: a smaller model that still works',
      ui.h('p', { html: 'A trained network usually carries far more precision, connections and capacity than its task needs. <strong>Compression</strong> exploits that slack so the same function fits in less memory, runs faster on phones and edge devices, and costs less to serve. The three classic levers act on different things: <em>quantization reduces the precision of each weight</em>, <em>pruning removes weights</em>, and <em>knowledge distillation transfers what a large teacher knows into a smaller student</em>.' }),
      ui.table(['Technique', 'What it changes', 'Typical saving', 'Accuracy cost'], [
        ['Quantization', 'bit-width of weights / activations (FP32 → INT8, INT4)', '4× (INT8), 8× (INT4), 16× (INT2)', 'INT8: usually &lt; 1% with calibration; INT4: noticeable without per-channel scales or QAT; INT2: usually severe'],
        ['Pruning', 'removes connections (unstructured) or whole channels / filters (structured)', 'memory only with sparse storage; speed only when structured', 'small at 50–90% sparsity if fine-tuned; structured costs more accuracy at equal sparsity'],
        ['Distillation', 'replaces a big teacher with a compact student trained on soft targets', 'often 2–10× fewer parameters (e.g. DistilBERT: 40% smaller, ~60% faster, ~97% of BERT)', 'student capacity caps the ceiling; a few points drop for large reductions'],
      ])
    );

    section(root, '1 · Quantization — fewer bits per weight',
      ui.h('p', { html: 'Store every weight with fewer bits. <strong>Asymmetric</strong> integer quantization maps the tensor’s [min, max] range onto integers 0…2ᵇ−1 using a scale s and a zero-point z, so that real value 0 is exactly representable. Dequantizing rebuilds an approximation ŵ. Each weight’s rounding error is at most s/2, so the error scales with the range divided by the number of levels.' }),
      ui.formula('s = (max − min) / (2<span class="v">ᵇ</span> − 1) &nbsp;&nbsp; z = round(−min / s) &nbsp;&nbsp; q = clamp(round(w / s) + z, 0, 2<span class="v">ᵇ</span> − 1)<br>ŵ = (q − z) · s &nbsp;&nbsp; <span class="lbl">// INT8: 256 levels, 4× smaller than FP32 · INT4: 16 levels, 8× · INT2: 4 levels, 16×</span>'),
      ui.h('p', { html: 'Switch the bit-width on the canvas. At <strong>INT8</strong> the cells still look like the originals and the error is tiny. At <strong>INT4</strong> the outliers at the corners force a large s, so the many small weights collapse onto a few integer values. At <strong>INT2</strong> only four levels survive and the matrix is visibly destroyed — which is why aggressive quantization needs per-channel scales, mixed precision, or quantization-aware training (QAT), where the network learns to live with rounding.' })
    );

    section(root, '2 · Pruning — delete the weights that matter least',
      ui.h('p', { html: '<strong>Magnitude pruning</strong> ranks weights by |w| and sets the smallest ones to exactly zero. Raise τ and watch sparsity climb. The catch is in the storage numbers: <em>unstructured</em> pruning produces an arbitrary pattern of zeros, so a dense FP32 array is no smaller — you need a sparse format storing (index, value) pairs, which only wins once most weights are gone. It also gives little wall-clock speedup on ordinary hardware. <em>Structured</em> pruning instead removes entire filters, channels or attention heads, leaving a dense smaller tensor that runs faster everywhere, at the price of a larger accuracy drop for the same sparsity. In practice both are followed by fine-tuning, and iterative prune-and-retrain beats one-shot pruning.' })
    );

    section(root, '3 · Knowledge distillation — Hinton’s soft targets',
      ui.h('p', { html: 'Train a small <strong>student</strong> to mimic a large <strong>teacher</strong> (or an ensemble). The teacher turns its logits z into a soft distribution p<sub>t</sub> = softmax(z/T). At T = 1 almost all probability sits on the top class, so the student only sees “cat”. Raise the <strong>temperature</strong> T and the distribution flattens: the teacher reveals <em>dark knowledge</em> — “dog” is clearly the second-best answer, “fox” is a plausible animal, while “truck” and “car” are remote. Those small probabilities encode how the teacher sees class <em>similarities</em>, which is exactly the information hard one-hot labels throw away. The student is trained to match the teacher’s soft distribution (KL divergence) plus, optionally, the true labels.' }),
      ui.formula('p<span class="v">ₜ</span>(i) = softmax(z<span class="v">ₜ</span> / T)        p<span class="m">ₛ</span>(i) = softmax(z<span class="m">ₛ</span> / T)<br>L = α · CE(y, p<span class="m">ₛ</span>) + (1 − α) · T² · KL(p<span class="v">ₜ</span>(T) ‖ p<span class="m">ₛ</span>(T)) &nbsp;&nbsp;<span class="lbl">// the T² factor keeps gradients O(1) when T is raised</span>'),
      ui.h('p', { html: 'Drag T and watch two things: the teacher entropy H(p<sub>t</sub>) rises toward ln 5 ≈ 1.609 nats, and the low-probability classes grow from fractions of a percent into readable numbers. Notice that in the teacher’s ranking cat &gt; dog &gt; fox is stable across T, even while the raw student still prefers dog at low temperature — the soft targets are precisely what pull the student toward the teacher’s ordering. The teacher here has 157 parameters and the student 47: a compact student trained on these soft targets learns faster and generalises better than the same student trained on hard labels alone, which is why DistilBERT kept ~97% of BERT’s performance with 40% fewer parameters and ~60% lower latency.' })
    );

    section(root, null,
      ui.callout('<b>Exam framing (Q30).</b> Say each lever in one sentence and add its cost: <b>Quantization reduces precision</b> — store weights (and activations) in low-bit integers, e.g. FP32 → INT8 gives 4× smaller memory, with scale s and zero-point z mapping w ≈ (q − z)·s; accuracy loss is small at 8 bits and grows as bits fall, worst for outliers. <b>Pruning removes weights</b> — set the least-important (smallest-magnitude) weights to zero; unstructured pruning yields sparse matrices (memory savings need sparse storage, limited speedup), structured pruning removes whole channels/filters (real speedup, larger accuracy cost); fine-tune afterwards. <b>Knowledge distillation transfers knowledge to a smaller model</b> — a large teacher’s softened outputs softmax(z/T) act as rich targets whose small probabilities encode class similarities, and a compact student is trained to match them (KL loss + optional hard-label CE).')
    );
  },
};
