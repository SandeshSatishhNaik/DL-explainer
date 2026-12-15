import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { clamp, lerp, mulberry32 } from '../core/math.js';
import { text, rr, cmap, cmapRGB, pointer, attachHint } from '../core/canvas.js';

const C = { acid: '#c9f24d', plasma: '#5ee0ff', rose: '#ff6b8a', ember: '#ff9d5c', violet: '#a78bfa', text: '#e9edf5', dim: '#828d9f', dimmer: '#596375', line: '#1d222d' };

// ---------- deterministic accuracy landscape over (log lr, log batch) ----------
const U0 = Math.log10(3e-3), V0 = 7;      // peak centre in log10(lr) and log2(batch)
const toLr = x => 10 ** (-4 + 3 * x);     // x ∈ [0,1] → 1e-4 .. 1e-1
const toBatch = y => 2 ** (4 + 5 * y);    // y ∈ [0,1] → 16 .. 512
const VMIN = 0.56, VMAX = 0.94, SY0 = 0.58, SY1 = 0.94, SEED = 17;
function accuracy(lr, batch) {
  const du = Math.log10(lr) - U0, dv = Math.log2(batch) - V0;
  const sdu = du > 0 ? 0.42 : 0.62;       // steeper fall-off on the high-lr side
  const bump = Math.exp(-0.5 * ((du / sdu) ** 2 + ((dv - 0.35 * du) / 1.75) ** 2));
  const ridge = Math.exp(-0.5 * ((du - 0.42 * dv + 1.05) / 0.24) ** 2) * Math.exp(-0.5 * ((dv + 0.55) / 1.7) ** 2);
  return 0.58 + 0.36 * bump + 0.11 * ridge;
}
function pt(x, y) { const lr = toLr(x), batch = toBatch(y); return { x, y, lr, batch, acc: accuracy(lr, batch) }; }

// true optimum: argmax over a fine 121 × 121 grid, computed at load
let OPT = { x: 0, y: 0, acc: -1 };
for (let i = 0; i <= 120; i++) for (let j = 0; j <= 120; j++) {
  const x = i / 120, y = j / 120, a = accuracy(toLr(x), toBatch(y));
  if (a > OPT.acc) OPT = { x, y, acc: a };
}

// ---------- search planners: each returns real trials with real accuracies ----------
function gridPlan(N) {
  const side = Math.max(2, Math.floor(Math.sqrt(N))), pts = [];
  for (let j = 0; j < side; j++) for (let i = 0; i < side; i++) pts.push(pt((i + 0.5) / side, (j + 0.5) / side));
  return pts;
}
function randomPlan(N, seed) {
  const rnd = mulberry32(seed), pts = [];
  for (let i = 0; i < N; i++) pts.push(pt(rnd(), rnd()));
  return pts;
}
function bayesPlan(N, seed) {
  const rnd = mulberry32(seed);
  const gauss = () => { const u = 1 - rnd(), v = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  const pts = [];
  for (let t = 0; t < N; t++) {
    if (t === 0) { pts.push(pt(0.15 + rnd() * 0.7, 0.15 + rnd() * 0.7)); continue; }
    if (t < 3) { pts.push(pt(0.06 + rnd() * 0.88, 0.06 + rnd() * 0.88)); continue; }
    let bi = 0; for (let i = 1; i < pts.length; i++) if (pts[i].acc > pts[bi].acc) bi = i;
    const best = pts[bi], ell = 0.13, prior = 0.66, priorW = 0.06, beta = 0.18;
    const sig = Math.max(0.045, 0.11 - t * 0.0012);
    let bx = 0, by = 0, bq = -Infinity;
    for (let m = 0; m < 320; m++) {
      let cx, cy;
      if (m % 5 < 2) {                    // 40% of candidates: exploit — local Gaussian around current best
        cx = best.x + gauss() * sig; cy = best.y + gauss() * sig;
        if (cx < 0.01 || cx > 0.99 || cy < 0.01 || cy > 0.99) { cx = 0.02 + rnd() * 0.96; cy = 0.02 + rnd() * 0.96; }
      } else { cx = 0.02 + rnd() * 0.96; cy = 0.02 + rnd() * 0.96; }   // rest: explore the whole space
      // surrogate: Nadaraya–Watson kernel mean of past trials + uncertainty bonus
      let sw = 0, swy = 0;
      for (const p of pts) {
        const dx = cx - p.x, dy = cy - p.y, w = Math.exp(-(dx * dx + dy * dy) / (2 * ell * ell));
        sw += w; swy += w * p.acc;
      }
      const pred = (swy + priorW * prior) / (sw + priorW), unc = Math.max(0, 1 - sw);
      const acq = pred + beta * unc;
      if (acq > bq) { bq = acq; bx = cx; by = cy; }
    }
    pts.push(pt(bx, by));
  }
  return pts;
}
const bestOf = pts => Math.max(...pts.map(p => p.acc));
function makePlans(N) {
  const grid = gridPlan(N), random = randomPlan(N, SEED), bayes = bayesPlan(N, SEED);
  return { grid, random, bayes, best: { grid: bestOf(grid), random: bestOf(random), bayes: bestOf(bayes) } };
}

// ---------- formatting ----------
const fmtLr = v => v.toExponential(1);
const fmtBs = v => String(Math.round(v));
const accColor = a => {
  const t = clamp((a - VMIN) / (VMAX - VMIN), 0, 1);
  return `rgb(${Math.round(lerp(130, 201, t))},${Math.round(lerp(141, 242, t))},${Math.round(lerp(159, 77, t))})`;
};
const MODES = {
  grid: { label: 'Grid', color: C.violet, desc: 'Every trial sits on a fixed lattice — evenly spaced learning rates × batch sizes in log space. Systematic and easy to parallelise, but the lattice never actually lands on the optimum.' },
  random: { label: 'Random', color: C.plasma, desc: 'Each trial is drawn uniformly in log-lr × log-batch space. No budget is spent aligning to a lattice, and distinct values of each hyperparameter are covered.' },
  bayes: { label: 'Bayesian', color: C.ember, desc: 'After 3 random warm-up trials, each new point maximises predicted accuracy + 0.18 × uncertainty: a distance-weighted mean of past trials (kernel width 0.13) plus an exploration bonus. It exploits around the best result and still explores.' },
};

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = { mode: 'grid', N: 25, speed: 6, shown: 0, running: true, done: false, plans: null, t: 0, noteKey: '' };

    const modeSeg = ui.segmented({
      label: 'search strategy', value: 'grid',
      options: ['grid', 'random', 'bayes'].map(v => ({ value: v, label: MODES[v].label })),
      onChange: v => { st.mode = v; reset(true); },
    });
    const trialS = ui.slider({ label: 'trial budget N', min: 16, max: 64, step: 1, value: st.N, format: v => v + ' trials', onInput: v => { st.N = Math.round(v); reset(true); } });
    const speedS = ui.slider({ label: 'reveal speed', min: 1, max: 24, step: 1, value: st.speed, format: v => v + ' trials/s', onInput: v => { st.speed = v; } });
    const btnRun = ui.button({ label: '▶ Run', variant: '', onClick: () => { if (st.running) st.running = false; else { if (st.done) { st.shown = 0; st.done = false; } st.running = true; } syncBtn(); } });
    const btnReset = ui.button({ label: '↺ Reset', onClick: () => reset(false) });
    btnRun.el.style.flex = '1'; btnReset.el.style.flex = '1';

    const reads = ui.reads([
      { key: 'acc', label: 'best accuracy', tone: 'acid' },
      { key: 'lr', label: 'best learning rate', tone: 'plasma' },
      { key: 'bs', label: 'best batch size', tone: 'plasma' },
      { key: 'used', label: 'trials used', tone: '' },
    ]);
    const cmpNote = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' } });
    const heatNote = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' }, html: 'Heatmap = validation accuracy at every (learning rate, batch size) pair on log–log axes. Each dot is one training run; the acid ring marks the best run so far.' });

    s.side.append(
      ui.group('Search strategy', modeSeg.el, trialS.el, speedS.el, ui.h('div', { style: { display: 'flex', gap: '8px' } }, btnRun.el, btnReset.el)),
      ui.group('Best trial so far', reads.el, cmpNote),
      ui.group('Legend', ui.legend([
        { color: C.acid, label: 'best trial (ring)' },
        { color: '#f0f921', label: 'high accuracy' },
        { color: '#7e03a8', label: 'low accuracy' },
        { color: C.ember, label: 'Bayesian path' },
        { color: '#e9edf5', label: 'true optimum (+)' },
      ]), heatNote),
    );

    function syncBtn() { btnRun.el.textContent = st.running ? '❚❚ Pause' : st.done ? '↻ Run again' : '▶ Run'; }
    function reset(run) { st.plans = makePlans(st.N); st.shown = 0; st.done = false; st.running = run; st.noteKey = ''; syncBtn(); }

    const ptr = pointer(s.canvas), hint = attachHint(s.stage.el);
    let hmOff = null;
    function heatmap() {
      if (hmOff) return hmOff;
      const N = 112, off = document.createElement('canvas'); off.width = off.height = N;
      const octx = off.getContext('2d'), img = octx.createImageData(N, N);
      for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
        const a = accuracy(toLr((i + 0.5) / N), toBatch(1 - (j + 0.5) / N));
        const t = clamp((a - VMIN) / (VMAX - VMIN), 0, 1), [r, g, b] = cmapRGB(t, 'viridis'), k = (j * N + i) * 4;
        img.data[k] = r * 0.64; img.data[k + 1] = g * 0.64; img.data[k + 2] = b * 0.64; img.data[k + 3] = 255;
      }
      octx.putImageData(img, 0, 0); hmOff = off; return off;
    }
    function fit(str, maxW, size) {
      const ctx = s.ctx; ctx.save(); ctx.font = `400 ${size}px ui-monospace,Consolas,monospace`;
      if (ctx.measureText(str).width <= maxW) { ctx.restore(); return str; }
      let lo = 0, hi = str.length;
      while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (ctx.measureText(str.slice(0, mid) + '…').width <= maxW) lo = mid; else hi = mid - 1; }
      ctx.restore(); return str.slice(0, lo) + '…';
    }

    function draw(dt) {
      st.t += dt;
      const { ctx, w: W, h: H } = s;
      const compact = W < 560;
      if (compact !== st.tall) { st.tall = compact; s.setHeight(compact ? 590 : null); }
      const N = st.N, m = st.mode, md = MODES[m], plans = st.plans, plan = plans[m];
      if (st.running) {
        st.shown = Math.min(plan.length, st.shown + dt * st.speed);
        if (st.shown >= plan.length) { st.done = true; st.running = false; syncBtn(); }
      }
      const rev = Math.min(plan.length, Math.floor(st.shown + 1e-4));
      let bestI = -1, bestAcc = -Infinity;
      for (let i = 0; i < rev; i++) if (plan[i].acc > bestAcc) { bestAcc = plan[i].acc; bestI = i; }
      const bp = bestI >= 0 ? plan[bestI] : null;

      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }
      const sz = compact ? Math.max(140, Math.min(W - 78, 300)) : Math.max(140, Math.min(W - 58 - 150, H - 58 - 48));
      const top = compact ? 62 : 58, padL = compact ? 40 : 58;
      const xAt = x => padL + x * sz, yAt = y => top + (1 - y) * sz;

      // ---------- header ----------
      text(ctx, 'Hyperparameter search', 20, 25, { size: 14, weight: 700, color: C.text });
      text(ctx, fit(`${md.label} search · budget ${N} trials · landscape = validation accuracy over learning rate × batch size`, W - 40, 10), 20, 42, { size: 10, mono: true, color: C.dim });

      // ---------- heatmap + axes ----------
      ctx.save(); ctx.imageSmoothingEnabled = true; ctx.drawImage(heatmap(), padL, top, sz, sz); ctx.restore();
      ctx.save();
      ctx.fillStyle = 'rgba(11,13,18,0.10)'; ctx.fillRect(padL, top, sz, sz);
      ctx.strokeStyle = 'rgba(233,237,245,0.07)'; ctx.lineWidth = 1; ctx.beginPath();
      for (let i = 0; i <= 3; i++) { const px = Math.round(xAt(i / 3)) + .5; ctx.moveTo(px, top); ctx.lineTo(px, top + sz); }
      for (let j = 0; j <= 5; j++) { const py = Math.round(yAt(j / 5)) + .5; ctx.moveTo(padL, py); ctx.lineTo(padL + sz, py); }
      ctx.stroke();
      ctx.strokeStyle = '#2b3340'; ctx.lineWidth = 1; ctx.strokeRect(padL + .5, top + .5, sz, sz);
      ctx.restore();
      ['1e-4', '1e-3', '1e-2', '1e-1'].forEach((str, i) => text(ctx, str, xAt(i / 3), top + sz + 16, { size: 9, mono: true, color: C.dim, align: 'center' }));
      ['16', '32', '64', '128', '256', '512'].forEach((str, j) => text(ctx, str, padL - 8, yAt(j / 5) + 3, { size: 9, mono: true, color: C.dim, align: 'right' }));
      text(ctx, 'learning rate (log scale, 1e-4 → 1e-1)', padL + sz / 2, top + sz + 34, { size: 9.5, color: C.dimmer, align: 'center' });
      ctx.save(); ctx.translate(15, top + sz / 2); ctx.rotate(-Math.PI / 2); text(ctx, 'batch size (log scale)', 0, 0, { size: 9.5, color: C.dimmer, align: 'center' }); ctx.restore();

      // ---------- Bayesian trajectory, trial dots, optimum, best ring ----------
      if (m === 'bayes' && rev > 1) {
        ctx.save(); ctx.strokeStyle = 'rgba(255,157,92,0.42)'; ctx.lineWidth = 1.2; ctx.lineJoin = 'round'; ctx.beginPath();
        for (let i = 0; i < rev; i++) { const px = xAt(plan[i].x), py = yAt(plan[i].y); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }
        ctx.stroke(); ctx.restore();
      }
      const dr = clamp(sz * 0.0145, 2.7, 4.2);
      for (let i = 0; i < rev; i++) {
        if (i === bestI) continue;
        const p = plan[i], t = clamp((p.acc - VMIN) / (VMAX - VMIN), 0, 1);
        ctx.save(); ctx.beginPath(); ctx.arc(xAt(p.x), yAt(p.y), dr, 0, Math.PI * 2); ctx.fillStyle = cmap(t, 'plasma'); ctx.fill();
        ctx.lineWidth = 1.1; ctx.strokeStyle = 'rgba(11,13,18,0.85)'; ctx.stroke(); ctx.restore();
      }
      ctx.save();
      const ox = xAt(OPT.x), oy = yAt(OPT.y); ctx.lineCap = 'round';
      for (const [col, lw] of [['rgba(11,13,18,0.7)', 3.4], ['rgba(240,244,250,0.92)', 1.3]]) {
        ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.beginPath(); ctx.moveTo(ox - 5, oy); ctx.lineTo(ox + 5, oy); ctx.moveTo(ox, oy - 5); ctx.lineTo(ox, oy + 5); ctx.stroke();
      }
      ctx.restore();
      if (bp) {
        const px = xAt(bp.x), py = yAt(bp.y), t = clamp((bp.acc - VMIN) / (VMAX - VMIN), 0, 1), pulse = 0.5 * Math.sin(st.t * 4);
        ctx.save();
        ctx.beginPath(); ctx.arc(px, py, dr + 0.6, 0, Math.PI * 2); ctx.fillStyle = cmap(t, 'plasma'); ctx.fill();
        ctx.lineWidth = 1.2; ctx.strokeStyle = 'rgba(11,13,18,0.9)'; ctx.stroke();
        ctx.shadowColor = C.acid; ctx.shadowBlur = 9 + 2.5 * Math.sin(st.t * 4);
        ctx.strokeStyle = C.acid; ctx.lineWidth = 1.8; ctx.beginPath(); ctx.arc(px, py, dr + 4 + pulse, 0, Math.PI * 2); ctx.stroke();
        ctx.restore();
      }

      // ---------- right column: running-best curve + latest trials ----------
      const sx = compact ? 20 : padL + sz + 26, sy = compact ? top + sz + 68 : top + 22;
      const sh = compact ? 54 : clamp(sz - 122, 64, 170);
      const bx = compact ? 62 : sx + 24, bw = Math.max(80, W - bx - 16), logY = compact ? sy + sh + 32 : top + sz - 78;
      const rh = compact ? sy - 10 : top + 11;
      text(ctx, 'running best accuracy', sx, rh, { size: 9.5, mono: true, color: C.dim });
      text(ctx, bp ? bp.acc.toFixed(3) : '—', W - 16, rh, { size: 10.5, mono: true, weight: 650, color: C.acid, align: 'right' });
      ctx.save(); rr(ctx, bx, sy, bw, sh, 5); ctx.fillStyle = '#0a0d14'; ctx.fill(); ctx.strokeStyle = '#1d222d'; ctx.lineWidth = 1; ctx.stroke(); ctx.restore();
      const Ys = v => sy + sh - clamp((v - SY0) / (SY1 - SY0), 0, 1) * sh;
      const Xs = i => bx + (plan.length <= 1 ? 0.5 : i / (plan.length - 1)) * bw;
      [0.60, 0.75, 0.90].forEach(v => {
        const py = Math.round(Ys(v)) + .5;
        ctx.save(); ctx.strokeStyle = '#151a23'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(bx + 1, py); ctx.lineTo(bx + bw - 1, py); ctx.stroke(); ctx.restore();
        text(ctx, v.toFixed(2), sx + 19, py + 3, { size: 8, mono: true, color: C.dimmer, align: 'right' });
      });
      if (rev > 0) {
        let run = -Infinity;
        ctx.save(); ctx.strokeStyle = C.acid; ctx.lineWidth = 1.8; ctx.lineJoin = 'round'; ctx.shadowColor = 'rgba(201,242,77,0.45)'; ctx.shadowBlur = 6;
        ctx.beginPath();
        for (let i = 0; i < rev; i++) { run = Math.max(run, plan[i].acc); const px = Xs(i), py = Ys(run); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }
        ctx.stroke(); ctx.restore();
        ctx.save(); ctx.fillStyle = C.acid; ctx.beginPath(); ctx.arc(Xs(rev - 1), Ys(run), 2.8, 0, Math.PI * 2); ctx.fill(); ctx.restore();
      } else {
        text(ctx, 'press Run to start', bx + bw / 2, sy + sh / 2 + 3, { size: 10, color: C.dimmer, align: 'center' });
      }
      text(ctx, 'trial 1', bx, sy + sh + 10, { size: 7.5, mono: true, color: C.dimmer });
      text(ctx, 'trial ' + plan.length, bx + bw, sy + sh + 10, { size: 7.5, mono: true, color: C.dimmer, align: 'right' });
      text(ctx, 'latest trials', sx, logY, { size: 8.5, mono: true, color: C.dimmer });
      if (rev === 0) text(ctx, 'no trials revealed yet', sx, logY + 15, { size: 9.5, mono: true, color: C.dimmer });
      for (let k = 0; k < Math.min(4, rev); k++) {
        const i = rev - 1 - k, p = plan[i], yy = logY + 15 + k * 15;
        text(ctx, `#${String(i + 1).padStart(2, ' ')}  lr ${fmtLr(p.lr)}  bs ${fmtBs(p.batch).padStart(3, ' ')}`, sx, yy, { size: 9.5, mono: true, color: k === 0 ? C.text : C.dim });
        text(ctx, p.acc.toFixed(3), W - 16, yy, { size: 9.5, mono: true, weight: k === 0 ? 650 : 500, color: accColor(p.acc), align: 'right' });
      }

      // ---------- hover hint over the heatmap ----------
      const inside = ptr.inside && ptr.x >= padL && ptr.x <= padL + sz && ptr.y >= top && ptr.y <= top + sz;
      if (inside) {
        const nx = clamp((ptr.x - padL) / sz, 0, 1), ny = clamp(1 - (ptr.y - top) / sz, 0, 1);
        const lr = toLr(nx), bs = toBatch(ny), a = accuracy(lr, bs);
        let near = -1, nd = 12 * 12;
        for (let i = 0; i < rev; i++) { const dx = xAt(plan[i].x) - ptr.x, dy = yAt(plan[i].y) - ptr.y, d = dx * dx + dy * dy; if (d < nd) { nd = d; near = i; } }
        hint.show(`cursor: lr <b>${fmtLr(lr)}</b> · batch <b>${fmtBs(bs)}</b><br>model accuracy here <b>${a.toFixed(3)}</b>` + (near >= 0 ? `<br>nearest trial #${near + 1} · accuracy ${plan[near].acc.toFixed(3)}` : ''), ptr.x, ptr.y);
      } else hint.hide();
      s.canvas.style.cursor = inside ? 'crosshair' : 'default';

      // ---------- side reads + comparison note ----------
      reads.set('acc', bp ? bp.acc.toFixed(4) : '—');
      reads.set('lr', bp ? fmtLr(bp.lr) : '—');
      reads.set('bs', bp ? fmtBs(bp.batch) : '—');
      reads.set('used', `${rev} / ${plan.length}`);
      const side = m === 'grid' ? Math.round(Math.sqrt(plan.length)) : 0;
      const gridPrefix = m === 'grid' ? `Lattice: ${side} × ${side} = ${plan.length} points` + (plan.length < N ? ` — a ${N}-trial budget still only buys floor(√${N})² = ${plan.length} runs.` : '.') + ' ' : '';
      const cmp = st.done ? `<br><b style="color:#e9edf5">Final best:</b> grid ${plans.best.grid.toFixed(3)} (${plans.grid.length} runs) · random ${plans.best.random.toFixed(3)} (${plans.random.length}) · Bayesian ${plans.best.bayes.toFixed(3)} (${plans.bayes.length}).` : '';
      const key = `${m}|${N}|${plan.length}|${st.done ? 1 : 0}`;
      if (key !== st.noteKey) { st.noteKey = key; cmpNote.innerHTML = gridPrefix + md.desc + cmp; }

      text(ctx, 'current best', 20, H - 10, { size: 0.1, color: 'transparent' }); // spacing guard
    }

    reset(true);
    kit.loop(draw);

    section(root, null,
      ui.h('p', { html: '<strong>Hyperparameters vs parameters.</strong> <em>Parameters</em> are what the model learns from data during training — every weight and bias, from thousands to hundreds of billions of numbers, updated by gradient descent. <em>Hyperparameters</em> are set <em>before</em> training starts and control how that learning happens: learning rate, batch size, number of layers, units per layer, dropout, weight decay, number of epochs. You tune them by training the model for each candidate setting and comparing <strong>validation</strong> accuracy (never the test set). In the canvas each dot is one complete training run, placed at its (learning rate, batch size) on log–log axes and coloured by its validation accuracy.' }),
      ui.formula('Grid cost = k<sup>d</sup> &nbsp;(k values per hyperparameter × d hyperparameters) &nbsp;·&nbsp; Random: λ ~ Uniform in log space &nbsp;·&nbsp; Bayesian: λ* = argmax<sub>λ</sub> [ μ(λ) + β σ(λ) ]'),
      ui.h('p', { html: '<strong>Grid search — simple, parallel, exponential.</strong> Pick a list of values for every hyperparameter and train every combination. The cost multiplies: a modest <strong>5 values × 4 hyperparameters = 5<sup>4</sup> = 625 training runs</strong>, and 6 values over 6 hyperparameters is 6<sup>6</sup> = 46,656 runs. Grids are trivially parallel and guarantee every value of each hyperparameter is tried, but almost all runs sit between lattice points — on the canvas the 5 × 5 lattice tops out near 0.926 while the true peak (the “+” marker, lr ≈ 3.0e-3, batch ≈ 128) is about 0.940. When the trial budget is not a perfect square, e.g. 30, the lattice snaps to floor(√30)² = 25 runs and the remaining 5 are simply wasted.' }),
      ui.h('p', { html: '<strong>Random search — usually more efficient per run.</strong> Draw every trial independently and uniformly in log-lr × log-batch space (Bergstra &amp; Bengio, 2012). Its advantage comes from <em>low effective dimensionality</em>: often only one or two hyperparameters strongly affect validation accuracy, so a grid wastes most of its runs re-testing the same values along unimportant axes, while random points give many distinct values of the important ones. On the default run random search reaches about 0.918 within its first 15 trials — a strong result with no model of the landscape, and it parallelises perfectly. Its weakness is that it never concentrates budget where the results say the peak is.' }),
      ui.h('p', { html: '<strong>Bayesian optimisation — learn from each trial.</strong> A sequential strategy that builds a cheap probabilistic <em>surrogate model</em> of validation accuracy as a function of the hyperparameters, then chooses the next point by maximising an <em>acquisition function</em> that balances <strong>exploitation</strong> (high predicted accuracy, μ(λ)) against <strong>exploration</strong> (high uncertainty, σ(λ)): λ* = argmax [ μ(λ) + β σ(λ) ]. In the canvas the surrogate is a real distance-weighted mean: after 3 random warm-up trials, 320 candidate points are scored each step (40% sampled locally around the current best, 60% across the full space); each candidate\'s prediction is a Gaussian-kernel average of all past trials (kernel width 0.13, small prior 0.66), its uncertainty is max(0, 1 − total kernel weight), and the highest predicted + 0.18 × uncertainty wins. Watch the orange path jump to 0.937 by trial 6 and find 0.940 by trial 22. It shines when one training run is expensive (hours or GPUs) and is naturally sequential, so it is harder to parallelise than grid or random search.' }),
      ui.table(['Hyperparameter', 'Typical search range', 'Search scale', 'Why it matters'], [
        ['Learning rate η', '1e-5 – 1e-1', 'log-uniform', 'Step size of weight updates; the single most important knob'],
        ['Batch size', '16 – 512 (powers of 2)', 'log-uniform', 'Gradient noise vs throughput; interacts strongly with η'],
        ['Number of layers', '1 – 5 (plus pretrained depth)', 'uniform', 'Model capacity / depth of feature reuse'],
        ['Units per layer', '32 – 1024', 'log or powers of 2', 'Width and capacity; more units → more parameters'],
        ['Dropout rate', '0 – 0.5', 'uniform', 'Regularisation strength; 0 disables it'],
        ['Weight decay', '1e-6 – 1e-2', 'log-uniform', 'L2 penalty on weights; keeps weights small'],
        ['Epochs', 'early stopping on validation loss', '—', 'How long to train before stopping'],
      ]),
      ui.h('p', { html: '<strong>The learning rate matters most.</strong> It scales every gradient step: too large and the loss oscillates or diverges (the steep drop-off on the right of the heatmap, beyond about 1e-2), too small and training crawls or stalls in a poor region (the dark left edge, below about 3e-4). Because its useful range spans orders of magnitude, always search it on a log scale. It also couples with batch size — the linear scaling rule says that roughly doubling the batch size allows doubling the learning rate — which is why the high-accuracy region tilts diagonally in (log-lr, log-batch) space. The landscape is not a single smooth hill either: besides the main Gaussian bump peaking near lr ≈ 3e-3, batch ≈ 128 (≈ 0.94), a narrow secondary ridge of about 0.73 runs near lr ≈ 1.6e-4, so tuning the two together matters more than tuning either alone.' }),
      ui.callout('<b>Exam key points.</b> <b>Parameters</b> are learned from data (weights, biases); <b>hyperparameters</b> are set before training and tuned on validation data. <b>Grid search</b> costs k<sup>d</sup> runs: 5 values × 4 hyperparameters = 625 runs — exponential in the number of hyperparameters. <b>Random search</b> is often more efficient because only a few hyperparameters matter and it explores many distinct values of each. <b>Bayesian optimisation</b> fits a surrogate of validation accuracy and picks the next trial by maximising an acquisition function — predicted accuracy (exploitation) + uncertainty bonus (exploration). The <b>learning rate is the most important hyperparameter</b>, tuned on a log scale, and it interacts with batch size.')
    );
  },
};
