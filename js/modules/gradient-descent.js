import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { clamp } from '../core/math.js';
import { text, rr } from '../core/canvas.js';

const SURFACES = {
  bowl: {
    name: 'Convex bowl', f: (x, y) => 0.16 * x * x + 0.85 * y * y,
    start: [2.1, 1.75], range: 2.6, note: 'The textbook case. Any learning rate below the curvature limit converges smoothly to the single global minimum.',
  },
  valley: {
    name: 'Elongated valley', f: (x, y) => 0.10 * x * x + 1.05 * (y - 0.34 * Math.sin(2.1 * x)) ** 2,
    start: [-2.2, 1.9], range: 2.6, note: 'Curvature differs wildly between axes. Plain SGD zig-zags across the valley floor; momentum and Adam shoot straight down it.',
  },
  saddle: {
    name: 'Saddle point', f: (x, y) => 0.35 * (x * x - y * y),
    start: [0.12, 1.9], range: 2.6, note: 'A minimum along x, a maximum along y. Gradients near the centre are tiny — plain SGD can stall for a long time before noise or momentum pushes it through.',
  },
  ripples: {
    name: 'Non-convex terrain', f: (x, y) => 0.10 * (x * x + y * y) + 0.42 * Math.sin(2.3 * x) * Math.cos(2.3 * y),
    start: [2.3, 2.2], range: 2.8, note: 'Several local minima. Where you land depends on the starting point and how much the optimiser accelerates — the honest picture of real deep learning.',
  },
};

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = {
      surf: 'bowl', opt: 'sgd', lr: 0.06, beta: 0.9, running: true, view: '3d',
      p: [0, 0], v: [0, 0], acc: 0, steps: 0, trail: [], losses: [], done: false,
    };

    const surfSel = ui.select({ label: 'loss surface', options: Object.entries(SURFACES).map(([k, v]) => ({ value: k, label: v.name })), value: 'bowl', onChange: v => { st.surf = v; reset(); } });
    const optSel = ui.segmented({
      label: 'optimizer', value: 'sgd',
      options: [{ value: 'sgd', label: 'SGD' }, { value: 'momentum', label: 'Mom.' }, { value: 'rmsprop', label: 'RMSprop' }, { value: 'adam', label: 'Adam' }],
      onChange: v => { st.opt = v; reset(); },
    });
    const viewSeg = ui.segmented({
      label: 'view', value: '3d',
      options: [{ value: '3d', label: '3D surface' }, { value: 'map', label: '2D map' }],
      onChange: v => { st.view = v; },
    });
    const lrS = ui.slider({ label: 'learning rate η', min: 0.001, max: 0.4, step: 0.001, value: st.lr, format: v => v.toFixed(3), onInput: v => { st.lr = v; } });
    const betaS = ui.slider({ label: 'momentum / decay β', min: 0.5, max: 0.99, step: 0.01, value: st.beta, format: v => v.toFixed(2), onInput: v => { st.beta = v; } });
    const btnRun = ui.button({ label: '❚❚ Pause', variant: '', onClick: () => { st.running = !st.running; btnRun.el.textContent = st.running ? '❚❚ Pause' : '▶ Run'; } });
    const btnStep = ui.button({ label: 'Single step', onClick: () => { stepOnce(); } });
    const btnReset = ui.button({ label: 'Reset', onClick: reset });

    const kp = ui.kpis([
      { key: 'step', label: 'step', tone: '' },
      { key: 'loss', label: 'loss', tone: 'acid' },
      { key: 'grad', label: '‖∇L‖', tone: 'plasma' },
    ]);
    const noteEl = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' } });

    s.side.append(
      ui.group('Landscape', surfSel.el, viewSeg.el),
      ui.group('Optimizer', optSel.el, lrS.el, betaS.el),
      ui.group('Run', btnRun.el, btnStep.el, btnReset.el),
      ui.group('Telemetry', kp.el),
      ui.group('What you are looking at', noteEl)
    );

    function f(x, y) { return SURFACES[st.surf].f(x, y); }
    function grad(x, y) {
      const h = 1e-3;
      return [(f(x + h, y) - f(x - h, y)) / (2 * h), (f(x, y + h) - f(x, y - h)) / (2 * h)];
    }

    function reset() {
      const S = SURFACES[st.surf];
      st.p = [...S.start];
      st.v = [0, 0];
      st.acc = [0, 0];
      st.steps = 0; st.trail = [st.p.slice()]; st.losses = [f(...st.p)]; st.done = false;
      noteEl.innerHTML = S.note;
    }

    function stepOnce() {
      const [x, y] = st.p;
      const [gx, gy] = grad(x, y);
      const lr = st.lr;
      st.t = (st.t || 0) + 1;
      if (st.opt === 'sgd') {
        st.p = [x - lr * gx, y - lr * gy];
      } else if (st.opt === 'momentum') {
        st.v = [st.beta * st.v[0] + gx, st.beta * st.v[1] + gy];
        st.p = [x - lr * st.v[0], y - lr * st.v[1]];
      } else if (st.opt === 'rmsprop') {
        st.acc = [st.beta * st.acc[0] + (1 - st.beta) * gx * gx, st.beta * st.acc[1] + (1 - st.beta) * gy * gy];
        st.p = [x - lr * gx / (Math.sqrt(st.acc[0]) + 1e-8), y - lr * gy / (Math.sqrt(st.acc[1]) + 1e-8)];
      } else {
        const b1 = 0.9, b2 = 0.999, t = st.t;
        st.v = [b1 * st.v[0] + (1 - b1) * gx, b1 * st.v[1] + (1 - b1) * gy];
        st.acc = [b2 * st.acc[0] + (1 - b2) * gx * gx, b2 * st.acc[1] + (1 - b2) * gy * gy];
        const c1 = 1 - Math.pow(b1, t), c2 = 1 - Math.pow(b2, t);
        const mh = [st.v[0] / c1, st.v[1] / c1];
        const vh = [st.acc[0] / c2, st.acc[1] / c2];
        st.p = [x - lr * mh[0] / (Math.sqrt(vh[0]) + 1e-8), y - lr * mh[1] / (Math.sqrt(vh[1]) + 1e-8)];
      }
      st.steps++;
      // clamp into view, mark escape
      const R = SURFACES[st.surf].range;
      st.p = [clamp(st.p[0], -R * 1.35, R * 1.35), clamp(st.p[1], -R * 1.35, R * 1.35)];
      st.trail.push(st.p.slice());
      if (st.trail.length > 900) st.trail.shift();
      const l = f(...st.p);
      st.losses.push(l);
      if (st.losses.length > 900) st.losses.shift();
      const [ngx, ngy] = grad(...st.p);
      if (Math.hypot(ngx, ngy) < 1e-3) { st.done = true; st.running = false; btnRun.el.textContent = '▶ Run'; }
    }

    // cached field
    let field = null, fieldKey = '';
    function getField(N) {
      const key = st.surf + '@' + N;
      if (fieldKey === key) return field;
      const R = SURFACES[st.surf].range;
      const data = new Float64Array(N * N);
      let mn = Infinity, mx = -Infinity;
      for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
        const x = -R + (i + .5) / N * 2 * R;
        const y = R - (j + .5) / N * 2 * R;
        const v = f(x, y);
        data[j * N + i] = v;
        if (v < mn) mn = v; if (v > mx) mx = v;
      }
      field = { N, data, mn, mx, R }; fieldKey = key;
      return field;
    }

    let acc2 = 0;
    const { Orbit, surface3d } = kit.viz3d;
    const orbit = new Orbit(s.canvas, { yaw: -0.78, pitch: 0.60, dist: 8, zoom: 1, autospin: 0.16 });

    function updateReads() {
      const [gx, gy] = grad(...st.p);
      kp.set('step', st.steps);
      kp.set('loss', f(...st.p).toFixed(4));
      kp.set('grad', Math.hypot(gx, gy).toFixed(3));
    }

    function draw3D(dt) {
      const { ctx, w: W, h: H } = s;
      orbit.tick(dt);
      orbit.resize(W, H, Math.min(W, H) * 0.285);
      orbit.cy = H * 0.52;
      (kit.bg || kit.canvas.bg)(ctx, W, H);
      const S = SURFACES[st.surf];
      const R = S.range;

      // ground grid + soft shadow under the surface
      orbit.floor(ctx, -0.66, { size: 1.75, step: 0.25, color: 'rgba(130,141,159,0.14)', major: 'rgba(130,141,159,0.28)' });
      orbit.shadow(ctx, 0, -0.655, 0, 1.25, 1.25, 0.38);

      const surf = surface3d(ctx, orbit, {
        fn: f, xmin: -R, xmax: R, ymin: -R, ymax: R,
        sx: 2.15, sz: 2.15, sy: 1.05, lift: -0.60, N: 30,
        cmap: (t) => cmapRGBLocal(t), alpha: 0.975, wire: false,
      });

      // trail on the surface
      ctx.save(); ctx.lineCap = 'round'; ctx.lineJoin = 'round';
      for (let i = 1; i < st.trail.length; i++) {
        const a = 0.05 + 0.9 * (i / st.trail.length);
        const p0 = surf.point(st.trail[i - 1][0], st.trail[i - 1][1], 0.02);
        const p1 = surf.point(st.trail[i][0], st.trail[i][1], 0.02);
        ctx.strokeStyle = `rgba(201,242,77,${a})`;
        ctx.lineWidth = i > st.trail.length - 8 ? 2.6 : 1.3;
        ctx.beginPath(); ctx.moveTo(p0.x, p0.y); ctx.lineTo(p1.x, p1.y); ctx.stroke();
      }
      ctx.restore();

      // start marker
      const S0 = S.start;
      const sp = surf.point(S0[0], S0[1], 0.03);
      ctx.save();
      ctx.strokeStyle = 'rgba(233,237,245,.4)'; ctx.setLineDash([3, 3]); ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.ellipse(sp.x, sp.y, 10, 5, 0, 0, Math.PI * 2); ctx.stroke();
      ctx.restore();

      // glowing ball + drop line
      const bp = surf.point(st.p[0], st.p[1], 0.06);
      ctx.save();
      ctx.strokeStyle = 'rgba(201,242,77,.35)'; ctx.lineWidth = 1; ctx.setLineDash([2, 3]);
      ctx.beginPath(); ctx.moveTo(bp.x, bp.y); ctx.lineTo(bp.x, bp.y + 22); ctx.stroke();
      ctx.restore();
      ctx.save();
      ctx.shadowColor = '#c9f24d'; ctx.shadowBlur = 26;
      const bg2 = ctx.createRadialGradient(bp.x - 2, bp.y - 2, 1, bp.x, bp.y, 8);
      bg2.addColorStop(0, '#f4ffd0'); bg2.addColorStop(1, '#c9f24d');
      ctx.fillStyle = bg2;
      ctx.beginPath(); ctx.arc(bp.x, bp.y, 7, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
      text(ctx, `(${st.p[0].toFixed(2)}, ${st.p[1].toFixed(2)})`, Math.min(bp.x + 14, W - 96), bp.y - 8, { size: 10, mono: true, color: '#eef1f7' });

      // header + hints
      text(ctx, S.name.toUpperCase(), 18, 24, { size: 10, mono: true, color: '#8b95a8', weight: 600 });
      text(ctx, 'drag to orbit  ·  scroll to zoom', W - 18, 24, { size: 9.5, mono: true, color: '#5d6779', align: 'right' });
      text(ctx, 'loss L', 18, H - 64, { size: 9, mono: true, color: '#5d6779' });
      text(ctx, 'θ₁ →', W - 18, H - 18, { size: 9, mono: true, color: '#5d6779', align: 'right' });

      // loss curve overlay strip
      const cx0 = 18, cw = W - 36, ch = 36, cy = H - 52;
      ctx.save();
      rr(ctx, cx0 - 8, cy - 8, cw + 16, ch + 22, 10);
      ctx.fillStyle = 'rgba(7,9,14,.72)'; ctx.fill();
      ctx.strokeStyle = 'rgba(43,51,66,.9)'; ctx.lineWidth = 1; ctx.stroke();
      ctx.restore();
      if (st.losses.length > 2) {
        const mx = Math.max(...st.losses.slice(0, 5), 0.5);
        ctx.save();
        const lg = ctx.createLinearGradient(cx0, 0, cx0 + cw, 0);
        lg.addColorStop(0, '#5ee0ff'); lg.addColorStop(1, '#c9f24d');
        ctx.strokeStyle = lg; ctx.lineWidth = 1.6; ctx.lineJoin = 'round';
        ctx.beginPath();
        st.losses.forEach((l, i) => {
          const px = cx0 + (i / Math.max(1, st.losses.length - 1)) * cw;
          const py = cy + ch - clamp(l / mx, 0, 1) * ch;
          i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
        });
        ctx.stroke();
        ctx.restore();
      }
      updateReads();
    }

    function drawMap() {
      const { ctx, w: W, h: H } = s;
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      const pad = 24;
      const sz = Math.min(W - pad * 2, H - pad * 2 - 56);
      const ox = (W - sz) / 2, oy = 20;
      const R = SURFACES[st.surf].range;
      const X = v => ox + ((v + R) / (2 * R)) * sz;
      const Y = v => oy + sz - ((v + R) / (2 * R)) * sz;

      const F = getField(150);
      // paint terrain
      const off = document.createElement('canvas');
      off.width = F.N; off.height = F.N;
      const octx = off.getContext('2d');
      const img = octx.createImageData(F.N, F.N);
      for (let i = 0; i < F.N * F.N; i++) {
        const t = (F.data[i] - F.mn) / (F.mx - F.mn || 1);
        const c = cmapRGBLocal(clamp(t, 0, 1));
        img.data[i * 4] = c[0]; img.data[i * 4 + 1] = c[1]; img.data[i * 4 + 2] = c[2]; img.data[i * 4 + 3] = 255;
      }
      octx.putImageData(img, 0, 0);
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.globalAlpha = 0.92;
      ctx.drawImage(off, ox, oy, sz, sz);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = '#1d222d';
      ctx.strokeRect(ox + .5, oy + .5, sz, sz);
      ctx.restore();

      // contour-ish iso lines by threshold bands
      ctx.save();
      ctx.strokeStyle = 'rgba(233,237,245,0.10)';
      ctx.lineWidth = 1;
      for (let b = 1; b < 9; b++) {
        const level = F.mn + (F.mx - F.mn) * (b / 9);
        ctx.beginPath();
        for (let j = 0; j < F.N; j++) for (let i = 0; i < F.N; i++) {
          const v = F.data[j * F.N + i];
          if (Math.abs(v - level) < (F.mx - F.mn) / 60) {
            const px = ox + (i / F.N) * sz, py = oy + (j / F.N) * sz;
            ctx.rect(px, py, sz / F.N + 1, sz / F.N + 1);
          }
        }
        ctx.stroke();
      }
      ctx.restore();

      // trail
      ctx.save();
      ctx.lineWidth = 2; ctx.lineCap = 'round';
      for (let i = 1; i < st.trail.length; i++) {
        const a = 0.06 + 0.85 * (i / st.trail.length);
        ctx.strokeStyle = `rgba(201,242,77,${a})`;
        ctx.beginPath();
        ctx.moveTo(X(st.trail[i - 1][0]), Y(st.trail[i - 1][1]));
        ctx.lineTo(X(st.trail[i][0]), Y(st.trail[i][1]));
        ctx.stroke();
      }
      ctx.restore();

      // ball
      const bx = X(st.p[0]), by = Y(st.p[1]);
      ctx.save();
      ctx.shadowColor = '#c9f24d'; ctx.shadowBlur = 22;
      ctx.fillStyle = '#c9f24d';
      ctx.beginPath(); ctx.arc(bx, by, 7, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
      ctx.save();
      ctx.strokeStyle = 'rgba(201,242,77,.55)'; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(bx, by, 13, 0, Math.PI * 2); ctx.stroke();
      ctx.restore();
      text(ctx, `(${st.p[0].toFixed(2)}, ${st.p[1].toFixed(2)})`, bx + 16, by - 10, { size: 10, mono: true, color: '#e9edf5' });

      // start marker
      const S0 = SURFACES[st.surf].start;
      ctx.save();
      ctx.strokeStyle = 'rgba(233,237,245,.35)'; ctx.setLineDash([3, 3]); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(X(S0[0]), Y(S0[1]), 9, 0, Math.PI * 2); ctx.stroke();
      ctx.restore();

      // loss curve strip
      const cy = oy + sz + 16, ch = 40, cx0 = ox, cw = sz;
      if (st.losses.length > 2) {
        const mx = Math.max(...st.losses.slice(0, 5), 0.5);
        ctx.save();
        ctx.strokeStyle = '#5ee0ff'; ctx.lineWidth = 1.5;
        ctx.beginPath();
        st.losses.forEach((l, i) => {
          const px = cx0 + (i / Math.max(1, st.losses.length - 1)) * cw;
          const py = cy + ch - clamp(l / mx, 0, 1) * ch;
          i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
        });
        ctx.stroke();
        ctx.restore();
        text(ctx, 'loss per step', cx0, cy + ch + 12, { size: 9, mono: true, color: '#596375' });
      }

      const [gx, gy] = grad(...st.p);
      kp.set('step', st.steps);
      kp.set('loss', f(...st.p).toFixed(4));
      kp.set('grad', Math.hypot(gx, gy).toFixed(3));
    }

    function draw(dt) {
      if (st.running) {
        acc2 += dt;
        const interval = 1 / 26;
        let guard = 0;
        while (acc2 > interval && guard++ < 8) { acc2 -= interval; stepOnce(); }
      }
      if (st.view === '3d') { draw3D(dt); return; }
      drawMap();
    }

    reset();
    kit.loop(draw);

    section(root, null,
      ui.formula('SGD: θ ← θ − η∇L &nbsp;·&nbsp; Momentum: v ← βv + ∇L,&nbsp; θ ← θ − ηv &nbsp;·&nbsp; Adam: θ ← θ − η·m̂/(√v̂ + ε)'),
      ui.h('p', { html: 'Gradient descent is the whole of deep learning training in one line: <strong>measure the slope, step downhill, repeat</strong>. Everything else — momentum, RMSprop, Adam — is a refinement of <em>how</em> you take that step.' }),
      ui.h('p', { html: '<strong>The experiment that matters.</strong> Choose the elongated valley with plain SGD and a small learning rate. Watch it zig-zag: the gradient across the valley is huge while along it is tiny, so a single scalar η cannot suit both. Now switch to momentum at the same η — the velocity accumulates along the floor and it converges in a fraction of the steps. That is precisely the pathology real deep networks have.' }),
      ui.h('p', { html: '<strong>Then break it.</strong> On the convex bowl, raise η past the curvature limit (about 0.25 for this surface) and watch the ball oscillate outward. That is divergence — the single most common failure when someone sets a learning rate by hand. Adam tolerates a wider η because it normalises each coordinate by its own gradient history, but it is not immune.' }),
      ui.callout('<b>Exam (Q12, Q21).</b> The update is <b>W ← W − η·∂L/∂W</b>. Batch GD uses the whole dataset per step, SGD one example, mini-batch a slice — notice the loss curve at the bottom of the canvas is smooth for batch and noisy for small batches, which is exactly the trade-off in your notes.')
    );
  },
};

function cmapRGBLocal(t) {
  const stops = [[68, 1, 84], [72, 35, 116], [64, 67, 135], [52, 94, 141], [41, 120, 142], [32, 144, 140], [34, 167, 132], [68, 190, 112], [121, 209, 81], [189, 222, 38], [253, 231, 37]];
  t = Math.max(0, Math.min(1, t)) * (stops.length - 1);
  const i = Math.floor(t), f = t - i;
  const a = stops[i], b = stops[Math.min(i + 1, stops.length - 1)];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}
