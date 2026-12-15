// ---------- dependency-free 3D for canvas 2D ----------
// Orbit camera with lighting, gradient-shaded solids, floor grid,
// shaded height-field surfaces and 3D node-link networks.

const CORNERS = [
  [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
];
const FACES = [
  { idx: [0, 3, 2, 1], n: [0, 0, -1] }, // back  (-z)
  { idx: [4, 5, 6, 7], n: [0, 0, 1] },  // front (+z)
  { idx: [0, 1, 5, 4], n: [0, -1, 0] }, // bottom (-y)
  { idx: [3, 7, 6, 2], n: [0, 1, 0] },  // top    (+y)
  { idx: [1, 2, 6, 5], n: [1, 0, 0] },  // right  (+x)
  { idx: [0, 4, 7, 3], n: [-1, 0, 0] }, // left   (-x)
];
const LIGHT = norm3([-0.42, 0.62, -0.66]);

export class Orbit {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.yaw = opts.yaw ?? -0.62;
    this.pitch = opts.pitch ?? 0.36;
    this.zoom = opts.zoom ?? 1;
    this.dist = opts.dist ?? 7;
    this.minZoom = opts.minZoom ?? 0.45;
    this.maxZoom = opts.maxZoom ?? 3;
    this.cx = 0; this.cy = 0; this.scale = 1;
    this.autospin = opts.autospin ?? 0;
    this.inertia = opts.inertia ?? true;
    this._vy = 0; this._vp = 0;
    this._bind();
  }
  resize(w, h, scale) {
    this.cx = w / 2; this.cy = h / 2;
    this.scale = scale ?? Math.min(w, h) * 0.34;
  }
  _bind() {
    const c = this.canvas;
    let drag = null;
    c.addEventListener('pointerdown', (e) => {
      drag = { x: e.clientX, y: e.clientY, yaw: this.yaw, pitch: this.pitch, t: performance.now() };
      this._vy = 0; this._vp = 0;
      try { c.setPointerCapture(e.pointerId); } catch (_) { }
      c.style.cursor = 'grabbing';
    });
    c.addEventListener('pointermove', (e) => {
      if (!drag) return;
      const now = performance.now();
      const dt = Math.max(1, now - drag.t) / 1000;
      const ny = drag.yaw + (e.clientX - drag.x) * 0.0075;
      const np = Math.max(-0.35, Math.min(1.2, drag.pitch + (e.clientY - drag.y) * 0.0055));
      this._vy = (ny - this.yaw) / dt * 0.016;
      this._vp = (np - this.pitch) / dt * 0.016;
      this.yaw = ny; this.pitch = np;
      drag.t = now;
    });
    const end = (e) => {
      if (drag) {
        drag = null; c.style.cursor = 'grab';
        try { c.releasePointerCapture(e.pointerId); } catch (_) { }
      }
    };
    c.addEventListener('pointerup', end);
    c.addEventListener('pointercancel', end);
    c.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.zoom = Math.max(this.minZoom, Math.min(this.maxZoom, this.zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
    }, { passive: false });
    c.style.cursor = 'grab';
  }
  tick(dt) {
    if (this.autospin) this.yaw += this.autospin * dt;
    if (this.inertia && !this.autospin) {
      if (Math.abs(this._vy) > 0.0004 || Math.abs(this._vp) > 0.0004) {
        this.yaw += this._vy * 46;
        this.pitch = Math.max(-0.35, Math.min(1.2, this.pitch + this._vp * 46));
        this._vy *= 0.93; this._vp *= 0.9;
      }
    }
  }
  // rotate a world vector into camera space
  rot(x, y, z) {
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    const X = x * cy - z * sy;
    const Z1 = x * sy + z * cy;
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    return [X, y * cp - Z1 * sp, y * sp + Z1 * cp];
  }
  project(x, y, z) {
    const [X, Y, Z] = this.rot(x, y, z);
    const f = this.dist / (this.dist + Z);
    return {
      x: this.cx + X * f * this.scale * this.zoom,
      y: this.cy - Y * f * this.scale * this.zoom,
      z: Z,
      s: f,
    };
  }
  poly(ctx, pts, fill, stroke, lw = 1, alpha = 1) {
    if (!pts.length) return;
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke(); }
    ctx.restore();
  }

  // Draw a lit box. Returns the projected centre below the box + the 8 corners.
  box(ctx, cx, cy, cz, sx, sy, sz, o = {}) {
    const hx = sx / 2, hy = sy / 2, hz = sz / 2;
    const P = CORNERS.map(([a, b, c]) => this.project(cx + a * hx, cy + b * hy, cz + c * hz));
    const faces = FACES.map((f) => {
      const pts = f.idx.map((i) => P[i]);
      const z = pts.reduce((s, p) => s + p.z, 0) / 4;
      return { pts, z, n: f.n };
    }).sort((a, b) => b.z - a.z);

    const base = hexToRgb(o.color || '#c9f24d');
    const alpha = o.alpha ?? 0.94;
    for (const f of faces) {
      const nc = this.rot(f.n[0], f.n[1], f.n[2]);
      const diff = Math.max(0, nc[0] * LIGHT[0] + nc[1] * LIGHT[1] + nc[2] * LIGHT[2]);
      const spec = Math.pow(diff, 8) * 0.35;
      const sh = 0.40 + 0.78 * diff;
      const col = (m) => {
        const r = Math.min(255, base[0] * sh + 255 * spec) | 0;
        const g = Math.min(255, base[1] * sh + 255 * spec) | 0;
        const b = Math.min(255, base[2] * sh + 255 * spec) | 0;
        return `rgba(${(r * m) | 0},${(g * m) | 0},${(b * m) | 0},${alpha})`;
      };
      // vertical gradient across the face for a softer, more solid look
      let y0 = Infinity, y1 = -Infinity;
      for (const p of f.pts) { if (p.y < y0) y0 = p.y; if (p.y > y1) y1 = p.y; }
      let fill;
      try {
        const gr = ctx.createLinearGradient(0, y0, 0, y1 + 0.01);
        gr.addColorStop(0, col(1.16));
        gr.addColorStop(1, col(0.84));
        fill = gr;
      } catch (_) { fill = col(1); }
      this.poly(ctx, f.pts, fill, o.edge || 'rgba(255,255,255,0.07)', 1);
    }
    if (o.outline) {
      ctx.save();
      ctx.shadowColor = o.outline; ctx.shadowBlur = 14;
      this.poly(ctx, P, null, o.outline, o.outlineW ?? 1.2);
      ctx.restore();
    }
    const c = this.project(cx, cy + hy + (o.labelDy ?? 0), cz);
    return { cx: c.x, cy: c.y, corners: P };
  }

  line(ctx, a, b, color = '#3a4453', lw = 1, dash = null) {
    const p = this.project(...a), q = this.project(...b);
    ctx.save();
    ctx.strokeStyle = color; ctx.lineWidth = lw;
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y); ctx.stroke();
    ctx.restore();
  }
  dot(ctx, p3, r = 3, color = '#c9f24d') {
    const p = this.project(...p3);
    ctx.save();
    ctx.fillStyle = color;
    ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
    return p;
  }

  // Soft lit sphere with optional glow
  sphere(ctx, x, y, z, r, color = '#c9f24d', glow = 0) {
    const p = this.project(x, y, z);
    const rr = Math.max(0.5, r * p.s * this.scale * this.zoom / 100);
    const rgb = hexToRgb(color);
    ctx.save();
    if (glow) { ctx.shadowColor = color; ctx.shadowBlur = glow; }
    const g = ctx.createRadialGradient(p.x - rr * 0.35, p.y - rr * 0.4, rr * 0.1, p.x, p.y, rr);
    g.addColorStop(0, `rgb(${Math.min(255, rgb[0] + 90)},${Math.min(255, rgb[1] + 90)},${Math.min(255, rgb[2] + 90)})`);
    g.addColorStop(0.55, color);
    g.addColorStop(1, `rgb(${(rgb[0] * 0.35) | 0},${(rgb[1] * 0.35) | 0},${(rgb[2] * 0.35) | 0})`);
    ctx.fillStyle = g;
    ctx.beginPath(); ctx.arc(p.x, p.y, rr, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
    return p;
  }

  // Grid on the XZ plane at height y
  floor(ctx, y = -1, o = {}) {
    const size = o.size ?? 3.2, step = o.step ?? 0.4;
    const color = o.color || 'rgba(130,141,159,0.16)';
    const fade = o.fade ?? true;
    ctx.save();
    ctx.lineWidth = 1;
    for (let i = -size; i <= size + 1e-6; i += step) {
      const major = Math.abs(Math.round(i / step)) % 4 === 0;
      ctx.strokeStyle = major ? (o.major || 'rgba(130,141,159,0.26)') : color;
      if (fade) ctx.globalAlpha = 0.55 + 0.45 * (1 - Math.abs(i) / (size + 0.01));
      ctx.beginPath();
      let a = this.project(-size, y, i), b = this.project(size, y, i);
      ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y);
      a = this.project(i, y, -size); b = this.project(i, y, size);
      ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }
    ctx.restore();
  }

  // Soft elliptical shadow on the XZ plane
  shadow(ctx, x, y, z, rx, rz, alpha = 0.35) {
    const pts = [];
    for (let k = 0; k < 18; k++) {
      const a = (k / 18) * Math.PI * 2;
      pts.push(this.project(x + Math.cos(a) * rx, y, z + Math.sin(a) * rz));
    }
    ctx.save();
    ctx.filter = 'blur(6px)';
    ctx.fillStyle = `rgba(0,0,0,${alpha})`;
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
    ctx.closePath(); ctx.fill();
    ctx.restore();
  }
}

// ---------- shaded height-field surface (loss landscapes etc.) ----------
// o: { fn(x,y), xmin,xmax,ymin,ymax, sx,sz,sy, lift, cmap(t)->[r,g,b], N, alpha }
export function surface3d(ctx, orbit, o) {
  const N = o.N || 30;
  const { fn, xmin, xmax, ymin, ymax } = o;
  const sx = o.sx ?? 2.5, sz = o.sz ?? 2.5, sy = o.sy ?? 1.05;
  const lift = o.lift ?? -0.55;
  const cmapFn = o.cmap || ((t) => [60 + 160 * t, 180 * (1 - t * 0.5), 90 + 120 * t]);
  const alpha = o.alpha ?? 0.96;

  // sample heights
  const V = new Float64Array((N + 1) * (N + 1));
  let mn = Infinity, mx = -Infinity;
  for (let j = 0; j <= N; j++) {
    const y = ymin + (j / N) * (ymax - ymin);
    for (let i = 0; i <= N; i++) {
      const x = xmin + (i / N) * (xmax - xmin);
      const v = fn(x, y);
      V[j * (N + 1) + i] = v;
      if (v < mn) mn = v; if (v > mx) mx = v;
    }
  }
  if (mx - mn < 1e-9) mx = mn + 1e-9;
  const wx = (x) => ((x - xmin) / (xmax - xmin) - 0.5) * sx;
  const wz = (y) => ((y - ymin) / (ymax - ymin) - 0.5) * sz;
  const wy = (v) => ((v - mn) / (mx - mn)) * sy + lift;
  // world-space slopes for lighting
  const dsx = (xmax - xmin) / sx, dsz = (ymax - ymin) / sz;

  // project grid once
  const P = new Array((N + 1) * (N + 1));
  const C = new Array((N + 1) * (N + 1));
  const dxh = (xmax - xmin) / N || 1e-4, dyh = (ymax - ymin) / N || 1e-4;
  for (let j = 0; j <= N; j++) {
    const y = ymin + (j / N) * (ymax - ymin);
    for (let i = 0; i <= N; i++) {
      const x = xmin + (i / N) * (xmax - xmin);
      const k = j * (N + 1) + i;
      const v = V[k];
      P[k] = orbit.project(wx(x), wy(v), wz(y));
      // world normal from local slope
      const im = Math.max(0, i - 1), ip = Math.min(N, i + 1);
      const jm = Math.max(0, j - 1), jp = Math.min(N, j + 1);
      const dvdx = (V[j * (N + 1) + ip] - V[j * (N + 1) + im]) / ((ip - im) * dxh);
      const dvdy = (V[jp * (N + 1) + i] - V[jm * (N + 1) + i]) / ((jp - jm) * dyh);
      const gx = dvdx * dsx * sy / (mx - mn || 1), gz = dvdy * dsz * sy / (mx - mn || 1);
      const n = norm3([-gx, 1, -gz]);
      const nc = orbit.rot(n[0], n[1], n[2]);
      const diff = Math.max(0, nc[0] * LIGHT[0] + nc[1] * LIGHT[1] + nc[2] * LIGHT[2]);
      const shade = 0.42 + 0.82 * diff;
      const base = cmapFn((v - mn) / (mx - mn));
      C[k] = [Math.min(255, base[0] * shade) | 0, Math.min(255, base[1] * shade) | 0, Math.min(255, base[2] * shade) | 0];
    }
  }

  // collect cells, painter-sort far → near
  const cells = [];
  for (let j = 0; j < N; j++) {
    for (let i = 0; i < N; i++) {
      const k00 = j * (N + 1) + i, k10 = k00 + 1, k01 = k00 + N + 1, k11 = k01 + 1;
      const z = (P[k00].z + P[k10].z + P[k01].z + P[k11].z) / 4;
      cells.push({ k00, k10, k11, k01, z });
    }
  }
  cells.sort((a, b) => b.z - a.z);
  ctx.save();
  for (const c of cells) {
    const col = C[c.k00];
    const col2 = C[c.k11];
    ctx.fillStyle = `rgba(${col[0]},${col[1]},${col[2]},${alpha})`;
    ctx.beginPath();
    ctx.moveTo(P[c.k00].x, P[c.k00].y);
    ctx.lineTo(P[c.k10].x, P[c.k10].y);
    ctx.lineTo(P[c.k11].x, P[c.k11].y);
    ctx.lineTo(P[c.k01].x, P[c.k01].y);
    ctx.closePath();
    ctx.fill();
    if (o.wire) {
      ctx.strokeStyle = `rgba(255,255,255,0.035)`;
      ctx.lineWidth = 0.6; ctx.stroke();
    }
  }
  ctx.restore();

  return {
    min: mn, max: mx,
    range: [wx(xmin), wz(ymin), wz(ymax)],
    point(x, y, dy = 0) {
      const v = fn(x, y);
      return orbit.project(wx(x), wy(v) + dy, wz(y));
    },
    worldY(v) { return wy(v); },
  };
}

// ---------- 3D node-link network ----------
// o: { sizes:[...], W:[{rows,cols,data}], act:[Float64Array...], colors:[...], radius, spacing, nodeR }
export function net3d(ctx, orbit, o) {
  const sizes = o.sizes;
  const L = sizes.length - 1;
  const spacing = o.spacing ?? 1.3;
  const radius = o.radius ?? 0.62;
  const layers = sizes.map((n, li) => {
    const z = (li - L / 2) * spacing;
    const show = Math.min(n, o.maxNodes ?? 14);
    const nodes = [];
    for (let j = 0; j < show; j++) {
      const a = (j / show) * Math.PI * 2 + li * 0.22;
      const rr = show === 1 ? 0 : radius * (0.82 + 0.18 * ((j % 2) ? 1 : 0.5));
      nodes.push({ x: Math.cos(a) * rr, y: Math.sin(a) * rr, z });
    }
    return { n, show, nodes, z };
  });
  // edges, far → near
  const edges = [];
  for (let li = 0; li < L; li++) {
    const A = layers[li], B = layers[li + 1];
    const w = o.W && o.W[li];
    let wmax = 1e-6;
    if (w) for (let k = 0; k < w.data.length; k++) if (Math.abs(w.data[k]) > wmax) wmax = Math.abs(w.data[k]);
    for (let a = 0; a < A.show; a++) for (let b = 0; b < B.show; b++) {
      let val = 0.4;
      if (w && a < w.cols && b < w.rows) val = w.data[b * w.cols + a] / wmax;
      const p = A.nodes[a], q = B.nodes[b];
      const depth = (p.z + q.z) / 2;
      edges.push({ p, q, val, depth });
    }
  }
  edges.sort((a, b) => b.depth - a.depth);
  ctx.save();
  ctx.lineCap = 'round';
  for (const e of edges) {
    const a = orbit.project(e.p.x, e.p.y, e.p.z);
    const b = orbit.project(e.q.x, e.q.y, e.q.z);
    const mag = Math.abs(e.val);
    const alpha = 0.045 + 0.42 * Math.min(1, mag);
    ctx.strokeStyle = e.val >= 0 ? `rgba(201,242,77,${alpha})` : `rgba(255,107,138,${alpha})`;
    ctx.lineWidth = 0.5 + 1.1 * Math.min(1, mag);
    ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
  }
  ctx.restore();
  // nodes far → near
  const nodeList = [];
  layers.forEach((ly, li) => ly.nodes.forEach((nd, j) => {
    nodeList.push({ li, j, nd, depth: orbit.project(nd.x, nd.y, nd.z).z });
  }));
  nodeList.sort((a, b) => b.depth - a.depth);
  const colors = o.colors || ['#5ee0ff', '#c9f24d', '#ff9d5c'];
  for (const { li, j, nd } of nodeList) {
    const col = colors[Math.min(li, colors.length - 1)];
    let glow = 8;
    let r = (o.nodeR ?? 7.2) * (li === 0 ? 0.85 : 1);
    if (o.act && o.act[li] && j < o.act[li].length) {
      const v = Math.abs(o.act[li][j]);
      glow = 6 + Math.min(22, v * 14);
      r *= 0.82 + 0.3 * Math.min(1, v);
    }
    orbit.sphere(ctx, nd.x, nd.y, nd.z, r, col, glow);
  }
  return layers;
}

function norm3(v) {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
}

function hexToRgb(h) {
  h = h.replace('#', '');
  if (h.length === 3) h = h.split('').map(c => c + c).join('');
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}
