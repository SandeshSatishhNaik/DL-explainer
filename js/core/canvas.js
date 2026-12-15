// ---------- canvas helpers ----------
import { clamp, mape } from './math.js';

export function createStage(container, opts = {}) {
  const el = document.createElement('div');
  el.className = 'stage ' + (opts.cls || 'tall');
  if (opts.height) el.style.height = opts.height + 'px';
  const canvas = document.createElement('canvas');
  el.appendChild(canvas);
  if (opts.foot) {
    const f = document.createElement('div');
    f.className = 'stage-foot';
    f.innerHTML = opts.foot;
    el.appendChild(f);
  }
  container.appendChild(el);
  const ctx = canvas.getContext('2d', { alpha: false });
  const state = { w: 0, h: 0, dpr: 1 };

  function fit() {
    const r = el.getBoundingClientRect();
    state.dpr = Math.min(window.devicePixelRatio || 1, 2);
    state.w = Math.max(1, Math.round(r.width));
    state.h = Math.max(1, Math.round(r.height));
    canvas.width = Math.round(state.w * state.dpr);
    canvas.height = Math.round(state.h * state.dpr);
    canvas.style.width = state.w + 'px';
    canvas.style.height = state.h + 'px';
    ctx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
  }
  const ro = new ResizeObserver(fit);
  ro.observe(el);
  fit();

  return {
    el, canvas, ctx, state,
    get w() { return state.w; },
    get h() { return state.h; },
    fit,
    // Narrow screens: let a module request a taller stage (px) or reset to the CSS default (null).
    setHeight(px) {
      if (px == null) { el.style.aspectRatio = ''; el.style.height = ''; el.style.minHeight = ''; }
      else { el.style.aspectRatio = 'auto'; el.style.minHeight = px + 'px'; el.style.height = px + 'px'; }
    },
    clear(color = '#0b0d12') { ctx.fillStyle = color; ctx.fillRect(0, 0, state.w, state.h); },
    dispose() { ro.disconnect(); el.remove(); },
  };
}

export function rr(ctx, x, y, w, h, r) {
  if (w <= 0 || h <= 0) return;
  r = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

// Shared canvas backdrop: deep gradient, soft corner glows, fine dot grid.
// Keeps every module on the same visual language without changing its layout.
export function bg(ctx, W, H) {
  const g = ctx.createLinearGradient(0, 0, W, H);
  g.addColorStop(0, '#0e131c');
  g.addColorStop(0.52, '#0a0e15');
  g.addColorStop(1, '#07090e');
  ctx.save();
  ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
  let r = ctx.createRadialGradient(W * 0.86, -H * 0.08, 0, W * 0.86, -H * 0.08, Math.max(W, H) * 0.78);
  r.addColorStop(0, 'rgba(94,224,255,0.11)'); r.addColorStop(1, 'rgba(94,224,255,0)');
  ctx.fillStyle = r; ctx.fillRect(0, 0, W, H);
  r = ctx.createRadialGradient(W * 0.04, H * 1.06, 0, W * 0.04, H * 1.06, Math.max(W, H) * 0.72);
  r.addColorStop(0, 'rgba(201,242,77,0.085)'); r.addColorStop(1, 'rgba(201,242,77,0)');
  ctx.fillStyle = r; ctx.fillRect(0, 0, W, H);
  r = ctx.createRadialGradient(W * 0.5, H * 0.5, 0, W * 0.5, H * 0.5, Math.max(W, H) * 0.6);
  r.addColorStop(0, 'rgba(167,139,250,0.035)'); r.addColorStop(1, 'rgba(167,139,250,0)');
  ctx.fillStyle = r; ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = 'rgba(255,255,255,0.035)';
  const step = 26;
  for (let y = 13; y < H; y += step) {
    for (let x = 13; x < W; x += step) ctx.fillRect(x, y, 1, 1);
  }
  // inner frame glow
  ctx.strokeStyle = 'rgba(255,255,255,0.03)';
  ctx.lineWidth = 1;
  ctx.strokeRect(0.5, 0.5, W - 1, H - 1);
  ctx.restore();
}

export function gridLines(ctx, w, h, step = 32, color = '#141821', lw = 1) {
  ctx.save();
  ctx.strokeStyle = color; ctx.lineWidth = lw;
  ctx.beginPath();
  for (let x = 0; x <= w; x += step) { ctx.moveTo(Math.round(x) + .5, 0); ctx.lineTo(Math.round(x) + .5, h); }
  for (let y = 0; y <= h; y += step) { ctx.moveTo(0, Math.round(y) + .5); ctx.lineTo(w, Math.round(y) + .5); }
  ctx.stroke();
  ctx.restore();
}

export function arrow(ctx, x1, y1, x2, y2, color = '#828d9f', lw = 1.4, head = 7) {
  const a = Math.atan2(y2 - y1, x2 - x1);
  ctx.save();
  ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = lw;
  ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - head * Math.cos(a - 0.4), y2 - head * Math.sin(a - 0.4));
  ctx.lineTo(x2 - head * Math.cos(a + 0.4), y2 - head * Math.sin(a + 0.4));
  ctx.closePath(); ctx.fill();
  ctx.restore();
}

export function text(ctx, str, x, y, o = {}) {
  const fam = o.mono ? 'ui-monospace,Consolas,monospace' : 'ui-sans-serif,system-ui,sans-serif';
  const weight = o.weight || 400;
  const align = o.align || 'left';
  let size = o.size || 11, s = String(str);
  ctx.save();
  ctx.font = `${weight} ${size}px ${fam}`;
  // Keep text inside the canvas: shrink a little, then cut with an ellipsis and clamp x.
  const tr = ctx.getTransform ? ctx.getTransform() : null;
  const sc = tr && tr.a > 0.2 ? tr.a : 1;
  const CW = ctx.canvas.width / sc;
  const pad = o.pad != null ? o.pad : 6;
  // width available from x to the canvas edge (follows the alignment)
  const avail = align === 'left' ? CW - pad - x : align === 'right' ? x - pad : 2 * Math.min(x - pad, CW - pad - x);
  const reqW = Math.max(20, Math.min(CW - pad * 2, avail, o.maxW || 1e9));
  let w = ctx.measureText(s).width;
  if (w > reqW) {
    const minSize = o.minSize || Math.max(7.5, size * 0.74);
    const ns = Math.max(minSize, size * reqW / w);
    if (ns < size) { size = ns; ctx.font = `${weight} ${size}px ${fam}`; w = ctx.measureText(s).width; }
  }
  if (w > reqW) {
    let n = s.length;
    while (n > 1 && ctx.measureText(s.slice(0, n) + '…').width > reqW) n--;
    s = s.slice(0, n).trimEnd() + '…';
    w = ctx.measureText(s).width;
  }
  const left = align === 'left' ? x : align === 'center' ? x - w / 2 : x - w;
  if (left < pad) x += pad - left;
  else if (left + w > CW - pad) x -= left + w - (CW - pad);
  ctx.fillStyle = o.color || '#828d9f';
  ctx.textAlign = align;
  ctx.textBaseline = o.base || 'alphabetic';
  if (o.alpha != null) ctx.globalAlpha = o.alpha;
  ctx.fillText(s, x, y);
  ctx.restore();
}

// Draw one line of text inside maxW px: shrink the font (down to o.minSize) and
// then cut with an ellipsis if it still does not fit. x follows o.align as in text().
export function fitText(ctx, str, x, y, maxW, o = {}) {
  const fam = o.mono ? 'ui-monospace,Consolas,monospace' : 'ui-sans-serif,system-ui,sans-serif';
  const weight = o.weight || 400;
  let size = o.size || 11, s = String(str);
  ctx.save();
  ctx.font = `${weight} ${size}px ${fam}`;
  let w = ctx.measureText(s).width;
  if (w > maxW) {
    const minSize = o.minSize || Math.max(7.5, size * 0.72);
    const ns = Math.max(minSize, size * maxW / w);
    if (ns < size) { size = ns; ctx.font = `${weight} ${size}px ${fam}`; w = ctx.measureText(s).width; }
  }
  if (w > maxW) {
    let n = s.length;
    while (n > 1 && ctx.measureText(s.slice(0, n) + '…').width > maxW) n--;
    s = s.slice(0, n).trimEnd() + '…';
  }
  ctx.fillStyle = o.color || '#828d9f';
  ctx.textAlign = o.align || 'left';
  ctx.textBaseline = o.base || 'alphabetic';
  if (o.alpha != null) ctx.globalAlpha = o.alpha;
  ctx.fillText(s, x, y);
  ctx.restore();
}

// ---------- colormaps ----------
const STOPS = {
  viridis: [[68,1,84],[72,35,116],[64,67,135],[52,94,141],[41,120,142],[32,144,140],[34,167,132],[68,190,112],[121,209,81],[189,222,38],[253,231,37]],
  magma: [[0,0,4],[28,16,68],[79,18,123],[129,37,129],[181,54,122],[229,80,100],[251,135,97],[254,194,135],[252,253,191]],
  plasma: [[13,8,135],[84,2,163],[139,10,165],[185,50,137],[219,92,104],[244,136,73],[254,188,43],[240,249,33]],
  coolwarm: [[59,76,192],[144,178,254],[220,220,220],[245,156,125],[180,4,38]],
  acid: [[10,13,18],[24,40,26],[48,80,40],[110,160,52],[201,242,77]],
  ice: [[8,12,20],[14,40,66],[18,80,120],[40,150,190],[120,220,235],[220,250,255]],
};

function lerpStop(stops, t) {
  t = clamp(t, 0, 1) * (stops.length - 1);
  const i = Math.floor(t), f = t - i;
  const a = stops[i], b = stops[Math.min(i + 1, stops.length - 1)];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}
export function cmap(t, name = 'viridis', alpha = 1) {
  const [r, g, b] = lerpStop(STOPS[name] || STOPS.viridis, t);
  return `rgba(${r | 0},${g | 0},${b | 0},${alpha})`;
}
export function cmapRGB(t, name = 'viridis') {
  const [r, g, b] = lerpStop(STOPS[name] || STOPS.viridis, t);
  return [r | 0, g | 0, b | 0];
}
export const CMAPS = Object.keys(STOPS);

// draw a scalar field (Float64Array, w*h) into a rect
export function drawField(ctx, data, w, h, dx, dy, dw, dh, o = {}) {
  const off = document.createElement('canvas');
  off.width = w; off.height = h;
  const octx = off.getContext('2d');
  const img = octx.createImageData(w, h);
  let mn = o.min, mx = o.max;
  if (mn == null || mx == null) {
    mn = Infinity; mx = -Infinity;
    for (let i = 0; i < data.length; i++) { if (data[i] < mn) mn = data[i]; if (data[i] > mx) mx = data[i]; }
    if (mx - mn < 1e-9) { mx = mn + 1e-9; }
  }
  const name = o.cmap || 'viridis';
  for (let i = 0; i < data.length; i++) {
    const t = (data[i] - mn) / (mx - mn);
    const [r, g, b] = cmapRGB(clamp(t, 0, 1), name);
    img.data[i * 4] = r; img.data[i * 4 + 1] = g; img.data[i * 4 + 2] = b; img.data[i * 4 + 3] = 255;
  }
  octx.putImageData(img, 0, 0);
  ctx.save();
  ctx.imageSmoothingEnabled = o.smooth !== false;
  ctx.drawImage(off, dx, dy, dw, dh);
  ctx.restore();
}

export function drawGray(ctx, data, w, h, dx, dy, dw, dh, invert = false) {
  const off = document.createElement('canvas');
  off.width = w; off.height = h;
  const octx = off.getContext('2d');
  const img = octx.createImageData(w, h);
  for (let i = 0; i < data.length; i++) {
    let v = data[i];
    if (invert) v = 1 - v;
    v = clamp(v, 0, 1) * 255;
    img.data[i * 4] = v; img.data[i * 4 + 1] = v; img.data[i * 4 + 2] = v; img.data[i * 4 + 3] = 255;
  }
  octx.putImageData(img, 0, 0);
  ctx.save();
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(off, dx, dy, dw, dh);
  ctx.restore();
}

// hover tooltip
export function attachHint(stageEl) {
  const hint = document.createElement('div');
  hint.className = 'hint';
  stageEl.appendChild(hint);
  return {
    show(html, x, y) {
      hint.innerHTML = html;
      hint.classList.add('on');
      const r = stageEl.getBoundingClientRect();
      const hw = hint.offsetWidth, hh = hint.offsetHeight;
      hint.style.left = Math.min(x + 14, r.width - hw - 8) + 'px';
      hint.style.top = Math.min(y + 14, r.height - hh - 8) + 'px';
    },
    hide() { hint.classList.remove('on'); },
  };
}

// ---------- plotting ----------
export function axes(ctx, box, o = {}) {
  const { x, y, w, h } = box;
  const xmin = o.xmin ?? -1, xmax = o.xmax ?? 1;
  const ymin = o.ymin ?? -1, ymax = o.ymax ?? 1;
  const X = (v) => x + ((v - xmin) / (xmax - xmin)) * w;
  const Y = (v) => y + h - ((v - ymin) / (ymax - ymin)) * h;
  ctx.save();
  ctx.strokeStyle = o.grid || '#151a23'; ctx.lineWidth = 1;
  const gx = o.gx ?? 8, gy = o.gy ?? 6;
  ctx.beginPath();
  for (let i = 0; i <= gx; i++) { const px = Math.round(X(xmin + (xmax - xmin) * i / gx)) + .5; ctx.moveTo(px, y); ctx.lineTo(px, y + h); }
  for (let j = 0; j <= gy; j++) { const py = Math.round(Y(ymin + (ymax - ymin) * j / gy)) + .5; ctx.moveTo(x, py); ctx.lineTo(x + w, py); }
  ctx.stroke();
  // zero lines
  ctx.strokeStyle = o.axis || '#2b3340'; ctx.beginPath();
  if (ymin <= 0 && ymax >= 0) { const py = Math.round(Y(0)) + .5; ctx.moveTo(x, py); ctx.lineTo(x + w, py); }
  if (xmin <= 0 && xmax >= 0) { const px = Math.round(X(0)) + .5; ctx.moveTo(px, y); ctx.lineTo(px, y + h); }
  ctx.stroke();
  ctx.restore();
  return { X, Y, box };
}

export function plotFn(ctx, box, fn, o = {}) {
  const xmin = o.xmin ?? -1, xmax = o.xmax ?? 1;
  const ymin = o.ymin ?? -1, ymax = o.ymax ?? 1;
  const { x, y, w, h } = box;
  const X = (v) => x + ((v - xmin) / (xmax - xmin)) * w;
  const Y = (v) => y + h - ((v - ymin) / (ymax - ymin)) * h;
  ctx.save();
  ctx.strokeStyle = o.color || '#c9f24d';
  ctx.lineWidth = o.lw || 2;
  ctx.lineJoin = 'round';
  if (o.dash) ctx.setLineDash(o.dash);
  ctx.beginPath();
  const N = o.samples || 320;
  let started = false;
  for (let i = 0; i <= N; i++) {
    const xv = xmin + (xmax - xmin) * i / N;
    const yv = fn(xv);
    if (!isFinite(yv)) { started = false; continue; }
    const px = X(xv), py = Y(clamp(yv, ymin - 1e6, ymax + 1e6));
    if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
  }
  ctx.stroke();
  ctx.restore();
}

export function pointMarker(ctx, box, xv, yv, o = {}) {
  const xmin = o.xmin ?? -1, xmax = o.xmax ?? 1, ymin = o.ymin ?? -1, ymax = o.ymax ?? 1;
  const px = box.x + ((xv - xmin) / (xmax - xmin)) * box.w;
  const py = box.y + box.h - ((yv - ymin) / (ymax - ymin)) * box.h;
  ctx.save();
  ctx.fillStyle = o.color || '#c9f24d';
  ctx.shadowColor = o.color || '#c9f24d';
  ctx.shadowBlur = 10;
  ctx.beginPath(); ctx.arc(px, py, o.r || 4, 0, Math.PI * 2); ctx.fill();
  ctx.restore();
  return { x: px, y: py };
}

export function pointer(canvas) {
  const p = { x: 0, y: 0, down: false, inside: false };
  const r = () => canvas.getBoundingClientRect();
  canvas.addEventListener('pointermove', (e) => {
    const b = r(); p.x = e.clientX - b.left; p.y = e.clientY - b.top; p.inside = true;
  });
  canvas.addEventListener('pointerleave', () => { p.inside = false; p.down = false; });
  canvas.addEventListener('pointerdown', (e) => { p.down = true; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointerup', (e) => { p.down = false; try { canvas.releasePointerCapture(e.pointerId); } catch (_) { } });
  return p;
}

export { mape };
