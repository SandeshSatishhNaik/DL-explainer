// Headless INTERACTION test: mount every module, then fire every listener
// (sliders, toggles, buttons, selects, pointer drags) and re-draw.
import { pathToFileURL } from 'url';

const FRAMES = 4;

function makeCtx(canvas) {
  const noop = () => { };
  const grad = { addColorStop: noop };
  return {
    canvas,
    save: noop, restore: noop, beginPath: noop, closePath: noop, moveTo: noop,
    lineTo: noop, arc: noop, arcTo: noop, ellipse: noop, rect: noop, roundRect: noop,
    quadraticCurveTo: noop, bezierCurveTo: noop,
    fill: noop, stroke: noop, clip: noop, fillRect: noop, strokeRect: noop, clearRect: noop,
    fillText: noop, strokeText: noop, translate: noop, rotate: noop, scale: noop,
    setTransform: noop, transform: noop, resetTransform: noop, setLineDash: noop,
    drawImage: noop, putImageData: noop,
    measureText: () => ({ width: 8 }),
    createLinearGradient: () => grad,
    createRadialGradient: () => grad,
    createPattern: () => null,
    createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
    getImageData: (x, y, w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4).fill(120) }),
    fillStyle: '#000', strokeStyle: '#000', lineWidth: 1, globalAlpha: 1,
    font: '', textAlign: 'left', textBaseline: 'alphabetic', lineCap: 'butt', lineJoin: 'miter',
    shadowColor: '', shadowBlur: 0, imageSmoothingEnabled: true, globalCompositeOperation: 'source-over',
  };
}

class El {
  constructor(tag) {
    this.tagName = String(tag).toUpperCase();
    this.children = [];
    this.childNodes = this.children;
    this.style = {};
    this.dataset = {};
    this._html = '';
    this.textContent = '';
    this.className = '';
    this.parentElement = null;
    this.value = '';
    this.checked = false;
    this.scrollTop = 0;
    this._ls = {};
    this.classList = {
      add: (c) => { if (!this.className.split(/\s+/).includes(c)) this.className = (this.className + ' ' + c).trim(); },
      remove: (c) => { this.className = this.className.split(/\s+/).filter(x => x && x !== c).join(' '); },
      toggle: (c, f) => { const has = this.className.split(/\s+/).includes(c); const on = f === undefined ? !has : !!f; on ? this.classList.add(c) : this.classList.remove(c); },
      contains: (c) => this.className.split(/\s+/).includes(c),
    };
    if (this.tagName === 'CANVAS') { this.width = 300; this.height = 150; this._ctx = makeCtx(this); }
  }
  get firstChild() { return this.children[0] || null; }
  get innerHTML() { return this._html; }
  set innerHTML(v) { this._html = v; if (v === '') this.children.length = 0; }
  appendChild(c) {
    if (!(c instanceof El)) c = document.createTextNode(String(c));
    this.children.push(c); c.parentElement = this; return c;
  }
  append(...cs) { cs.forEach(c => this.appendChild(c)); }
  insertBefore(a, b) { const i = b ? this.children.indexOf(b) : -1; i < 0 ? this.children.push(a) : this.children.splice(i, 0, a); if (a) a.parentElement = this; return a; }
  removeChild(c) { const i = this.children.indexOf(c); if (i >= 0) this.children.splice(i, 1); }
  remove() { if (this.parentElement) this.parentElement.removeChild(this); }
  setAttribute(k, v) { this[k] = v; }
  getAttribute(k) { return this[k]; }
  addEventListener(t, fn) { (this._ls[t] = this._ls[t] || []).push(fn); }
  removeEventListener(t, fn) { this._ls[t] = (this._ls[t] || []).filter(f => f !== fn); }
  fire(t, ev = {}) {
    const e = {
      type: t, target: this, currentTarget: this,
      clientX: 320, clientY: 240, pageX: 320, pageY: 240, offsetX: 320, offsetY: 240,
      buttons: 1, button: 0, pointerId: 1, pointerType: 'mouse', deltaY: -120,
      shiftKey: false, ctrlKey: false, metaKey: false, altKey: false,
      key: '', code: '', touches: [], changedTouches: [],
      preventDefault() { }, stopPropagation() { }, stopImmediatePropagation() { },
      ...ev,
    };
    for (const fn of (this._ls[t] || [])) fn(e);
  }
  getContext() { return this._ctx; }
  getBoundingClientRect() { return { left: 0, top: 0, width: 760, height: 470, right: 760, bottom: 470, x: 0, y: 0 }; }
  setPointerCapture() { }
  releasePointerCapture() { }
  querySelector() { return null; }
  querySelectorAll() { return []; }
  focus() { }
  blur() { }
  select() { }
  closest() { return null; }
}

const rafQueue = [];
globalThis.requestAnimationFrame = (cb) => { rafQueue.push(cb); return rafQueue.length; };
globalThis.cancelAnimationFrame = () => { };
let t = 0;
globalThis.performance = { now: () => (t += 16.7) };

class RO {
  constructor(cb) { this.cb = cb; }
  observe(el) { this.cb([{ target: el, contentRect: el.getBoundingClientRect() }], this); }
  disconnect() { }
  unobserve() { }
}
globalThis.ResizeObserver = RO;

globalThis.localStorage = { _d: {}, getItem(k) { return this._d[k] ?? null; }, setItem(k, v) { this._d[k] = String(v); } };
globalThis.document = {
  createElement: (tag) => new El(tag),
  createTextNode: (txt) => { const e = new El('#text'); e.textContent = txt; return e; },
  querySelector: () => null,
  addEventListener: () => { },
  body: new El('body'),
  documentElement: new El('html'),
  activeElement: null,
};
globalThis.window = globalThis;
globalThis.devicePixelRatio = 2;
globalThis.HTMLElement = El;
try { Object.defineProperty(globalThis, 'navigator', { value: { userAgent: 'node' }, configurable: true }); } catch { }
globalThis.getComputedStyle = () => ({ getPropertyValue: () => '' });

const { REGISTRY } = await import(pathToFileURL('./js/registry.js').href);
const { ui } = await import(pathToFileURL('./js/core/ui.js').href);
const math = await import(pathToFileURL('./js/core/math.js').href);
const canvas = await import(pathToFileURL('./js/core/canvas.js').href);
const viz3d = await import(pathToFileURL('./js/core/viz3d.js').href);
const { section, proseBlock, twoCol } = await import(pathToFileURL('./js/core/scaffold.js').href);

function walk(el, out = []) {
  if (!el) return out;
  out.push(el);
  for (const c of el.children || []) walk(c, out);
  return out;
}

function frames(kit) {
  const q = rafQueue.splice(0, rafQueue.length);
  for (const cb of q) cb(performance.now());
  for (const fn of kit._loops) fn(0.016);
}

let fail = 0, pass = 0;
const problems = [];

for (const m of REGISTRY) {
  const root = new El('div');
  const loops = [];
  const kit = { ui, math, canvas, viz3d, loop: (fn) => { loops.push(fn); return { stop() { } }; }, onCleanup: () => { }, section, proseBlock, twoCol };
  kit._loops = loops;

  let mod;
  try {
    mod = await import(pathToFileURL(`./js/modules/${m.id}.js`).href);
    mod.default.mount(root, kit);
  } catch (e) {
    problems.push(`[${m.id}] MOUNT  ${e.message}`);
    fail++;
    continue;
  }

  frames(kit);
  const all = walk(root);
  let localErr = 0;

  const attempt = (label, fn) => {
    try { fn(); frames(kit); }
    catch (e) { localErr++; problems.push(`[${m.id}] ${label}  ${e.message}`); }
  };

  for (const el of all) {
    const types = Object.keys(el._ls || {});
    if (!types.length) continue;
    const tag = el.tagName;

    if (tag === 'INPUT' && el.type === 'range') {
      const lo = parseFloat(el.min ?? '0');
      const hi = parseFloat(el.max ?? '100');
      for (const v of [lo, (lo + hi) / 2, hi]) {
        attempt(`range ${el.min}..${el.max} → ${v}`, () => { el.value = String(v); el.fire('input'); });
      }
    } else if (tag === 'INPUT' && el.type === 'checkbox') {
      for (const v of [true, false]) {
        attempt(`checkbox ${el.checked}→${v}`, () => { el.checked = v; el.fire('change'); });
      }
    } else if (tag === 'SELECT') {
      attempt('select change', () => el.fire('change'));
    } else if (tag === 'BUTTON') {
      attempt(`button "${String(el.textContent).slice(0, 24)}"`, () => el.fire('click'));
    } else if (tag === 'INPUT') {
      attempt('text input', () => { el.value = 'the cat sat on a mat'; el.fire('input'); });
    } else {
      for (const ty of types) {
        attempt(`${tag.toLowerCase()} ${ty}`, () => el.fire(ty));
      }
    }
  }

  // canvas drags (Orbit / editors)
  for (const el of all.filter(e => e.tagName === 'CANVAS')) {
    for (const ty of ['pointerdown', 'pointermove', 'pointerup', 'wheel', 'mousedown', 'mousemove', 'mouseup']) {
      if (!(el._ls[ty] || []).length) continue;
      attempt(`canvas ${ty}`, () => el.fire(ty));
    }
  }

  if (localErr === 0) pass++; else fail++;
}

console.log(problems.length ? problems.join('\n') : '(no interaction errors)');
console.log(`\ninteraction ok: ${pass}   modules with errors: ${fail}   total: ${REGISTRY.length}`);
