// Headless smoke test: minimal DOM + canvas stubs, mount every module, run frames.
import { readdirSync } from 'fs';
import { pathToFileURL } from 'url';

const FRAMES = 6;

function makeCtx(canvas) {
  const noop = () => { };
  const grad = { addColorStop: noop };
  const ctx = {
    canvas,
    save: noop, restore: noop, beginPath: noop, closePath: noop, moveTo: noop,
    lineTo: noop, arc: noop, arcTo: noop, ellipse: noop, rect: noop, roundRect: noop, quadraticCurveTo: noop, bezierCurveTo: noop,
    fill: noop, stroke: noop, clip: noop, fillRect: noop, strokeRect: noop, clearRect: noop,
    fillText: noop, strokeText: noop, translate: noop, rotate: noop, scale: noop,
    setTransform: noop, transform: noop, resetTransform: noop, setLineDash: noop,
    drawImage: noop, putImageData: noop,
    measureText: () => ({ width: 8 }),
    createLinearGradient: () => grad,
    createRadialGradient: () => grad,
    createPattern: () => null,
    createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
    getImageData: (x, y, w, h) => {
      const d = new Uint8ClampedArray(w * h * 4);
      for (let i = 0; i < w * h; i++) {
        const v = 40 + ((i * 37) % 200);
        d[i * 4] = v; d[i * 4 + 1] = (v * 1.3) % 255; d[i * 4 + 2] = (v * 0.7) % 255; d[i * 4 + 3] = 255;
      }
      return { width: w, height: h, data: d };
    },
    // style props
    fillStyle: '#000', strokeStyle: '#000', lineWidth: 1, globalAlpha: 1,
    font: '', textAlign: 'left', textBaseline: 'alphabetic', lineCap: 'butt', lineJoin: 'miter',
    shadowColor: '', shadowBlur: 0, imageSmoothingEnabled: true, globalCompositeOperation: 'source-over',
  };
  return ctx;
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
    this.classList = {
      add: (c) => { if (!this.className.includes(c)) this.className += ' ' + c; },
      remove: (c) => { this.className = this.className.split(/\s+/).filter(x => x && x !== c).join(' '); },
      toggle: (c, f) => { const has = this.className.split(/\s+/).includes(c); const on = f === undefined ? !has : !!f; on ? this.classList.add(c) : this.classList.remove(c); },
      contains: (c) => this.className.split(/\s+/).includes(c),
    };
    if (this.tagName === 'CANVAS') {
      this.width = 300; this.height = 150;
      this._ctx = makeCtx(this);
    }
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
  addEventListener() { }
  removeEventListener() { }
  getContext() { return this._ctx; }
  getBoundingClientRect() { return { left: 0, top: 0, width: 760, height: 470, right: 760, bottom: 470 }; }
  setPointerCapture() { }
  releasePointerCapture() { }
  querySelector() { return null; }
  querySelectorAll() { return []; }
  focus() { }
  blur() { }
  select() { }
  closest() { return null; }
  getFiles() { return []; }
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

globalThis.localStorage = {
  _d: {},
  getItem(k) { return this._d[k] ?? null; },
  setItem(k, v) { this._d[k] = String(v); },
};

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

let fail = 0, pass = 0;

function kitFor() {
  const loops = [];
  return {
    ui, math, canvas, viz3d,
    loop: (fn) => { loops.push(fn); return { stop() { } }; },
    onCleanup: () => { },
    section, proseBlock, twoCol,
    _loops: loops,
  };
}

for (const m of REGISTRY) {
  const root = new El('div');
  const kit = kitFor();
  try {
    const mod = await import(pathToFileURL(`./js/modules/${m.id}.js`).href);
    mod.default.mount(root, kit);
  } catch (e) {
    console.log(`MOUNT FAIL [${m.id}] ${e.message}`);
    console.log(String(e.stack).split('\n').slice(1, 4).join('\n'));
    fail++;
    continue;
  }
  // run frames
  let err = null;
  for (let f = 0; f < FRAMES; f++) {
    const q = rafQueue.splice(0, rafQueue.length);
    for (const cb of q) {
      try { cb(performance.now()); } catch (e) { err = e; break; }
    }
    // modules that use kit.loop bypass global rAF in this harness; call them directly
    for (const fn of kit._loops) {
      if (err) break;
      try { fn(0.016); } catch (e) { err = e; break; }
    }
    if (err) break;
  }
  if (err) {
    console.log(`DRAW FAIL [${m.id}] ${err.message}`);
    console.log(String(err.stack).split('\n').slice(1, 4).join('\n'));
    fail++;
  } else {
    pass++;
  }
}

console.log(`\nmounted+drew ok: ${pass}   failed: ${fail}   total: ${REGISTRY.length}`);
