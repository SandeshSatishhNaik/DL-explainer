import { REGISTRY, UNITS, byId } from './registry.js';
import { h, ui } from './core/ui.js';
import * as math from './core/math.js';
import * as canvas from './core/canvas.js';
import * as viz3d from './core/viz3d.js';
import { section, proseBlock, twoCol } from './core/scaffold.js';

const $ = (s, r = document) => r.querySelector(s);
const docEl = $('#doc');
const navEl = $('#nav');
const scrollEl = $('#scroll');
const searchEl = $('#search');
const progTxt = $('#progTxt');
const progBar = $('#progBar');
const doneBtn = $('#btnDone');

const DONE_KEY = 'dl-atlas-done';
const done = new Set(JSON.parse(localStorage.getItem(DONE_KEY) || '[]'));

let loops = [];
let cleanupFns = [];
let currentId = null;

// ---------- animation registry (auto-cleaned per route) ----------
function loop(fn) {
  let raf = 0, last = performance.now(), alive = true;
  const tick = (now) => {
    if (!alive) return;
    const dt = Math.min(64, now - last) / 1000;
    last = now;
    try { fn(dt, now / 1000); } catch (e) { console.error(e); alive = false; return; }
    raf = requestAnimationFrame(tick);
  };
  raf = requestAnimationFrame(tick);
  const handle = { stop() { alive = false; cancelAnimationFrame(raf); } };
  loops.push(handle);
  return handle;
}
function onCleanup(fn) { cleanupFns.push(fn); }

const kit = { ui, math, canvas, viz3d, loop, onCleanup, section, proseBlock, twoCol, bg: canvas.bg };

// ---------- sidebar ----------
function renderNav(filter = '') {
  const f = filter.trim().toLowerCase();
  navEl.innerHTML = '';
  for (const unit of UNITS) {
    const mods = REGISTRY.filter((m) => m.unit === unit.id &&
      (!f || m.title.toLowerCase().includes(f) || m.tags.join(' ').toLowerCase().includes(f) || m.id.includes(f)));
    if (!mods.length) continue;
    const items = h('div', { class: 'nav-items' });
    mods.forEach((m) => {
      const idx = REGISTRY.indexOf(m) + 1;
      const item = h('button', {
        class: 'nav-item' + (m.id === currentId ? ' active' : ''),
        'data-id': m.id,
        'data-done': done.has(m.id) ? '1' : '0',
        onclick: () => { location.hash = '#/' + m.id; if (window.innerWidth <= 1080) $('#rail').classList.remove('open'); },
      },
        h('span', { class: 'num' }, String(idx).padStart(2, '0')),
        h('span', { class: 't' }, m.title),
        h('span', { class: 'dot' })
      );
      items.appendChild(item);
    });
    const head = h('button', { class: 'nav-unit-head', onclick: (e) => {
      e.currentTarget.parentElement.classList.toggle('closed');
    } },
      h('span', { class: 'car' }, '▾'),
      h('span', {}, 'Unit ' + unit.id + ' — ' + unit.name)
    );
    navEl.appendChild(h('div', { class: 'nav-unit' + (f ? '' : '') }, head, items));
  }
  if (!navEl.children.length) {
    navEl.appendChild(h('div', { style: { padding: '16px', fontSize: '12px', color: '#596375' } }, 'No match.'));
  }
}

function updateProgress() {
  progTxt.textContent = `${done.size} / ${REGISTRY.length}`;
  progBar.style.width = ((done.size / REGISTRY.length) * 100).toFixed(1) + '%';
}
function saveDone() { localStorage.setItem(DONE_KEY, JSON.stringify([...done])); }

// ---------- content ----------
function head(m, idx) {
  return h('div', { class: 'mod-head' },
    h('div', { class: 'mod-kicker' },
      h('span', { class: 'tag acid' }, 'Unit ' + m.unit),
      h('span', { class: 'tag' }, 'Module ' + String(idx).padStart(2, '0')),
      ...m.tags.slice(0, 2).map((t) => h('span', { class: 'tag' }, t)),
      m.exam.length ? h('span', { class: 'exam-tag' }, 'exam ', h('b', {}, m.exam.join(' · '))) : h('span', { class: 'exam-tag' }, 'gap-filler ', h('b', {}, 'read this'))
    ),
    h('h1', { class: 'mod-title' }, m.title),
    h('p', { class: 'mod-blurb' }, m.blurb)
  );
}

function overview() {
  currentId = null;
  document.title = 'Deep Learning Atlas';
  $('#crumbs').innerHTML = `<b>Overview</b><i>/</i>${REGISTRY.length} interactive modules`;
  docEl.innerHTML = '';
  docEl.appendChild(h('div', { class: 'mod-head' },
    h('div', { class: 'mod-kicker' },
      h('span', { class: 'tag acid' }, 'Interactive'),
      h('span', { class: 'tag' }, '6 units'),
      h('span', { class: 'tag' }, REGISTRY.length + ' modules')
    ),
    h('h1', { class: 'mod-title' }, 'Every model, ', h('span', { class: 'accent' }, 'actually running.')),
    h('p', { class: 'mod-blurb' },
      'Not animations — computations. Every module below executes the real arithmetic: real convolutions, real gradients, real softmax, real optimizers. Change a parameter and the mathematics changes with it. Pick anything from the left, or start with a suggestion.')
  ));

  docEl.appendChild(h('h3', { class: 'prose', style: { margin: '26px 0 0' } }, 'Start here'));
  const picks = ['mlp', 'gradient-descent', 'cnn3d', 'attention'];
  const cards = h('div', { class: 'cards' });
  picks.forEach((id) => {
    const m = byId(id);
    cards.appendChild(h('div', { class: 'card', onclick: () => { location.hash = '#/' + m.id; } },
      h('div', { class: 'cn' }, 'Unit ' + m.unit),
      h('h4', {}, m.title),
      h('p', {}, m.blurb)
    ));
  });
  docEl.appendChild(cards);

  for (const unit of UNITS) {
    const mods = REGISTRY.filter((m) => m.unit === unit.id);
    docEl.appendChild(h('h3', { class: 'prose', style: { margin: '34px 0 0' } }, `Unit ${unit.id} — ${unit.name}`));
    const c = h('div', { class: 'cards' });
    mods.forEach((m) => {
      c.appendChild(h('div', { class: 'card', onclick: () => { location.hash = '#/' + m.id; } },
        h('div', { class: 'cn' }, m.tags[0] || ''),
        h('h4', {}, m.title),
        h('p', {}, m.blurb)
      ));
    });
    docEl.appendChild(c);
  }
}

async function open(id) {
  const m = byId(id);
  if (!m) { location.hash = '#/'; return; }

  // teardown
  loops.forEach((l) => l.stop());
  loops = [];
  cleanupFns.forEach((f) => { try { f(); } catch (e) { console.error(e); } });
  cleanupFns = [];

  currentId = m.id;
  const idx = REGISTRY.indexOf(m) + 1;
  document.title = m.title + ' — Deep Learning Atlas';
  $('#crumbs').innerHTML = `<b>Unit ${m.unit}</b><i>/</i>${m.title}`;
  doneBtn.textContent = done.has(m.id) ? 'Reviewed ✓' : 'Mark reviewed';
  doneBtn.classList.toggle('ghost', done.has(m.id));

  docEl.innerHTML = '';
  docEl.appendChild(head(m, idx));
  const host = h('div');
  docEl.appendChild(host);

  renderNav(searchEl.value);
  scrollEl.scrollTop = 0;

  try {
    const mod = await import(`./modules/${m.id}.js`);
    if (currentId !== m.id) return;
    const ret = mod.default.mount(host, kit);
    if (typeof ret === 'function') cleanupFns.push(ret);
    // Wide tables scroll inside their own box instead of widening the whole page.
    host.querySelectorAll('table.tbl').forEach((t) => {
      if (t.parentElement && t.parentElement.classList.contains('tbl-wrap')) return;
      const w = document.createElement('div');
      w.className = 'tbl-wrap';
      t.parentNode.insertBefore(w, t);
      w.appendChild(t);
    });
  } catch (err) {
    console.error(err);
    host.appendChild(h('div', { class: 'callout warn' },
      `<b>This module failed to load.</b><br>${String(err && err.message || err)}`));
  }
}

// ---------- routing ----------
function route() {
  const id = (location.hash || '').replace(/^#\/?/, '');
  if (!id) { overview(); renderNav(searchEl.value); return; }
  open(id);
}
window.addEventListener('hashchange', route);

// ---------- topbar ----------
$('#btnPrev').addEventListener('click', () => {
  const i = Math.max(0, REGISTRY.findIndex((m) => m.id === currentId));
  const p = REGISTRY[(i - 1 + REGISTRY.length) % REGISTRY.length];
  location.hash = '#/' + p.id;
});
$('#btnNext').addEventListener('click', () => {
  const i = REGISTRY.findIndex((m) => m.id === currentId);
  const n = REGISTRY[((i < 0 ? 0 : i + 1)) % REGISTRY.length];
  location.hash = '#/' + n.id;
});
doneBtn.addEventListener('click', () => {
  if (!currentId) return;
  if (done.has(currentId)) { done.delete(currentId); doneBtn.textContent = 'Mark reviewed'; doneBtn.classList.add('ghost'); }
  else { done.add(currentId); doneBtn.textContent = 'Reviewed ✓'; doneBtn.classList.remove('ghost'); }
  saveDone(); updateProgress(); renderNav(searchEl.value);
});

// ---------- search + sidebar toggle ----------
let st;
searchEl.addEventListener('input', () => { clearTimeout(st); st = setTimeout(() => renderNav(searchEl.value), 90); });
document.addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
    e.preventDefault(); searchEl.focus(); searchEl.select();
  }
  if (e.key === 'Escape' && document.activeElement === searchEl) { searchEl.blur(); searchEl.value = ''; renderNav(''); }
});
const rail = $('#rail');
const scrim = h('div', { class: 'rail-scrim', onclick: () => rail.classList.remove('open') });
rail.after(scrim);
$('#railToggle').addEventListener('click', () => rail.classList.remove('open'));
$('#railOpen').addEventListener('click', () => rail.classList.add('open'));

// ---------- boot ----------
updateProgress();
route();
setTimeout(() => $('#boot').classList.add('gone'), 260);
