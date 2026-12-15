// ---------- shared module scaffold ----------
import { h, group } from './ui.js';
import { createStage } from './canvas.js';

export function scaffold(root, opts = {}) {
  root.innerHTML = '';
  const layout = h('div', { class: 'viz-layout' + (opts.side === false ? ' no-side' : opts.side === 'left' ? ' side-left' : '') });
  const mainCol = h('div', { class: 'viz-main' });
  const sideCol = h('div', { class: 'viz-side' });
  if (opts.side === 'left') { layout.append(sideCol, mainCol); }
  else { layout.append(mainCol, sideCol); }
  root.appendChild(layout);

  const stage = createStage(mainCol, { cls: opts.cls || 'tall', height: opts.height, foot: opts.foot });
  let side = sideCol;
  if (opts.side === false) { side = h('div'); }

  return {
    layout, main: mainCol, side, stage,
    canvas: stage.canvas, ctx: stage.ctx,
    get w() { return stage.w; }, get h() { return stage.h; },
    setHeight(px) { stage.setHeight(px); },
    dispose() { stage.dispose(); },
  };
}

// section = a titled block of explanatory prose below the viz
export function section(root, title, ...children) {
  const wrap = h('div', { class: 'prose' });
  if (title) wrap.appendChild(h('h3', {}, title));
  for (const c of children) {
    if (c == null) continue;
    if (typeof c === 'string') wrap.appendChild(h('p', { html: c }));
    else wrap.appendChild(c);
  }
  root.appendChild(wrap);
  return wrap;
}

export function proseBlock(...children) {
  const wrap = h('div', { class: 'prose' });
  for (const c of children) {
    if (c == null) continue;
    if (typeof c === 'string') wrap.appendChild(h('p', { html: c }));
    else wrap.appendChild(c);
  }
  return wrap;
}

export function twoCol(...kids) {
  return h('div', { class: 'grid-2' }, ...kids);
}
