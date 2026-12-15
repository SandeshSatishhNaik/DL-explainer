// ---------- small DOM toolkit ----------
export function h(tag, props = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'html') el.innerHTML = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2).toLowerCase(), v);
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else el.setAttribute(k, v);
  }
  for (const kid of kids.flat()) {
    if (kid == null || kid === false) continue;
    el.appendChild(
      (typeof kid === 'string' || typeof kid === 'number')
        ? document.createTextNode(String(kid))
        : kid
    );
  }
  return el;
}

export function group(title, ...children) {
  return h('div', { class: 'panel' },
    h('div', { class: 'panel-head' }, h('span', { html: title })),
    h('div', { class: 'panel-body' }, ...children)
  );
}

export function slider(o) {
  const fmt = o.format || ((v) => v);
  const out = h('output', {}, fmt(o.value));
  const input = h('input', {
    type: 'range', min: o.min, max: o.max, step: o.step ?? 1, value: o.value,
  });
  const field = h('div', { class: 'field' },
    h('div', { class: 'field-top' }, h('label', { html: o.label }), out),
    input
  );
  input.addEventListener('input', () => {
    const v = parseFloat(input.value);
    out.textContent = fmt(v);
    o.onInput && o.onInput(v);
  });
  return {
    el: field, input,
    get value() { return parseFloat(input.value); },
    set(v) { input.value = v; out.textContent = fmt(v); },
  };
}

export function select(o) {
  const sel = h('select');
  for (const opt of o.options) {
    const value = typeof opt === 'string' ? opt : opt.value;
    const label = typeof opt === 'string' ? opt : opt.label;
    sel.appendChild(h('option', { value }, label));
  }
  sel.value = String(o.value ?? (typeof o.options[0] === 'string' ? o.options[0] : o.options[0].value));
  sel.addEventListener('change', () => o.onChange && o.onChange(sel.value));
  const field = h('div', { class: 'field' },
    o.label ? h('label', { html: o.label }) : null, sel);
  return { el: field, select: sel, get value() { return sel.value; }, set(v) { sel.value = String(v); } };
}

export function segmented(o) {
  const buttons = [];
  const wrap = h('div', { class: 'seg' });
  let current = o.value ?? o.options[0].value;
  o.options.forEach((opt) => {
    const b = h('button', {
      class: opt.value === current ? 'on' : '',
      type: 'button',
      title: opt.hint || '',
      onclick: () => {
        current = opt.value;
        buttons.forEach((x) => x.el.classList.toggle('on', x.opt.value === current));
        o.onChange && o.onChange(current);
      },
    }, opt.label);
    buttons.push({ el: b, opt });
    wrap.appendChild(b);
  });
  const el = h('div', { class: 'field' }, o.label ? h('label', { html: o.label }) : null, wrap);
  return { el, wrap, get value() { return current; }, set(v) { current = v; buttons.forEach(x => x.el.classList.toggle('on', x.opt.value === v)); } };
}

export function toggle(o) {
  const input = h('input', { type: 'checkbox' });
  input.checked = !!o.value;
  input.addEventListener('change', () => o.onChange && o.onChange(input.checked));
  const el = h('label', { class: 'switch' }, input, h('span', { class: 'track' }), h('span', { class: 'lbl', html: o.label }));
  return { el, input, get value() { return input.checked; }, set(v) { input.checked = v; } };
}

export function button(o) {
  const b = h('button', { class: 'btn ' + (o.variant || 'ghost') + ' ' + (o.size || 'sm') + (o.wide ? ' wide' : ''), type: 'button', title: o.title || '' }, o.label);
  b.addEventListener('click', () => o.onClick && o.onClick());
  return { el: b, btn: b };
}

export function reads(rows) {
  const wrap = h('div', { class: 'reads' });
  const refs = {};
  for (const r of rows) {
    const b = h('b', { class: r.tone || '' }, r.value ?? '—');
    wrap.appendChild(h('div', { class: 'read' }, h('span', { html: r.label }), b));
    refs[r.key || r.label] = b;
  }
  return {
    el: wrap,
    set(key, val) { if (refs[key]) refs[key].textContent = val; },
    refs,
  };
}

export function kpis(rows) {
  const wrap = h('div', { class: 'kpis' });
  const refs = {};
  for (const r of rows) {
    const b = h('b', { class: r.tone || '' }, r.value ?? '—');
    wrap.appendChild(h('div', { class: 'kpi' }, h('i', { html: r.label }), b));
    refs[r.key || r.label] = b;
  }
  return { el: wrap, set(k, v) { if (refs[k]) refs[k].textContent = v; }, refs };
}

export function table(headers, rows, opts = {}) {
  const t = h('table', { class: 'tbl' });
  if (headers) t.appendChild(h('thead', {}, h('tr', {}, ...headers.map(x => h('th', { html: x })))));
  t.appendChild(h('tbody', {}, ...rows.map(r => h('tr', {}, ...r.map(c => h('td', { html: String(c) }))))));
  return t;
}

export function code(src) {
  return h('pre', { class: 'code', html: highlight(src) });
}

export function highlight(src) {
  const esc = (t) => t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const plain = (t) => esc(t)
    .replace(/\b(import|from|def|class|return|for|while|in|if|else|elif|with|as|and|or|not|lambda|None|True|False)\b/g, '<span class="kw">$1</span>')
    .replace(/\b(\d+\.?\d*(?:e-?\d+)?)\b/g, '<span class="nm">$1</span>');
  const re = /(#[^\n]*)|('[^'\n]*'|"[^"\n]*")/g;
  let out = '', last = 0, m;
  while ((m = re.exec(src))) {
    out += plain(src.slice(last, m.index));
    out += m[1]
      ? '<span class="cm">' + esc(m[0]) + '</span>'
      : '<span class="st">' + esc(m[0]) + '</span>';
    last = m.index + m[0].length;
  }
  out += plain(src.slice(last));
  return out;
}

export function formula(html) { return h('div', { class: 'formula', html }); }
export function callout(html, kind) { return h('div', { class: 'callout' + (kind === 'warn' ? ' warn' : ''), html }); }
export function ul(items) { return h('ul', {}, ...items.map(i => h('li', { html: i }))); }

export function legend(items) {
  return h('div', { class: 'legend' }, ...items.map(i => h('span', {}, h('i', { style: { background: i.color } }), i.label)));
}

export function tabs(items, onChange, initial = 0) {
  const bar = h('div', { class: 'tabs' });
  let idx = initial;
  const bg = items.map((it, i) => {
    const b = h('button', { class: i === idx ? 'on' : '', type: 'button' }, it.label);
    b.addEventListener('click', () => {
      idx = i; bg.forEach((x, j) => x.classList.toggle('on', j === i)); onChange(it.value ?? i);
    });
    bar.appendChild(b);
    return b;
  });
  return { el: bar, get index() { return idx; }, set(i) { idx = i; bg.forEach((x, j) => x.classList.toggle('on', j === i)); } };
}

export const ui = { h, group, slider, select, segmented, toggle, button, reads, kpis, table, code, formula, callout, ul, legend, tabs };
