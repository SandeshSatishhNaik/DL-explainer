import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { clamp, fmt, fmtInt } from '../core/math.js';
import { text, rr } from '../core/canvas.js';

const TYPES = {
  conv: { name: 'Conv2D', color: '#5ee0ff' },
  dense: { name: 'Dense', color: '#c9f24d' },
  maxpool: { name: 'MaxPool', color: '#ff9d5c' },
  avgpool: { name: 'AvgPool', color: '#a78bfa' },
};
const inStr = (s) => `${s.h}×${s.w}×${s.c}`;
const shapeStr = (o, kind) => kind === 'dense' ? `[${o.c}]` : `${o.h}×${o.w}×${o.c}`;
const fnum = (n) => n < 1e6 ? fmtInt(n) : fmt(n);
const cfgText = (cfg, kind) => kind === 'conv'
  ? `k ${cfg.k}×${cfg.k} · ${cfg.filters} filters · stride ${cfg.stride} · pad ${cfg.pad}`
  : kind === 'dense' ? `${cfg.units} units` : `window ${cfg.pool}×${cfg.pool} · stride ${cfg.pool}`;
function fmtBytes(b) {
  if (b >= 1e9) return (b / 1e9).toFixed(1) + ' GB';
  if (b >= 1e6) return (b / 1e6).toFixed(1) + ' MB';
  if (b >= 1e3) return (b / 1e3).toFixed(1) + ' KB';
  return Math.round(b) + ' B';
}

// real arithmetic for one layer
function computeLayer(cfg, inp) {
  const inFlat = inp.h * inp.w * inp.c;
  if (cfg.type === 'conv') {
    const { k, filters: cout, stride: s, pad: p } = cfg;
    const rawH = Math.floor((inp.h + 2 * p - k) / s) + 1, rawW = Math.floor((inp.w + 2 * p - k) / s) + 1;
    const oh = Math.max(1, rawH), ow = Math.max(1, rawW);
    return { out: { h: oh, w: ow, c: cout }, params: k * k * inp.c * cout + cout, macs: oh * ow * cout * k * k * inp.c, inp, inFlat, oh, ow, rawBad: rawH < 1 || rawW < 1 };
  }
  if (cfg.type === 'dense') {
    const u = cfg.units;
    return { out: { h: 1, w: 1, c: u }, params: inFlat * u + u, macs: inFlat * u, inp, inFlat, rawBad: false };
  }
  const k = cfg.pool, s = k;
  const rawH = Math.floor((inp.h - k) / s) + 1, rawW = Math.floor((inp.w - k) / s) + 1;
  const oh = Math.max(1, rawH), ow = Math.max(1, rawW);
  return { out: { h: oh, w: ow, c: inp.c }, params: 0, macs: 0, inp, inFlat, oh, ow, rawBad: rawH < 1 || rawW < 1 };
}

const CONV = (filters) => ({ type: 'conv', k: 3, filters, stride: 1, pad: 1, units: 128, pool: 2 });
const POOL = () => ({ type: 'maxpool', k: 3, filters: 32, stride: 1, pad: 1, units: 128, pool: 2 });
const DENSE = (units) => ({ type: 'dense', k: 3, filters: 32, stride: 1, pad: 1, units, pool: 2 });

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = {
      inH: 32, inW: 32, inC: 3, sel: -1,
      cfg: { type: 'conv', k: 3, filters: 32, stride: 1, pad: 1, units: 128, pool: 2 },
      draft: { type: 'conv', k: 3, filters: 32, stride: 1, pad: 1, units: 128, pool: 2 },
      layers: [CONV(16), POOL(), CONV(32), POOL(), DENSE(128), DENSE(10)].map(cfg => ({ cfg })),
    };

    // KPI row above the canvas
    const kp = ui.kpis([
      { key: 'params', label: 'total params', tone: 'acid' },
      { key: 'macs', label: 'total MACs', tone: 'plasma' },
      { key: 'flops', label: 'total FLOPs', tone: 'ember' },
      { key: 'shape', label: 'output shape', tone: 'mint' },
    ]);
    kp.el.style.marginBottom = '10px';
    s.main.insertBefore(kp.el, s.stage.el);

    // live formulas below the canvas
    const formulaTitle = ui.h('div', { style: { fontSize: '10px', letterSpacing: '.9px', textTransform: 'uppercase', color: '#596375', fontWeight: '650', marginBottom: '8px' } });
    const formulaEl = ui.formula('');
    formulaEl.style.margin = '0';
    s.main.appendChild(ui.h('div', { style: { marginTop: '14px' } }, formulaTitle, formulaEl));

    const reads = ui.reads([
      { key: 'layers', label: 'layers in stack', tone: '' },
      { key: 'params', label: 'total params', tone: 'acid' },
      { key: 'macs', label: 'total MACs', tone: 'plasma' },
      { key: 'flops', label: 'total FLOPs (2 × MACs)', tone: 'ember' },
      { key: 'shape', label: 'output shape', tone: '' },
      { key: 'mem', label: 'weights @ FP32 (4 B)', tone: '' },
    ]);
    const editorHost = ui.h('div', { style: { display: 'flex', flexDirection: 'column', gap: '13px' } });
    const actionsHost = ui.h('div', { style: { display: 'flex', gap: '8px', flexWrap: 'wrap' } });
    s.side.append(
      ui.group('Layer editor', editorHost, actionsHost),
      ui.group('Stack totals', reads.el, ui.h('p', { style: { fontSize: '11px', color: '#596375', margin: 0, lineHeight: '1.55' }, html: 'Click any block in the stack to edit it live or delete it. The dashed block is the layer the sliders will add next.' })),
    );

    function rebuild() {
      let inp = { h: st.inH, w: st.inW, c: st.inC };
      st.layers.forEach((L, i) => {
        if (i === st.sel) L.cfg = { ...st.cfg };
        const r = computeLayer(L.cfg, inp);
        Object.assign(L, r);
        inp = L.out;
      });
      return inp;
    }
    function preview() {
      const inp = st.layers.length ? st.layers[st.layers.length - 1].out : { h: st.inH, w: st.inW, c: st.inC };
      return computeLayer(st.cfg, inp);
    }

    function formulaHTML(L) {
      const cfg = L.cfg, inp = L.inp, v = (n) => `<span class="v">${n < 1e12 ? fmtInt(n) : fmt(n)}</span>`, lbl = (x) => `<span class="lbl">${x}</span>`;
      const lines = [], flat = inp.h * inp.w * inp.c, kind = cfg.type;
      if (kind === 'conv') {
        lines.push(`${lbl('shape')} H_out = ⌊(${inp.h} + 2·${cfg.pad} − ${cfg.k}) / ${cfg.stride}⌋ + 1 = ${v(L.oh)}, W_out = ⌊(${inp.w} + 2·${cfg.pad} − ${cfg.k}) / ${cfg.stride}⌋ + 1 = ${v(L.ow)} → ${shapeStr(L.out, 'conv')}${L.rawBad ? ' <span style="color:#ff6b8a">(kernel &gt; padded input → clamped to 1)</span>' : ''}`);
        lines.push(`${lbl('params')} k·k·Cin·Cout + Cout = ${cfg.k}·${cfg.k}·${inp.c}·${cfg.filters} + ${cfg.filters} = ${v(L.params)}`);
        lines.push(`${lbl('MACs')} H_out·W_out·Cout·k·k·Cin = ${L.oh}·${L.ow}·${cfg.filters}·${cfg.k}·${cfg.k}·${inp.c} = ${v(L.macs)}`);
        lines.push(`${lbl('FLOPs')} 2 × MACs = 2 × ${fnum(L.macs)} = ${v(2 * L.macs)}`);
      } else if (kind === 'dense') {
        lines.push(`${lbl('flatten')} Cin = H·W·C = ${inp.h}·${inp.w}·${inp.c} = ${v(flat)} → output ${shapeStr(L.out, 'dense')}`);
        lines.push(`${lbl('params')} Cin·Cout + Cout = ${flat}·${cfg.units} + ${cfg.units} = ${v(L.params)}`);
        lines.push(`${lbl('MACs')} Cin·Cout = ${flat}·${cfg.units} = ${v(L.macs)}`);
        lines.push(`${lbl('FLOPs')} 2 × MACs = 2 × ${fnum(L.macs)} = ${v(2 * L.macs)}`);
      } else {
        lines.push(`${lbl('shape')} H_out = ⌊(${inp.h} − ${cfg.pool}) / ${cfg.pool}⌋ + 1 = ${v(L.oh)}, W_out = ⌊(${inp.w} − ${cfg.pool}) / ${cfg.pool}⌋ + 1 = ${v(L.ow)} → ${shapeStr(L.out, kind)}`);
        lines.push(`${lbl('params')} ${v(0)} — pooling has no learnable weights &nbsp;·&nbsp; ${lbl('MACs')} ${v(0)} — no multiply-adds, only ${kind === 'maxpool' ? 'max' : 'average'} comparisons`);
      }
      return lines.map(l => `<div>${l}</div>`).join('');
    }

    function refresh() {
      rebuild();
      let tP = 0, tM = 0;
      st.layers.forEach(L => { tP += L.params; tM += L.macs; });
      const n = st.layers.length;
      const last = n ? st.layers[n - 1] : null;
      const fShape = last ? shapeStr(last.out, last.cfg.type) : inStr({ h: st.inH, w: st.inW, c: st.inC });
      kp.set('params', fmt(tP)); kp.set('macs', fmt(tM)); kp.set('flops', fmt(2 * tM)); kp.set('shape', fShape);
      reads.set('layers', String(n));
      reads.set('params', tP < 1e9 ? fmtInt(tP) : fmt(tP));
      reads.set('macs', tM < 1e9 ? fmtInt(tM) : fmt(tM));
      reads.set('flops', (2 * tM) < 1e9 ? fmtInt(2 * tM) : fmt(2 * tM));
      reads.set('shape', fShape);
      reads.set('mem', fmtBytes(tP * 4));

      let L, title;
      if (st.sel >= 0) { L = st.layers[st.sel]; title = `Live arithmetic — L${st.sel + 1} · ${TYPES[L.cfg.type].name}`; }
      else if (n) { L = st.layers[n - 1]; title = `Live arithmetic — L${n} · ${TYPES[L.cfg.type].name}`; }
      else { L = { cfg: { ...st.cfg }, ...preview() }; title = `Live arithmetic — next layer · ${TYPES[st.cfg.type].name} (preview)`; }
      formulaTitle.textContent = title;
      formulaEl.innerHTML = formulaHTML(L)
        + `<div><span class="lbl">Σ stack</span> &nbsp;params = <span class="v">${tP < 1e12 ? fmtInt(tP) : fmt(tP)}</span> &nbsp;·&nbsp; MACs = <span class="v">${tM < 1e12 ? fmtInt(tM) : fmt(tM)}</span> &nbsp;·&nbsp; FLOPs = 2 × MACs = <span class="v">${(2 * tM) < 1e12 ? fmtInt(2 * tM) : fmt(2 * tM)}</span></div>`;
    }

    // ---------- editor ----------
    function renderEditor() {
      editorHost.innerHTML = ''; actionsHost.innerHTML = '';
      const n = st.layers.length, editing = st.sel >= 0;
      const firstLayerMode = st.sel === 0 || (st.sel === -1 && n === 0);
      const inp = editing ? st.layers[st.sel].inp : (n ? st.layers[n - 1].out : { h: st.inH, w: st.inW, c: st.inC });
      editorHost.appendChild(ui.h('div', { style: { fontSize: '11px', color: '#828d9f', lineHeight: '1.5' } },
        ui.h('b', { style: { color: editing ? '#c9f24d' : '#e9edf5', fontWeight: '600' } }, editing ? `Editing L${st.sel + 1}` : 'New layer'),
        ' · ', firstLayerMode ? 'input image (set below)' : `input ${inStr(inp)} from L${editing ? st.sel : n}`,
      ));
      if (firstLayerMode) {
        editorHost.appendChild(ui.h('div', { style: { display: 'flex', flexDirection: 'column', gap: '13px' } },
          ui.slider({ label: 'input height H', min: 8, max: 64, step: 1, value: st.inH, format: v => v + ' px', onInput: v => { st.inH = v; refresh(); } }).el,
          ui.slider({ label: 'input width W', min: 8, max: 64, step: 1, value: st.inW, format: v => v + ' px', onInput: v => { st.inW = v; refresh(); } }).el,
          ui.slider({ label: 'input channels C', min: 1, max: 64, step: 1, value: st.inC, format: v => v + ' ch', onInput: v => { st.inC = v; refresh(); } }).el,
        ));
      }
      editorHost.appendChild(ui.segmented({
        label: 'layer type', value: st.cfg.type,
        options: Object.keys(TYPES).map(k => ({ value: k, label: TYPES[k].name })),
        onChange: (v) => { st.cfg.type = v; if (st.sel >= 0) st.layers[st.sel].cfg = { ...st.cfg }; renderEditor(); refresh(); },
      }).el);
      const add = (key, o) => editorHost.appendChild(ui.slider({ ...o, value: st.cfg[key], onInput: v => { st.cfg[key] = v; refresh(); } }).el);
      if (st.cfg.type === 'conv') {
        add('k', { label: 'kernel size k', min: 1, max: 7, step: 2, format: v => `${v}×${v}` });
        add('filters', { label: 'filters (Cout)', min: 1, max: 256, step: 1, format: v => String(v) });
        add('stride', { label: 'stride s', min: 1, max: 2, step: 1, format: v => String(v) });
        add('pad', { label: 'padding p', min: 0, max: 3, step: 1, format: v => String(v) });
      } else if (st.cfg.type === 'dense') {
        add('units', { label: 'units (Cout)', min: 1, max: 1024, step: 1, format: v => String(v) });
      } else {
        add('pool', { label: 'pool size k (stride = k)', min: 2, max: 4, step: 1, format: v => `${v}×${v}` });
      }
      if (editing) {
        actionsHost.append(
          ui.button({ label: `Delete L${st.sel + 1}`, variant: 'ghost', onClick: deleteSelected }).el,
          ui.button({ label: 'Done editing', variant: '', onClick: deselect }).el,
        );
      } else {
        const addB = ui.button({ label: '＋ Add layer', variant: '', onClick: addLayer });
        if (n >= 24) { addB.btn.disabled = true; addB.btn.title = 'Stack is full (24 layers max)'; }
        actionsHost.append(addB.el, ui.button({ label: 'Reset stack', variant: 'ghost', onClick: resetStack }).el);
      }
    }
    function selectLayer(i) {
      if (st.sel === i) return;
      if (st.sel === -1) st.draft = { ...st.cfg };
      st.sel = i; st.cfg = { ...st.layers[i].cfg };
      rebuild(); renderEditor(); refresh();
    }
    function deselect() {
      if (st.sel < 0) return;
      st.sel = -1; st.cfg = { ...st.draft };
      renderEditor(); refresh();
    }
    function addLayer() {
      if (st.sel >= 0 || st.layers.length >= 24) return;
      st.layers.push({ cfg: { ...st.cfg } });
      st.draft = { ...st.cfg };
      rebuild(); renderEditor(); refresh();
    }
    function deleteSelected() {
      if (st.sel < 0) return;
      st.layers.splice(st.sel, 1);
      st.sel = -1; st.cfg = { ...st.draft };
      rebuild(); renderEditor(); refresh();
    }
    function resetStack() {
      st.layers = []; st.sel = -1; st.cfg = { ...st.draft };
      rebuild(); renderEditor(); refresh();
    }

    // ---------- canvas ----------
    let hit = [];
    s.canvas.addEventListener('click', (e) => {
      const r = s.canvas.getBoundingClientRect();
      const mx = (e.clientX - r.left) * (s.w / Math.max(1, r.width));
      const my = (e.clientY - r.top) * (s.h / Math.max(1, r.height));
      for (const b of hit) {
        if (mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h) { selectLayer(b.i); return; }
      }
    });

    function draw() {
      const { ctx, w: W, h: H } = s;
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }
      const layers = st.layers, n = layers.length, showGhost = st.sel === -1;
      const total = n + (showGhost ? 1 : 0);

      // top line: input shape + legend
      text(ctx, 'input ' + inStr({ h: st.inH, w: st.inW, c: st.inC }), 18, 16, { size: 10.5, mono: true, color: '#828d9f' });
      ctx.save(); ctx.font = '10px ui-sans-serif,system-ui,sans-serif';
      const items = Object.keys(TYPES).map(k => ({ l: TYPES[k].name, c: TYPES[k].color }));
      const ws = items.map(it => 12 + ctx.measureText(it.l).width);
      ctx.restore();
      const narrow = W < 560;
      let lx = narrow ? 18 : W - 18;
      for (let i = 0; i < items.length; i++) {
        const k = narrow ? i : items.length - 1 - i;
        if (narrow) {
          ctx.save(); ctx.fillStyle = items[k].c; rr(ctx, lx, 25.5, 7, 7, 2); ctx.fill(); ctx.restore();
          text(ctx, items[k].l, lx + 11, 33, { size: 10, color: '#828d9f' });
          lx += ws[k] + 13;
        } else {
          lx -= ws[k];
          ctx.save(); ctx.fillStyle = items[k].c; rr(ctx, lx, 8.5, 7, 7, 2); ctx.fill(); ctx.restore();
          text(ctx, items[k].l, lx + 11, 16, { size: 10, color: '#828d9f' });
          lx -= 13;
        }
      }

      // comparison strip geometry (bottom)
      const compact = H < 420, compH = compact ? 70 : 84, compY = H - compH - 4;
      ctx.save(); ctx.strokeStyle = '#161b24'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(18, compY + .5); ctx.lineTo(W - 18, compY + .5); ctx.stroke(); ctx.restore();

      // layer blocks
      const topY = narrow ? 44 : 28, bottomLimit = compY - 8, avail = bottomLimit - topY;
      hit = [];
      if (total === 0) {
        text(ctx, 'Stack is empty — press "＋ Add layer" to append the previewed layer.', W / 2, (topY + bottomLimit) / 2, { size: 11.5, color: '#596375', align: 'center' });
      } else {
        let gap = total > 6 ? 6 : 9;
        let bh = (avail - gap * (total - 1)) / total;
        if (bh < 36) { bh = 36; gap = 5; }
        bh = Math.min(bh, 86);
        const maxVis = Math.max(1, Math.floor((avail + gap) / (bh + gap)));
        let start = 0;
        if (total > maxVis) {
          const anchor = showGhost ? total - 1 : (st.sel >= 0 ? st.sel : total - 1);
          start = clamp(anchor - maxVis + 1, 0, total - maxVis);
        }
        const end = Math.min(total, start + maxVis), shown = end - start;
        const y0 = topY + Math.max(0, (avail - (shown * bh + (shown - 1) * gap)) / 2);
        if (start > 0) text(ctx, `▲ ${start} more layer${start > 1 ? 's' : ''} above`, W - 20, topY - (narrow ? 4 : 1), { size: 9.5, mono: true, color: '#596375', align: 'right' });
        if (end < total) text(ctx, `▼ ${total - end} more below`, W - 20, compY - 2, { size: 9.5, mono: true, color: '#596375', align: 'right' });

        let pv = null;
        for (let idx = start; idx < end; idx++) {
          const y = y0 + (idx - start) * (bh + gap), isGhost = idx >= n, x = 18, w = W - 36;
          let cfg, out, params, macs, kind;
          if (isGhost) { pv = pv || preview(); cfg = st.cfg; ({ out, params, macs } = pv); kind = cfg.type; }
          else { const L = layers[idx]; cfg = L.cfg; ({ out, params, macs } = L); kind = cfg.type; }
          const selected = !isGhost && idx === st.sel, col = TYPES[kind].color, stripe = isGhost ? '#3d4a5e' : col;
          ctx.save();
          if (isGhost) ctx.setLineDash([5, 4]);
          ctx.fillStyle = selected ? '#131a12' : '#0f131a';
          rr(ctx, x, y, w, bh, 9); ctx.fill();
          ctx.strokeStyle = selected ? '#c9f24d' : isGhost ? '#283242' : '#1d2532'; ctx.lineWidth = selected ? 1.8 : 1.1;
          if (selected) { ctx.shadowColor = 'rgba(201,242,77,.35)'; ctx.shadowBlur = 14; }
          rr(ctx, x, y, w, bh, 9); ctx.stroke();
          ctx.restore();
          ctx.save(); ctx.fillStyle = stripe; ctx.globalAlpha = isGhost ? 0.75 : 0.95; rr(ctx, x, y, 4, bh, 2); ctx.fill(); ctx.restore();

          const cy1 = y + bh * 0.36 + 4, cy2 = y + bh * 0.72 + 4;
          const chipW = 30, chipH = 17, chipX = x + 12, chipY = y + bh * 0.36 - chipH / 2;
          ctx.save(); ctx.fillStyle = stripe; ctx.globalAlpha = 0.16; rr(ctx, chipX, chipY, chipW, chipH, 4); ctx.fill(); ctx.restore();
          text(ctx, isGhost ? '＋' : `L${idx + 1}`, chipX + chipW / 2, chipY + chipH / 2 + 0.5, { size: isGhost ? 12 : 9.5, mono: !isGhost, weight: 700, color: isGhost ? '#a9b4c5' : col, align: 'center', base: 'middle' });
          const tx = chipX + chipW + 9, fs = bh >= 62 ? 12.5 : 11.5;
          text(ctx, TYPES[kind].name, tx, cy1, { size: fs, weight: 700, color: isGhost ? '#828d9f' : col });
          ctx.save(); ctx.font = `700 ${fs}px ui-sans-serif,system-ui,sans-serif`; const tw = ctx.measureText(TYPES[kind].name).width; ctx.restore();
          const shp = (narrow && isGhost) ? '' : shapeStr(out, kind);
          const shapeW = shp ? shp.length * (bh >= 62 ? 8.2 : 7.4) : 0;
          const maxCfg = x + w - 12 - shapeW - 8 - (tx + tw + 8);
          text(ctx, (isGhost ? '(preview) ' : '') + cfgText(cfg, kind), tx + tw + 8, cy1, { size: fs - 1.5, color: isGhost ? '#525d6e' : '#828d9f', maxW: narrow ? Math.max(50, maxCfg) : undefined });
          if (shp) text(ctx, shp, x + w - 12, cy1, { size: bh >= 62 ? 13 : 11.5, mono: true, weight: 700, color: isGhost ? '#6c7789' : '#e9edf5', align: 'right' });
          const line2 = params === 0 && macs === 0
            ? 'no weights · 0 MACs · 0 FLOPs'
            : `params ${fnum(params)} · MACs ${fmt(macs)} · FLOPs ${fmt(2 * macs)}`;
          text(ctx, line2, tx, cy2, { size: bh >= 62 ? 10.5 : 10, mono: true, color: isGhost ? '#4b5668' : '#828d9f' });
          if (!isGhost) hit.push({ x, y, w, h: bh, i: idx });
        }
      }

      // comparison with reference architectures (log-scaled bar length)
      const totalP = layers.reduce((a, L) => a + L.params, 0);
      text(ctx, 'parameters vs reference models', 18, compY + (compact ? 11 : 13), { size: 10, color: '#596375' });
      text(ctx, 'bar length ∝ log₁₀(params)', W - 18, compY + (compact ? 11 : 13), { size: 9.5, mono: true, color: '#3d4757', align: 'right' });
      const refs = [
        { name: 'your stack', p: totalP, disp: fmt(totalP), col: '#c9f24d' },
        { name: 'EfficientNet-B0', p: 5.3e6, disp: '5.3M', col: '#3f5666' },
        { name: 'ResNet-50', p: 25.6e6, disp: '25.6M', col: '#3f5666' },
        { name: 'VGG-16', p: 138e6, disp: '138M', col: '#3f5666' },
      ];
      const hi = Math.log10(Math.max(138e6, totalP, 1e5) * 3), lo = 4;
      const labelW = W < 700 ? 98 : 112, valW = 58;
      const bx = 18 + labelW, bw = W - 36 - labelW - valW;
      const rowsTop = compY + (compact ? 14 : 18), rh = (compH - (compact ? 14 : 18)) / 4;
      refs.forEach((rf, i) => {
        const cy = rowsTop + (i + 0.5) * rh;
        const len = clamp((Math.log10(Math.max(rf.p, 10)) - lo) / (hi - lo), 0.018, 1);
        text(ctx, rf.name, 18, cy + 3.5, { size: 10, weight: i === 0 ? 700 : 400, color: i === 0 ? '#e9edf5' : '#828d9f' });
        ctx.save();
        ctx.fillStyle = '#111620'; rr(ctx, bx, cy - 3, bw, 6, 3); ctx.fill();
        ctx.fillStyle = rf.col; rr(ctx, bx, cy - 3, Math.max(3, bw * len), 6, 3); ctx.fill();
        ctx.restore();
        text(ctx, rf.disp, W - 18, cy + 3.5, { size: 10, mono: true, color: i === 0 ? '#c9f24d' : '#828d9f', align: 'right' });
      });
    }

    refresh();
    renderEditor();
    kit.loop(draw);

    section(root, null,
      ui.formula('out = ⌊(n + 2p − k) / s⌋ + 1 &nbsp;·&nbsp; Conv params = k·k·Cin·Cout + Cout &nbsp;·&nbsp; Conv MACs = H_out·W_out·Cout·k·k·Cin<br>Dense params = Cin·Cout + Cout &nbsp;·&nbsp; Dense MACs = Cin·Cout &nbsp;·&nbsp; FLOPs = 2 × MACs'),
      ui.h('p', { html: '<strong>Parameters are weights; MACs and FLOPs are work.</strong> Parameters decide how much memory the model needs (4 bytes each in FP32); MACs (multiply–accumulate operations) decide how much arithmetic one forward pass costs. One MAC is one multiplication plus one addition, which counts as 2 FLOPs, so FLOPs = 2 × MACs. The KPI row above the canvas tracks totals for your stack in real time.' }),
      ui.h('p', { html: '<strong>Why convolutions have few parameters but many FLOPs.</strong> A 3×3 convolution with 3 input and 64 output channels has only 3·3·3·64 + 64 = 1,792 weights, because the same small kernel is reused at every spatial position. But it applies that kernel at every one of the H_out·W_out output positions for all 64 output channels, so its MACs are H_out·W_out·64·3·3·3 — the spatial size multiplies the work while leaving the parameter count untouched. A Dense layer is the opposite: every input touches every unit, so params and MACs are nearly equal (Cin·Cout each).' }),
      ui.h('p', { html: '<strong>How to do it by hand in the exam.</strong> (1) Write the output size first: ⌊(n + 2p − k)/s⌋ + 1 — with “same” padding (p = (k−1)/2, s = 1) it stays n. (2) Parameters: k·k·Cin·Cout + Cout. (3) MACs: output positions × filters × kernel weights = H_out·W_out·Cout·k·k·Cin. (4) Double MACs for FLOPs. For a Dense layer, flatten the previous output (Cin = H·W·C) and use Cin·Cout + Cout and Cin·Cout. Pooling contributes 0 to both. Add each layer to get the network totals. Try it on the default stack, then add a Conv2D with stride 2 and watch the MACs fall by roughly 4× while the params stay the same.' }),
      ui.callout('<b>Exam (Q21, Q22).</b> Be explicit about what is being counted: <b>parameters</b> = learnable weights + biases (memory), <b>MACs</b> = multiply–accumulate operations per forward pass (compute), <b>FLOPs</b> = 2 × MACs. Always show the substituted arithmetic, e.g. “params = 3·3·3·64 + 64 = 1,792”, and state the output size before computing MACs.')
    );
  },
};
