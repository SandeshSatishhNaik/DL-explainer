import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { fmtInt, clamp } from '../core/math.js';
import { text, rr, arrow } from '../core/canvas.js';

const FAMILIES = [
  {
    id: 'mobilenet', name: 'MobileNet', color: '#c9f24d',
    idea: 'Depthwise separable convolution variants',
    context: 'Mobile and edge vision',
    params: '4.2M', flops: '0.57G',
    detail: 'Replaces every standard 3×3 convolution with a depthwise 3×3 (one spatial filter per channel) followed by a 1×1 pointwise convolution (mixes channels). The splitting cuts multiply-adds by roughly 8–9× at the same channel widths, which is why MobileNet runs on phones.',
    take: 'Use when the target is a phone, camera or microcontroller with tight compute.',
  },
  {
    id: 'squeezenet', name: 'SqueezeNet', color: '#5ee0ff',
    idea: 'Compact fire modules and fewer parameters',
    context: 'Small model storage',
    params: '1.2M', flops: '0.35G',
    detail: 'The fire module first “squeezes” channels down with 1×1 filters, then “expands” them with a mix of 1×1 and 3×3 filters. It reaches AlexNet-level accuracy with about 50× fewer parameters (1.2M vs 60M), so the model file is tiny.',
    take: 'Use when storage size matters more than raw speed; fewer weights, similar FLOPs to AlexNet.',
  },
  {
    id: 'shufflenet', name: 'ShuffleNet', color: '#a78bfa',
    idea: 'Grouped pointwise convolutions and channel shuffle',
    context: 'Mobile inference',
    params: '2.3M', flops: '0.14G',
    detail: 'Pointwise 1×1 convolutions are split into groups, which is cheap but blocks information flow between groups. A channel shuffle mixes channels from different groups after each grouped convolution so every group sees every input. This gives strong accuracy at very low FLOPs.',
    take: 'Use when pointwise convolutions dominate the FLOPs; channel shuffle restores cross-group flow.',
  },
  {
    id: 'efficientnet', name: 'EfficientNet', color: '#ff9d5c',
    idea: 'Compound scaling of depth, width and input resolution',
    context: 'Image classification across resource budgets',
    params: '5.3M (B0)', flops: '0.39G (B0)',
    detail: 'Built from MBConv blocks (inverted bottleneck + depthwise convolution + squeeze-and-excitation), then scaled with one compound coefficient φ: depth α^φ, width β^φ, resolution γ^φ with α·β²·γ² ≈ 2. One baseline design gives a clean B0–B7 ladder of accuracy and cost.',
    take: 'Use when you need to pick a model for a fixed compute budget; see the EfficientNet module for the scaling law.',
  },
];

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = { view: 'depthwise', K: 3, C: 64, M: 128, r: 4, fam: 0, t: 0 };

    const viewSel = ui.segmented({
      label: 'topic', value: 'depthwise',
      options: [
        { value: 'depthwise', label: 'Depthwise' },
        { value: 'bottleneck', label: 'Bottleneck' },
        { value: 'families', label: 'Families' },
      ],
      onChange: v => { st.view = v; syncCtls(); },
    });
    function makeSliders() {
      const k = ui.slider({ label: 'kernel size K', min: 3, max: 7, step: 2, value: st.K, format: v => v + '×' + v, onInput: v => { st.K = v; refresh(); } });
      const c = ui.slider({ label: 'input channels C', min: 8, max: 256, step: 8, value: st.C, format: v => v, onInput: v => { st.C = v; refresh(); } });
      const m = ui.slider({ label: 'output channels M', min: 8, max: 512, step: 8, value: st.M, format: v => v, onInput: v => { st.M = v; refresh(); } });
      return { k, c, m };
    }
    const sA = makeSliders(), sB = makeSliders();
    const rS = ui.slider({ label: 'bottleneck reduction r', min: 2, max: 8, step: 1, value: st.r, format: v => '÷' + v, onInput: v => { st.r = v; refresh(); } });

    const ctlDepth = ui.group('Depthwise separable convolution', sA.k.el, sA.c.el, sA.m.el);
    const ctlBottle = ui.group('Bottleneck block', sB.k.el, sB.c.el, sB.m.el, rS.el);
    const famBtns = ui.h('div', { style: { display: 'flex', flexWrap: 'wrap', gap: '6px' } });
    FAMILIES.forEach((f, i) => {
      const b = ui.button({ label: f.name, onClick: () => { st.fam = i; refresh(); } });
      famBtns.appendChild(b.el);
    });
    const ctlFam = ui.group('Architecture family', ui.h('p', { style: { fontSize: '11px', color: '#828d9f', lineHeight: '1.55', margin: '0 0 8px' }, html: 'Click a card on the canvas, or use the buttons.' }), famBtns);

    const kpis = ui.kpis([
      { key: 'std', label: 'standard', tone: '' },
      { key: 'sep', label: 'efficient', tone: 'acid' },
      { key: 'ratio', label: 'cost ratio', tone: 'plasma' },
    ]);
    const noteEl = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' } });
    const infoEl = ui.h('div', { style: { fontSize: '11.5px', color: '#828d9f', lineHeight: '1.65' } });

    const kpiGroup = ui.group('Cost per output location', kpis.el);
    s.side.append(
      ui.group('Topic', viewSel.el),
      ctlDepth, ctlBottle, ctlFam,
      kpiGroup,
      ui.group('What this means', noteEl),
      ui.group('Selected family', infoEl)
    );

    function syncCtls() {
      ctlDepth.style.display = st.view === 'depthwise' ? '' : 'none';
      ctlBottle.style.display = st.view === 'bottleneck' ? '' : 'none';
      ctlFam.style.display = st.view === 'families' ? '' : 'none';
      kpiGroup.style.display = st.view === 'families' ? 'none' : '';
      sA.k.set(st.K); sA.c.set(st.C); sA.m.set(st.M);
      sB.k.set(st.K); sB.c.set(st.C); sB.m.set(st.M); rS.set(st.r);
      refresh();
    }

    function numbers() {
      const K2 = st.K * st.K, C = st.C, M = st.M;
      const stdMacs = K2 * C * M;
      const depthMacs = K2 * C;
      const pointMacs = C * M;
      const sepMacs = depthMacs + pointMacs;
      const Cr = Math.max(1, Math.round(C / st.r));
      const redMacs = C * Cr;
      const midMacs = K2 * Cr;
      const expMacs = Cr * M;
      const botMacs = redMacs + midMacs + expMacs;
      return { stdMacs, depthMacs, pointMacs, sepMacs, redMacs, midMacs, expMacs, botMacs, Cr };
    }

    function refresh() {
      const n = numbers();
      if (st.view === 'families') {
        const f = FAMILIES[st.fam];
        infoEl.innerHTML = `<b style="color:${f.color}">${f.name}</b><br>${f.idea}<br><br><b style="color:#e9edf5">Use:</b> ${f.context}<br><b style="color:#e9edf5">Typical size:</b> ${f.params} params, ${f.flops} FLOPs<br><br>${f.detail}`;
        noteEl.innerHTML = `<b style="color:${f.color}">${f.name}.</b> ${f.take} The fastest architecture depends on the target device and software stack: fewer FLOPs does not always mean lower latency if the hardware does not support the operation well.`;
        kpis.set('std', f.params);
        kpis.set('sep', f.flops);
        kpis.set('ratio', f.name);
        return;
      }
      if (st.view === 'depthwise') {
        kpis.set('std', fmtInt(n.stdMacs));
        kpis.set('sep', fmtInt(n.sepMacs));
        kpis.set('ratio', (n.stdMacs / n.sepMacs).toFixed(1) + '×');
        noteEl.innerHTML = `A standard K×K convolution mixes space and channels in one step: <b>K²·C·M</b> = ${st.K}²·${st.C}·${st.M} = ${fmtInt(n.stdMacs)} multiply-adds per output position. A depthwise separable convolution splits the job: a depthwise K×K filter per input channel (<b>K²·C</b> = ${fmtInt(n.depthMacs)}) plus a 1×1 pointwise filter that mixes channels (<b>C·M</b> = ${fmtInt(n.pointMacs)}). Total ${fmtInt(n.sepMacs)} — <b style="color:#c9f24d">${(n.stdMacs / n.sepMacs).toFixed(1)}× fewer operations</b>. The saving grows as C and M grow, because K² is replaced by 1 in the channel-mixing term.`;
      } else {
        kpis.set('std', fmtInt(n.stdMacs));
        kpis.set('sep', fmtInt(n.botMacs));
        kpis.set('ratio', (n.stdMacs / n.botMacs).toFixed(1) + '×');
        noteEl.innerHTML = `A direct K×K convolution over C→M channels costs <b>K²·C·M</b> = ${fmtInt(n.stdMacs)} multiply-adds per position. The bottleneck first reduces C = ${st.C} channels to C/r = ${n.Cr} with a 1×1 layer (<b>C·C/r</b> = ${fmtInt(n.redMacs)}), runs the expensive K×K operation in that smaller space (<b>K²·C/r</b> = ${fmtInt(n.midMacs)}), then expands back to M with another 1×1 layer (<b>C/r·M</b> = ${fmtInt(n.expMacs)}). Total ${fmtInt(n.botMacs)} — <b style="color:#c9f24d">${(n.stdMacs / n.botMacs).toFixed(1)}× cheaper</b>. Most of the work happens in a lower-dimensional space, which is the whole point of a bottleneck.`;
      }
    }

    // ---------- drawing helpers ----------
    function box(ctx, x, y, w, h, title, lines, col, ts = 9.5, ls = 8) {
      rr(ctx, x, y, w, h, 7);
      ctx.fillStyle = '#0e1117'; ctx.fill();
      ctx.strokeStyle = col; ctx.lineWidth = 1.4; ctx.stroke();
      text(ctx, title, x + 9, y + 18, { size: ts, mono: true, color: col, weight: 650 });
      lines.forEach((ln, i) => text(ctx, ln, x + 9, y + 34 + i * 12, { size: ls, mono: true, color: '#828d9f' }));
    }

    function costBars(ctx, W, y, rows, label, maxV) {
      const bx = Math.min(180, W * 0.34), barW = W - bx - 110;
      rows.forEach((r, i) => {
        const yy = y + i * 30;
        text(ctx, r.name, 20, yy + 16, { size: 9, mono: true, color: r.col });
        rr(ctx, bx, yy, barW, 22, 5); ctx.fillStyle = '#12161d'; ctx.fill();
        rr(ctx, bx, yy, Math.max(3, (r.v / maxV) * barW), 22, 5); ctx.fillStyle = r.col; ctx.globalAlpha = 0.8; ctx.fill(); ctx.globalAlpha = 1;
        text(ctx, label(r.v), bx + barW + 8, yy + 15, { size: 9, mono: true, color: r.col });
      });
    }

    function drawDepthwise(ctx, W, H) {
      const n = numbers();
      text(ctx, 'Standard convolution vs depthwise separable convolution', 20, 72, { size: 11, mono: true, color: '#e9edf5' });
      text(ctx, `K = ${st.K}×${st.K} · C = ${st.C} input channels · M = ${st.M} output channels`, 20, 88, { size: 8.8, mono: true, color: '#596375' });
      if (W < 560) {
        // phone: stack the pipeline boxes vertically
        const bx = 20, bw = W - 40, bh = 40;
        let yy = 112;
        text(ctx, 'STANDARD CONVOLUTION — spatial filtering and channel mixing in one step', 20, 104, { size: 8.2, mono: true, color: '#ff6b8a' });
        box(ctx, bx, yy, bw, bh, 'Input', [`${st.C} channels · H × W spatial`], '#5ee0ff'); yy += bh;
        arrow(ctx, W / 2, yy + 2, W / 2, yy + 11, '#5ee0ff', 1.4, 6); yy += 13;
        box(ctx, bx, yy, bw, bh, `Standard ${st.K}×${st.K}`, [`K²·C·M = ${fmtInt(n.stdMacs)} · space + channels together`], '#ff6b8a'); yy += bh;
        arrow(ctx, W / 2, yy + 2, W / 2, yy + 11, '#ff6b8a', 1.4, 6); yy += 13;
        box(ctx, bx, yy, bw, bh, 'Output', [`${st.M} channels · H × W spatial`], '#c9f24d'); yy += bh + 22;
        text(ctx, 'DEPTHWISE SEPARABLE CONVOLUTION — split into two cheaper steps', 20, yy, { size: 8.2, mono: true, color: '#c9f24d' });
        yy += 8;
        box(ctx, bx, yy, bw, bh, 'Input', [`${st.C} ch · H × W`], '#5ee0ff'); yy += bh;
        arrow(ctx, W / 2, yy + 2, W / 2, yy + 11, '#5ee0ff', 1.4, 6); yy += 13;
        box(ctx, bx, yy, bw, bh, `Depthwise ${st.K}×${st.K}`, [`one filter per channel · K²·C = ${fmtInt(n.depthMacs)}`], '#c9f24d'); yy += bh;
        arrow(ctx, W / 2, yy + 2, W / 2, yy + 11, '#5ee0ff', 1.4, 6); yy += 13;
        box(ctx, bx, yy, bw, bh, 'Pointwise 1×1', [`mixes channels · C·M = ${fmtInt(n.pointMacs)}`], '#5ee0ff'); yy += bh;
        arrow(ctx, W / 2, yy + 2, W / 2, yy + 11, '#5ee0ff', 1.4, 6); yy += 13;
        box(ctx, bx, yy, bw, bh, 'Output', [`${st.M} ch · H × W`], '#c9f24d'); yy += bh + 14;
        const maxV = Math.max(n.stdMacs, n.sepMacs);
        costBars(ctx, W, yy, [
          { name: 'standard', v: n.stdMacs, col: '#ff6b8a' },
          { name: 'separable', v: n.sepMacs, col: '#c9f24d' },
        ], v => fmtInt(v), maxV);
        text(ctx, `saving = 1 − (K²·C + C·M) / (K²·C·M) = ${(100 - (n.sepMacs / n.stdMacs) * 100).toFixed(1)}% fewer multiply-adds`,
          20, yy + 74, { size: 9, mono: true, color: '#e9edf5' });
        return;
      }

      const g3 = 24, g4 = 18;
      const bw3 = (W - 40 - 2 * g3) / 3;
      const bw4 = (W - 40 - 3 * g4) / 4;

      // row 1: standard
      const y1 = 106, h1 = 72;
      text(ctx, 'STANDARD CONVOLUTION — spatial filtering and channel mixing in one step', 20, y1 - 6, { size: 8.2, mono: true, color: '#ff6b8a' });
      box(ctx, 20, y1, bw3, h1, 'Input', [`${st.C} channels`, 'H × W spatial'], '#5ee0ff');
      box(ctx, 20 + bw3 + g3, y1, bw3, h1, `Standard ${st.K}×${st.K}`, [`K²·C·M = ${fmtInt(n.stdMacs)}`, 'space + channels together'], '#ff6b8a');
      box(ctx, 20 + 2 * (bw3 + g3), y1, bw3, h1, 'Output', [`${st.M} channels`, 'H × W spatial'], '#c9f24d');
      arrow(ctx, 20 + bw3 + 4, y1 + h1 / 2, 20 + bw3 + g3 - 4, y1 + h1 / 2, '#5ee0ff', 1.4, 6);
      arrow(ctx, 20 + 2 * bw3 + g3 + 4, y1 + h1 / 2, 20 + 2 * bw3 + 2 * g3 - 4, y1 + h1 / 2, '#ff6b8a', 1.4, 6);

      // row 2: separable
      const y2 = 206, h2 = 72;
      text(ctx, 'DEPTHWISE SEPARABLE CONVOLUTION — split into two cheaper steps', 20, y2 - 6, { size: 8.2, mono: true, color: '#c9f24d' });
      box(ctx, 20, y2, bw4, h2, 'Input', [`${st.C} ch`, 'H × W'], '#5ee0ff', 9, 7.8);
      box(ctx, 20 + bw4 + g4, y2, bw4, h2, `Depthwise ${st.K}×${st.K}`, ['one filter', 'per channel', `K²·C = ${fmtInt(n.depthMacs)}`], '#c9f24d', 8.8, 7.6);
      box(ctx, 20 + 2 * (bw4 + g4), y2, bw4, h2, 'Pointwise 1×1', ['mixes', 'channels', `C·M = ${fmtInt(n.pointMacs)}`], '#5ee0ff', 8.8, 7.6);
      box(ctx, 20 + 3 * (bw4 + g4), y2, bw4, h2, 'Output', [`${st.M} ch`, 'H × W'], '#c9f24d', 9, 7.8);
      for (let i = 0; i < 3; i++) {
        const xa = 20 + i * (bw4 + g4) + bw4;
        arrow(ctx, xa + 3, y2 + h2 / 2, xa + g4 - 3, y2 + h2 / 2, '#5ee0ff', 1.4, 6);
      }

      // cost bars
      const maxV = Math.max(n.stdMacs, n.sepMacs);
      costBars(ctx, W, 298, [
        { name: 'standard', v: n.stdMacs, col: '#ff6b8a' },
        { name: 'separable', v: n.sepMacs, col: '#c9f24d' },
      ], v => fmtInt(v), maxV);
      text(ctx, `saving = 1 − (K²·C + C·M) / (K²·C·M) = ${(100 - (n.sepMacs / n.stdMacs) * 100).toFixed(1)}% fewer multiply-adds`,
        20, 364, { size: 9, mono: true, color: '#e9edf5' });
    }

    function drawBottleneck(ctx, W, H) {
      const n = numbers();
      text(ctx, 'Bottleneck block — compute in a lower-dimensional space', 20, 72, { size: 11, mono: true, color: '#e9edf5' });
      text(ctx, `C = ${st.C} → C/r = ${n.Cr} → M = ${st.M} · K = ${st.K}×${st.K} · r = ${st.r}`, 20, 88, { size: 8.8, mono: true, color: '#596375' });

      const baseY = 104, maxH = 92;
      const stages = [
        { name: 'input', ch: st.C, col: '#5ee0ff', op: '' },
        { name: '1×1 reduce', ch: n.Cr, col: '#c9f24d', op: `C·C/r = ${fmtInt(n.redMacs)}` },
        { name: `${st.K}×${st.K} conv`, ch: n.Cr, col: '#ff9d5c', op: `K²·C/r = ${fmtInt(n.midMacs)}` },
        { name: '1×1 expand', ch: st.M, col: '#a78bfa', op: `C/r·M = ${fmtInt(n.expMacs)}` },
      ];
      const maxCh = Math.max(st.C, n.Cr, st.M);
      const sw = (W - 40) / stages.length;
      stages.forEach((sg, i) => {
        const x = 20 + i * sw + sw / 2;
        const h = 16 + (sg.ch / maxCh) * (maxH - 16);
        const y = baseY + maxH - h;
        ctx.save();
        rr(ctx, x - 20, y, 40, h, 5);
        ctx.fillStyle = '#0e1117'; ctx.fill();
        ctx.strokeStyle = sg.col; ctx.lineWidth = 1.5; ctx.stroke();
        ctx.restore();
        ctx.save();
        ctx.fillStyle = sg.col; ctx.globalAlpha = 0.25;
        rr(ctx, x - 20, y, 40, h, 5); ctx.fill(); ctx.restore();
        text(ctx, sg.ch + ' ch', x, y - 8, { size: 9, mono: true, color: sg.col, align: 'center' });
        text(ctx, sg.name, x, baseY + maxH + 18, { size: 8.8, mono: true, color: '#e9edf5', align: 'center' });
        if (sg.op) text(ctx, sg.op, x, baseY + maxH + 32, { size: 7.8, mono: true, color: '#596375', align: 'center' });
        if (i < stages.length - 1) arrow(ctx, x + 24, baseY + maxH / 2, x + sw - 24, baseY + maxH / 2, '#3d4553', 1.4, 5);
      });

      const maxV = Math.max(n.stdMacs, n.botMacs);
      costBars(ctx, W, 268, [
        { name: `direct ${st.K}×${st.K} conv`, v: n.stdMacs, col: '#ff6b8a' },
        { name: 'bottleneck block', v: n.botMacs, col: '#c9f24d' },
      ], v => fmtInt(v), maxV);
      text(ctx, `K²·C·M = ${fmtInt(n.stdMacs)} → C·C/r + K²·C/r + C/r·M = ${fmtInt(n.botMacs)} (${(n.stdMacs / n.botMacs).toFixed(1)}× cheaper)`,
        20, 348, { size: 8.8, mono: true, color: '#e9edf5' });
      text(ctx, 'cost is per output spatial location; bias terms are ignored', 20, 364, { size: 8.2, mono: true, color: '#3d4553' });
    }

    let famBoxes = [];
    function drawFamilies(ctx, W, H) {
      text(ctx, 'Efficient architecture families — the main efficiency idea of each', 20, 72, { size: 11, mono: true, color: '#e9edf5' });
      text(ctx, 'click a card to read more in the side panel', 20, 88, { size: 8.8, mono: true, color: '#596375' });

      const compact = W < 560, gap = 10;
      const cw = compact ? W - 40 : (W - 40 - gap) / 2;
      const ch = compact ? 88 : clamp((H - 124 - 46) / 2, 100, 150);
      famBoxes = [];
      FAMILIES.forEach((f, i) => {
        const col = compact ? 0 : i % 2, row = compact ? i : Math.floor(i / 2);
        const x = 20 + col * (cw + gap), y = 106 + row * (ch + gap);
        const on = i === st.fam;
        ctx.save();
        rr(ctx, x, y, cw, ch, 9);
        ctx.fillStyle = on ? '#12160f' : '#0e1117'; ctx.fill();
        ctx.strokeStyle = on ? f.color : '#232a36'; ctx.lineWidth = on ? 2 : 1.2;
        if (on) { ctx.shadowColor = f.color; ctx.shadowBlur = 10; }
        ctx.stroke(); ctx.restore();

        text(ctx, f.name, x + 12, y + (compact ? 20 : 24), { size: compact ? 11.5 : 12, mono: true, color: on ? f.color : '#e9edf5', weight: 650 });
        text(ctx, f.idea, x + 12, y + (compact ? 35 : 43), { size: 8.4, mono: true, color: '#828d9f' });
        text(ctx, 'use: ' + f.context, x + 12, y + (compact ? 49 : 60), { size: 8, mono: true, color: '#596375' });

        const bw = cw - 24;
        text(ctx, `params ${f.params}`, x + 12, y + ch - (compact ? 22 : 28), { size: 8.2, mono: true, color: '#5ee0ff' });
        text(ctx, `FLOPs ${f.flops}`, x + cw - 12, y + ch - (compact ? 22 : 28), { size: 8.2, mono: true, color: '#ff9d5c', align: 'right' });
        rr(ctx, x + 12, y + ch - (compact ? 12 : 18), bw, 6, 3); ctx.fillStyle = '#151a23'; ctx.fill();
        rr(ctx, x + 12, y + ch - (compact ? 12 : 18), Math.max(4, bw * clamp(i === 3 ? 0.55 : i === 0 ? 0.45 : i === 1 ? 0.15 : 0.25, 0, 1)), 6, 3);
        ctx.fillStyle = f.color; ctx.globalAlpha = 0.8; ctx.fill(); ctx.globalAlpha = 1;

        famBoxes.push({ x, y, w: cw, h: ch, i });
      });
      text(ctx, 'typical published figures are indicative; the best choice depends on device and software support',
        20, H - 12, { size: 8, mono: true, color: '#3d4553' });
      s.canvas.style.cursor = 'pointer';
    }

    function draw(dt) {
      st.t += dt;
      const { ctx, w: W, h: H } = s;
      const compact = W < 560;
      const wantH = compact ? (st.view === 'depthwise' ? 596 : st.view === 'bottleneck' ? 390 : 514) : null;
      if (compact !== st.tall || (compact && st.wantH !== wantH)) { st.tall = compact; st.wantH = wantH; s.setHeight(wantH); }
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      text(ctx, 'Efficient architecture design — less compute for the same quality', 20, 26, { size: 13, mono: true, color: '#e9edf5' });
      text(ctx, 'Unit 6 · optimization by architecture, not just by compression',
        20, 44, { size: 9, mono: true, color: '#596375' });

      if (st.view === 'depthwise') drawDepthwise(ctx, W, H);
      else if (st.view === 'bottleneck') drawBottleneck(ctx, W, H);
      else drawFamilies(ctx, W, H);
    }

    s.canvas.addEventListener('pointerdown', (e) => {
      const r = s.canvas.getBoundingClientRect();
      const mx = e.clientX - r.left, my = e.clientY - r.top;
      const hit = famBoxes.find(b => mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h);
      if (hit) { st.fam = hit.i; refresh(); }
    });

    syncCtls();
    kit.loop(draw);

    section(root, null,
      ui.formula('standard conv cost per output position ≈ K²·C·M<br>depthwise separable ≈ K²·C + C·M &nbsp;&nbsp;·&nbsp;&nbsp; bottleneck ≈ C·C/r + K²·C/r + C/r·M'),
      ui.h('p', { html: '<strong>Efficient architecture design</strong> tries to reach the required prediction quality with less computation, memory and latency. The unit lists four levers: <b>model depth and width</b> (a larger model is not always better — extra capacity adds cost without meaningful accuracy on a simple task), <b>input resolution and sequence length</b> (doubling image height and width gives about four times as many spatial positions; longer sequences make attention much more expensive), <b>depthwise separable convolution</b>, and <b>bottleneck blocks</b>.' }),
      ui.h('p', { html: '<strong>Depthwise separable convolution.</strong> A standard convolution filters space <em>and</em> mixes channels in one operation. A depthwise separable convolution splits that into a depthwise step (one K×K filter per input channel, no channel mixing) and a pointwise step (1×1 filters that mix channels). The cost per output position drops from K²·C·M to K²·C + C·M. With C = 64, M = 128 and K = 3, that is 73,728 versus 8,768 multiply-adds — about 8× fewer.' }),
      ui.h('p', { html: '<strong>Bottleneck blocks.</strong> Reduce the channel count with a 1×1 layer, run the expensive spatial operation on the narrower representation, then expand with another 1×1 layer. The same computation happens in a lower-dimensional space, so it costs much less.' }),
      ui.table(['Architecture family', 'Main efficiency idea', 'Common context', 'Typical size'], [
        ['<b>MobileNet</b>', 'Depthwise separable convolution variants', 'Mobile and edge vision', '≈4.2M params · 0.57G FLOPs'],
        ['<b>EfficientNet</b>', 'Compound scaling of depth, width and input resolution', 'Image classification across resource budgets', 'B0: 5.3M params · 0.39G FLOPs'],
        ['<b>SqueezeNet</b>', 'Compact fire modules and fewer parameters', 'Small model storage', '≈1.2M params · 0.35G FLOPs'],
        ['<b>ShuffleNet</b>', 'Grouped pointwise operations and channel shuffle', 'Mobile inference', '≈2.3M params · 0.14G FLOPs'],
      ]),
      ui.h('p', { html: '<strong>FLOPs is not latency.</strong> An architecture with fewer FLOPs may not always be faster: if the target hardware or software library does not support an operation well, the extra operations can be cheaper than the "efficient" ones. Measure on the real device.' }),
      ui.callout('<b>Exam (Q30 — efficiency and compression; also linked to Q22).</b> Q30 covers quantization, pruning and knowledge distillation. This module is the architecture-side partner from Unit 6 §9. Write the depthwise separable cost formula K²·C + C·M against K²·C·M, explain the bottleneck reduce–process–expand idea, and name one efficiency idea for each family: MobileNet — depthwise separable; EfficientNet — compound scaling; SqueezeNet — fire modules and few parameters; ShuffleNet — grouped pointwise plus channel shuffle. Close with the caveat that fewer FLOPs does not guarantee lower latency on every device.')
    );
  },
};
