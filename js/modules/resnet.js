import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { clamp, fmtInt } from '../core/math.js';
import { text, rr, arrow } from '../core/canvas.js';

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = { depth: 50, d: 0.25, residual: true, flow: 0 };

    const depthS = ui.slider({ label: 'network depth (layers)', min: 2, max: 120, step: 1, value: 50, format: v => v, onInput: v => { st.depth = v; } });
    const dS = ui.slider({ label: 'per-layer factor  w·σ′(z)', min: 0.02, max: 0.98, step: 0.01, value: 0.25, format: v => v.toFixed(2), onInput: v => { st.d = v; } });
    const resT = ui.toggle({ label: 'show residual (skip connection) curve', value: true, onChange: v => { st.residual = v; } });

    const kpis = ui.kpis([
      { key: 'plain', label: 'plain @ depth', tone: 'rose' },
      { key: 'res', label: 'residual @ depth', tone: 'acid' },
    ]);
    const noteEl = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' }, html: 'A plain deep network multiplies one small number per layer. A residual network adds the identity path, so each layer contributes <b>1 + w·σ′</b> instead of <b>w·σ′</b>.' });

    s.side.append(
      ui.group('Geometry', depthS.el, dS.el),
      ui.group('Curves', resT.el),
      ui.group('At the last layer', kpis.el),
      ui.group('Why it works', noteEl)
    );

    function draw(dt) {
      const { ctx, w: W, h: H } = s;
      st.flow = (st.flow + dt * 0.5) % 1;
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      const compact = W < 560;
      const chartTop = compact ? 66 : 54, chartH = compact ? H - 132 : H * 0.50;
      const box = compact ? { x: 62, y: chartTop, w: W - 84, h: chartH } : { x: 74, y: chartTop, w: W - 110, h: chartH };
      const ymin = -45, ymax = 3;
      const X = i => box.x + (i / Math.max(1, st.depth - 1)) * box.w;
      const Y = v => box.y + box.h - ((v - ymin) / (ymax - ymin)) * box.h;

      text(ctx, 'gradient magnitude reaching layer 1', 20, 24, { size: 12, mono: true, color: '#e9edf5' });
      text(ctx, 'log scale, 1 = no attenuation', 20, 40, { size: 9.5, mono: true, color: '#596375' });

      // vanishing zone
      ctx.save();
      ctx.fillStyle = 'rgba(255,107,138,.055)';
      ctx.fillRect(box.x, Y(-5), box.w, Y(ymin) - Y(-5));
      ctx.restore();
      text(ctx, 'vanishing zone  (< 1e-5)', box.x + 8, Y(-5) - 8, { size: 9, mono: true, color: 'rgba(255,107,138,.75)' });

      // grid
      ctx.save();
      ctx.strokeStyle = '#151a23'; ctx.lineWidth = 1;
      for (let v = 0; v >= -45; v -= 5) {
        const y = Math.round(Y(v)) + .5;
        ctx.beginPath(); ctx.moveTo(box.x, y); ctx.lineTo(box.x + box.w, y); ctx.stroke();
        text(ctx, v === 0 ? '1' : '1e' + v, box.x - 8, y + 3, { size: 8.5, mono: true, color: '#3d4553', align: 'right' });
      }
      for (let k = 0; k <= 6; k++) {
        const i = Math.round((k / 6) * (st.depth - 1));
        const x = Math.round(X(i)) + .5;
        ctx.beginPath(); ctx.moveTo(x, box.y); ctx.lineTo(x, box.y + box.h); ctx.stroke();
        text(ctx, i + 1, x, box.y + box.h + 15, { size: 8.5, mono: true, color: '#3d4553', align: 'center' });
      }
      ctx.restore();
      text(ctx, 'layer index (gradient flows from here back to layer 1)', box.x + box.w / 2, box.y + box.h + 30, { size: 9.5, mono: true, color: '#596375', align: 'center' });

      function curve(factor, color, lw, dash) {
        ctx.save();
        ctx.strokeStyle = color; ctx.lineWidth = lw;
        if (dash) ctx.setLineDash(dash);
        ctx.lineJoin = 'round';
        ctx.beginPath();
        let started = false;
        for (let i = 0; i < st.depth; i++) {
          const lg = i * Math.log10(factor);
          if (lg < ymin - 4) break;
          const x = X(i), y = Y(clamp(lg, ymin - 3, ymax));
          started ? ctx.lineTo(x, y) : (ctx.moveTo(x, y), started = true);
        }
        ctx.stroke();
        ctx.restore();
      }

      curve(st.d, '#ff6b8a', 2.2);
      if (st.residual) curve(1 + st.d, '#c9f24d', 2.4);

      // end markers
      const plainEnd = st.depth * Math.log10(st.d);
      const resEnd = st.depth * Math.log10(1 + st.d);
      const pY = Y(clamp(plainEnd, ymin - 3, ymax));
      ctx.save();
      ctx.fillStyle = '#ff6b8a';
      ctx.beginPath(); ctx.arc(X(st.depth - 1), pY, 4, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
      if (st.residual) {
        const rY = Y(clamp(resEnd, ymin - 3, ymax));
        ctx.save();
        ctx.fillStyle = '#c9f24d'; ctx.shadowColor = '#c9f24d'; ctx.shadowBlur = 10;
        ctx.beginPath(); ctx.arc(X(st.depth - 1), rY, 4, 0, Math.PI * 2); ctx.fill();
        ctx.restore();
      }

      // legend
      ctx.save();
      const lgX = compact ? 16 : box.x + box.w - 190, lgY = compact ? 52 : 22;
      ctx.fillStyle = '#ff6b8a'; ctx.fillRect(lgX, lgY, 12, 3);
      text(ctx, 'plain', lgX + 18, lgY + 4, { size: 9.5, mono: true, color: '#828d9f' });
      if (st.residual) {
        ctx.fillStyle = '#c9f24d'; ctx.fillRect(lgX + (compact ? 72 : 82), lgY, 12, 3);
        text(ctx, 'residual', lgX + (compact ? 90 : 100), lgY + 4, { size: 9.5, mono: true, color: '#828d9f' });
      }
      ctx.restore();

      kpis.set('plain', plainEnd < -12 ? plainEnd.toFixed(1) : Math.pow(10, plainEnd).toExponential(2));
      kpis.set('res', resEnd < -12 ? resEnd.toFixed(1) : Math.pow(10, resEnd).toExponential(2));

      // ---------- bottleneck diagram ----------
      const dy = chartTop + chartH + 54;
      const dh = H - dy - 26;
      if (dh > 60) {
        const bw = 74, bh = 30, gap = 26;
        const startX = (W - (6 * bw + 5 * gap)) / 2 + 40;
        const cy = dy + dh / 2 - 6;

        text(ctx, 'ResNet bottleneck block', 20, dy - 6, { size: 9.5, mono: true, color: '#596375' });

        const nodes = [
          { label: 'x', w: 30 },
          { label: '1×1 conv', sub: 'C/4' },
          { label: 'BN + ReLU' },
          { label: '3×3 conv', sub: 'C/4' },
          { label: 'BN + ReLU' },
          { label: '1×1 conv', sub: 'C' },
        ];
        let x = startX;
        const pts = [];
        nodes.forEach((nd, i) => {
          const w = nd.label === 'x' ? 26 : bw;
          const fill = i === 0 ? '#151a23' : i === 2 || i === 4 ? '#0d1a22' : '#171d12';
          const stroke = i === 0 ? '#2b3340' : i === 2 || i === 4 ? '#1d4152' : '#2c3a18';
          ctx.save();
          rr(ctx, x, cy - bh / 2, w, bh, 5);
          ctx.fillStyle = fill; ctx.fill();
          ctx.strokeStyle = st.residual ? '#c9f24d' : stroke; ctx.lineWidth = 1;
          ctx.globalAlpha = 0.95;
          ctx.stroke();
          ctx.restore();
          text(ctx, nd.label, x + w / 2, cy + 4, { size: 9, mono: true, color: '#e9edf5', align: 'center' });
          pts.push({ x, w });
          if (i < nodes.length - 1) {
            arrow(ctx, x + w + 3, cy, x + w + gap - 3, cy, '#3d4553', 1.3, 5);
          }
          x += w + gap;
        });

        // final add + relu
        const addX = x;
        ctx.save();
        ctx.strokeStyle = '#c9f24d'; ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.arc(addX + 12, cy, 11, 0, Math.PI * 2); ctx.stroke();
        ctx.restore();
        text(ctx, '+', addX + 12, cy + 4, { size: 13, mono: true, color: '#c9f24d', align: 'center' });
        arrow(ctx, addX + 25, cy, addX + 52, cy, '#3d4553', 1.3, 5);
        text(ctx, 'ReLU', addX + 78, cy + 4, { size: 9, mono: true, color: '#828d9f', align: 'center' });

        // skip arc
        const skipFrom = startX + 26;
        const skipTo = addX + 12;
        ctx.save();
        ctx.strokeStyle = '#5ee0ff'; ctx.lineWidth = 1.8; ctx.setLineDash([]);
        ctx.shadowColor = '#5ee0ff'; ctx.shadowBlur = st.residual ? 10 : 0;
        ctx.beginPath();
        ctx.moveTo(skipFrom, cy - bh / 2);
        ctx.bezierCurveTo(skipFrom, cy - 62, skipTo, cy - 62, skipTo, cy - 12);
        ctx.stroke();
        // moving pulse along the skip
        const t = st.flow;
        const px = skipFrom + (skipTo - skipFrom) * t;
        const py = cy - bh / 2 + (cy - 12 - (cy - bh / 2)) * (t * t * (3 - 2 * t));
        ctx.fillStyle = '#5ee0ff';
        ctx.beginPath(); ctx.arc(px, py - 34 * Math.sin(Math.PI * t), 3, 0, Math.PI * 2); ctx.fill();
        ctx.restore();
        text(ctx, 'identity skip — the gradient path', (skipFrom + skipTo) / 2, cy - 56, { size: 9, mono: true, color: '#5ee0ff', align: 'center' });

        text(ctx, `params per block ≈ ${fmtInt(4 * 512 * 512 + 4 * 512 * 128 + 2 * 512)} at C=512`, W / 2, H - 8, { size: 9, mono: true, color: '#3d4553', align: 'center' });
      }
    }

    kit.loop(draw);

    section(root, null,
      ui.formula('plain: g₁ = Π<sub>l</sub> (w<sub>l</sub>·σ′(z<sub>l</sub>)) &nbsp;&nbsp;&nbsp; residual: g₁ = Π<sub>l</sub> (1 + w<sub>l</sub>·σ′(z<sub>l</sub>)) &nbsp;&nbsp;&nbsp; y = F(x) + x'),
      ui.h('p', { html: 'The chart is the entire argument for ResNet. Every layer in a plain network multiplies the gradient by some factor below 1, so after 50 layers the product is <strong>10<sup>−30</sup></strong> — the early layers receive nothing and never learn. Add the identity path and each factor becomes <em>1 + (small)</em>, which is at least 1. The gradient survives.' }),
      ui.h('p', { html: '<strong>Play with the two sliders.</strong> Drop the per-layer factor to 0.1 and the plain curve plunges off the chart within 15 layers while the residual curve sits flat near the top. Raise depth to 120 and the gap becomes absurd. Now set the factor to 0.9 — plain still vanishes, because 0.9<sup>100</sup> ≈ 0.000026. Any number below 1, raised to enough layers, dies.' }),
      ui.h('p', { html: '<strong>The other half of the story.</strong> Residual connections do not just preserve gradients; they let a network learn an <em>identity</em> easily. If a layer is useless, the optimiser can push F(x) to zero and the block becomes a pass-through, which means adding depth can never hurt training accuracy. That is why ResNet could go from 34 to 50 to 152 layers while plain networks got <em>worse</em> as they deepened.' }),
      ui.h('p', { html: '<strong>ResNet50 by the numbers.</strong> One 7×7 stem convolution, then 3+4+6+3 = 16 bottleneck blocks containing 48 convolutions, then one dense layer: 1 + 48 + 1 = 50 layers. About 25.6M parameters, 4.1 GFLOPs, 76.1% top-1 on ImageNet. Each bottleneck squeezes 256 channels down to 64 with a 1×1, does its 3×3 work there, then expands back — roughly a third of the cost of two 3×3 convolutions at full width.' }),
      ui.callout('<b>Exam (Q13).</b> The three questions to be able to answer: what is a residual/skip connection (y = F(x) + x, an identity shortcut around one or more layers); what problem does it solve (vanishing gradient and degradation in very deep networks); what is ResNet50 (50 layers, 25.6M parameters, bottleneck blocks). Do not confuse degradation — deeper plain nets getting worse training error — with overfitting; it is an optimisation failure, not a generalisation one.')
    );
  },
};
