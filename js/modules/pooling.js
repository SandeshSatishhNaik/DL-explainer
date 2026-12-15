import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { maxpool, avgpool, clamp, mulberry32 } from '../core/math.js';
import { text, cmap, rr } from '../core/canvas.js';

const FM = 8;
function makeFeatureMap() {
  const a = new Float64Array(FM * FM);
  const rnd = mulberry32(23);
  for (let y = 0; y < FM; y++) for (let x = 0; x < FM; x++) {
    const b1 = Math.exp(-(((x - 2.2) ** 2 + (y - 2.0) ** 2) / 3.2)) * 3.4;
    const b2 = Math.exp(-(((x - 6.0) ** 2 + (y - 5.2) ** 2) / 2.1)) * 2.6;
    const b3 = Math.exp(-(((x - 1.2) ** 2 + (y - 6.3) ** 2) / 2.6)) * 1.5;
    a[y * FM + x] = Math.max(0.05, b1 + b2 + b3 + rnd() * 0.22);
  }
  return a;
}

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = { map: makeFeatureMap(), mode: 'max', k: 2, stride: 2, pos: 0, playing: true, acc: 0, speed: 1 };

    const modeSel = ui.segmented({
      label: 'pooling type', value: 'max',
      options: [{ value: 'max', label: 'Max' }, { value: 'avg', label: 'Average' }],
      onChange: v => { st.mode = v; reset(); },
    });
    const kSel = ui.segmented({ label: 'window', value: '2', options: [{ value: '2', label: '2×2' }, { value: '3', label: '3×3' }], onChange: v => { st.k = +v; reset(); } });
    const sSel = ui.segmented({ label: 'stride', value: '2', options: [{ value: '1', label: '1' }, { value: '2', label: '2' }], onChange: v => { st.stride = +v; reset(); } });
    const spS = ui.slider({ label: 'speed', min: 0.25, max: 4, step: 0.25, value: 1, format: v => v.toFixed(2) + '×', onInput: v => { st.speed = v; } });
    const bPlay = ui.button({ label: '❚❚ Pause', variant: '', onClick: () => { st.playing = !st.playing; bPlay.el.textContent = st.playing ? '❚❚ Pause' : '▶ Play'; } });
    const bReset = ui.button({ label: '↺ Replay', onClick: () => { st.pos = 0; st.playing = true; bPlay.el.textContent = '❚❚ Pause'; } });
    const bNew = ui.button({ label: 'New feature map', onClick: () => { st.map = makeFeatureMap().map(v => v * (0.6 + Math.random() * 0.8)); reset(); } });

    const reads = ui.reads([
      { key: 'out', label: 'output size', tone: 'acid' },
      { key: 'win', label: 'window values', tone: '' },
      { key: 'res', label: 'result', tone: 'plasma' },
      { key: 'cmp', label: 'max vs mean', tone: 'ember' },
      { key: 'shrink', label: 'spatial reduction', tone: '' },
    ]);
    const noteEl = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' } });

    s.side.append(
      ui.group('Pooling', modeSel.el, kSel.el, sSel.el),
      ui.group('Playback', spS.el, bPlay.el, bReset.el, bNew.el),
      ui.group('Live numbers', reads.el),
      ui.group('Reading it', noteEl)
    );

    function dims() {
      const ow = Math.floor((FM - st.k) / st.stride) + 1;
      return { ow, total: ow * ow };
    }
    let out = null;
    function reset() {
      const { ow } = dims();
      out = st.mode === 'max' ? maxpool(st.map, FM, FM, st.k, st.stride) : avgpool(st.map, FM, FM, st.k, st.stride);
      st.pos = 0; st.acc = 0;
    }
    reset();

    function draw(dt) {
      const { ctx, w: W, h: H } = s;
      const compact = W < 560;
      if (compact !== st.tall) { st.tall = compact; s.setHeight(compact ? 380 : null); }
      const { ow, total } = dims();
      if (st.playing) {
        st.acc += dt;
        const per = 0.42 / st.speed;
        while (st.acc > per) {
          st.acc -= per;
          if (st.pos < total - 1) st.pos++;
          else { st.playing = false; bPlay.el.textContent = '▶ Play'; break; }
        }
      }
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      const gap = compact ? 50 : 90;
      const csIn = compact ? Math.min(36, (W - 2 * 18 - gap) / (FM + ow * 0.86)) : Math.min(44, (W - 320) / (FM + ow + 2));
      const csOut = csIn * 0.86;
      const inW = FM * csIn, outW = ow * csOut;
      const ox = compact ? 18 : Math.max(40, (W - (inW + 90 + outW)) / 2);
      const oy = compact ? 66 : Math.max(64, (H - Math.max(FM * csIn, ow * csOut)) / 2 - 6);
      const rx = ox + inW + gap, ry = oy + (FM * csIn - outW) / 2;

      const mx = st.map.reduce((a, v) => Math.max(a, v), 0);

      // ---- input feature map ----
      for (let y = 0; y < FM; y++) for (let x = 0; x < FM; x++) {
        const v = st.map[y * FM + x];
        ctx.fillStyle = cmap(clamp(v / mx, 0, 1), 'ice', 0.95);
        ctx.fillRect(ox + x * csIn, oy + y * csIn, csIn - 1.5, csIn - 1.5);
        if (csIn > 26) text(ctx, v.toFixed(1), ox + x * csIn + csIn / 2, oy + y * csIn + csIn / 2 + 3,
          { size: 8.5, mono: true, color: v / mx > 0.6 ? '#08111a' : '#9fb2c4', align: 'center' });
      }
      ctx.save(); ctx.strokeStyle = '#1d222d'; ctx.lineWidth = 1;
      ctx.strokeRect(ox + .5, oy + .5, inW - 1.5, FM * csIn - 1.5); ctx.restore();
      text(ctx, `feature map  ${FM}×${FM}`, ox, oy - 10, { size: 9.5, mono: true, color: '#596375' });

      // window
      const wy = Math.floor(st.pos / ow), wx = st.pos % ow;
      const wpx = ox + wx * st.stride * csIn, wpy = oy + wy * st.stride * csIn;
      ctx.save();
      ctx.strokeStyle = '#c9f24d'; ctx.lineWidth = 2.2;
      ctx.shadowColor = '#c9f24d'; ctx.shadowBlur = 12;
      ctx.strokeRect(wpx + 1, wpy + 1, st.k * csIn - 3, st.k * csIn - 3);
      ctx.restore();

      // arrow
      ctx.save();
      ctx.strokeStyle = '#3d4553'; ctx.lineWidth = 1.6; ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(ox + inW + 8, oy + FM * csIn / 2); ctx.lineTo(rx - 14, oy + FM * csIn / 2); ctx.stroke();
      ctx.restore();
      text(ctx, st.mode === 'max' ? 'take max' : 'take mean', compact ? ox + inW + gap / 2 : ox + inW + 12, oy + FM * csIn / 2 - 12, { size: 9.5, mono: true, color: '#828d9f', align: compact ? 'center' : 'left' });

      // ---- output ----
      for (let j = 0; j < ow; j++) for (let i = 0; i < ow; i++) {
        const idx = j * ow + i;
        const x = rx + i * csOut, y = ry + j * csOut;
        if (idx > st.pos) {
          ctx.fillStyle = '#0f1319'; ctx.fillRect(x, y, csOut - 1.5, csOut - 1.5);
        } else {
          const v = out.data[idx];
          ctx.fillStyle = cmap(clamp(v / mx, 0, 1), 'acid', 0.9);
          ctx.fillRect(x, y, csOut - 1.5, csOut - 1.5);
          if (csOut > 26) text(ctx, v.toFixed(1), x + csOut / 2, y + csOut / 2 + 3,
            { size: 8.5, mono: true, color: v / mx > 0.55 ? '#101505' : '#6f7f45', align: 'center' });
        }
      }
      ctx.save(); ctx.strokeStyle = '#1d222d'; ctx.lineWidth = 1;
      ctx.strokeRect(rx + .5, ry + .5, outW - 1.5, ow * csOut - 1.5);
      ctx.strokeStyle = '#c9f24d'; ctx.globalAlpha = 0.9;
      ctx.strokeRect(rx + wx * csOut + 1, ry + wy * csOut + 1, csOut - 2.5, csOut - 2.5);
      ctx.restore();
      text(ctx, `pooled  ${ow}×${ow}`, rx, ry - 10, { size: 9.5, mono: true, color: '#c9f24d' });

      // ---- arithmetic strip ----
      const vals = [], mean = { s: 0 };
      for (let j = 0; j < st.k; j++) for (let i = 0; i < st.k; i++) {
        const v = st.map[(wy * st.stride + j) * FM + (wx * st.stride + i)];
        vals.push(v); mean.s += v;
      }
      mean.s /= vals.length;
      const result = out.data[st.pos];
      const maxV = Math.max(...vals);

      const ay = H - 48;
      ctx.save();
      rr(ctx, 20, ay - 22, W - 40, 46, 8);
      ctx.fillStyle = 'rgba(10,12,17,.92)'; ctx.fill();
      ctx.strokeStyle = '#1d222d'; ctx.stroke();
      ctx.restore();

      let bx = 36;
      vals.forEach((v, i) => {
        const isPick = st.mode === 'max' ? (v === maxV) : false;
        ctx.save();
        ctx.fillStyle = isPick ? '#c9f24d' : '#151a23';
        rr(ctx, bx, ay - 12, 46, 24, 4); ctx.fill();
        ctx.strokeStyle = isPick ? '#c9f24d' : '#2b3340'; ctx.stroke();
        ctx.restore();
        text(ctx, v.toFixed(2), bx + 23, ay + 5, { size: 9.5, mono: true, color: isPick ? '#0a0d05' : '#bcc4d1', align: 'center' });
        bx += 52;
      });
      text(ctx, st.mode === 'max' ? `max → ${result.toFixed(3)}` : `mean → ${result.toFixed(3)}`,
        W - 36, ay + 5, { size: 12, mono: true, color: '#c9f24d', align: 'right' });

      // reads
      reads.set('out', `${ow}×${ow}×1`);
      reads.set('win', vals.map(v => v.toFixed(1)).join(', '));
      reads.set('res', result.toFixed(3));
      reads.set('cmp', `max ${maxV.toFixed(2)} · mean ${mean.s.toFixed(2)}`);
      const red = (1 - (ow * ow) / (FM * FM)) * 100;
      reads.set('shrink', `−${red.toFixed(0)}% pixels`);
      noteEl.innerHTML = st.mode === 'max'
        ? 'Max pooling keeps only the strongest activation in each window. It says: <em>was this feature present anywhere in this patch?</em> — which makes the network tolerant of small shifts.'
        : 'Average pooling takes the mean, so it preserves overall intensity but dilutes a single strong spike. It is smoother but less selective than max.';
    }

    kit.loop(draw);

    section(root, null,
      ui.formula('maxpool: y = <span class="v">max</span>(window) &nbsp;&nbsp;·&nbsp;&nbsp; avgpool: y = (1/k²)<span class="v">Σ</span> window &nbsp;&nbsp;·&nbsp;&nbsp; out = ⌊(W − k)/s⌋ + 1'),
      ui.h('p', { html: 'Pooling does two jobs at once: it <strong>shrinks the spatial dimensions</strong> (fewer numbers to process) and it <strong>buys translation invariance</strong> (a small shift of the object barely changes the pooled output). The animation shows one window at a time so you can see exactly which values survive.' }),
      ui.h('p', { html: '<strong>Max vs average is a real design choice.</strong> Watch the two blobs in the feature map. With max pooling the two peaks stay at full strength and the flat regions collapse to near zero — high contrast, high selectivity. Switch to average pooling and the same windows return much smaller numbers because the zeros drag the mean down. Modern CNNs almost always use max (or stride-2 convolutions) for this reason.' }),
      ui.h('p', { html: '<strong>Note what is destroyed.</strong> There are no learnable parameters in a pooling layer — it is a fixed operation, which is why it adds nothing to the model&rsquo;s parameter count but a lot to its receptive field. The trade-off is information loss: after pooling you can never recover the exact pixel positions inside a window.' }),
      ui.callout('<b>Exam (Q9).</b> Q9 asks for the pooling output size: 224×224 with 2×2 pooling stride 2 → 112×112. Write the formula and state the three reasons to pool — dimensionality reduction, translation invariance, and reducing overfitting by cutting parameters downstream.')
    );
  },
};
