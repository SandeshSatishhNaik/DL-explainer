import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { fmt, fmtInt, clamp } from '../core/math.js';
import { text, rr } from '../core/canvas.js';

const GROUPS = [
  { id: 'b1', name: 'Block 1', sub: 'edges, colours', params: 38720 },
  { id: 'b2', name: 'Block 2', sub: 'textures', params: 221440 },
  { id: 'b3', name: 'Block 3', sub: 'patterns', params: 1475328 },
  { id: 'b4', name: 'Block 4', sub: 'object parts', params: 5899776 },
  { id: 'b5', name: 'Block 5', sub: 'semantics', params: 5899776 },
  { id: 'head', name: 'New head', sub: 'your task', params: 5130 },
];

const PRESETS = {
  frozen: { label: 'Feature extraction', frozen: ['b1', 'b2', 'b3', 'b4', 'b5'] },
  b5: { label: 'Fine-tune block 5', frozen: ['b1', 'b2', 'b3', 'b4'] },
  b45: { label: 'Fine-tune 4–5', frozen: ['b1', 'b2', 'b3'] },
  full: { label: 'Full fine-tune', frozen: [] },
  lora: { label: 'LoRA / adapters', frozen: ['b1', 'b2', 'b3', 'b4', 'b5'], lora: true },
};

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = {
      frozen: new Set(['b1', 'b2', 'b3', 'b4', 'b5']),
      data: 4000, lora: false, flow: 0, preset: 'frozen',
    };

    const presetSel = ui.segmented({
      label: 'strategy', value: 'frozen',
      options: [
        { value: 'frozen', label: 'Frozen' },
        { value: 'b5', label: 'B5' },
        { value: 'b45', label: 'B4–5' },
        { value: 'full', label: 'Full' },
        { value: 'lora', label: 'LoRA' },
      ],
      onChange: v => {
        st.preset = v; st.lora = v === 'lora';
        st.frozen = new Set(PRESETS[v].frozen);
        if (v === 'lora') st.loraParams = 512 * 8 * 2;
        refresh();
      },
    });
    const dataS = ui.slider({
      label: 'labelled images you have', min: 200, max: 100000, step: 200, value: st.data,
      format: v => v >= 1000 ? (v / 1000).toFixed(0) + 'K' : v + '',
      onInput: v => { st.data = v; refresh(); },
    });
    const bReset = ui.button({ label: 'Click layers to toggle them', onClick: () => { } });

    const kpis = ui.kpis([
      { key: 'train', label: 'trainable', tone: 'acid' },
      { key: 'pct', label: '% of model', tone: '' },
      { key: 'lr', label: 'suggested LR', tone: 'plasma' },
    ]);
    const riskWrap = ui.h('div');
    const noteEl = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' } });

    s.side.append(
      ui.group('Strategy preset', presetSel.el),
      ui.group('Your dataset', dataS.el),
      ui.group('Consequence', kpis.el, riskWrap),
      ui.group('Verdict', noteEl)
    );

    let boxes = [];

    function trainable() {
      let n = 0;
      for (const g of GROUPS) if (!st.frozen.has(g.id)) n += g.params;
      if (st.lora) n += 512 * 8 * 2;
      return n;
    }
    function total() {
      return GROUPS.reduce((a, g) => a + g.params, 0);
    }

    function refresh() {
      const t = trainable(), T = total();
      kpis.set('train', fmt(t));
      kpis.set('pct', ((t / T) * 100).toFixed(1) + '%');
      const lr = st.frozen.size === 5 ? '1e-3' : st.frozen.size >= 3 ? '1e-4' : '1e-5';
      kpis.set('lr', lr);

      const risk = clamp(t / (st.data * 60), 0, 1);
      const pct = risk * 100;
      const col = risk > 0.66 ? '#ff6b8a' : risk > 0.33 ? '#ff9d5c' : '#4ade80';
      riskWrap.innerHTML = `
        <div style="display:flex;justify-content:space-between;font-size:10px;color:#596375;letter-spacing:.5px;text-transform:uppercase;margin-bottom:5px">
          <span>overfitting risk</span><span style="color:${col};font-family:var(--mono)">${risk > 0.66 ? 'HIGH' : risk > 0.33 ? 'MODERATE' : 'LOW'}</span>
        </div>
        <div style="height:5px;background:#151a23;border-radius:99px;overflow:hidden">
          <i style="display:block;height:100%;width:${pct.toFixed(1)}%;background:${col};border-radius:99px"></div>`;

      const t2 = trainable();
      if (st.lora) noteEl.innerHTML = '<b style="color:#a78bfa">LoRA.</b> The backbone stays frozen and only two small low-rank matrices per layer train — typically 0.1–1% of parameters. You keep the full pretrained knowledge and train in minutes, which is why it dominates LLM fine-tuning.';
      else if (st.frozen.size === 5) noteEl.innerHTML = '<b style="color:#4ade80">Feature extraction.</b> The backbone is a fixed feature detector and only your new head learns. Safest option, needs the least data, trains in minutes. Start here almost always.';
      else if (st.frozen.size === 3) noteEl.innerHTML = '<b style="color:#ff9d5c">Partial fine-tune.</b> You are letting the last two blocks adapt. This is the sweet spot for medium datasets — enough flexibility to shift the high-level features toward your task without destroying the low-level detectors.';
      else if (st.frozen.size === 0) noteEl.innerHTML = '<b style="color:#ff6b8a">Full fine-tune.</b> Every weight moves. Powerful, but you need a lot of data or you will wash out the pretrained features — which is the entire reason you started from a pretrained model.';
      else noteEl.innerHTML = '<b style="color:#ff9d5c">Mixed.</b> Some blocks frozen, some trainable. The general rule: the earlier the block, the more generic and worth keeping frozen.';
    }

    function draw(dt) {
      const { ctx, w: W, h: H } = s;
      const compact = W < 560;
      if (compact !== st.tall) { st.tall = compact; s.setHeight(compact ? 560 : null); }
      st.flow = (st.flow + dt * 0.45) % 1;
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      const n = GROUPS.length;
      const gap = compact ? 10 : 12;
      const bw = compact ? (W - 32 - gap) / 2 : (W - 48 - gap * (n - 1)) / n;
      const top = compact ? 62 : 92, bh = compact ? 104 : H - 250;

      text(ctx, 'Pretrained VGG16 backbone  +  your new head', 20, 28, { size: 12, mono: true, color: '#e9edf5' });
      text(ctx, 'click any block to freeze or unfreeze it', 20, 46, { size: 10, mono: true, color: '#596375' });

      boxes = [];
      GROUPS.forEach((g, i) => {
        const x = compact ? 16 + (i % 2) * (bw + gap) : 24 + i * (bw + gap);
        const cy0 = compact ? top + Math.floor(i / 2) * (bh + 10) : top;
        const frozen = st.frozen.has(g.id);
        const isHead = g.id === 'head';
        const col = frozen ? '#2b3340' : isHead ? '#ff9d5c' : '#c9f24d';

        ctx.save();
        rr(ctx, x, cy0, bw, bh, 10);
        ctx.fillStyle = frozen ? '#0d1015' : isHead ? '#181109' : '#12160f';
        ctx.fill();
        ctx.strokeStyle = col;
        ctx.lineWidth = frozen ? 1 : 1.8;
        if (!frozen) { ctx.shadowColor = col; ctx.shadowBlur = 12; }
        ctx.stroke();
        ctx.restore();

        // lock / unlock glyph
        ctx.save();
        ctx.strokeStyle = frozen ? '#596375' : col;
        ctx.lineWidth = 1.6;
        const lx = x + bw / 2, ly = cy0 + (compact ? 20 : 34);
        if (frozen) {
          ctx.beginPath(); ctx.arc(lx, ly - 4, 5, Math.PI, 0); ctx.stroke();
          rr(ctx, lx - 7, ly - 4, 14, 11, 2); ctx.stroke();
        } else {
          ctx.beginPath(); ctx.arc(lx - 3, ly - 4, 5, Math.PI, 0); ctx.stroke();
          rr(ctx, lx - 8, ly - 4, 14, 11, 2); ctx.stroke();
        }
        ctx.restore();

        text(ctx, g.name, x + bw / 2, cy0 + (compact ? 44 : 62), { size: compact ? 9.5 : 10, mono: true, color: frozen ? '#596375' : '#e9edf5', align: 'center' });
        text(ctx, g.sub, x + bw / 2, cy0 + (compact ? 56 : 77), { size: compact ? 8 : 8.5, mono: true, color: '#3d4553', align: 'center' });

        // param bar
        const maxP = Math.max(...GROUPS.map(z => z.params));
        if (compact) {
          const ph = Math.max(2, (g.params / maxP) * 10);
          ctx.save();
          ctx.fillStyle = col; ctx.globalAlpha = frozen ? 0.18 : 0.75;
          rr(ctx, x + bw / 2 - 6, cy0 + 70 - ph, 12, ph, 3);
          ctx.fill();
          ctx.restore();
          text(ctx, fmt(g.params), x + bw / 2, cy0 + 84, { size: 8.5, mono: true, color: frozen ? '#3d4553' : '#828d9f', align: 'center' });
          text(ctx, frozen ? 'frozen' : 'training', x + bw / 2, cy0 + 97, { size: 8.5, mono: true, color: frozen ? '#3d4553' : col, align: 'center' });
        } else {
          const ph = Math.max(2, (g.params / maxP) * (bh - 130));
          ctx.save();
          ctx.fillStyle = col; ctx.globalAlpha = frozen ? 0.18 : 0.75;
          rr(ctx, x + bw / 2 - 9, cy0 + bh - 44 - ph, 18, ph, 3);
          ctx.fill();
          ctx.restore();
          text(ctx, fmt(g.params), x + bw / 2, cy0 + bh - 26, { size: 8.5, mono: true, color: frozen ? '#3d4553' : '#828d9f', align: 'center' });
          text(ctx, frozen ? 'frozen' : 'training', x + bw / 2, cy0 + bh - 10, {
            size: 8.5, mono: true, color: frozen ? '#3d4553' : col, align: 'center',
          });
        }

        boxes.push({ id: g.id, x, y: cy0, w: bw, h: bh });
      });

      // ---- gradient flow ----
      const gy = compact ? top + 3 * bh + 20 + 44 : top + bh + 46;
      text(ctx, 'backward gradient', 24, gy - 10, { size: 9.5, mono: true, color: '#596375' });

      // flow line
      ctx.save();
      ctx.strokeStyle = '#1b212c'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(W - 24, gy + 12); ctx.lineTo(24, gy + 12); ctx.stroke();
      ctx.restore();

      // actually gradient flows until the first frozen layer blocks it
      let boundary = n;
      for (let i = n - 1; i >= 0; i--) {
        if (st.frozen.has(GROUPS[i].id)) { boundary = i; break; }
      }

      // phone: one tick per block, spread along the flow strip
      const tickX = i => compact ? 24 + (i + 0.5) * (W - 48) / n : 24 + i * (bw + gap) + bw / 2;
      for (let i = 0; i < n; i++) {
        const x = tickX(i);
        const blocked = i < boundary;
        ctx.save();
        ctx.strokeStyle = blocked ? '#3a1f26' : '#c9f24d';
        ctx.globalAlpha = blocked ? 0.5 : 0.85;
        ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(x, gy - 2); ctx.lineTo(x, gy + 26); ctx.stroke();
        ctx.restore();
        if (compact) text(ctx, GROUPS[i].id === 'head' ? 'head' : 'B' + (i + 1), x, gy + 38, { size: 8, mono: true, color: blocked ? '#596375' : '#828d9f', align: 'center' });
        if (blocked) {
          // barrier
          ctx.save();
          ctx.strokeStyle = '#ff6b8a'; ctx.lineWidth = 2;
          ctx.beginPath(); ctx.moveTo(x, gy + 6); ctx.lineTo(x, gy + 20); ctx.stroke();
          ctx.restore();
        }
      }

      // animated pulses travelling right to left, stopping at boundary
      const spanStart = tickX(boundary);
      const spanEnd = tickX(n - 1);
      for (let k = 0; k < 5; k++) {
        const t = (st.flow + k / 5) % 1;
        const px = spanEnd - t * (spanEnd - spanStart);
        if (spanEnd - spanStart < 4) break;
        ctx.save();
        ctx.fillStyle = '#c9f24d';
        ctx.shadowColor = '#c9f24d'; ctx.shadowBlur = 10;
        ctx.beginPath(); ctx.arc(px, gy + 12, 3.5, 0, Math.PI * 2); ctx.fill();
        ctx.restore();
      }

      if (compact) {
        if (boundary < n) text(ctx, 'gradient stops here — frozen weights get no update', W / 2, gy + 58, { size: 9, mono: true, color: '#ff6b8a', align: 'center' });
        else text(ctx, 'gradient reaches every block — full fine-tune', W / 2, gy + 58, { size: 9, mono: true, color: '#c9f24d', align: 'center' });
      } else if (boundary < n) {
        text(ctx, 'gradient stops here — frozen weights receive no update',
          24 + boundary * (bw + gap) + bw / 2 + 8, gy + 42, { size: 9, mono: true, color: '#ff6b8a' });
      } else {
        text(ctx, 'gradient reaches every block — full fine-tune', W / 2, gy + 42, { size: 9, mono: true, color: '#c9f24d', align: 'center' });
      }

      // grand total
      const T = total(), tr = trainable();
      if (compact) {
        text(ctx, `${fmt(tr)} / ${fmt(T)} trainable  (${((tr / T) * 100).toFixed(1)}%)`, 24, H - 36, { size: 10.5, mono: true, color: '#e9edf5' });
        text(ctx, `${(st.data / 1000).toFixed(0)}K labelled images`, 24, H - 18, { size: 10.5, mono: true, color: '#5ee0ff' });
      } else {
        text(ctx, `${fmt(tr)} / ${fmt(T)} trainable  (${((tr / T) * 100).toFixed(1)}%)`, 24, H - 22, { size: 11, mono: true, color: '#e9edf5' });
        text(ctx, `${(st.data / 1000).toFixed(0)}K labelled images`, W - 24, H - 22, { size: 11, mono: true, color: '#5ee0ff', align: 'right' });
      }
    }

    s.canvas.addEventListener('pointerup', (e) => {
      const r = s.canvas.getBoundingClientRect();
      const x = e.clientX - r.left, y = e.clientY - r.top;
      const hit = boxes.find(b => x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h);
      if (hit) {
        if (st.frozen.has(hit.id)) st.frozen.delete(hit.id); else st.frozen.add(hit.id);
        st.preset = 'custom';
        refresh();
      }
    });

    refresh();
    kit.loop(draw);

    section(root, null,
      ui.formula('trainable params = Σ unfrozen weights &nbsp;→&nbsp; η = 1e-3 (head only) · 1e-4 (partial) · 1e-5 (full)'),
      ui.h('p', { html: 'Transfer learning rests on one empirical fact: <strong>early layers of a vision network learn generic things</strong> — edges, colour gradients, simple textures — and those are useful for almost any image task. Only the later layers become dataset-specific. So you keep the early layers, throw away the original classifier head, and train a small new head on your data.' }),
      ui.h('p', { html: '<strong>Try the four strategies in order.</strong> Start on Frozen: 5K trainable parameters out of 13.5M, 0.04% of the model. That is remarkably little — and it is why feature extraction works with only a few hundred images. Now click B4–5 and watch the trainable count jump to 11.8M. Same head, same data, but you have just told the optimiser it may rewrite most of the network. The risk meter explains why that needs more images.' }),
      ui.h('p', { html: '<strong>The subtle danger.</strong> Fine-tuning with too high a learning rate destroys pretrained features — the first epochs take large steps and overwrite the very weights you borrowed. That is why the suggested learning rate drops by an order of magnitude for each strategy down the list. The sets in your notes are exactly right: 1e-3 for a frozen backbone, 1e-4 for partial, 1e-5 for full fine-tuning.' }),
      ui.h('p', { html: '<strong>LoRA, the modern variant.</strong> Instead of unfreezing anything, LoRA freezes the whole backbone and injects two tiny low-rank matrices (A of shape r×d, B of shape d×r) into selected layers. Only A and B train — often 0.1% of parameters — but the model can still adapt strongly because the low-rank update is added directly to the frozen weight. Select LoRA above and note that the trainable count is smaller than the original head.' }),
      ui.callout('<b>Exam (Q15, Q17, Q18, Q19).</b> For Q15 explain why the first layers transfer: they detect generic low-level features that are dataset-independent. For Q18/Q19 the three strategies are feature extraction (freeze all, train head), partial fine-tuning (unfreeze last blocks, low LR), and full fine-tuning (all layers, very low LR, large dataset). State the data requirement and learning rate for each — that is what the marks are for.')
    );
  },
};
