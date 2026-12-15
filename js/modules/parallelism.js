import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { clamp, fmt } from '../core/math.js';
import { text, rr } from '../core/canvas.js';

const GPU_COL = ['#c9f24d', '#5ee0ff', '#a78bfa', '#ff9d5c', '#4ade80', '#ff6b8a', '#f472b6', '#38bdf8'];
const C_COMM = '#ff6b8a';
const C_DIM = '#828d9f';
const C_DIM2 = '#3d4553';
const C_INK = '#e9edf5';

const MODES = {
  data: {
    name: 'Data parallelism',
    short: 'Data',
    what: 'full model on every GPU · batch split across GPUs',
    detail: 'Each GPU keeps a complete copy of the network and runs it on its own slice of the batch. Every GPU computes its own gradients, then all GPUs average those gradients before the optimiser takes a step. The model must therefore fit on one device.',
    comm: 'one all-reduce of the gradients, per optimiser step',
    rule: 'utilisation = 1 / (1 + c)',
    good: 'near-linear scaling, and the communication does not grow with model depth',
    bad: 'the model must fit on a single GPU, and batch-norm statistics are per-device',
  },
  model: {
    name: 'Model parallelism',
    short: 'Model',
    what: 'model split across GPUs · one layer group per GPU',
    detail: 'Layer 1 lives on GPU 0, layer 2 on GPU 1, and so on; data flows through them in sequence. At any instant exactly one GPU has work. The other N−1 are waiting for the previous stage to finish.',
    comm: 'activations at every stage boundary',
    rule: 'utilisation = 1 / N',
    good: 'lets a single layer that is too big for one device be split at all',
    bad: 'almost no speedup — it is pure latency, not parallelism',
  },
  pipeline: {
    name: 'Pipeline parallelism',
    short: 'Pipeline',
    what: 'model split across GPUs · micro-batches staggered to fill the pipe',
    detail: 'The same stage-per-GPU split, but the batch is chopped into m micro-batches and pushed through like a factory line: GPU 0 works on micro-batch 3 while GPU 1 works on micro-batch 2. Only the start and end of the pipeline are idle.',
    comm: 'activations between stages, per micro-batch',
    rule: 'utilisation = m / (m + N − 1)',
    good: 'recovers most of the utilisation that naive model parallelism throws away',
    bad: 'ramp-up and ramp-down bubbles, and a much smaller per-device batch',
  },
  tensor: {
    name: 'Tensor parallelism',
    short: 'Tensor',
    what: 'each layer split across GPUs · every GPU holds a slice of every tensor',
    detail: 'One matrix multiply is cut into N column blocks, one per GPU, and the partial results are summed with an all-reduce. Every GPU is busy at every layer, so utilisation is high — but the all-reduce now happens inside each layer instead of once per step.',
    comm: 'two all-reduces per transformer block',
    rule: 'utilisation = 1 / (1 + c) · comm per layer',
    good: 'high utilisation, and it lets a single layer span devices',
    bad: 'needs fast interconnect (NVLink); comm is per layer, not per step',
  },
};

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = {
      mode: 'data', n: 4, m: 6, c: 0.35, params: 1.5e9, batch: 256, cap: 80, t: 0, paused: false,
    };

    const modeSel = ui.segmented({
      label: 'strategy', value: 'data',
      options: [
        { value: 'data', label: 'Data' },
        { value: 'model', label: 'Model' },
        { value: 'pipeline', label: 'Pipeline' },
        { value: 'tensor', label: 'Tensor' },
      ],
      onChange: v => { st.mode = v; st.t = 0; refresh(); },
    });
    const gpuS = ui.slider({
      label: 'GPUs', min: 2, max: 8, step: 1, value: 4, format: v => v,
      onInput: v => { st.n = v; },
    });
    const microS = ui.slider({
      label: 'micro-batches (pipeline)', min: 1, max: 24, step: 1, value: 6, format: v => v,
      onInput: v => { st.m = v; },
    });
    const commS = ui.slider({
      label: 'comm cost c (× compute)', min: 0.02, max: 1.2, step: 0.01, value: 0.35,
      format: v => v.toFixed(2),
      onInput: v => { st.c = v; },
    });
    const parS = ui.slider({
      label: 'model parameters', min: 7, max: 11.7, step: 0.1, value: Math.log10(1.5e9),
      format: v => fmt(Math.pow(10, v)),
      onInput: v => { st.params = Math.pow(10, v); },
    });
    const capS = ui.slider({
      label: 'GPU memory', min: 8, max: 141, step: 1, value: 80, format: v => v + ' GB',
      onInput: v => { st.cap = v; },
    });
    const bPlay = ui.button({
      label: '❚❚ Pause',
      onClick: () => { st.paused = !st.paused; bPlay.el.textContent = st.paused ? '▶ Play' : '❚❚ Pause'; },
    });
    const bRestart = ui.button({ label: 'Restart timeline', onClick: () => { st.t = 0; } });

    const kpis = ui.kpis([
      { key: 'util', label: 'utilisation', tone: 'acid' },
      { key: 'speed', label: 'speedup', tone: 'plasma' },
      { key: 'mem', label: 'weights / GPU', tone: 'ember' },
      { key: 'fit', label: 'fits on device', tone: 'mint' },
    ]);
    const infoEl = ui.h('div', { style: { fontSize: '11.5px', color: '#828d9f', lineHeight: '1.7' } });
    const noteEl = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' } });

    s.side.append(
      ui.group('Strategy', modeSel.el),
      ui.group('Scale', gpuS.el, microS.el),
      ui.group('Network & model', commS.el, parS.el, capS.el),
      ui.group('Playback', bPlay.el, bRestart.el),
      ui.group('Efficiency', kpis.el),
      ui.group('How it works', infoEl),
      ui.group('Reading it', noteEl)
    );

    function refresh() {
      const M = MODES[st.mode];
      infoEl.innerHTML = `<b style="color:${C_INK}">${M.name}</b><br>
        <span style="color:#596375">${M.what}</span><br><br>
        ${M.detail}<br><br>
        <span style="color:${C_COMM}">comm:</span> ${M.comm}<br>
        <span style="color:#c9f24d">${M.rule}</span>`;
    }
    refresh();

    // ---------- schedule construction (all real arithmetic) ----------
    function build() {
      const N = st.n, c = st.c, m = st.m;
      const blocks = [];
      const push = (gpu, start, len, kind, label) => blocks.push({ gpu, start, len, kind, label });

      if (st.mode === 'data') {
        const steps = 4;
        for (let k = 0; k < steps; k++) {
          for (let g = 0; g < N; g++) push(g, k * (1 + c), 1, 'compute', `step ${k + 1}`);
          for (let g = 0; g < N; g++) push(g, k * (1 + c) + 1, c, 'comm', 'all-reduce');
        }
      } else if (st.mode === 'model') {
        const steps = 3;
        for (let b = 0; b < steps; b++) {
          for (let g = 0; g < N; g++) push(g, b * N + g, 1, 'compute', `L${g + 1}`);
        }
      } else if (st.mode === 'pipeline') {
        for (let mb = 0; mb < m; mb++) {
          for (let g = 0; g < N; g++) push(g, mb + g, 1, 'compute', `µb ${mb + 1}`);
        }
      } else {
        const layers = 4;
        for (let l = 0; l < layers; l++) {
          for (let g = 0; g < N; g++) push(g, l * (1 + c), 1, 'compute', `layer ${l + 1}`);
          for (let g = 0; g < N; g++) push(g, l * (1 + c) + 1, c, 'comm', 'all-reduce');
        }
      }

      const makespan = Math.max(...blocks.map(b => b.start + b.len));
      const busy = blocks.filter(b => b.kind === 'compute').reduce((a, b) => a + b.len, 0);
      const util = busy / (N * makespan);
      const commBars = blocks.filter(b => b.kind === 'comm').length / N;
      return { blocks, makespan, util, speed: util * N, commBars };
    }

    function memPerGpu() {
      const bytes = st.params * 4;                       // fp32 weights
      const split = st.mode === 'data' ? 1 : st.n;       // model/pipeline/tensor shard the weights
      return bytes / split / 1e9;
    }

    function draw(dt) {
      const { ctx, w: W, h: H } = s;
      const B = build();
      const M = MODES[st.mode];

      if (!st.paused) {
        st.t = (st.t + dt * (B.makespan / 5.5 + 1.4)) % (B.makespan + 2);
      }

      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      text(ctx, M.name, 20, 24, { size: 13, mono: true, color: C_INK });
      text(ctx, `${st.n} GPUs · ${M.what}`, 20, 42, { size: 9.5, mono: true, color: '#596375' });

      // ---------- timeline ----------
      const labelW = 66;
      const gx = 20 + labelW;
      const gw = W - gx - 34;
      const cols = Math.ceil(B.makespan);
      const cw = gw / cols;
      const top = 72;
      const rowH = clamp((H - top - 180) / st.n, 16, 38);

      text(ctx, 'time →', gx, top - 8, { size: 8.5, mono: true, color: C_DIM2 });

      // column grid
      ctx.save();
      ctx.strokeStyle = '#12161d';
      ctx.lineWidth = 1;
      for (let i = 0; i <= cols; i++) {
        const x = Math.round(gx + i * cw) + 0.5;
        ctx.beginPath();
        ctx.moveTo(x, top);
        ctx.lineTo(x, top + st.n * rowH);
        ctx.stroke();
      }
      ctx.restore();

      // playhead
      const phx = gx + clamp(st.t, 0, B.makespan) * cw;
      ctx.save();
      ctx.strokeStyle = 'rgba(233,237,245,.25)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(phx, top - 5);
      ctx.lineTo(phx, top + st.n * rowH + 5);
      ctx.stroke();
      ctx.restore();

      // rows
      for (let g = 0; g < st.n; g++) {
        const y = top + g * rowH;
        const col = GPU_COL[g % GPU_COL.length];
        text(ctx, 'GPU ' + g, 20, y + rowH / 2 + 3, { size: 9, mono: true, color: col });

        ctx.save();
        rr(ctx, gx, y + 3, cols * cw, rowH - 6, 3);
        ctx.fillStyle = '#0e1117';
        ctx.fill();
        ctx.restore();

        for (const b of B.blocks) {
          if (b.gpu !== g) continue;
          const x = gx + b.start * cw;
          const bw = Math.max(2.5, b.len * cw - 1.5);
          ctx.save();
          rr(ctx, x, y + 3, bw, rowH - 6, 3);
          if (b.kind === 'comm') {
            ctx.fillStyle = C_COMM;
            ctx.globalAlpha = 0.8;
          } else {
            ctx.fillStyle = col;
            ctx.globalAlpha = 0.82;
          }
          ctx.fill();
          ctx.restore();
          if (bw > 30 && b.kind === 'compute') {
            text(ctx, b.label, x + bw / 2, y + rowH / 2 + 3, {
              size: 7.5, mono: true, color: '#0a0d05', align: 'center',
            });
          }
        }

        // idle shading where nothing is scheduled
        const busySpans = B.blocks.filter(b => b.gpu === g).map(b => [b.start, b.start + b.len]);
        busySpans.sort((a, b) => a[0] - b[0]);
        let cursor = 0;
        for (const [bs, be] of busySpans) {
          if (bs > cursor) {
            ctx.save();
            ctx.fillStyle = 'rgba(255,107,138,.10)';
            rr(ctx, gx + cursor * cw, y + 3, (bs - cursor) * cw, rowH - 6, 3);
            ctx.fill();
            ctx.restore();
          }
          cursor = Math.max(cursor, be);
        }
        if (cursor < cols) {
          ctx.save();
          ctx.fillStyle = 'rgba(255,107,138,.10)';
          rr(ctx, gx + cursor * cw, y + 3, (cols - cursor) * cw, rowH - 6, 3);
          ctx.fill();
          ctx.restore();
        }
      }

      // ---------- captions ----------
      const capY = top + st.n * rowH + 20;
      const idle = 1 - B.util;
      text(ctx, `makespan ${B.makespan.toFixed(2)} units · busy ${(B.util * 100).toFixed(0)}% · idle ${(idle * 100).toFixed(0)}%`,
        20, capY, { size: 9.5, mono: true, color: idle > 0.3 ? C_COMM : '#4ade80' });

      const cap2 = st.mode === 'model'
        ? 'each stage waits for the one before it — the pipeline is a chain, not a fan-out'
        : st.mode === 'pipeline'
          ? `bubbles = N − 1 = ${st.n - 1} units of ramp-up, and again at the end`
          : st.mode === 'data'
            ? 'pink = gradient all-reduce, once per optimiser step, identical on every GPU'
            : 'pink = all-reduce inside every layer — far more communication than data parallel';
      text(ctx, cap2, 20, capY + 15, { size: 9, mono: true, color: '#3d4553' });

      // ---------- comparison bars ----------
      const by = capY + 34;
      const bh = Math.max(0, H - by - 26);
      if (bh > 54) {
        text(ctx, 'utilisation & speedup for every strategy at this scale', 20, by, { size: 9, mono: true, color: '#596375' });
        const saved = st.mode;
        const all = ['data', 'model', 'pipeline', 'tensor'].map(k => {
          st.mode = k;
          const r = build();
          return { k, util: r.util, speed: r.speed };
        });
        st.mode = saved;

        const bw = (W - 44) / 4 - 12;
        all.forEach((r, i) => {
          const x = 22 + i * ((W - 44) / 4);
          const maxH = bh - 34;
          const hgt = Math.max(2, maxH * r.util);
          ctx.save();
          rr(ctx, x, by + 14 + maxH - hgt, bw, hgt, 3);
          ctx.fillStyle = r.k === st.mode ? '#c9f24d' : '#2c3620';
          ctx.globalAlpha = 0.9;
          ctx.fill();
          ctx.restore();
          text(ctx, `${(r.util * 100).toFixed(0)}%`, x + bw / 2, by + 14 + maxH - hgt - 5, {
            size: 8.5, mono: true, color: r.k === st.mode ? '#c9f24d' : '#596375', align: 'center',
          });
          text(ctx, MODES[r.k].short, x + bw / 2, by + 14 + maxH + 13, {
            size: 8, mono: true, color: r.k === st.mode ? C_INK : '#3d4553', align: 'center',
          });
          text(ctx, '×' + r.speed.toFixed(2), x + bw / 2, by + 14 + maxH + 26, {
            size: 8, mono: true, color: '#3d4553', align: 'center',
          });
        });
      }

      // ---------- readouts ----------
      const mem = memPerGpu();
      const fits = mem <= st.cap;
      kpis.set('util', (B.util * 100).toFixed(0) + '%');
      kpis.set('speed', '×' + B.speed.toFixed(2));
      kpis.set('mem', mem >= 1 ? mem.toFixed(1) + ' GB' : (mem * 1000).toFixed(0) + ' MB');
      kpis.set('fit', fits ? 'yes' : 'no · OOM');

      if (st.mode === 'data') {
        noteEl.innerHTML = fits
          ? `<b style="color:#c9f24d">This is the default and you should try it first.</b> Every GPU holds the full ${fmt(st.params)}-parameter model — ${mem.toFixed(1)} GB in fp32, under the ${st.cap} GB you have. Add GPUs and throughput rises almost linearly, because the only synchronisation is one gradient all-reduce per step. The all-reduce cost c = ${st.c.toFixed(2)} caps utilisation at ${(100 / (1 + st.c)).toFixed(0)}%.`
          : `<b style="color:#ff6b8a">Out of memory.</b> ${fmt(st.params)} parameters in fp32 needs ${mem.toFixed(1)} GB per GPU and you only have ${st.cap} GB. Data parallelism requires the model to fit on <em>one</em> device. Shrink the model, store it in bf16, or move to pipeline parallelism — which shards the weights across GPUs. That is exactly the decision every large training run has to make.`;
      } else if (st.mode === 'model') {
        noteEl.innerHTML = `<b style="color:#ff6b8a">Naive model parallelism wastes ${(100 - B.util * 100).toFixed(0)}% of your hardware.</b> With ${st.n} GPUs the utilisation is 1/${st.n} = ${(100 / st.n).toFixed(0)}%, so ${st.n} devices deliver the throughput of exactly one. The timeline shows why: at every instant only one row has work. This is not parallelism, it is latency. The mistake people make is hitting an out-of-memory error, putting layers on different GPUs, and concluding that multi-GPU training does not scale.`;
      } else if (st.mode === 'pipeline') {
        const m = st.m, N = st.n;
        noteEl.innerHTML = `<b style="color:#c9f24d">Fill the pipe and the bubbles disappear.</b> Utilisation is m/(m+N−1) = ${m}/(${m}+${N}−1) = ${(B.util * 100).toFixed(0)}%. With ${m} micro-batches across ${N} stages, ${N - 1} units are lost at the start and ${N - 1} at the end. Push m up and those fixed costs get amortised — raise the slider to 24 and watch the pink bubbles become negligible. The price is that each device now sees only ${m} micro-batches of the original batch, so per-device batch size shrinks and the batch-norm statistics get thin.`;
      } else {
        noteEl.innerHTML = `<b style="color:#a78bfa">Tensor parallelism keeps everyone busy, at the cost of talking constantly.</b> Utilisation is 1/(1+c) = ${(B.util * 100).toFixed(0)}%, but look at the pink: an all-reduce inside <em>every</em> layer instead of once per step. Data parallelism communicates ${fmt(st.params * 4 / 1e9 * 1)} GB per step (one gradient buffer); tensor parallelism moves a comparable volume several times per layer. That is why it lives inside a node on NVLink and never across a slow network.`;
      }
    }

    kit.loop(draw);

    section(root, null,
      ui.formula('data: util = 1/(1+c) &nbsp;·&nbsp; model: util = 1/N &nbsp;·&nbsp; pipeline: util = m/(m+N−1) &nbsp;·&nbsp; tensor: util = 1/(1+c) with per-layer comm<br>speedup = utilisation × N'),
      ui.h('p', { html: 'All four strategies answer the same question — how do I use N GPUs instead of one — and they differ only in <em>what</em> gets divided. Data parallelism divides the <strong>batch</strong>. Model parallelism divides the <strong>layers</strong>. Pipeline parallelism divides the layers too but staggers micro-batches so the devices stay busy. Tensor parallelism divides the <strong>tensors inside each layer</strong>. A modern large-scale training run uses all four at once.' }),
      ui.h('p', { html: '<strong>The timeline is the whole argument.</strong> A GPU that is not computing is wasted money. Data parallelism keeps every row busy and pays one all-reduce per step. Naive model parallelism keeps one row busy — the total work is unchanged, so the "speedup" is exactly 1.00 no matter how many GPUs you buy. Pipeline parallelism fills the idle rows by staggering micro-batches, but the first and last N−1 slots are structurally empty. Tensor parallelism fills everything but needs an all-reduce inside every single layer.' }),
      ui.h('p', { html: '<strong>Memory is the constraint that forces the choice.</strong> Data parallelism is only available while the model plus activations plus optimiser state fits on one device. Once it does not, you must shard the weights, and that means model or pipeline parallelism. This is why 7B models train fine with plain data parallelism on 80 GB cards while 70B models need pipeline plus tensor plus data parallelism — 3D parallelism — across thousands of accelerators.' }),
      ui.h('p', { html: '<strong>The communication hierarchy decides the layout.</strong> An all-reduce over NVLink between the 8 GPUs inside one node is fast; the same operation over InfiniBand between nodes is roughly two orders of magnitude slower. So the rule is: frequent communication goes inside a node, infrequent communication goes across nodes. Tensor parallelism communicates per layer, so it stays intra-node. Data parallelism communicates once per step, so it can span the whole cluster. Every published training recipe is a consequence of that one physical fact.' }),
      ui.h('p', { html: '<strong>Batch size is the hidden cost.</strong> All of these strategies split the batch, and split it again. Global batch 4096 across 512 GPUs with 4 pipeline stages and 8 tensor shards leaves two examples per device per step — at which point batch normalisation is meaningless and you need GroupNorm or LayerNorm instead. Conversely, a large global batch changes the optimisation problem: you usually have to raise the learning rate to keep the same number of effective steps, which is the linear scaling rule.' }),
      ui.h('p', { html: '<strong>Q24 in full — the five terms you must write down.</strong> <b>Data parallelism:</b> copy the whole model to every GPU, split the global batch, each replica computes gradients on its slice, then gradients are aggregated (all-reduce) so every copy applies the same update. The model must fit on one device. <b>Model parallelism:</b> split the model itself — one GPU holds and runs some layers, another GPU runs the remaining layers; activations (and sometimes gradients) move between devices. Needed when the model does not fit on one device, but devices wait on each other and scaling is limited by communication.' }),
      ui.h('p', { html: '<strong>Pipeline parallelism.</strong> Divide the model into sequential stages on different devices, then split each mini-batch into smaller micro-batches so different micro-batches are in different stages at the same time. For N stages and m micro-batches the timeline has N − 1 slots of ramp-up and N − 1 slots of ramp-down where some stage has no work — these idle periods are <b>pipeline bubbles</b>. Utilisation is m / (m + N − 1): more micro-batches shrink the bubble fraction. Each device now holds only its stage\'s weights, so a model too big for one GPU fits. The cost is the bubble and a smaller per-device batch.' }),
      ui.h('p', { html: '<strong>Tensor parallelism.</strong> Split large tensor operations — a matrix multiplication or a Transformer layer\'s weight matrices — across devices. Each device computes part of the operation (for example a block of output columns or a slice of attention heads) and the partial results are combined, typically with an all-reduce. It lets one huge layer span several GPUs. The catch: communication happens inside every layer, not once per step, so it needs a fast interconnect such as NVLink and usually stays inside one node.' }),
      ui.h('p', { html: '<strong>Synchronous vs asynchronous training.</strong> In <b>synchronous</b> training, all workers finish their gradients and synchronise before the next update. Updates are consistent, but the slowest worker holds back the group. In <b>asynchronous</b> training, each worker updates without waiting for the others. Utilisation can be higher, but a worker may read stale parameters or stale gradients, which can slow or destabilise convergence.' }),
      ui.table(['Paradigm', 'What is split', 'How devices communicate', 'Main limit', 'When to use'], [
        ['<b>Data parallelism</b>', 'The global batch across replicas', 'Gradients aggregated once per step (all-reduce)', 'Model must fit on one GPU; batch-norm statistics are per replica', 'Model fits on one device and you want faster training'],
        ['<b>Model parallelism</b>', 'Layers across devices', 'Activations between consecutive stages', 'Only one device works at a time; utilisation ≈ 1/N', 'A single layer or the model is too big for one device'],
        ['<b>Pipeline parallelism</b>', 'Layers into stages; batch into micro-batches', 'Activations per micro-batch between stages', 'Pipeline bubbles (ramp-up and ramp-down), small per-device batch', 'Model too big for one GPU, but stage splits exist'],
        ['<b>Tensor parallelism</b>', 'Each tensor/layer across devices', 'All-reduce of partial results inside every layer', 'Heavy per-layer communication; needs fast NVLink', 'One layer is too large; usually inside one node'],
      ]),
      ui.formula('speedup = single-device training time ÷ multi-device training time<br>parallel efficiency = speedup ÷ number of devices<br>example: 100 min on 1 GPU, 30 min on 4 GPUs → speedup = 100 / 30 = 3.33× · efficiency = 3.33 / 4 = 0.833 ≈ 83.3%'),
      ui.h('p', { html: '<strong>Why efficiency is never 100%.</strong> Adding GPUs does not give proportional speedup, because each device must exchange gradients, activations or parameters. As device count rises, communication overhead, synchronisation waits and network bandwidth become the limit. Communication is cheapest across a fast link inside a node (NVLink) and much slower between nodes (InfiniBand), so frequent communication stays intra-node and infrequent communication spans the cluster. Distributed training pays off only when the workload is large enough: for small models or small datasets, one GPU or a CPU is simpler, faster and cheaper. Real large training runs combine data, pipeline and tensor parallelism — 3D parallelism.' }),
      ui.callout('<b>Exam (Q24).</b> Define both, then compare. <span style="color:#c9f24d">Data parallelism:</span> replicate the model, split the batch, all-reduce gradients once per step — near-linear speedup, but the model must fit on one device. <span style="color:#ff6b8a">Model parallelism:</span> split the layers across devices — needed when a single layer does not fit, but utilisation is 1/N because only one device computes at a time. Then name the two refinements: <b>pipeline</b> (stagger micro-batches, utilisation m/(m+N−1)) and <b>tensor</b> (split each layer, all-reduce per layer, needs NVLink). One sentence to finish: real large-scale training combines all of them as 3D parallelism.')
    );
  },
};
