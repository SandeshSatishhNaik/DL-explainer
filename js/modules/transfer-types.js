import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { text, rr, arrow } from '../core/canvas.js';

const TYPES = [
  {
    id: 'inductive', name: 'Inductive transfer learning', color: '#c9f24d',
    domain: 'same or different', task: 'different',
    labels: 'labelled target data is available',
    def: 'The target task differs from the source task. The model starts from knowledge learned on the source task and is adapted using labelled target data.',
    example: 'An ImageNet-pretrained CNN fine-tuned to classify flower species. BERT fine-tuned for sentiment analysis.',
    why: 'This is the most common type in deep learning: almost every "fine-tune a pretrained model on my dataset" workflow is inductive.',
    domainSame: false, taskSame: false, domainNote: 'same or different', taskNote: 'different',
  },
  {
    id: 'transductive', name: 'Transductive transfer learning', color: '#5ee0ff',
    domain: 'different', task: 'same',
    labels: 'no labelled target data needed for the shared task',
    def: 'The task stays the same but the domain changes — called domain adaptation. The model solves the same problem on a different data distribution.',
    example: 'A sentiment classifier trained on product reviews applied to tweets. A day-time road-sign detector used on night images.',
    why: 'The label space is unchanged, so only the input distribution shift has to be handled — by fine-tuning on a little target data or aligning features.',
    domainSame: false, taskSame: true, domainNote: 'different', taskNote: 'same',
  },
  {
    id: 'unsupervised', name: 'Unsupervised transfer learning', color: '#a78bfa',
    domain: 'different', task: 'different, unlabelled target',
    labels: 'target data has no labels',
    def: 'The target task differs and the target data is unlabelled. Knowledge comes from self-supervised or unsupervised pretraining, then transfers to the unlabelled target.',
    example: 'Using features from an autoencoder or self-supervised model to cluster unlabelled images, or to reduce dimensions before another task.',
    why: 'Self-supervised pretraining (masked language modelling, masked audio prediction) uses huge unlabelled corpora and needs no target labels.',
    domainSame: false, taskSame: false, domainNote: 'different', taskNote: 'different (unlabelled)',
  },
];

const WHAT = [
  {
    id: 'instance', name: 'Instance-based', color: '#5ee0ff',
    def: 'Re-weight or re-use source samples so they help the target task. Some source examples look like target examples and should count more.',
    example: 'Importance weighting: down-weight source samples that look unlike the target data, up-weight the similar ones.',
    icon: 'weights',
  },
  {
    id: 'feature', name: 'Feature-based', color: '#c9f24d',
    def: 'Map source and target data into a shared feature space, then train the target model in that space.',
    example: 'Using the penultimate layer of a pretrained CNN as a feature extractor, or domain-adversarial alignment of features.',
    icon: 'features',
  },
  {
    id: 'parameter', name: 'Parameter-based', color: '#ff9d5c',
    def: 'Share model parameters or priors between source and target models. This is the most common form in deep learning.',
    example: 'Copy ImageNet-pretrained weights into the backbone, then fine-tune them for the new task.',
    icon: 'params',
  },
  {
    id: 'relational', name: 'Relational-based', color: '#ff6b8a',
    def: 'Transfer the relationships between data points from the source domain to the target domain. It is used less often in deep learning.',
    example: 'A graph model that learns relations between people in a social network and reuses those relation patterns in another network.',
    icon: 'graph',
  },
];

const CROSS = [
  {
    id: 'vision', name: 'Vision — CNNs and ViT', color: '#c9f24d',
    modality: 'images',
    pretrain: 'ImageNet (≈1.2M labelled images, 1000 classes)',
    model: 'VGG16 / VGG19, ResNet50, EfficientNet, Vision Transformer (ViT)',
    objective: 'Supervised image classification (cross-entropy)',
    adapt: 'Freeze the backbone and train a new head, or fine-tune the last blocks at a low learning rate.',
    tasks: 'Image classification, detection, segmentation',
    facts: [
      'ViT splits the image into fixed-size patches (e.g. 16×16), embeds each patch as a token, and runs a Transformer encoder over the patch sequence.',
      'ViT has weaker built-in image priors than a CNN (no locality or translation-invariance bias), so it needs large pretraining data such as ImageNet-21k or JFT-300M to match a CNN.',
      'Once pretrained, ViT transfers with the same strategies: feature extraction, partial fine-tuning, full fine-tuning, PEFT.',
    ],
  },
  {
    id: 'nlp', name: 'NLP — BERT and GPT', color: '#5ee0ff',
    modality: 'text',
    pretrain: 'Large unlabelled text corpora',
    model: 'BERT (encoder-only), RoBERTa, GPT (decoder-only)',
    objective: 'BERT: masked language modelling (+ next-sentence prediction in the original); GPT: next-token prediction',
    adapt: 'Add a task head and fine-tune, freeze the Transformer and train the head, use prompting, or apply PEFT such as LoRA.',
    tasks: 'Classification, NER, question answering, summarisation, generation',
    facts: [
      'BERT reads text in both directions, so it is strong at understanding tasks: sentiment, named entity recognition, extractive QA.',
      'GPT reads left to right and predicts the next token, so it is strong at generation: text completion, summaries, dialogue.',
      'The transfer strategy mirrors vision: freeze + light head, full fine-tune at low learning rate, or parameter-efficient fine-tuning for very large models.',
    ],
  },
  {
    id: 'audio', name: 'Audio — wav2vec', color: '#ff9d5c',
    modality: 'raw audio waveform',
    pretrain: 'Large unlabelled speech audio',
    model: 'wav2vec / wav2vec 2.0',
    objective: 'Self-supervised: mask parts of the latent speech sequence and predict them from the surrounding audio',
    adapt: 'Fine-tune on a small labelled dataset of audio + transcripts.',
    tasks: 'Automatic speech recognition, speaker identification, keyword spotting, emotion recognition',
    facts: [
      'A convolutional feature encoder turns the raw waveform into latent speech vectors; these are quantised into discrete units.',
      'A Transformer predicts the masked latent units from context — like BERT masked language modelling, but on audio.',
      'Unlabelled speech is far more abundant than transcribed speech, so pretraining works even for low-resource languages.',
    ],
  },
  {
    id: 'cross', name: 'Cross-modality — CLIP', color: '#a78bfa',
    modality: 'image + text together',
    pretrain: 'Hundreds of millions of image–caption pairs from the web',
    model: 'CLIP: an image encoder and a text encoder trained together',
    objective: 'Contrastive: matching image–caption pairs get close embeddings, wrong pairs get far apart',
    adapt: 'Zero-shot classification: embed the class names as text prompts and compare with the image embedding.',
    tasks: 'Zero-shot image classification, image search, guiding generative models',
    facts: [
      'Both modalities land in one shared embedding space, so an image and a sentence can be compared directly with a dot product.',
      'Cross-modality transfer also works the simple way: convert audio to a spectrogram (treated as an image) and feed it to an image CNN.',
      'Shared Transformer blocks are the reason one architecture family now serves text, vision and audio.',
    ],
  },
];

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = { view: 'types', sel: 0, t: 0 };

    const viewSel = ui.segmented({
      label: 'topic', value: 'types',
      options: [
        { value: 'types', label: 'Types' },
        { value: 'what', label: 'What transfers' },
        { value: 'cross', label: 'Across modalities' },
      ],
      onChange: v => { st.view = v; st.sel = 0; rebuildPick(); },
    });
    const pickHost = ui.h('div');
    const infoEl = ui.h('div', { style: { fontSize: '11.5px', color: '#828d9f', lineHeight: '1.65' } });
    const reads = ui.reads([
      { key: 'domain', label: 'source → target domain', tone: '' },
      { key: 'task', label: 'source → target task', tone: 'acid' },
      { key: 'labels', label: 'target labels', tone: 'plasma' },
    ]);

    const pickGroup = ui.group('Select', pickHost);
    const readGroup = ui.group('Summary', reads.el);
    const infoGroup = ui.group('Details', infoEl);
    s.side.append(ui.group('Topic', viewSel.el), pickGroup, readGroup, infoGroup);

    let pick = null; // segmented control for current view
    function rebuildPick() {
      pickHost.innerHTML = '';
      const items = st.view === 'types' ? TYPES : st.view === 'what' ? WHAT : CROSS;
      pick = ui.segmented({
        label: 'choose one', value: items[0].id,
        options: items.map(x => ({ value: x.id, label: x.name.split(' ')[0].split(' — ')[0].replace('-based', '') })),
        onChange: v => { st.sel = items.findIndex(x => x.id === v); refresh(); },
      });
      pickHost.appendChild(pick.el);
      st.sel = 0;
      refresh();
    }

    function refresh() {
      if (st.view === 'types') {
        const t = TYPES[st.sel];
        infoEl.innerHTML = `<b style="color:${t.color}">${t.name}</b><br>${t.def}<br><br><b style="color:#e9edf5">Example:</b> ${t.example}<br><br><b style="color:#e9edf5">Why it is used:</b> ${t.why}`;
        reads.set('domain', t.domainNote);
        reads.set('task', t.taskNote);
        reads.set('labels', t.labels);
      } else if (st.view === 'what') {
        const w = WHAT[st.sel];
        infoEl.innerHTML = `<b style="color:${w.color}">${w.name} transfer</b><br>${w.def}<br><br><b style="color:#e9edf5">Example:</b> ${w.example}`;
        reads.set('domain', '—');
        reads.set('task', 'what is transferred');
        reads.set('labels', w.name.toLowerCase());
      } else {
        const c = CROSS[st.sel];
        infoEl.innerHTML = `<b style="color:${c.color}">${c.name}</b><br><br>
          <b style="color:#e9edf5">Pretraining data:</b> ${c.pretrain}<br>
          <b style="color:#e9edf5">Model:</b> ${c.model}<br>
          <b style="color:#e9edf5">Pretraining objective:</b> ${c.objective}<br>
          <b style="color:#e9edf5">Adaptation:</b> ${c.adapt}<br>
          <b style="color:#e9edf5">Target tasks:</b> ${c.tasks}`;
        reads.set('domain', c.modality);
        reads.set('task', c.tasks.split(',')[0]);
        reads.set('labels', 'small labelled set');
      }
    }

    // ---------- drawing ----------
    function node(ctx, x, y, w, h, title, lines, color, fill) {
      rr(ctx, x, y, w, h, 8);
      ctx.fillStyle = fill || '#0e1117'; ctx.fill();
      ctx.strokeStyle = color; ctx.lineWidth = 1.4; ctx.stroke();
      text(ctx, title, x + 10, y + 19, { size: 10.5, mono: true, color, weight: 650 });
      (lines || []).forEach((ln, i) => text(ctx, ln, x + 10, y + 36 + i * 13, { size: 8.8, mono: true, color: '#828d9f' }));
    }

    function drawTypes(ctx, W, H, t) {
      const y0 = 86;
      const bw = (W - 60) / 2, bh = 96;
      node(ctx, 20, y0, bw, bh, 'SOURCE', ['domain  Ds', 'task    Ts', 'large labelled data'], '#5ee0ff');
      node(ctx, W - 20 - bw, y0, bw, bh, 'TARGET', ['domain  Dt', 'task    Tt', 'new problem, small data'], t.color);

      // relation markers
      const rx = W / 2, ry = y0 + bh + 34;
      arrow(ctx, 20 + bw + 3, y0 + bh / 2, W - 20 - bw - 3, y0 + bh / 2, t.color, 2.2, 7);
      text(ctx, 'transfer knowledge', rx, y0 - 10, { size: 9.5, mono: true, color: t.color, align: 'center' });

      // domain / task comparison chips
      const chipW = 230, chipH = 40;
      const cx1 = rx - chipW - 10, cx2 = rx + 10, cy = y0 + bh + 30;
      const chips = [
        { x: cx1, label: 'DOMAIN  Ds → Dt', val: t.domainNote, same: t.domainSame },
        { x: cx2, label: 'TASK  Ts → Tt', val: t.taskNote, same: t.taskSame },
      ];
      chips.forEach(ch => {
        const neutral = ch.val.includes('same or different');
        const col = ch.same ? '#4ade80' : neutral ? '#5ee0ff' : '#ff6b8a';
        rr(ctx, ch.x, cy, chipW, chipH, 7);
        ctx.fillStyle = ch.same ? '#0f1712' : neutral ? '#0d141a' : '#171017'; ctx.fill();
        ctx.strokeStyle = col; ctx.lineWidth = 1.2; ctx.stroke();
        text(ctx, ch.label, ch.x + 10, cy + 16, { size: 8.5, mono: true, color: '#596375' });
        text(ctx, ch.val, ch.x + 10, cy + 32, { size: 10, mono: true, color: col });
      });

      // condition line
      const cy2 = cy + chipH + 34;
      text(ctx, t.labels, W / 2, cy2, { size: 10.5, mono: true, color: '#e9edf5', align: 'center' });
      const maxChars = Math.floor((W - 60) / 5.4);
      const wrap = (str, prefix = '') => {
        const words = (prefix + str).split(' ');
        const lines = [];
        let line = '';
        for (const w of words) {
          if ((line + ' ' + w).trim().length > maxChars) { lines.push(line.trim()); line = w; }
          else line = (line + ' ' + w).trim();
        }
        if (line) lines.push(line);
        return lines;
      };
      let ly = cy2 + 22;
      wrap(t.def).forEach(l => { text(ctx, l, W / 2, ly, { size: 9, mono: true, color: '#596375', align: 'center' }); ly += 14; });
      ly += 6;
      wrap(t.example, 'example: ').forEach(l => { text(ctx, l, W / 2, ly, { size: 9, mono: true, color: t.color, align: 'center' }); ly += 14; });
    }

    function drawWhat(ctx, W, H, w) {
      const y0 = 86;
      const bw = W * 0.27, bh = 92;
      const x1 = 20, x2 = W / 2 - bw / 2, x3 = W - 20 - bw;
      node(ctx, x1, y0, bw, bh, 'SOURCE', ['data + labels', 'learned knowledge'], '#5ee0ff');
      node(ctx, x3, y0, bw, bh, 'TARGET', ['new data', 'new task'], w.color);
      arrow(ctx, x1 + bw + 4, y0 + bh / 2, x2 - 4, y0 + bh / 2, '#5ee0ff', 1.6, 6);
      arrow(ctx, x2 + bw + 4, y0 + bh / 2, x3 - 4, y0 + bh / 2, w.color, 1.6, 6);
      node(ctx, x2, y0, bw, bh, w.name, ['what moves'], w.color, '#12160f');

      // illustration box
      const iy = y0 + bh + 30, ih = H - iy - 54;
      rr(ctx, 20, iy, W - 40, ih, 9);
      ctx.fillStyle = '#0c0f15'; ctx.fill();
      ctx.strokeStyle = '#1d222d'; ctx.lineWidth = 1; ctx.stroke();

      const cx = W / 2, cy = iy + ih / 2;
      if (w.icon === 'weights') {
        // source points with weights
        for (let i = 0; i < 9; i++) {
          const x = 60 + i * ((W - 140) / 9), r = 3 + (i % 3) * 1.6;
          const near = i > 4;
          ctx.save();
          ctx.fillStyle = near ? '#5ee0ff' : '#2b3340';
          ctx.beginPath(); ctx.arc(x, cy, r + (near ? 2 : 0), 0, Math.PI * 2); ctx.fill();
          ctx.restore();
          text(ctx, near ? 'w=1.0' : 'w=0.2', x, cy + 26, { size: 8, mono: true, color: near ? '#5ee0ff' : '#3d4553', align: 'center' });
        }
        text(ctx, 'source samples near the target distribution get larger weight', W / 2, cy - 34, { size: 9.5, mono: true, color: '#828d9f', align: 'center' });
      } else if (w.icon === 'features') {
        // two clusters mapped into one shared box
        const boxW = 190, boxH = 110, bx = cx - boxW / 2, by = cy - boxH / 2 + 8;
        rr(ctx, bx, by, boxW, boxH, 8); ctx.strokeStyle = '#c9f24d'; ctx.lineWidth = 1.4; ctx.stroke();
        text(ctx, 'shared feature space', cx, by - 10, { size: 9, mono: true, color: '#c9f24d', align: 'center' });
        for (let i = 0; i < 8; i++) {
          const x = bx + 24 + (i % 4) * 44, y = by + 28 + Math.floor(i / 4) * 44 + (i % 2) * 8;
          ctx.save(); ctx.fillStyle = i < 4 ? '#5ee0ff' : '#ff9d5c';
          ctx.beginPath(); ctx.arc(x, y, 5, 0, Math.PI * 2); ctx.fill(); ctx.restore();
        }
        text(ctx, 'source →   ← target', cx, by + boxH + 18, { size: 9, mono: true, color: '#828d9f', align: 'center' });
      } else if (w.icon === 'params') {
        // layer stack copied
        for (let l = 0; l < 4; l++) {
          const lx = cx - 130 + l * 66;
          rr(ctx, lx, cy - 42, 54, 68, 6);
          ctx.fillStyle = l < 3 ? '#101a14' : '#181109'; ctx.fill();
          ctx.strokeStyle = l < 3 ? '#4ade80' : '#ff9d5c'; ctx.lineWidth = 1.3; ctx.stroke();
          text(ctx, 'L' + (l + 1), lx + 27, cy - 4, { size: 9.5, mono: true, color: l < 3 ? '#4ade80' : '#ff9d5c', align: 'center' });
        }
        text(ctx, 'pretrained weights copied, then trained further', cx, cy + 48, { size: 9.5, mono: true, color: '#828d9f', align: 'center' });
      } else {
        // relational graph
        const nodes = [[-110, -20], [-40, 26], [30, -26], [100, 14], [0, -36], [70, -4]];
        const edges = [[0, 1], [1, 2], [2, 3], [0, 5], [5, 4], [4, 2], [3, 5]];
        edges.forEach(([a, b]) => {
          ctx.save(); ctx.strokeStyle = '#3d4553'; ctx.lineWidth = 1.2;
          ctx.beginPath(); ctx.moveTo(cx + nodes[a][0], cy + nodes[a][1]); ctx.lineTo(cx + nodes[b][0], cy + nodes[b][1]); ctx.stroke();
          ctx.restore();
        });
        nodes.forEach(([dx, dy], i) => {
          ctx.save(); ctx.fillStyle = i % 2 ? '#ff6b8a' : '#ff9d5c';
          ctx.beginPath(); ctx.arc(cx + dx, cy + dy, 6, 0, Math.PI * 2); ctx.fill(); ctx.restore();
        });
        text(ctx, 'relations (edges) learned on the source graph are reused on the target graph', cx, cy + 58, { size: 9, mono: true, color: '#828d9f', align: 'center' });
      }
    }

    function drawCross(ctx, W, H, c, t) {
      const y0 = 80;
      const bw = (W - 56) / 3, bh = 104;
      const maxCh = Math.max(14, Math.floor((bw - 20) / 5.1));
      const wrap = (str) => {
        const words = str.split(' ');
        const lines = [];
        let line = '';
        for (const w of words) {
          if ((line + ' ' + w).trim().length > maxCh) { lines.push(line.trim()); line = w; }
          else line = (line + ' ' + w).trim();
        }
        if (line) lines.push(line);
        return lines.slice(0, 5);
      };
      const boxes = [
        { title: 'PRETRAIN', lines: wrap(c.pretrain + ' · ' + c.objective), col: '#5ee0ff' },
        { title: 'BACKBONE', lines: [c.model.split(' — ')[0], c.model.includes(' — ') ? c.model.split(' — ')[1] : '', 'learned representations'].filter(Boolean), col: c.color },
        { title: 'ADAPT + TASK', lines: wrap(c.tasks + ' · small labelled target set'), col: '#4ade80' },
      ];
      boxes.forEach((b, i) => {
        const x = 20 + i * (bw + 8);
        node(ctx, x, y0, bw, bh, b.title, [], b.col);
        let ly = y0 + 37;
        b.lines.forEach(ln => {
          wrap(ln).forEach(sub => {
            if (ly > y0 + bh - 8) return;
            text(ctx, sub, x + 10, ly, { size: 8.3, mono: true, color: '#828d9f' });
            ly += 12;
          });
        });
        if (i < 2) arrow(ctx, x + bw + 0.5, y0 + bh / 2, x + bw + 8.5, y0 + bh / 2, '#3d4553', 1.4, 4);
      });

      if (c.id === 'cross') {
        // two encoders into shared space
        const my = y0 + bh + 38, mh = H - my - 50;
        const ex = 30, ew = (W - 90) / 2, eh = 46;
        node(ctx, ex, my, ew, eh, 'IMAGE ENCODER', ['photo → vector'], '#c9f24d');
        node(ctx, W - 30 - ew, my, ew, eh, 'TEXT ENCODER', ['\u201ca dog on grass\u201d → vector'], '#5ee0ff');
        const cx = W / 2, cy = my + eh + 36;
        arrow(ctx, ex + ew / 2, my + eh + 2, cx - 30, cy - 10, '#c9f24d', 1.5, 5);
        arrow(ctx, W - 30 - ew / 2, my + eh + 2, cx + 30, cy - 10, '#5ee0ff', 1.5, 5);
        rr(ctx, cx - 120, cy - 10, 240, 36, 8);
        ctx.fillStyle = '#151025'; ctx.fill();
        ctx.strokeStyle = '#a78bfa'; ctx.lineWidth = 1.4; ctx.stroke();
        text(ctx, 'shared embedding space', cx, cy + 12, { size: 9.5, mono: true, color: '#a78bfa', align: 'center' });
        text(ctx, 'cosine similarity = match score', cx, cy + 46, { size: 9, mono: true, color: '#828d9f', align: 'center' });
        text(ctx, 'zero-shot: compare image embedding with text prompts of the class names', cx, cy + 64, { size: 8.8, mono: true, color: '#596375', align: 'center' });
      } else {
        // fact lines
        let fy = y0 + bh + 30;
        text(ctx, 'key points', 24, fy, { size: 9.5, mono: true, color: '#596375' });
        fy += 18;
        c.facts.forEach(f => {
          const words = f.split(' ');
          let line = '', ln = 0;
          const maxW = W - 60;
          ctx.save(); ctx.font = '400 9.5px ui-monospace,Consolas,monospace';
          ctx.restore();
          const approxChars = Math.floor(maxW / 5.9);
          const lines = [];
          for (const w of words) {
            if ((line + ' ' + w).trim().length > approxChars) { lines.push(line.trim()); line = w; }
            else line = (line + ' ' + w).trim();
          }
          if (line) lines.push(line);
          lines.forEach(l => {
            text(ctx, '• ' + (ln === 0 ? '' : '  ') + l, 24, fy, { size: 9.5, mono: true, color: '#a6b0bf' });
            fy += 14; ln++;
          });
          fy += 6;
          if (fy > H - 40) return;
        });
      }
    }

    function draw(dt) {
      st.t += dt;
      const { ctx, w: W, h: H } = s;
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      const titles = {
        types: 'Types of transfer learning — Q17',
        what: 'What is transferred — Q17',
        cross: 'Transfer learning across modalities — Q18',
      };
      text(ctx, titles[st.view], 20, 26, { size: 13.5, mono: true, color: '#e9edf5' });
      text(ctx, 'reuse source knowledge (Ds, Ts) on a target problem (Dt, Tt), where Ds ≠ Dt or Ts ≠ Tt',
        20, 46, { size: 9, mono: true, color: '#596375' });

      if (st.view === 'types') drawTypes(ctx, W, H, TYPES[st.sel]);
      else if (st.view === 'what') drawWhat(ctx, W, H, WHAT[st.sel]);
      else drawCross(ctx, W, H, CROSS[st.sel], st.t);
    }

    rebuildPick();
    kit.loop(draw);

    section(root, null,
      ui.formula('transfer learning: D<sub>s</sub>, T<sub>s</sub> &nbsp;→&nbsp; D<sub>t</sub>, T<sub>t</sub> &nbsp; with D<sub>s</sub> ≠ D<sub>t</sub> or T<sub>s</sub> ≠ T<sub>t</sub>'),
      ui.h('p', { html: '<strong>Why transfer learning is needed.</strong> Most real target problems — local crop diseases, a medical imaging task, a factory-line defect detector — have only hundreds or a few thousand labelled examples. A deep network trained from random weights on that little data overfits. Pretrained weights already encode general patterns: edges and textures in vision, syntax and meaning in text. Transfer learning gives <strong>less data needed, less compute, faster convergence and better generalisation</strong>.' }),
      ui.table(['Type', 'Source / target domain', 'Source / target task', 'Example'], [
        ['<b>Inductive</b> transfer learning', 'Same or different', '<b>Different</b>', 'ImageNet-pretrained CNN fine-tuned for flower species; BERT fine-tuned for sentiment analysis'],
        ['<b>Transductive</b> transfer learning', '<b>Different</b>', '<b>Same</b>', 'Domain adaptation: sentiment classifier trained on product reviews applied to tweets'],
        ['<b>Unsupervised</b> transfer learning', 'Different', 'Different, target unlabelled', 'Self-supervised pretrained features used to cluster unlabelled images'],
      ]),
      ui.table(['By what is transferred', 'Meaning', 'Example'], [
        ['<b>Instance-based</b>', 'Re-weight source samples so they help the target task', 'Down-weight source samples unlike the target data'],
        ['<b>Feature-based</b>', 'Map source and target data into a shared feature space', 'Use pretrained CNN features; domain-adversarial alignment'],
        ['<b>Parameter-based</b>', 'Share model parameters or priors — most common in deep learning', 'Reuse ImageNet CNN weights and fine-tune'],
        ['<b>Relational-based</b>', 'Transfer relationships between data points', 'Relation patterns in a social network graph (less common)'],
      ]),
      ui.h('p', { html: '<strong>Negative transfer.</strong> Transfer helps only when source and target are related. If the source task is very different from the target task, a transferred model can perform worse than one trained from scratch. That is called negative transfer.' }),
      ui.h('p', { html: '<strong>Across modalities (Q18).</strong> A modality is a type of data: image, text, audio. The same pretrain-then-adapt idea works in all three. In <b>vision</b>, a CNN or a Vision Transformer (ViT) is pretrained on ImageNet and then adapted. In <b>NLP</b>, BERT (bidirectional, masked language modelling) and GPT (causal, next-token prediction) are pretrained on large text and then fine-tuned or prompted. In <b>audio</b>, wav2vec 2.0 is pretrained self-supervised on unlabelled speech by predicting masked latent audio units, then fine-tuned on a small labelled set for speech recognition. In <b>cross-modality</b>, CLIP trains an image encoder and a text encoder together on image–caption pairs with a contrastive objective, so both land in one shared embedding space; zero-shot classification compares an image with text prompts. Audio can also cross into vision by converting the waveform to a spectrogram and using an image model.' }),
      ui.callout('<b>Exam (Q17, Q18).</b> For Q17 give the three types with the domain/task table and one example each, then the four "what is transferred" categories, and mention negative transfer. For Q18 structure the answer by modality: vision (CNN/ViT), NLP (BERT/GPT), audio (wav2vec), plus cross-modality (CLIP, shared embedding space). State the common strategies: feature extraction, partial or full fine-tuning, and PEFT such as LoRA.')
    );
  },
};
