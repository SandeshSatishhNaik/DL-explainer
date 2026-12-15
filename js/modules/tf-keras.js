import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { fmtInt } from '../core/math.js';
import { text, rr, arrow } from '../core/canvas.js';

const STEPS = [
  {
    id: 'collect', name: '1 · Collect data', sub: 'MNIST digits',
    desc: 'Get a labelled dataset. For the course example it is MNIST: 70,000 handwritten digits (28×28 grayscale) with labels 0–9. Split it into train, validation and test sets.',
    code: `(x_train, y_train), (x_test, y_test) =\n    tf.keras.datasets.mnist.load_data()\nprint(x_train.shape)   # (60000, 28, 28)`,
    note: 'Labels must match the output layer. 10 digit classes means the last layer needs 10 units.',
  },
  {
    id: 'prep', name: '2 · Preprocess', sub: 'resize · normalise',
    desc: 'Make the data easy for the network to learn from. Resize inputs to one shape, scale pixel values to 0–1, and flatten each 28×28 image into a 784-value vector for a dense network.',
    code: `x_train = x_train.astype('float32') / 255.0\nx_test  = x_test.astype('float32') / 255.0\nx_train = x_train.reshape(-1, 784)`,
    note: 'Normalisation keeps activations small, so gradients are stable and training converges faster.',
  },
  {
    id: 'build', name: '3 · Build model', sub: 'Sequential stack',
    desc: 'Stack the layers in order. Each Dense layer is a matrix multiply plus a bias, then an activation. The last layer uses softmax to give 10 class probabilities.',
    code: null, // built dynamically from the controls
    note: 'Keras is the high-level API of TensorFlow. Sequential is the simple linear stack; Functional or Model subclassing adds branches and skip connections.',
  },
  {
    id: 'train', name: '4 · Train', sub: 'compile · fit',
    desc: 'Compile fixes three things: the optimiser (how weights move), the loss (how wrong the prediction is) and the metric (how to score it). Fit then loops over batches of data and updates the weights by backpropagation.',
    code: `model.compile(optimizer='adam',\n              loss='sparse_categorical_crossentropy',\n              metrics=['accuracy'])\nmodel.fit(x_train, y_train, epochs=10,\n          batch_size=32, validation_split=0.1)`,
    note: 'Sparse categorical cross-entropy expects integer labels 0–9. Use categorical cross-entropy if labels are one-hot vectors.',
  },
  {
    id: 'eval', name: '5 · Evaluate', sub: 'unseen test set',
    desc: 'Score the trained model on data it never saw. The test set is the honest measure. The validation split during training tells you when to stop.',
    code: `test_loss, test_acc = model.evaluate(x_test, y_test)\nprint('Test accuracy:', test_acc)`,
    note: 'High training accuracy with low test accuracy is overfitting. Add dropout, regularisation or more data.',
  },
  {
    id: 'predict', name: '6 · Predict', sub: 'use the model',
    desc: 'Send a new input through the same preprocessing and call predict. The output is a probability vector; argmax gives the class.',
    code: `probs = model.predict(x_test[:1])\nprint(probs.argmax())   # predicted digit 0..9`,
    note: 'The same preprocessing must be applied at inference time. A different scale on new inputs breaks the predictions.',
  },
];

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = { step: 0, layers: 2, units: 32, act: 'relu', t: 0 };

    const stepTabs = ui.tabs(STEPS.map(x => ({ label: x.name.split(' · ')[0], value: x.id })), (id) => {
      st.step = STEPS.findIndex(x => x.id === id);
      refresh();
    });
    const layersS = ui.slider({
      label: 'hidden layers', min: 1, max: 4, step: 1, value: st.layers,
      format: v => v, onInput: v => { st.layers = v; refresh(); },
    });
    const unitsS = ui.slider({
      label: 'units per hidden layer', min: 8, max: 128, step: 8, value: st.units,
      format: v => v, onInput: v => { st.units = v; refresh(); },
    });
    const actSel = ui.segmented({
      label: 'hidden activation', value: 'relu',
      options: [{ value: 'relu', label: 'ReLU' }, { value: 'tanh', label: 'tanh' }, { value: 'sigmoid', label: 'sigmoid' }],
      onChange: v => { st.act = v; refresh(); },
    });

    const stepTitle = ui.h('div', { style: { fontSize: '13px', color: '#e9edf5', fontWeight: 600, marginBottom: '4px' } });
    const stepDesc = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', lineHeight: '1.6', margin: '0 0 8px' } });
    const stepNote = ui.h('p', { style: { fontSize: '11px', color: '#ff9d5c', lineHeight: '1.55', margin: '8px 0 0' } });
    const codeHost = ui.h('div');

    const reads = ui.reads([
      { key: 'shape', label: 'input → output', tone: '' },
      { key: 'params', label: 'parameters', tone: 'acid' },
      { key: 'loss', label: 'loss', tone: 'plasma' },
      { key: 'opt', label: 'optimiser', tone: '' },
    ]);

    s.side.append(
      ui.group('Workflow step', stepTabs.el, stepTitle, stepDesc, codeHost, stepNote),
      ui.group('Model controls', layersS.el, unitsS.el, actSel.el),
      ui.group('Model summary', reads.el)
    );

    function arch() {
      const layers = [];
      layers.push({ name: 'Input', shape: '784', units: 784, kind: 'in' });
      let prev = 784;
      for (let i = 0; i < st.layers; i++) {
        const p = prev * st.units + st.units;
        layers.push({ name: 'Dense ' + st.units + ' ' + st.act, shape: String(st.units), kind: 'hidden', params: p });
        prev = st.units;
      }
      const po = prev * 10 + 10;
      layers.push({ name: 'Dense 10 softmax', shape: '10', kind: 'out', params: po });
      const total = layers.reduce((a, l) => a + (l.params || 0), 0);
      return { layers, total };
    }

    function modelCode() {
      const lines = ['from tensorflow.keras.models import Sequential', 'from tensorflow.keras.layers import Dense', '', 'model = Sequential(['];
      lines.push(`    Dense(${st.units}, activation='${st.act}', input_shape=(784,)),`);
      for (let i = 1; i < st.layers; i++) lines.push(`    Dense(${st.units}, activation='${st.act}'),`);
      lines.push(`    Dense(10, activation='softmax')`);
      lines.push('])');
      return lines.join('\n');
    }

    function refresh() {
      const step = STEPS[st.step];
      stepTitle.textContent = step.name + ' — ' + step.sub;
      stepDesc.textContent = step.desc;
      stepNote.textContent = step.note;
      codeHost.innerHTML = '';
      codeHost.appendChild(ui.code(step.code || modelCode()));
      const A = arch();
      reads.set('shape', '784 → ' + st.units + ' → 10');
      reads.set('params', fmtInt(A.total));
      reads.set('loss', st.step >= 3 ? 'sparse categorical CE' : '—');
      reads.set('opt', st.step >= 3 ? 'Adam' : '—');
    }

    let boxes = [];
    function draw(dt) {
      st.t += dt;
      const { ctx, w: W, h: H } = s;
      const compact = W < 560;
      const A0 = arch(), n0 = A0.layers.length;
      const dTopC = 206, rowHC = 34, rgC = 8;
      const wantH = dTopC + n0 * (rowHC + rgC) - rgC + 36;
      if (compact !== st.tall || (compact && st.wantH !== wantH)) {
        st.tall = compact; st.wantH = wantH;
        s.setHeight(compact ? wantH : null);
      }
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      text(ctx, 'Deep learning development workflow in TensorFlow / Keras', 20, 26, { size: 13.5, mono: true, color: '#e9edf5' });
      text(ctx, 'click any stage to see what happens there and the Keras code that does it', 20, 44, { size: 9.8, mono: true, color: '#596375' });

      // ---------- phone: 3 x 2 pipeline, one row per layer ----------
      if (compact) {
        const gap = 8, bw = (W - 40 - gap * 2) / 3, bh = 48, top = 64;
        boxes = [];
        STEPS.forEach((step, i) => {
          const x = 20 + (i % 3) * (bw + gap), y = top + Math.floor(i / 3) * (bh + 12);
          const on = i === st.step, done = i < st.step;
          const col = on ? '#c9f24d' : done ? '#4ade80' : '#2b3340';
          ctx.save();
          rr(ctx, x, y, bw, bh, 8);
          ctx.fillStyle = on ? '#12160f' : '#0e1117'; ctx.fill();
          ctx.strokeStyle = col; ctx.lineWidth = on ? 2 : 1.2;
          if (on) { ctx.shadowColor = col; ctx.shadowBlur = 10; }
          ctx.stroke(); ctx.restore();
          const [num, label] = step.name.split(' · ');
          text(ctx, `${num} · ${label}`, x + bw / 2, y + 19, { size: 9.5, mono: true, color: on ? '#e9edf5' : col, align: 'center', weight: on ? 700 : 500 });
          text(ctx, step.sub, x + bw / 2, y + 35, { size: 8.5, mono: true, color: on ? '#b9c4d4' : '#596375', align: 'center' });
          if (on) {
            const px = x + 8 + ((st.t * 0.35) % 1) * (bw - 16);
            ctx.save(); ctx.fillStyle = '#c9f24d'; ctx.shadowColor = '#c9f24d'; ctx.shadowBlur = 8;
            ctx.beginPath(); ctx.arc(px, y + bh - 5, 2.2, 0, Math.PI * 2); ctx.fill(); ctx.restore();
          }
          boxes.push({ x, y, w: bw, h: bh, i });
        });

        const dTop = dTopC;
        text(ctx, 'The model built in step 3 — a Multilayer Perceptron for MNIST', 20, dTop - 12, { size: 9.8, mono: true, color: '#596375' });
        A0.layers.forEach((layer, i) => {
          const y = dTop + i * (rowHC + rgC);
          const isIn = layer.kind === 'in', isOut = layer.kind === 'out';
          const col = isIn ? '#5ee0ff' : isOut ? '#ff9d5c' : '#c9f24d';
          ctx.save();
          rr(ctx, 20, y, W - 40, rowHC, 8);
          ctx.fillStyle = '#0e1117'; ctx.fill();
          ctx.strokeStyle = col; ctx.globalAlpha = 0.65; ctx.lineWidth = 1.2; ctx.stroke();
          ctx.restore();
          const dots = isIn ? 4 : isOut ? 3 : Math.min(5, Math.max(2, Math.round(st.units / 32) + 1));
          for (let k = 0; k < dots; k++) {
            ctx.save(); ctx.fillStyle = col; ctx.globalAlpha = 0.85;
            ctx.beginPath(); ctx.arc(36 + k * 9, y + rowHC / 2, 2.6, 0, Math.PI * 2); ctx.fill(); ctx.restore();
          }
          text(ctx, layer.name, 36 + dots * 9 + 6, y + rowHC / 2 + 3.5, { size: 9.8, mono: true, color: col, weight: 650 });
          text(ctx, `shape ${layer.shape} · ${isIn ? 'input' : fmtInt(layer.params) + ' params'}`, W - 32, y + rowHC / 2 + 3.5, { size: 9, mono: true, color: isIn ? '#5ee0ff' : '#c9d2df', align: 'right' });
        });

        text(ctx, `activation ${st.act} · softmax over 10 digits · total ${fmtInt(A0.total)} params`, 20, H - 14, { size: 9.5, mono: true, color: '#828d9f' });
        s.canvas.style.cursor = 'pointer';
        return;
      }

      // ---------- pipeline strip ----------
      const gap = 8, bw = (W - 40 - gap * 5) / 6, top = 70, bh = 64;
      boxes = [];
      STEPS.forEach((step, i) => {
        const x = 20 + i * (bw + gap);
        const on = i === st.step, done = i < st.step;
        const col = on ? '#c9f24d' : done ? '#4ade80' : '#2b3340';
        ctx.save();
        rr(ctx, x, top, bw, bh, 8);
        ctx.fillStyle = on ? '#12160f' : '#0e1117'; ctx.fill();
        ctx.strokeStyle = col; ctx.lineWidth = on ? 2 : 1.2;
        if (on) { ctx.shadowColor = col; ctx.shadowBlur = 10; }
        ctx.stroke(); ctx.restore();

        if (on) {
          rr(ctx, x + 4, top + bh + 4, bw - 8, 2.5, 1.5);
          ctx.save(); ctx.fillStyle = '#c9f24d'; ctx.fill(); ctx.restore();
        }
        const [num, label] = step.name.split(' · ');
        text(ctx, num, x + bw / 2, top + 20, { size: 11, mono: true, color: col, align: 'center', weight: 700 });
        text(ctx, label, x + bw / 2, top + 37, { size: 9, mono: true, color: on ? '#e9edf5' : '#828d9f', align: 'center' });
        text(ctx, step.sub, x + bw / 2, top + 52, { size: 8, mono: true, color: '#4a5261', align: 'center' });
        boxes.push({ x, y: top, w: bw, h: bh, i });

        if (i < 5) arrow(ctx, x + bw + 0.5, top + bh / 2, x + bw + gap - 0.5, top + bh / 2, '#3d4553', 1.3, 4);
      });

      // pulse along the chosen stage
      const onBox = boxes[st.step];
      const px = onBox.x + ((st.t * 0.35) % 1) * onBox.w;
      ctx.save(); ctx.fillStyle = '#c9f24d'; ctx.shadowColor = '#c9f24d'; ctx.shadowBlur = 8;
      ctx.beginPath(); ctx.arc(px, top + bh + 14, 2.6, 0, Math.PI * 2); ctx.fill(); ctx.restore();

      // ---------- model diagram ----------
      const A = arch();
      const n = A.layers.length;
      const dTop = top + bh + 40;
      const dH = H - dTop - 74;
      const colW = (W - 40 - 12 * (n - 1)) / n;

      text(ctx, 'The model built in step 3 — a Multilayer Perceptron for MNIST', 20, dTop - 12, { size: 9.8, mono: true, color: '#596375' });

      A.layers.forEach((layer, i) => {
        const x = 20 + i * (colW + 12);
        const isIn = layer.kind === 'in', isOut = layer.kind === 'out';
        const col = isIn ? '#5ee0ff' : isOut ? '#ff9d5c' : '#c9f24d';
        ctx.save();
        rr(ctx, x, dTop, colW, dH, 9);
        ctx.fillStyle = '#0e1117'; ctx.fill();
        ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.stroke();
        ctx.restore();

        // neuron dots
        const dots = isIn ? 6 : isOut ? 4 : Math.min(8, Math.max(3, Math.round(st.units / 16) + 2));
        const cx = x + colW / 2;
        for (let k = 0; k < dots; k++) {
          const yy = dTop + 46 + k * Math.min(16, (dH - 110) / dots);
          ctx.save();
          ctx.fillStyle = col; ctx.globalAlpha = 0.28;
          ctx.beginPath(); ctx.arc(cx, yy, 4.5, 0, Math.PI * 2); ctx.fill();
          ctx.globalAlpha = 0.9;
          ctx.beginPath(); ctx.arc(cx, yy, 2.2, 0, Math.PI * 2); ctx.fill();
          ctx.restore();
        }

        text(ctx, layer.name.split(' ').slice(0, 2).join(' '), cx, dTop + 22, { size: 9, mono: true, color: col, align: 'center', weight: 650 });
        if (!isIn) text(ctx, layer.name.split(' ').slice(2).join(' '), cx, dTop + 35, { size: 8, mono: true, color: '#828d9f', align: 'center' });
        text(ctx, 'shape ' + layer.shape, cx, dTop + dH - 30, { size: 8.5, mono: true, color: '#828d9f', align: 'center' });
        text(ctx, isIn ? 'input' : fmtInt(layer.params) + ' params', cx, dTop + dH - 14, {
          size: 8.5, mono: true, color: isIn ? '#5ee0ff' : '#e9edf5', align: 'center',
        });

        if (i < n - 1) arrow(ctx, x + colW + 1, dTop + dH / 2, x + colW + 11, dTop + dH / 2, '#3d4553', 1.3, 4);
      });

      text(ctx, `hidden activation: ${st.act}  ·  output: softmax over 10 digits  ·  total parameters: ${fmtInt(A.total)}`,
        20, H - 22, { size: 9.5, mono: true, color: '#828d9f' });

      s.canvas.style.cursor = 'pointer';
    }

    s.canvas.addEventListener('pointerdown', (e) => {
      const r = s.canvas.getBoundingClientRect();
      const mx = e.clientX - r.left, my = e.clientY - r.top;
      const hit = boxes.find(b => mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h);
      if (hit) {
        st.step = hit.i;
        stepTabs.set(hit.i);
        refresh();
      }
    });

    refresh();
    kit.loop(draw);

    section(root, null,
      ui.formula('workflow: collect → preprocess → build → train → evaluate → predict'),
      ui.h('p', { html: '<strong>TensorFlow</strong> is an open-source deep learning framework by Google. It builds neural networks, trains them, predicts outputs, processes images, text and speech, and runs on CPU or GPU. <strong>Keras</strong> is its high-level API: you describe layers with simple Python calls and Keras builds the computation graph.' }),
      ui.formula(`from tensorflow.keras.models import Sequential<br>from tensorflow.keras.layers import Dense<br>model = Sequential()<br>model.add(Dense(8, activation='relu'))<br>model.add(Dense(1, activation='sigmoid'))`),
      ui.table(['Workflow step', 'What you do', 'MNIST example', 'Keras call'], [
        ['1 · Collect data', 'Gather a labelled dataset and split train / validation / test', 'MNIST handwritten digits with labels 0–9', '<code>mnist.load_data()</code>'],
        ['2 · Preprocess', 'Resize, normalise, flatten, encode labels', 'Scale pixels to 0–1, reshape 28×28 to 784', '<code>x / 255.0</code> · <code>reshape()</code>'],
        ['3 · Build model', 'Choose layers, units and activations', 'MLP: Dense hidden layers + softmax output', '<code>Sequential</code> · <code>Dense</code>'],
        ['4 · Train', 'Compile optimiser, loss and metric; fit over batches', 'Adam + sparse categorical cross-entropy, 10 epochs', '<code>compile()</code> · <code>fit()</code>'],
        ['5 · Evaluate', 'Measure accuracy and loss on unseen data', 'Test set of 10,000 digits', '<code>evaluate()</code>'],
        ['6 · Predict', 'Run new inputs through the same preprocessing', 'Recognise a digit as 0, 1, 2 … 9', '<code>predict()</code>'],
      ]),
      ui.h('p', { html: '<strong>Layer vocabulary.</strong> <code>Dense</code> is a fully connected layer. Other common Keras layers: <code>Conv2D</code>, <code>MaxPooling2D</code>, <code>Flatten</code>, <code>Dropout</code>, <code>BatchNormalization</code>, <code>Embedding</code>, <code>LSTM</code>, <code>GRU</code>. In the pretrained-model labs, <code>tf.keras.applications</code> loads VGG16 or ResNet50 with ImageNet weights in one line, and <code>image_dataset_from_directory</code> reads labelled image folders into batches.' }),
      ui.h('p', { html: '<strong>Why the workflow order matters.</strong> A model is only as good as its data pipeline. Normalisation must match between training and prediction. The loss must match the label format and the output activation: sigmoid with binary cross-entropy for two classes, softmax with categorical cross-entropy for many classes. The optimiser and learning rate control how fast the weights move. Each choice can be tuned as a hyperparameter.' }),
      ui.callout('<b>Exam (Q19, Q29).</b> Q19 asks you to design and implement a custom image classifier with a pretrained backbone. Write the workflow in order, then show the Keras steps: load the backbone with <code>include_top=False</code>, freeze its layers, add <code>GlobalAveragePooling2D</code> + a new <code>Dense</code> softmax head, <code>compile</code>, <code>fit</code>, <code>evaluate</code>. Q29 asks for grid and random search in code; Q21 asks for the hyperparameters — layers, units, learning rate, batch size, epochs, optimiser, activation, dropout rate.')
    );
  },
};
