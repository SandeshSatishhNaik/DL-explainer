# Deep Learning Atlas

An interactive visualizer for the whole `UE24AI3501` Deep Learning syllabus — 30 modules,
one per exam question, every one of them driven by real computation rather than a canned animation.

Zero dependencies. No build step. Hand-written ES modules and CSS.

## Run it

Double-click **`Start Atlas.bat`** — it starts a small local server and opens the browser.

Or from a terminal:

```bash
node serve.mjs          # → http://127.0.0.1:5180/
node serve.mjs --no-open
```

A server is required. Browsers block `import` from `file://` as a CORS error, so opening
`index.html` directly by double-click will show a blank page.

## What's in it

| Unit | Modules |
| --- | --- |
| 1 — Foundations | neuron, activations, perceptron, mlp, loss, gradient-descent, backprop, regularization, dropout, batchnorm |
| 2 — CNNs | convolution, pooling, cnn3d, classic-cnns, vgg16, transfer-learning |
| 3 — Modern CNNs | resnet, efficientnet |
| 4 — Sequence models | rnn, lstm, gru |
| 5 — Attention & LLMs | attention, transformer, llm-families, metrics |
| 6 — Practice | complexity, hyperparams, parallelism, mixed-precision, compression |

Good places to start: **MLP** (train a real network on a spiral dataset), **Gradient Descent**
(run the optimiser and watch it fall into a valley), **CNN 3D** (drag a real convolutional
network in three dimensions), **Attention** (see the actual softmax weights), **VGG16**
(parametrised end to end), **Parallelism** (why 4 GPUs sometimes give you 1×).

## Honesty about what is real

- Real: every forward pass, gradient, convolution, pooling operation, softmax, BLEU/ROUGE score,
  quantisation error, batch-norm statistic, dropout mask, attention weight, FLOP count and
  parameter count.
- Illustrative: the **weights** of VGG16 / ResNet50 / EfficientNet. The architectures, tensor
  shapes and parameter counts are exact (VGG16 = 137,177,896 ≈ 138M, of which fc6 alone is
  102,764,544 ≈ 75%); the learned filters are synthetic, because shipping the real 500 MB
  checkpoint would defeat the point of a page that loads instantly.

## Layout

```
index.html          shell, sidebar, topbar
css/                tokens · base · components · viz
js/main.js          hash router, sidebar, search, progress (localStorage)
js/registry.js      the 30-module catalogue and exam mapping
js/core/            math · canvas · viz3d (custom 3D projector) · ui · scaffold
js/modules/         one file per module, lazily import()ed
serve.mjs           zero-dependency static server
```

Each module exports `{ mount(root, kit) }` and uses `kit.loop(fn)`, so its animation loop is
cancelled automatically when you navigate away.
