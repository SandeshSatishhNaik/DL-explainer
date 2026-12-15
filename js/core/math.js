// ---------- core math + tiny neural net engine ----------
export const TAU = Math.PI * 2;
export const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
export const lerp = (a, b, t) => a + (b - a) * t;
export const mape = (v, a, b) => clamp((v - a) / (b - a), 0, 1);

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const sigmoid = (x) => 1 / (1 + Math.exp(-x));
export const dsigmoid = (y) => y * (1 - y);
export const tanh = Math.tanh;
export const dtanh = (y) => 1 - y * y;
export const relu = (x) => (x > 0 ? x : 0);
export const leaky = (x, s = 0.01) => (x > 0 ? x : x * s);
export const gelu = (x) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));
export const step = (x) => (x >= 0 ? 1 : 0);

export function softmax(z) {
  const out = new Float64Array(z.length);
  let max = -Infinity;
  for (let i = 0; i < z.length; i++) if (z[i] > max) max = z[i];
  let sum = 0;
  for (let i = 0; i < z.length; i++) { out[i] = Math.exp(z[i] - max); sum += out[i]; }
  for (let i = 0; i < z.length; i++) out[i] /= sum;
  return out;
}

export function activate(name, z) {
  const o = new Float64Array(z.length);
  for (let i = 0; i < z.length; i++) {
    const v = z[i];
    o[i] = name === 'relu' ? relu(v)
      : name === 'leaky' ? leaky(v)
      : name === 'tanh' ? tanh(v)
      : name === 'sigmoid' ? sigmoid(v)
      : name === 'gelu' ? gelu(v)
      : v;
  }
  return o;
}

export const ACT_FN = {
  sigmoid: (x) => sigmoid(x), tanh: (x) => tanh(x), relu: (x) => relu(x),
  leaky: (x) => leaky(x), gelu: (x) => gelu(x), identity: (x) => x,
};
export const ACT_DERIV = {
  sigmoid: (z, y) => dsigmoid(y), tanh: (z, y) => dtanh(y),
  relu: (z) => (z > 0 ? 1 : 0), leaky: (z) => (z > 0 ? 1 : 0.01),
  gelu: (z) => { const t = tanh(0.7978845608 * (z + 0.044715 * z ** 3)); return 0.5 * (1 + t) + 0.5 * z * (1 - t * t) * 0.7978845608 * (1 + 3 * 0.044715 * z * z); },
  identity: () => 1,
};

// ---------- ok: real MLP with adam ----------
export class MLP {
  constructor(sizes, opts = {}) {
    this.sizes = sizes.slice();
    this.act = opts.act || 'relu';
    this.outAct = opts.outAct || 'softmax';
    this.L = sizes.length - 1;
    const rnd = mulberry32(opts.seed ?? 7);
    this.W = []; this.b = [];
    for (let l = 0; l < this.L; l++) {
      const nin = sizes[l], nout = sizes[l + 1];
      const scale = Math.sqrt(2 / Math.max(1, nin));
      const data = new Float64Array(nin * nout);
      for (let i = 0; i < data.length; i++) data[i] = (rnd() * 2 - 1) * scale;
      this.W.push({ rows: nout, cols: nin, data });
      this.b.push(new Float64Array(nout));
    }
    this.mW = this.W.map(w => new Float64Array(w.data.length));
    this.vW = this.W.map(w => new Float64Array(w.data.length));
    this.mB = this.b.map(b => new Float64Array(b.length));
    this.vB = this.b.map(b => new Float64Array(b.length));
    this.t = 0;
  }
  get paramCount() {
    let n = 0;
    for (let l = 0; l < this.L; l++) n += this.W[l].data.length + this.b[l].length;
    return n;
  }
  forward(x) {
    const A = [Float64Array.from(x)], Z = [];
    for (let l = 0; l < this.L; l++) {
      const { rows, cols, data } = this.W[l];
      const z = new Float64Array(rows);
      for (let j = 0; j < rows; j++) {
        let s = this.b[l][j]; const o = j * cols;
        for (let i = 0; i < cols; i++) s += data[o + i] * A[l][i];
        z[j] = s;
      }
      Z.push(z);
      const last = l === this.L - 1;
      A.push(last && this.outAct === 'softmax' ? softmax(z)
        : last && this.outAct === 'sigmoid' ? activate('sigmoid', z)
        : last && this.outAct === 'linear' ? z
        : activate(this.act, z));
    }
    return { A, Z };
  }
  // returns loss and accumulates grads into this.gW/gB
  backward(A, Z, target) {
    const L = this.L;
    const gW = this.W.map(w => new Float64Array(w.data.length));
    const gB = this.b.map(b => new Float64Array(b.length));
    let loss = 0;
    let delta = new Float64Array(A[L].length);
    const out = A[L];
    for (let j = 0; j < out.length; j++) {
      const t = typeof target === 'number' ? target : target[j];
      if (this.outAct === 'softmax') {
        delta[j] = out[j] - t;
        loss -= t * Math.log(Math.max(1e-12, out[j]));
      } else if (this.outAct === 'sigmoid') {
        delta[j] = out[j] - t;
        loss -= t * Math.log(Math.max(1e-12, out[j])) + (1 - t) * Math.log(Math.max(1e-12, 1 - out[j]));
      } else {
        const d = out[j] - t;
        delta[j] = d; loss += 0.5 * d * d;
      }
    }
    for (let l = L - 1; l >= 0; l--) {
      const { rows, cols, data } = this.W[l];
      const prevA = A[l];
      const W = gW[l], B = gB[l];
      for (let j = 0; j < rows; j++) {
        const d = delta[j]; if (d === 0) continue;
        const o = j * cols;
        for (let i = 0; i < cols; i++) W[o + i] += d * prevA[i];
        B[j] += d;
      }
      if (l > 0) {
        const nd = new Float64Array(cols);
        for (let i = 0; i < cols; i++) {
          let s = 0;
          for (let j = 0; j < rows; j++) s += data[j * cols + i] * delta[j];
          const g = ACT_DERIV[this.act](Z[l - 1][i], A[l][i]);
          nd[i] = s * g;
        }
        delta = nd;
      }
    }
    return { loss, gW, gB };
  }
  step(gW, gB, lr, opt = 'adam', weightDecay = 0) {
    this.t++;
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    for (let l = 0; l < this.L; l++) {
      const W = this.W[l].data, B = this.b[l];
      const mWl = this.mW[l], vWl = this.vW[l], mBl = this.mB[l], vBl = this.vB[l];
      for (let i = 0; i < W.length; i++) {
        let g = gW[l][i] + weightDecay * W[i];
        if (opt === 'adam') {
          mWl[i] = b1 * mWl[i] + (1 - b1) * g;
          vWl[i] = b2 * vWl[i] + (1 - b2) * g * g;
          const mh = mWl[i] / (1 - Math.pow(b1, this.t));
          const vh = vWl[i] / (1 - Math.pow(b2, this.t));
          W[i] -= lr * mh / (Math.sqrt(vh) + eps);
        } else if (opt === 'momentum') {
          mWl[i] = 0.9 * mWl[i] + g;
          W[i] -= lr * mWl[i];
        } else {
          W[i] -= lr * g;
        }
      }
      for (let j = 0; j < B.length; j++) {
        let g = gB[l][j];
        if (opt === 'adam') {
          mBl[j] = b1 * mBl[j] + (1 - b1) * g;
          vBl[j] = b2 * vBl[j] + (1 - b2) * g * g;
          const mh = mBl[j] / (1 - Math.pow(b1, this.t));
          const vh = vBl[j] / (1 - Math.pow(b2, this.t));
          B[j] -= lr * mh / (Math.sqrt(vh) + eps);
        } else if (opt === 'momentum') {
          mBl[j] = 0.9 * mBl[j] + g;
          B[j] -= lr * mBl[j];
        } else B[j] -= lr * g;
      }
    }
  }
  trainBatch(X, Y, lr, opt = 'adam', weightDecay = 0) {
    let loss = 0;
    const accW = this.W.map(w => new Float64Array(w.data.length));
    const accB = this.b.map(b => new Float64Array(b.length));
    for (let n = 0; n < X.length; n++) {
      const { A, Z } = this.forward(X[n]);
      const r = this.backward(A, Z, Y[n]);
      loss += r.loss;
      for (let l = 0; l < this.L; l++) {
        for (let i = 0; i < r.gW[l].length; i++) accW[l][i] += r.gW[l][i] / X.length;
        for (let i = 0; i < r.gB[l].length; i++) accB[l][i] += r.gB[l][i] / X.length;
      }
    }
    this.step(accW, accB, lr, opt, weightDecay);
    return loss / X.length;
  }
}

// ---------- convolution ----------
export function conv2d(src, w, h, k, opt = {}) {
  const stride = opt.stride || 1, pad = opt.pad || 0;
  const kh = k.length, kw = k[0].length;
  const outW = Math.floor((w + 2 * pad - kw) / stride) + 1;
  const outH = Math.floor((h + 2 * pad - kh) / stride) + 1;
  const out = new Float64Array(outW * outH);
  for (let y = 0; y < outH; y++) {
    for (let x = 0; x < outW; x++) {
      let s = 0;
      for (let ky = 0; ky < kh; ky++) {
        for (let kx = 0; kx < kw; kx++) {
          const iy = y * stride + ky - pad, ix = x * stride + kx - pad;
          if (iy < 0 || iy >= h || ix < 0 || ix >= w) continue;
          s += src[iy * w + ix] * k[ky][kx];
        }
      }
      out[y * outW + x] = s;
    }
  }
  return { w: outW, h: outH, data: out };
}

export function maxpool(src, w, h, k = 2, stride = 2) {
  const outW = Math.floor((w - k) / stride) + 1;
  const outH = Math.floor((h - k) / stride) + 1;
  const out = new Float64Array(outW * outH);
  for (let y = 0; y < outH; y++) for (let x = 0; x < outW; x++) {
    let m = -Infinity;
    for (let ky = 0; ky < k; ky++) for (let kx = 0; kx < k; kx++) {
      const v = src[(y * stride + ky) * w + (x * stride + kx)];
      if (v > m) m = v;
    }
    out[y * outW + x] = m;
  }
  return { w: outW, h: outH, data: out };
}

export function avgpool(src, w, h, k = 2, stride = 2) {
  const outW = Math.floor((w - k) / stride) + 1;
  const outH = Math.floor((h - k) / stride) + 1;
  const out = new Float64Array(outW * outH);
  for (let y = 0; y < outH; y++) for (let x = 0; x < outW; x++) {
    let s = 0;
    for (let ky = 0; ky < k; ky++) for (let kx = 0; kx < k; kx++) s += src[(y * stride + ky) * w + (x * stride + kx)];
    out[y * outW + x] = s / (k * k);
  }
  return { w: outW, h: outH, data: out };
}

export const outSize = (n, k, stride = 1, pad = 0) => Math.floor((n + 2 * pad - k) / stride) + 1;

// ---------- param / flop formulas ----------
export const paramsConv = (k, cin, cout, bias = true) => k * k * cin * cout + (bias ? cout : 0);
export const paramsDense = (nin, nout, bias = true) => nin * nout + (bias ? nout : 0);
export const macsConv = (oh, ow, cout, k, cin) => oh * ow * cout * k * k * cin;
export const flopsConv = (...a) => 2 * macsConv(...a);

export function fmt(n) {
  if (!isFinite(n)) return '—';
  const a = Math.abs(n);
  if (a >= 1e9) return (n / 1e9).toFixed(2) + 'B';
  if (a >= 1e6) return (n / 1e6).toFixed(1) + 'M';
  if (a >= 1e3) return (n / 1e3).toFixed(1) + 'K';
  if (a === 0) return '0';
  if (a < 0.001) return n.toExponential(1);
  return (+n.toFixed(2)).toString();
}
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');

// ---------- 2d datasets ----------
export function makeSpiral(n = 240, classes = 2, noise = 0.14, seed = 3) {
  const rnd = mulberry32(seed);
  const X = [], Y = [];
  for (let c = 0; c < classes; c++) {
    for (let i = 0; i < n / classes; i++) {
      const r = (i / (n / classes)) * 0.9 + 0.06;
      const t = c * (TAU / classes) + (i / (n / classes)) * 3.4 + (rnd() - 0.5) * noise;
      X.push([r * Math.cos(t) * 1.05, r * Math.sin(t) * 1.05]);
      Y.push(c);
    }
  }
  return { X, Y, classes };
}

export function makeMoons(n = 240, noise = 0.12, seed = 5) {
  const rnd = mulberry32(seed);
  const X = [], Y = [];
  for (let i = 0; i < n; i++) {
    const c = i % 2;
    const t = rnd() * Math.PI;
    if (c === 0) { X.push([Math.cos(t) * 0.85 - 0.3 + (rnd() - .5) * noise, Math.sin(t) * 0.85 - 0.25 + (rnd() - .5) * noise]); }
    else { X.push([Math.cos(t + Math.PI) * 0.85 + 0.3 + (rnd() - .5) * noise, Math.sin(t + Math.PI) * 0.85 + 0.25 + (rnd() - .5) * noise]); }
    Y.push(c);
  }
  return { X, Y, classes: 2 };
}

export function makeCircles(n = 260, noise = 0.1, seed = 9) {
  const rnd = mulberry32(seed);
  const X = [], Y = [];
  for (let i = 0; i < n; i++) {
    const c = i % 2;
    const r = c === 0 ? 0.36 : 0.86;
    const t = rnd() * TAU;
    X.push([Math.cos(t) * r + (rnd() - .5) * noise, Math.sin(t) * r + (rnd() - .5) * noise]);
    Y.push(c);
  }
  return { X, Y, classes: 2 };
}

export function makeBlobs(n = 240, noise = 0.2, seed = 11) {
  const rnd = mulberry32(seed);
  const X = [], Y = [];
  const centers = [[-0.45, -0.35], [0.5, -0.2], [0.0, 0.6]];
  for (let i = 0; i < n; i++) {
    const c = i % 3, [cx, cy] = centers[c];
    X.push([cx + (rnd() - .5) * noise * 2, cy + (rnd() - .5) * noise * 2]);
    Y.push(c);
  }
  return { X, Y, classes: 3 };
}

// ---------- misc ----------
export function mul(A, B) { // A: rows x cols, B: rows x cols as arrays of arrays
  const r = A.length, n = B[0].length, m = B.length;
  const out = Array.from({ length: r }, () => new Float64Array(n));
  for (let i = 0; i < r; i++) for (let j = 0; j < n; j++) {
    let s = 0; for (let k = 0; k < m; k++) s += A[i][k] * B[k][j];
    out[i][j] = s;
  }
  return out;
}
export function transpose(A) {
  const out = Array.from({ length: A[0].length }, () => new Float64Array(A.length));
  for (let i = 0; i < A.length; i++) for (let j = 0; j < A[0].length; j++) out[j][i] = A[i][j];
  return out;
}
export function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
