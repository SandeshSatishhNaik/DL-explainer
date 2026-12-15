import { scaffold, section } from '../core/scaffold.js';
import { ui } from '../core/ui.js';
import { clamp, mulberry32 } from '../core/math.js';
import { text, rr, cmap } from '../core/canvas.js';

const SR = 16000;
const NPTS = 16000;          // 1 second clip
const FRAME = 400;           // 25 ms
const HOP = 160;             // 10 ms
const NFFT = 512;
const NMFCC = 13;
const NFILT = 26;

const PRESETS = {
  ah: { label: "'ah'", F1: 730, F2: 1090, f0: 120, color: '#c9f24d' },
  ee: { label: "'ee'", F1: 270, F2: 2290, f0: 135, color: '#5ee0ff' },
  oo: { label: "'oo'", F1: 300, F2: 870, f0: 110, color: '#ff9d5c' },
};
const KEYS = Object.keys(PRESETS);
const NFRAMES = Math.floor((NPTS - FRAME) / HOP) + 1;

// ---------- real DSP ----------
function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr;
      const ti = im[i]; im[i] = im[j]; im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let j = 0; j < len / 2; j++) {
        const a = i + j, b = a + len / 2;
        const vr = re[b] * cr - im[b] * ci;
        const vi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - vr; im[b] = im[a] - vi;
        re[a] += vr; im[a] += vi;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr; cr = ncr;
      }
    }
  }
}

const mel = f => 2595 * Math.log10(1 + f / 700);
const invMel = m => 700 * (Math.pow(10, m / 2595) - 1);

// 26 triangular mel filters over FFT bins
const FILTERS = (() => {
  const nBins = NFFT / 2 + 1;
  const pts = [];
  for (let i = 0; i <= NFILT + 1; i++) {
    const f = invMel(mel(0) + (i / (NFILT + 1)) * (mel(SR / 2) - mel(0)));
    pts.push(Math.min(nBins - 1, (f / SR) * NFFT));
  }
  const flt = [];
  for (let j = 0; j < NFILT; j++) {
    const l = pts[j], c = pts[j + 1], r = pts[j + 2];
    const w = new Float64Array(nBins);
    for (let k = 0; k < nBins; k++) {
      if (k >= l && k <= c) w[k] = (k - l) / Math.max(1e-6, c - l);
      else if (k > c && k <= r) w[k] = (r - k) / Math.max(1e-6, r - c);
    }
    flt.push(w);
  }
  return flt;
})();

const HAMMING = new Float64Array(FRAME);
for (let n = 0; n < FRAME; n++) HAMMING[n] = 0.54 - 0.46 * Math.cos((2 * Math.PI * n) / (FRAME - 1));

const DCT = [];
for (let c = 0; c < NMFCC; c++) {
  const row = new Float64Array(NFILT);
  for (let j = 0; j < NFILT; j++) row[j] = Math.cos((Math.PI * c * (j + 0.5)) / NFILT);
  DCT.push(row);
}

function makeSignal(key, noise) {
  const p = PRESETS[key];
  const x = new Float32Array(NPTS);
  const rnd = mulberry32(1234);
  for (let n = 0; n < NPTS; n++) {
    const t = n / SR;
    const vib = 1 + 0.008 * Math.sin(2 * Math.PI * 5 * t);
    let v = 0;
    for (let h = 1; h <= 36; h++) {
      const f = h * p.f0 * vib;
      if (f > SR / 2 - 100) break;
      const a1 = 1 / (1 + ((f - p.F1) / 90) ** 2);
      const a2 = 0.6 / (1 + ((f - p.F2) / 150) ** 2);
      const a3 = 0.08 / h;
      v += (a1 + a2 + a3) * Math.sin(2 * Math.PI * f * t + h);
    }
    v *= 0.22;
    const env = Math.min(1, n / 240, (NPTS - 1 - n) / 240);
    x[n] = v * env + (rnd() * 2 - 1) * noise * 0.35;
  }
  let peak = 1e-6;
  for (let n = 0; n < NPTS; n++) peak = Math.max(peak, Math.abs(x[n]));
  for (let n = 0; n < NPTS; n++) x[n] = (x[n] / peak) * 0.9;
  return x;
}

function extractMFCC(sig) {
  const frames = [];
  const y = new Float32Array(NPTS);
  y[0] = sig[0];
  for (let n = 1; n < NPTS; n++) y[n] = sig[n] - 0.97 * sig[n - 1];

  const re = new Float64Array(NFFT), im = new Float64Array(NFFT);
  const specDummy = null;
  for (let f = 0; f < NFRAMES; f++) {
    const start = f * HOP;
    re.fill(0); im.fill(0);
    for (let n = 0; n < FRAME; n++) re[n] = y[start + n] * HAMMING[n];
    fft(re, im);
    const nb = NFFT / 2 + 1;
    const power = new Float64Array(nb);
    for (let k = 0; k < nb; k++) power[k] = re[k] * re[k] + im[k] * im[k];
    const melE = new Float64Array(NFILT);
    for (let j = 0; j < NFILT; j++) {
      let s = 0;
      const w = FILTERS[j];
      for (let k = 0; k < nb; k++) s += w[k] * power[k];
      melE[j] = Math.log(Math.max(1e-10, s));
    }
    const mf = new Float64Array(NMFCC);
    for (let c = 0; c < NMFCC; c++) {
      let s = 0;
      const d = DCT[c];
      for (let j = 0; j < NFILT; j++) s += melE[j] * d[j];
      mf[c] = s;
    }
    frames.push({ mf, power, melE });
  }
  return frames;
}

const cache = {};
function analyse(key, noise) {
  const tag = key + '_' + noise.toFixed(2);
  if (!cache[tag]) {
    const sig = makeSignal(key, noise);
    cache[tag] = { sig, frames: extractMFCC(sig) };
  }
  return cache[tag];
}

// class templates: mean of coefficients 1..12 over all frames, noise-free
const TEMPLATES = {};
for (const k of KEYS) {
  const fr = analyse(k, 0).frames;
  const m = new Float64Array(NMFCC);
  for (const f of fr) for (let c = 1; c < NMFCC; c++) m[c] += f.mf[c] / fr.length;
  TEMPLATES[k] = m;
}
function classify(frames) {
  const m = new Float64Array(NMFCC);
  for (const f of frames) for (let c = 1; c < NMFCC; c++) m[c] += f.mf[c] / frames.length;
  const sims = KEYS.map(k => {
    let dot = 0, na = 0, nb = 0;
    for (let c = 1; c < NMFCC; c++) { dot += m[c] * TEMPLATES[k][c]; na += m[c] * m[c]; nb += TEMPLATES[k][c] * TEMPLATES[k][c]; }
    return dot / Math.sqrt(na * nb + 1e-12);
  });
  const ex = sims.map(s => Math.exp(s * 14));
  const sum = ex.reduce((a, b) => a + b, 0);
  return KEYS.map((k, i) => ({ k, p: ex[i] / sum }));
}

export default {
  mount(root, kit) {
    const s = scaffold(root, { cls: 'tall', side: true });
    const st = { key: 'ah', noise: 0.02, frame: 40, t: 0 };

    const soundSel = ui.segmented({
      label: 'audio clip (1 s, 16 kHz synthetic vowel)',
      value: 'ah',
      options: KEYS.map(k => ({ value: k, label: PRESETS[k].label })),
      onChange: v => { st.key = v; refresh(); },
    });
    const noiseS = ui.slider({
      label: 'background noise', min: 0, max: 0.3, step: 0.01, value: st.noise,
      format: v => v.toFixed(2), onInput: v => { st.noise = v; refresh(); },
    });
    const frameS = ui.slider({
      label: 'frame to inspect', min: 0, max: NFRAMES - 1, step: 1, value: st.frame,
      format: v => `#${v} · ${(v * 10)} ms`, onInput: v => { st.frame = v; },
    });
    const kpis = ui.kpis([
      { key: 'shape', label: 'input shape', tone: 'acid' },
      { key: 'top', label: 'predicted class', tone: 'plasma' },
      { key: 'conf', label: 'softmax score', tone: '' },
    ]);
    const noteEl = ui.h('p', { style: { fontSize: '11.5px', color: '#828d9f', margin: 0, lineHeight: '1.6' } });

    s.side.append(
      ui.group('Clip', soundSel.el, noiseS.el, frameS.el),
      ui.group('Model output', kpis.el),
      ui.group('Reading it', noteEl)
    );

    let cur = analyse(st.key, st.noise), cls = classify(cur.frames), heatBox = null;

    function refresh() {
      cur = analyse(st.key, st.noise);
      cls = classify(cur.frames);
      const top = cls.reduce((a, b) => (b.p > a.p ? b : a), cls[0]);
      kpis.set('shape', `${NFRAMES} × ${NMFCC}`);
      kpis.set('top', PRESETS[top.k].label);
      kpis.set('conf', (top.p * 100).toFixed(1) + '%');
      noteEl.innerHTML = `<b style="color:${PRESETS[st.key].color}">${PRESETS[st.key].label}</b> — harmonic spectrum shaped by formants F1 = ${PRESETS[st.key].F1} Hz, F2 = ${PRESETS[st.key].F2} Hz. The frames are real MFCCs computed in your browser. The class bars come from a small nearest-template demo head on the averaged MFCCs; in the real pipeline the averaged context comes from the last hidden state of the LSTM/GRU and the head is Dense + softmax.`;
    }

    s.canvas.addEventListener('pointerdown', (e) => {
      const r = s.canvas.getBoundingClientRect();
      const mx = e.clientX - r.left, my = e.clientY - r.top;
      if (heatBox && mx >= heatBox.x && mx <= heatBox.x + heatBox.w && my >= heatBox.y && my <= heatBox.y + heatBox.h) {
        const f = clamp(Math.floor(((mx - heatBox.x) / heatBox.w) * NFRAMES), 0, NFRAMES - 1);
        st.frame = f; frameS.set(f);
      }
    });

    function draw(dt) {
      st.t += dt;
      const { ctx, w: W, h: H } = s;
      const compact = W < 560;
      if (compact !== st.tall) { st.tall = compact; s.setHeight(compact ? 760 : null); }
      if (kit.bg) kit.bg(ctx, W, H); else { ctx.fillStyle = '#0a0d13'; ctx.fillRect(0, 0, W, H); }

      const leftW = compact ? W : Math.round(W * 0.56);
      const frames = cur.frames;
      const sel = clamp(st.frame | 0, 0, NFRAMES - 1);
      const fr = frames[sel];

      text(ctx, 'Speech classification: waveform → MFCC frames → LSTM/GRU → class', 20, 24, { size: 13, mono: true, color: '#e9edf5' });
      text(ctx, `1 s clip · ${SR} Hz · ${FRAME} sample frame (25 ms) · ${HOP} sample hop (10 ms) · ${NFRAMES} frames × ${NMFCC} coefficients`,
        20, 42, { size: 9.2, mono: true, color: '#596375' });

      // ---------- waveform ----------
      const wx = 20, wy = 68, ww = leftW - 36, wh = 70;
      rr(ctx, wx, wy, ww, wh, 6); ctx.fillStyle = '#0d1015'; ctx.fill();
      ctx.strokeStyle = '#1b212c'; ctx.lineWidth = 1; ctx.stroke();
      ctx.save();
      ctx.strokeStyle = PRESETS[st.key].color; ctx.lineWidth = 1.2; ctx.globalAlpha = 0.85;
      ctx.beginPath();
      const sig = cur.sig;
      for (let px = 0; px < ww; px++) {
        const a = Math.floor((px / ww) * NPTS);
        const b = Math.floor(((px + 1) / ww) * NPTS);
        let lo = 1, hi = -1;
        for (let n = a; n < b; n++) { const v = sig[n]; if (v < lo) lo = v; if (v > hi) hi = v; }
        const y1 = wy + wh / 2 - hi * (wh / 2 - 4);
        const y2 = wy + wh / 2 - lo * (wh / 2 - 4);
        ctx.moveTo(wx + px, y1); ctx.lineTo(wx + px, Math.max(y1 + 0.6, y2));
      }
      ctx.stroke();
      ctx.restore();
      // selected frame window on waveform
      const fx = wx + ((sel * HOP) / NPTS) * ww;
      const fw = (FRAME / NPTS) * ww;
      ctx.save(); ctx.fillStyle = 'rgba(94,224,255,.22)'; ctx.fillRect(fx, wy, Math.max(2, fw), wh); ctx.restore();
      text(ctx, 'waveform x[n]', wx + 6, wy - 5, { size: 8.5, mono: true, color: '#596375' });
      text(ctx, `frame #${sel} highlighted`, wx + ww, wy - 5, { size: 8.5, mono: true, color: '#5ee0ff', align: 'right' });

      // ---------- MFCC heatmap ----------
      const hx = wx + 34, hy = wy + wh + 34;
      const heatH = compact ? 150 : Math.floor(clamp(H - hy - 100, 110, 200));
      const cellH = heatH / NMFCC;
      const heatW = leftW - 20 - 34 - 16;
      const cellW = heatW / NFRAMES;
      heatBox = { x: hx, y: hy, w: heatW, h: heatH };

      let maxAbs = 1e-6;
      for (const f of frames) for (let c = 1; c < NMFCC; c++) maxAbs = Math.max(maxAbs, Math.abs(f.mf[c]));

      text(ctx, 'MFCC heatmap — rows = 13 coefficients, columns = time frames', wx, hy - 16, { size: 8.8, mono: true, color: '#596375' });
      for (let f = 0; f < NFRAMES; f++) {
        const mf = frames[f].mf;
        for (let c = 0; c < NMFCC; c++) {
          let t;
          if (c === 0) t = clamp((mf[0] + 400) / 400, 0, 1);
          else t = clamp(0.5 + (0.5 * mf[c]) / maxAbs, 0, 1);
          ctx.fillStyle = cmap(t, 'viridis');
          ctx.fillRect(hx + f * cellW, hy + c * cellH, Math.ceil(cellW) + 0.4, cellH + 0.4);
        }
      }
      // labels
      for (let c = 0; c < NMFCC; c += 3) {
        text(ctx, 'c' + c, hx - 6, hy + c * cellH + cellH * 0.85, { size: 8, mono: true, color: '#828d9f', align: 'right' });
      }
      text(ctx, 'c12', hx - 6, hy + 12.4 * cellH + cellH * 0.85, { size: 8, mono: true, color: '#828d9f', align: 'right' });
      for (let f = 0; f < NFRAMES; f += 20) {
        text(ctx, (f * 10) + 'ms', hx + f * cellW, hy + heatH + 14, { size: 7.5, mono: true, color: '#3d4553' });
      }
      ctx.save();
      ctx.strokeStyle = '#5ee0ff'; ctx.lineWidth = 1.4;
      ctx.strokeRect(hx + sel * cellW - 0.5, hy - 0.5, Math.max(2, cellW) + 1, heatH + 1);
      ctx.restore();
      text(ctx, 'click the heatmap to choose a frame', hx + heatW, hy + heatH + 27, { size: 8, mono: true, color: '#3d4553', align: 'right' });

      // ---------- right column (below the heatmap on phones) ----------
      const rx = compact ? 20 : leftW + 8, rw = compact ? W - 40 : W - rx - 18;

      // spectrum + mel filterbank
      const sy = compact ? hy + heatH + 44 : 70, sh = 68;
      text(ctx, `frame #${sel} power spectrum + ${NFILT}-filter mel bank`, rx, sy - 6, { size: 8.5, mono: true, color: '#596375' });
      rr(ctx, rx, sy, rw, sh, 6); ctx.fillStyle = '#0d1015'; ctx.fill();
      ctx.strokeStyle = '#1b212c'; ctx.stroke();
      const nb = NFFT / 2 + 1;
      let maxP = 1e-12;
      for (let k = 0; k < nb; k++) maxP = Math.max(maxP, Math.log10(1 + fr.power[k] * 1e5));
      const specH = k => (Math.log10(1 + fr.power[k] * 1e5) / maxP) * (sh - 6);
      ctx.save(); ctx.fillStyle = 'rgba(94,224,255,.35)';
      for (let k = 0; k < 160; k++) {
        const kk = Math.floor((k / 160) * nb);
        const bh2 = specH(kk);
        ctx.fillRect(rx + (k / 160) * rw, sy + sh - bh2, rw / 160 - 1, bh2);
      }
      ctx.restore();
      // mel filterbank triangles overlay
      ctx.save();
      ctx.strokeStyle = 'rgba(255,157,92,.55)'; ctx.lineWidth = 0.8;
      for (let j = 0; j < NFILT; j += 2) {
        const w = FILTERS[j];
        ctx.beginPath();
        for (let k = 0; k < nb; k += 2) {
          const x = rx + (k / nb) * rw, y = sy + sh - 2 - w[k] * (sh - 12);
          k ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
        }
        ctx.stroke();
      }
      ctx.restore();

      // MFCC bars of selected frame
      const my = sy + sh + 30;
      text(ctx, `MFCC vector of frame #${sel} (13 values)`, rx, my - 8, { size: 9, mono: true, color: '#e9edf5' });
      const mh = 56, midY = my + mh / 2;
      ctx.save(); ctx.strokeStyle = '#1d222d'; ctx.beginPath(); ctx.moveTo(rx, midY); ctx.lineTo(rx + rw, midY); ctx.stroke(); ctx.restore();
      let mAbs = 1e-6;
      for (let c = 1; c < NMFCC; c++) mAbs = Math.max(mAbs, Math.abs(fr.mf[c]));
      const bw2 = rw / NMFCC;
      for (let c = 0; c < NMFCC; c++) {
        const v = c === 0 ? 0 : clamp(fr.mf[c] / mAbs, -1, 1);
        const bh2 = Math.abs(v) * (mh / 2 - 4);
        ctx.save();
        ctx.fillStyle = c === 0 ? '#3d4553' : v >= 0 ? '#c9f24d' : '#ff6b8a';
        ctx.globalAlpha = 0.85;
        ctx.fillRect(rx + c * bw2 + 3, v >= 0 ? midY - bh2 : midY, bw2 - 6, Math.max(1.5, bh2));
        ctx.restore();
        text(ctx, c === 0 ? 'c0' : String(c), rx + c * bw2 + bw2 / 2, my + mh + 11, { size: 7.2, mono: true, color: '#596375', align: 'center' });
      }
      if (Math.abs(fr.mf[0] / 400) > 1) {
        text(ctx, 'c0 (energy) is drawn neutral so the shape of c1–c12 stays visible', rx, my + mh + 22, { size: 7.8, mono: true, color: '#3d4553' });
      }

      // classifier output
      const cy = my + mh + 40;
      text(ctx, 'LSTM / GRU (many-to-one) → Dense → softmax', rx, cy - 10, { size: 9, mono: true, color: '#e9edf5' });
      text(ctx, 'input: 98 time steps × 13 MFCCs · output: class probabilities', rx, cy + 4, { size: 8.2, mono: true, color: '#596375' });
      const barY = cy + 16;
      const rowH = clamp((H - cy - 62) / KEYS.length, 18, 32);
      cls.forEach((c, i) => {
        const y = barY + i * rowH;
        text(ctx, PRESETS[c.k].label, rx, y + 13, { size: 10, mono: true, color: PRESETS[c.k].color });
        const bx = rx + 40, bw3 = rw - 96;
        ctx.save();
        rr(ctx, bx, y + 2, bw3, 15, 4); ctx.fillStyle = '#12161d'; ctx.fill();
        rr(ctx, bx, y + 2, Math.max(2, bw3 * c.p), 15, 4); ctx.fillStyle = PRESETS[c.k].color; ctx.globalAlpha = 0.82; ctx.fill();
        ctx.restore();
        text(ctx, (c.p * 100).toFixed(1) + '%', rx + rw, y + 14, { size: 9.5, mono: true, color: c.p > 0.5 ? '#e9edf5' : '#596375', align: 'right' });
      });

      text(ctx, 'Audio → Pre-emphasis → Framing → Hamming window → FFT → Mel filterbank → Log → DCT → 13 MFCCs',
        20, H - 14, { size: 8.4, mono: true, color: '#3d4553' });
    }

    refresh();
    kit.loop(draw);

    section(root, null,
      ui.formula('mel: m = 2595 · log<sub>10</sub>(1 + f / 700) &nbsp;&nbsp;&nbsp; pre-emphasis: y[n] = x[n] − 0.97·x[n−1] &nbsp;&nbsp;&nbsp; output shape ≈ (100 frames, 13 MFCCs)'),
      ui.h('p', { html: '<strong>Speech classification is a many-to-one sequence task.</strong> The input is a sequence of audio frames with no fixed alignment; the output is one class label (spoken command, speaker, emotion). Raw audio at 16,000 samples per second is too long and noisy to feed directly to a classifier, so it is converted to a compact sequence of features: MFCCs — Mel-Frequency Cepstral Coefficients.' }),
      ui.h('p', { html: '<strong>The MFCC pipeline, step by step.</strong> <b>Pre-emphasis</b> boosts high frequencies. <b>Framing</b> cuts the signal into 25 ms overlapping frames with a 10 ms hop, because speech is roughly stationary over 20–30 ms. <b>Windowing</b> with a Hamming window reduces spectral leakage. <b>FFT</b> converts each frame to a power spectrum. The <b>mel filterbank</b> (26–40 triangular filters) sums energy in bands spaced on the mel scale, which follows human hearing. <b>Log</b> compresses the energies, and <b>DCT</b> decorrelates them so the first 12–13 coefficients keep most of the information. These capture the vocal-tract shape (formants). Optional Δ and ΔΔ add change over time.' }),
      ui.table(['Step', 'What happens', 'Typical value'], [
        ['Pre-emphasis', 'High-pass filter boosts high frequencies', 'α = 0.95–0.97'],
        ['Framing', 'Split into short overlapping frames', '25 ms frame, 10 ms hop'],
        ['Windowing', 'Hamming window reduces spectral leakage', 'Hamming'],
        ['FFT', 'Frame to frequency domain, power spectrum', '512-point FFT'],
        ['Mel filterbank', 'Triangular filters spaced on the mel scale', '26–40 filters'],
        ['Log', 'Log of filterbank energies', '—'],
        ['DCT', 'Decorrelate, compact into cepstral coefficients', 'Keep 12–13'],
        ['Deltas (optional)', 'First and second derivatives over time', '13 → 39 features'],
      ]),
      ui.h('p', { html: '<strong>Model and training.</strong> Split the data into train / validation / test (stratified, speaker-independent if possible), encode labels, and normalise with training statistics. The model is Input (frames × n_mfcc) → LSTM/GRU layer(s) → Dropout → Dense + softmax. Train with sparse categorical cross-entropy, Adam, gradient clipping, early stopping and a learning-rate schedule. The LSTM/GRU reads the frames in order and the hidden state at the last timestep summarises the clip — that is the many-to-one shape.' }),
      ui.h('p', { html: '<strong>Evaluation and deployment.</strong> Report accuracy, per-class precision, recall and F1, plus a confusion matrix to see which classes are mixed up. Tune with more data or augmentation (time shift, pitch shift, noise), more or fewer units and layers, dropout, GRU instead of LSTM, or a Bidirectional LSTM / CNN + LSTM. At deployment, apply the exact same preprocessing and MFCC pipeline to new audio.' }),
      ui.callout('<b>Exam (Q14).</b> Lay out the four stages in order: (1) audio processing — resample to 16 kHz mono, trim silence, normalise, pad/truncate to 1 s; (2) MFCC extraction — pre-emphasis → framing → windowing → FFT → mel filterbank → log → DCT → 13 coefficients, giving about 100 × 13; (3) model building and training — LSTM/GRU many-to-one → Dropout → Dense + softmax, trained with cross-entropy and Adam; (4) evaluation — accuracy, precision/recall/F1, confusion matrix, then deploy the same pipeline. Mention why: 16,000 samples per second is too long and noisy, and MFCCs describe the short-term spectrum on the human-like mel scale, with one feature vector per time step for the LSTM.')
    );
  },
};
