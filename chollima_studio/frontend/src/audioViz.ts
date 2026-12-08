/**
 * Pure client-side 48 kHz Waveform + Full-Band 0–24 kHz Mel Spectrogram renderer.
 * Uses radix-2 FFT directly on decoded AudioBuffer PCM for crisp zero-server-overhead visuals.
 */

const CMAP_MAGMA = new Uint8Array(256 * 3);

function buildColormap(
  dst: Uint8Array,
  stops: [number, number, number, number][],
) {
  for (let i = 0; i < 256; i++) {
    const f = i / 255;
    let s0 = stops[0];
    let s1 = stops[stops.length - 1];
    for (let j = 0; j < stops.length - 1; j++) {
      if (f >= stops[j][0] && f <= stops[j + 1][0]) {
        s0 = stops[j];
        s1 = stops[j + 1];
        break;
      }
    }
    const u = (f - s0[0]) / Math.max(1e-6, s1[0] - s0[0]);
    dst[i * 3 + 0] = Math.round(s0[1] + (s1[1] - s0[1]) * u);
    dst[i * 3 + 1] = Math.round(s0[2] + (s1[2] - s0[2]) * u);
    dst[i * 3 + 2] = Math.round(s0[3] + (s1[3] - s0[3]) * u);
  }
}

// Authentic matplotlib `magma` perceptual colormap stops
buildColormap(CMAP_MAGMA, [
  [0.0,   0,   0,   4],
  [0.11, 24,  15,  61],
  [0.22, 68,  15, 118],
  [0.33, 114, 31, 129],
  [0.44, 158, 47, 127],
  [0.55, 205, 64, 113],
  [0.66, 241, 96,  93],
  [0.78, 253, 150, 104],
  [0.89, 254, 202, 141],
  [1.0,  252, 253, 191],
]);

// Fast in-place radix-2 Cooley-Tukey FFT
function fft(re: Float32Array, im: Float32Array) {
  const n = re.length;
  let j = 0;
  for (let i = 1; i < n; i++) {
    let bit = n >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      let tmp = re[i]; re[i] = re[j]; re[j] = tmp;
      tmp = im[i]; im[i] = im[j]; im[j] = tmp;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      const half = len >> 1;
      for (let k = 0; k < half; k++) {
        const uRe = re[i + k];
        const uIm = im[i + k];
        const vRe = re[i + k + half] * wRe - im[i + k + half] * wIm;
        const vIm = re[i + k + half] * wIm + im[i + k + half] * wRe;
        re[i + k] = uRe + vRe;
        im[i + k] = uIm + vIm;
        re[i + k + half] = uRe - vRe;
        im[i + k + half] = uIm - vIm;
        const nextWRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextWRe;
      }
    }
  }
}

export interface AnalyzedAudio {
  sampleRate: number;
  duration: number;
  peaks: Float32Array;
  melBins: number;
  melFrames: number;
  melData: Uint8Array; // [melBins * melFrames], row-major bin 0..melBins-1
}

export function analyzeAudioBuffer(buf: AudioBuffer): AnalyzedAudio {
  const ch = buf.getChannelData(0);
  const sr = buf.sampleRate;
  const n = ch.length;

  // Waveform peaks (320 bars)
  const nBars = 320;
  const peaks = new Float32Array(nBars);
  const step = Math.max(1, Math.floor(n / nBars));
  let maxPeak = 1e-4;
  for (let i = 0; i < nBars; i++) {
    const start = i * step;
    const end = Math.min(n, start + step);
    let m = 0;
    for (let k = start; k < end; k++) {
      const a = Math.abs(ch[k]);
      if (a > m) m = a;
    }
    peaks[i] = m;
    if (m > maxPeak) maxPeak = m;
  }
  for (let i = 0; i < nBars; i++) peaks[i] /= maxPeak;

  // Full-band 0..sr/2 Mel Spectrogram (n_fft=1024, 64 mel bins, up to 260 frames)
  const nFft = 1024;
  const melBins = 64;
  const maxFrames = 260;
  const hop = Math.max(256, Math.floor(Math.max(1, n - nFft) / maxFrames));
  const melFrames = Math.max(1, Math.min(maxFrames, Math.floor(Math.max(0, n - nFft) / hop) + 1));

  // Hann window
  const win = new Float32Array(nFft);
  for (let i = 0; i < nFft; i++) {
    win[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (nFft - 1)));
  }

  // Mel filterbank edges (40 Hz .. sr/2)
  const hzToMel = (f: number) => 2595 * Math.log10(1 + f / 700);
  const melToHz = (m: number) => 700 * (Math.pow(10, m / 2595) - 1);
  const melMin = hzToMel(40);
  const melMax = hzToMel(sr * 0.5);
  const binIdx = new Int32Array(melBins + 2);
  for (let b = 0; b < melBins + 2; b++) {
    const hz = melToHz(melMin + ((melMax - melMin) * b) / (melBins + 1));
    binIdx[b] = Math.max(0, Math.min(nFft / 2, Math.floor(((nFft + 1) * hz) / sr)));
  }

  const re = new Float32Array(nFft);
  const im = new Float32Array(nFft);
  const power = new Float32Array(nFft / 2 + 1);
  const melFloat = new Float32Array(melBins * melFrames);
  let maxDb = -120;

  for (let f = 0; f < melFrames; f++) {
    const off = f * hop;
    for (let i = 0; i < nFft; i++) {
      re[i] = off + i < n ? ch[off + i] * win[i] : 0;
      im[i] = 0;
    }
    fft(re, im);
    for (let k = 0; k <= nFft / 2; k++) {
      power[k] = re[k] * re[k] + im[k] * im[k];
    }
    for (let b = 0; b < melBins; b++) {
      const b0 = binIdx[b];
      const b1 = Math.max(b0 + 1, binIdx[b + 1]);
      const b2 = Math.max(b1 + 1, binIdx[b + 2]);
      let sum = 1e-10;
      for (let k = b0; k < b1; k++) {
        const w = (k - b0) / Math.max(1, b1 - b0);
        sum += power[k] * w;
      }
      for (let k = b1; k <= Math.min(nFft / 2, b2); k++) {
        const w = (b2 - k) / Math.max(1, b2 - b1);
        sum += power[k] * Math.max(0, w);
      }
      const db = 10 * Math.log10(sum);
      melFloat[b * melFrames + f] = db;
      if (db > maxDb) maxDb = db;
    }
  }

  const melData = new Uint8Array(melBins * melFrames);
  const topDb = 72;
  for (let i = 0; i < melFloat.length; i++) {
    const norm = Math.max(0, Math.min(1, (melFloat[i] - (maxDb - topDb)) / topDb));
    melData[i] = Math.round(norm * 255);
  }

  return {
    sampleRate: sr,
    duration: buf.duration,
    peaks,
    melBins,
    melFrames,
    melData,
  };
}

export function drawWaveform(
  canvas: HTMLCanvasElement,
  data: AnalyzedAudio,
  progress: number,
  dark: boolean,
  accent: string,
) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = dark ? '#0f172a' : '#f8fafc';
  ctx.fillRect(0, 0, W, H);

  const padX = 14;
  const plotW = W - padX * 2;
  const n = data.peaks.length;
  const step = plotW / n;
  const barW = Math.max(1.5, step * 0.65);
  const midY = H / 2;
  const maxH = H * 0.82;
  const playX = padX + progress * plotW;

  for (let i = 0; i < n; i++) {
    const x = padX + i * step;
    const h = Math.max(3, data.peaks[i] * maxH);
    const played = x <= playX;
    ctx.fillStyle = played
      ? accent
      : dark
        ? 'rgba(148,163,184,0.28)'
        : 'rgba(100,116,139,0.28)';
    ctx.beginPath();
    ctx.roundRect(x, midY - h / 2, barW, h, 2);
    ctx.fill();
  }

  if (progress > 0.002 && progress < 0.998) {
    ctx.strokeStyle = accent;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(playX, 6);
    ctx.lineTo(playX, H - 6);
    ctx.stroke();
  }
}

export function drawSpectrogram(
  canvas: HTMLCanvasElement,
  data: AnalyzedAudio,
  progress: number,
  _dark: boolean,
  _accent: string,
) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  // Magma floor background
  ctx.fillStyle = '#000004';
  ctx.fillRect(0, 0, W, H);

  const padL = 52;
  const padR = 12;
  const padT = 10;
  const padB = 18;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const off = document.createElement('canvas');
  off.width = data.melFrames;
  off.height = data.melBins;
  const octx = off.getContext('2d')!;
  const img = octx.createImageData(data.melFrames, data.melBins);
  const cmap = CMAP_MAGMA;
  for (let b = 0; b < data.melBins; b++) {
    const y = data.melBins - 1 - b;
    for (let t = 0; t < data.melFrames; t++) {
      const v = data.melData[b * data.melFrames + t] * 3;
      const p = (y * data.melFrames + t) * 4;
      img.data[p] = cmap[v];
      img.data[p + 1] = cmap[v + 1];
      img.data[p + 2] = cmap[v + 2];
      img.data[p + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);

  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, padL, padT, plotW, plotH);
  ctx.restore();

  // Frequency ticks (0..24 kHz)
  const nyq = data.sampleRate / 2;
  const hzToMel = (f: number) => 2595 * Math.log10(1 + f / 700);
  const melMin = hzToMel(40);
  const melMax = hzToMel(nyq);
  const ticks = [24000, 16000, 8000, 4000, 1000, 100].filter((f) => f <= nyq + 100);
  ctx.font = '600 11px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const hz of ticks) {
    const frac = Math.max(0, Math.min(1, (hzToMel(hz) - melMin) / (melMax - melMin)));
    const y = padT + plotH * (1 - frac);
    ctx.strokeStyle = 'rgba(255,255,255,0.12)';
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = hz >= 16000 ? '#feca8d' : '#cbd5e1';
    ctx.fillText(hz >= 1000 ? `${Math.round(hz / 1000)}k` : '0', padL - 6, y);
  }

  // Crisp bright playhead against magma
  const px = padL + Math.max(0, Math.min(1, progress)) * plotW;
  if (progress > 0.002 && progress < 0.998) {
    ctx.strokeStyle = '#fcfdbf';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, padT);
    ctx.lineTo(px, padT + plotH);
    ctx.stroke();
  }
}
