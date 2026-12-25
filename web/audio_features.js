/* Prosody features mirroring affectar/audio.py (25 ms Hann, 10 ms hop, 512 FFT). */
(function () {
  "use strict";
  const SR = 16000, WIN = 400, HOP = 160, NFFT = 512, BINS = NFFT / 2 + 1;
  const FREQS = new Float64Array(BINS);
  for (let k = 0; k < BINS; k++) FREQS[k] = (k * SR) / NFFT;
  const HANN = new Float64Array(WIN);
  for (let i = 0; i < WIN; i++) HANN[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (WIN - 1));

  function fft(re, im) {
    const n = re.length;
    let j = 0;
    for (let i = 1; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        let t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = (-2 * Math.PI) / len;
      const wr = Math.cos(ang), wi = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let k = 0; k < len / 2; k++) {
          const ur = re[i + k], ui = im[i + k];
          const vr = re[i + k + len / 2] * cr - im[i + k + len / 2] * ci;
          const vi = re[i + k + len / 2] * ci + im[i + k + len / 2] * cr;
          re[i + k] = ur + vr; im[i + k] = ui + vi;
          re[i + k + len / 2] = ur - vr; im[i + k + len / 2] = ui - vi;
          const ncr = cr * wr - ci * wi;
          ci = cr * wi + ci * wr; cr = ncr;
        }
      }
    }
  }

  function percentile(sorted, p) {
    if (!sorted.length) return 0;
    const pos = (sorted.length - 1) * p;
    const lo = Math.floor(pos), hi = Math.ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  }

  function frameEnergies(x) {
    const n = Math.max(1, 1 + Math.floor((x.length - WIN) / HOP));
    const out = new Float64Array(n);
    for (let f = 0; f < n; f++) {
      let e = 0;
      for (let i = 0; i < WIN; i++) {
        const idx = f * HOP + i;
        const v = idx < x.length ? x[idx] : 0;
        e += v * v;
      }
      out[f] = e / WIN;
    }
    return out;
  }

  function estimateSnrDb(x) {
    const e = Array.from(frameEnergies(x)).sort((a, b) => a - b);
    const p90 = percentile(e, 0.9), p10 = percentile(e, 0.1);
    return 10 * Math.log10(Math.max(p90 - p10, 1e-12) / Math.max(p10, 1e-12));
  }

  function qualityFromSnr(snrDb, refDb = 20.0) {
    return Math.min(1, Math.max(0, snrDb / refDb));
  }

  function meanStd(arr, idxs) {
    let s = 0;
    for (const i of idxs) s += arr[i];
    const m = s / idxs.length;
    let v = 0;
    for (const i of idxs) v += (arr[i] - m) * (arr[i] - m);
    return [m, Math.sqrt(v / idxs.length)];
  }

  function resampleLinear(x, sr) {
    if (sr === SR) return x;
    const ratio = SR / sr;
    const n = Math.max(1, Math.round(x.length * ratio));
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const pos = i / ratio;
      const i0 = Math.floor(pos), i1 = Math.min(x.length - 1, i0 + 1);
      out[i] = x[i0] + (x[i1] - x[i0]) * (pos - i0);
    }
    return out;
  }

  function extract(samples, sr = SR) {
    const x = resampleLinear(samples instanceof Float64Array ? samples : Float64Array.from(samples), sr);
    const nFrames = Math.max(1, 1 + Math.floor((x.length - WIN) / HOP));
    const energy = new Float64Array(nFrames), zcr = new Float64Array(nFrames);
    const centroid = new Float64Array(nFrames), bandwidth = new Float64Array(nFrames);
    const rolloff = new Float64Array(nFrames), flatness = new Float64Array(nFrames);
    const entropy = new Float64Array(nFrames), flux = new Float64Array(nFrames);
    const re = new Float64Array(NFFT), im = new Float64Array(NFFT);
    let prevMag = new Float64Array(BINS);
    for (let f = 0; f < nFrames; f++) {
      let e = 0, zc = 0, prevSign = 0;
      for (let i = 0; i < WIN; i++) {
        const idx = f * HOP + i;
        const v = idx < x.length ? x[idx] : 0;
        e += v * v;
        const s = v < 0 ? 1 : 0;
        if (i > 0 && s !== prevSign) zc++;
        prevSign = s;
        re[i] = v * HANN[i];
      }
      energy[f] = e / WIN;
      zcr[f] = zc / (WIN - 1);
      for (let i = WIN; i < NFFT; i++) re[i] = 0;
      im.fill(0);
      fft(re, im);
      const power = new Float64Array(BINS), mag = new Float64Array(BINS);
      let pSum = 0, mSum = 0;
      for (let k = 0; k < BINS; k++) {
        const p = (re[k] * re[k] + im[k] * im[k]) / NFFT;
        power[k] = p; mag[k] = Math.sqrt(p); pSum += p; mSum += mag[k];
      }
      let cNum = 0;
      for (let k = 0; k < BINS; k++) cNum += mag[k] * FREQS[k];
      const cen = cNum / (mSum + 1e-12);
      centroid[f] = cen;
      let bwNum = 0, cum = 0, roll = FREQS[BINS - 1];
      let logSum = 0;
      for (let k = 0; k < BINS; k++) {
        bwNum += power[k] * (FREQS[k] - cen) * (FREQS[k] - cen);
        cum += power[k];
        logSum += Math.log(power[k] + 1e-12);
      }
      bandwidth[f] = Math.sqrt(bwNum / (pSum + 1e-12));
      const target = 0.85 * cum;
      cum = 0;
      for (let k = 0; k < BINS; k++) { cum += power[k]; if (cum >= target) { roll = FREQS[k]; break; } }
      rolloff[f] = roll;
      flatness[f] = Math.exp(logSum / BINS) / (pSum / BINS + 1e-12);
      let ent = 0, fl = 0;
      for (let k = 0; k < BINS; k++) {
        const pn = power[k] / (pSum + 1e-12);
        ent -= pn * Math.log(pn + 1e-12);
        const dm = mag[k] - prevMag[k];
        if (dm > 0) fl += dm * dm;
      }
      entropy[f] = ent / Math.log(BINS);
      flux[f] = Math.sqrt(fl) / (mSum + 1e-12);
      prevMag = mag;
    }
    const sortedE = Array.from(energy).sort((a, b) => a - b);
    const e90 = percentile(sortedE, 0.9);
    let active = [];
    for (let i = 0; i < nFrames; i++) if (energy[i] > Math.max(1e-9, 0.1 * e90)) active.push(i);
    if (active.length < 3) active = Array.from({ length: nFrames }, (_, i) => i);
    const logRms = new Float64Array(nFrames);
    for (let i = 0; i < nFrames; i++) logRms[i] = 10 * Math.log10(energy[i] + 1e-12);
    const out = [];
    const push = (a) => { const [m, s] = meanStd(a, active); out.push(m, s); };
    push(logRms); push(zcr); push(centroid);
    { const [m] = meanStd(rolloff, active); out.push(m); }
    { const [m] = meanStd(flatness, active); out.push(m); }
    push(flux);
    { const [m] = meanStd(bandwidth, active); out.push(m); }
    { const [m] = meanStd(entropy, active); out.push(m); }
    return out.map((v) => (Number.isFinite(v) ? v : 0));
  }

  window.AudioFeatures = { extract, estimateSnrDb, qualityFromSnr, SR };
})();
