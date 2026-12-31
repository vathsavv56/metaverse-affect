/* AffectAR live demo (simple). Face+voice tone run locally in browser.
   Speech-to-text happens ONLY when user clicks Record & transcribe (local router). */
let FaceLandmarker = null;
let FilesetResolver = null;
async function loadMediaPipe() {
  if (FaceLandmarker && FilesetResolver) return;
  const mod = await import("./vendor/mediapipe/vision_bundle.mjs");
  FaceLandmarker = mod.FaceLandmarker;
  FilesetResolver = mod.FilesetResolver;
}

const EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"];
const EMOJI = { anger: "\uD83D\uDE20", disgust: "\uD83E\uDD22", fear: "\uD83D\uDE28", joy: "\uD83D\uDE04", neutral: "\uD83D\uDE10", sadness: "\uD83D\uDE22", surprise: "\uD83D\uDE32" };
const MOOD = {
  anger:    { emoji: "", label: "angry / tense" },
  disgust:  { emoji: "", label: "disgusted / uncomfortable" },
  fear:     { emoji: "", label: "anxious / fearful" },
  joy:      { emoji: "", label: "happy / positive" },
  neutral:  { emoji: "", label: "calm / neutral" },
  sadness:  { emoji: "", label: "sad / low" },
  surprise: { emoji: "", label: "surprised / alert" },
};
function describeMood(probs) {
  const idx = probs.map((p,i)=>[p,i]).sort((a,b)=>b[0]-a[0]);
  const top = EMOTIONS[idx[0][1]];
  const m = MOOD[top];
  return { emoji: m.emoji, label: m.label };
}
const VALENCE_W = { joy: 1, anger: -1, disgust: -1, fear: -1, sadness: -1, neutral: 0, surprise: 0 };
const FACE_MODEL = window.FACE_MODEL_FULL_BASE;
const FACE_MODEL_SAFE = window.FACE_MODEL_SAFE;
const TEXT_MODEL = window.TEXT_MODEL_GOEMOTIONS;
const PROSODY_MODEL = window.PROSODY_MODEL;
const BLENDSHAPE_NAMES = FACE_MODEL.input_names;

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
function softmax(arr, temp = 1) {
  const t = Math.max(temp, 1e-3);
  let m = -Infinity; for (const v of arr) { const x = v / t; if (x > m) m = x; }
  let s = 0; const out = arr.map((v) => { const e = Math.exp(v / t - m); s += e; return e; });
  return out.map((v) => v / s);
}
function argmax(arr) { let bi = 0; for (let i = 1; i < arr.length; i++) if (arr[i] > arr[bi]) bi = i; return bi; }
function entropyNorm(p) { let h = 0; for (const v of p) { const c = Math.max(v, 1e-12); h -= c * Math.log(c); } return h / Math.log(p.length); }
function valence(p) { let v = 0; for (let i = 0; i < EMOTIONS.length; i++) v += (VALENCE_W[EMOTIONS[i]] || 0) * p[i]; return v; }
function uniform() { return EMOTIONS.map(() => 1 / EMOTIONS.length); }
function confidenceOf(p) {
  const sorted = p.slice().sort((a,b)=>b-a);
  const top = sorted[0] || 0;
  const margin = top - (sorted[1] || 0); // how clearly ahead the top emotion is
  const cert = 1 - entropyNorm(p);
  return clamp(0.55 * cert + 0.45 * margin * 2.2, 0, 1);
}
// Face coverage 0..1: how much of a usable face is actually in frame.
// Combines landmark visibility (half-covered faces report low visibility),
// mesh size (tiny/far mesh = unreliable), and frame-edge contact (face cut off).
function faceCoverageScore(box, landmarks) {
  if (!box || !(box.w > 0) || !(box.h > 0)) return 0;
  const area = box.w * box.h;
  const sizeF = clamp(area / 0.03, 0, 1); // mesh spanning <3% of frame is too small to trust
  const edge = (box.x < 0.01 || box.y < 0.01 || box.x + box.w > 0.99 || box.y + box.h > 0.99) ? 0.30 : 1;
  let visFrac = 1;
  if (Array.isArray(landmarks) && landmarks.length) {
    let vis = 0, visN = 0, maxVis = 0;
    for (const p of landmarks) {
      const v = p.visibility;
      if (v !== undefined) { visN++; if (v > maxVis) maxVis = v; if (v > 0.5) vis++; }
    }
    // MediaPipe's decoder defaults visibility to 0 when the proto field is absent
    // (face mesh does not populate it): all-zero means "not reported", not occluded.
    if (visN && maxVis > 0.001) visFrac = vis / visN;
  }
  return clamp(Math.min(sizeF, visFrac) * edge, 0, 1);
}

function mlpForward(model, xVec) {
  const mean = model.mean, scale = model.scale;
  let h = xVec.map((v, i) => (v - mean[i]) / (Math.abs(scale[i]) < 1e-12 ? 1 : scale[i]));
  for (let l = 0; l < model.weights.length; l++) {
    const W = model.weights[l], b = model.biases[l];
    const outDim = b.length;
    const next = new Array(outDim).fill(0);
    for (let j = 0; j < outDim; j++) {
      let s = b[j];
      for (let i = 0; i < h.length; i++) s += h[i] * W[i][j];
      next[j] = (l < model.weights.length - 1) ? Math.max(0, s) : s;
    }
    h = next;
  }
  return h;
}
function mlpProbs(model, xVec, calibrated = true) { return softmax(mlpForward(model, xVec), calibrated ? (model.temperature || 1) : 1); }
function zeroVec(n) { return new Array(n).fill(0); }
function faceVector(blendshapes) {
  const byName = {};
  if (Array.isArray(blendshapes)) for (const b of blendshapes) byName[b.categoryName || b.name] = b.score ?? b.value ?? 0;
  return BLENDSHAPE_NAMES.map((n) => Number(byName[n] || 0));
}

// v3: ONE pretrained voice model via local backend (wav2vec2 emotion ONNX)
async function predictVoiceBackend() {
  if (!S.micOn) return null;
  const base = (el.routerUrl?.value || "http://127.0.0.1:8790").replace(/\/+$/, "");
  const now = performance.now();
  // Voice-only (camera off / no usable face): refresh faster so voice drives the label in real time.
  // Voice-only is optimized for responsiveness: ~2s context, 500ms minimum request gap.
  // With a usable face, keep the slower 1.5s cadence to avoid competing backend work.
  const minGap = (!S.cameraOn || S.faceQuality <= 0.02) ? 500 : 1500;
  if (now - (S._lastVoiceReqTs || 0) < minGap) return S._lastVoiceBackend || null;
  if (S._voiceReqBusy) return S._lastVoiceBackend || null;
  S._lastVoiceReqTs = now;
  S._voiceReqBusy = true;
  try {
    // Short context for responsive voice-only predictions (~2s at 48kHz).
    // The model still receives enough speech frames while reducing perceived lag.
    const chunks = (S._rolling || []).slice(-24);
    if (!chunks.length) return null;
    let len = 0; for (const c of chunks) len += c.length;
    const merged = new Float32Array(len);
    let off = 0; for (const c of chunks) { merged.set(c, off); off += c.length; }
    const sr = (S.audioCtx && S.audioCtx.sampleRate) || 48000;
    // quick rms check over the most recent ~1s (not the whole 5s window)
    const recentStart = Math.max(0, merged.length - sr);
    let sum = 0; for (let i=recentStart;i<merged.length;i++) sum += merged[i]*merged[i];
    const rms = Math.sqrt(sum / Math.max(merged.length - recentStart, 1));
    // only predict when there is actual voice activity (prevents random flips on silence)
    const speakingNow = (S.vadSmooth || 0) > 0.12;
    const recentlySpoke = (performance.now()/1000 - (S.lastSpeechTs || -999)) < 1.5;
    if (rms < 0.015 || (!speakingNow && !recentlySpoke)) {
      S._voiceBackendOk = false;
      S.voiceQuality = Math.max(0, S.voiceQuality * 0.75);
      if (S.voiceQuality < 0.15) S.voiceProbs = uniform();
      return null;
    }
    const wav = encodeWav([await resampleTo16k(merged, sr)], 16000);
    const fd = new FormData();
    fd.append('file', wav, 'voice.wav');
    const r = await fetch(base + '/api/predict_voice', { method: 'POST', body: fd });
    const j = await r.json();
    if (j && j.ok && Array.isArray(j.probs)) {
      S._lastVoiceBackend = j; S._voiceBackendOk = true; S.voiceProbs = j.probs;
      const conf = confidenceOf(j.probs);
      const speech = clamp((S.vadSmooth || 0) / 0.35, 0, 1);
      const loud = clamp((rms - 0.015) / 0.05, 0, 1);
      // quality reflects both signal presence and model certainty
      S.voiceQuality = clamp(0.20 + 0.55 * conf + 0.15 * speech + 0.10 * loud, 0, 0.98);
      return j;
    }
    // backend error/no result: decay stale voice instead of holding it while speaking
    S.voiceQuality = Math.max(0, S.voiceQuality * 0.7);
    if (S.voiceQuality < 0.15) S.voiceProbs = uniform();
    return null;
  } catch (e) {
    S._voiceBackendOk = false;
    S.voiceQuality = Math.max(0, S.voiceQuality * 0.7);
    if (S.voiceQuality < 0.15) S.voiceProbs = uniform();
    return null;
  }
  finally { S._voiceReqBusy = false; }
}
function scheduleVoicePredict() {
  if (S._voiceTimer) clearInterval(S._voiceTimer);
  // Poll twice per second; predictVoiceBackend's minGap prevents duplicate requests.
  S._voiceTimer = setInterval(() => { if (S.micOn) predictVoiceBackend().catch(()=>{}); }, 500);
}

// Face emotion model via local backend: BEiT-Large on GPU (falls back to HSEmotion enet_b2_8 ONNX).
// Sends a cropped face (from MediaPipe landmarks) so the classifier sees the face like its training data.
async function predictFaceBackend() {
  if (!S.cameraOn || !S.video || S.video.readyState < 2) return null;
  const base = (el.routerUrl?.value || "http://127.0.0.1:8790").replace(/\/+$/, "");
  const now = performance.now();
  if (now - (S._lastFaceReqTs || 0) < 800) return S._lastFaceBackend || null;
  if (S._faceReqBusy) return S._lastFaceBackend || null;
  S._lastFaceReqTs = now;
  S._faceReqBusy = true;
  try {
    const out = 288;
    if (!S._faceCanvas) { S._faceCanvas = document.createElement('canvas'); }
    S._faceCanvas.width = out; S._faceCanvas.height = out;
    const ctx = S._faceCanvas.getContext('2d');
    const vw = S.video.videoWidth || 640, vh = S.video.videoHeight || 480;
    const box = S.faceBox;
    if (box && box.w > 0.02 && box.h > 0.02) {
      const cx = (box.x + box.w / 2) * vw, cy = (box.y + box.h / 2) * vh;
      const side = clamp(Math.max(box.w * vw, box.h * vh) * 1.35, 64, Math.min(vw, vh));
      const sx = clamp(cx - side / 2, 0, Math.max(0, vw - side));
      const sy = clamp(cy - side / 2, 0, Math.max(0, vh - side));
      ctx.drawImage(S.video, sx, sy, side, side, 0, 0, out, out);
    } else {
      ctx.drawImage(S.video, 0, 0, out, out);
    }
    const blob = await new Promise(res => S._faceCanvas.toBlob(res, 'image/jpeg', 0.9));
    if (!blob) return null;
    const fd = new FormData();
    fd.append('file', blob, 'face.jpg');
    const r = await fetch(base + '/api/predict_face', { method: 'POST', body: fd });
    const j = await r.json();
    if (j && j.ok && Array.isArray(j.probs)) { S._lastFaceBackend = j; S._faceBackendOk = true; return j; }
    S._faceBackendOk = false;
    return null;
  } catch (e) { S._faceBackendOk = false; return null; }
  finally { S._faceReqBusy = false; }
}

/* text scorer */
const TOKEN_RE = /[A-Za-z0-9_']+|[^\w\s]/gu;
function tokenize(text) { return (String(text || "").toLowerCase().match(TOKEN_RE) || []); }
function cleanSpeaker(text) { return String(text || "").replace(/^(?:[A-Za-z]+(?:\s+[A-Za-z]+)?):\s*/, "").trim(); }
function textProbs(text) {
  const toks = tokenize(cleanSpeaker(text));
  if (!toks.length) return { probs: uniform(), ok: false };
  const counts = new Map();
  const feats = [];
  for (const t of toks) feats.push(t);
  for (let i = 0; i < toks.length - 1; i++) feats.push(toks[i] + " " + toks[i + 1]);
  for (const f of feats) counts.set(f, (counts.get(f) || 0) + 1);
  const vocab = TEXT_MODEL.vocab, idf = TEXT_MODEL.idf;
  const entries = [];
  let norm2 = 0;
  for (const [term, tf] of counts) {
    const idx = vocab[term];
    if (idx === undefined) continue;
    const w = (1 + Math.log(tf)) * idf[idx];
    entries.push([idx, w]); norm2 += w * w;
  }
  const norm = Math.sqrt(norm2) || 1;
  const logits = TEXT_MODEL.intercept.slice();
  for (const [idx, w] of entries) { const x = w / norm; for (let c = 0; c < logits.length; c++) logits[c] += TEXT_MODEL.coef[c][idx] * x; }
  return { probs: softmax(logits, TEXT_MODEL.temperature || 1), ok: entries.length > 0 };
}

/* smoothing / fusion */
function smoothingFactor(dt, cutoff) { const r = 2 * Math.PI * Math.max(cutoff, 1e-4) * Math.max(dt, 1e-6); return r / (1 + r); }
class QOneEuro1D {
  constructor({ f0 = 3.0, beta = 60.0, dCutoff = 1.0, lRef = 0.55, kappa = 0.15, k = 2.2 } = {}) {
    this.f0 = f0; this.beta = beta; this.dCutoff = dCutoff; this.lRef = lRef; this.kappa = kappa; this.k = k; this.reset();
  }
  reset() { this.xHat = null; this.dxHat = 0; this.prevX = null; }
  step(x, dt, luma) {
    if (this.xHat === null) { this.xHat = x; this.prevX = x; this.dxHat = 0; return x; }
    const dx = (x - this.prevX) / Math.max(dt, 1e-6);
    const ad = smoothingFactor(dt, this.dCutoff);
    this.dxHat = ad * dx + (1 - ad) * this.dxHat;
    const L = clamp(luma, 0, 1);
    const fMin = this.f0 * clamp(L / this.lRef, this.kappa, 1.0);
    const sigma = 0.003 + 0.0126 * Math.pow(1 - L, 2);
    const fc = fMin + this.beta * Math.max(0, Math.abs(this.dxHat) - this.k * sigma);
    const a = smoothingFactor(dt, fc);
    this.xHat = a * x + (1 - a) * this.xHat; this.prevX = x; return this.xHat;
  }
}
class Hysteresis {
  constructor() { this.reset(); }
  reset() { this.pHat = null; this.label = null; this.candidate = null; this.candSince = null; this.lastT = null; }
  step(p, t) {
    if (!this.pHat || this.lastT === null) { this.pHat = p.slice(); this.label = argmax(p); this.lastT = t; return { label: this.label, pHat: this.pHat.slice() }; }
    const dt = Math.max(t - this.lastT, 1e-6);
    // Adaptive smoothing: when model is confident, react faster; when uncertain, stay stable.
    const conf = confidenceOf(p);
    const tau = conf > 0.55 ? 0.28 : (conf > 0.35 ? 0.45 : 0.70);
    const lam = Math.exp(-dt / tau);
    this.pHat = this.pHat.map((v, i) => lam * v + (1 - lam) * p[i]);
    this.lastT = t;
    const top = argmax(this.pHat);
    if (top !== this.label) {
      const sorted = this.pHat.slice().sort((a, b) => b - a);
      const lead = sorted[0] - sorted[1];
      const needLead = conf > 0.55 ? 0.10 : 0.14;
      const needHold = conf > 0.55 ? 0.22 : 0.38;
      if (lead >= needLead) {
        if (this.candidate !== top) { this.candidate = top; this.candSince = t; }
        if (this.candSince !== null && (t - this.candSince) >= needHold) { this.label = top; this.candidate = null; this.candSince = null; }
      } else { this.candidate = null; this.candSince = null; }
    } else { this.candidate = null; this.candSince = null; }
    return { label: this.label, pHat: this.pHat.slice() };
  }
}
function fuse(channels) {
  const active = channels.filter((c) => c && c.probs && c.quality > 0.02);
  if (!active.length) return { probs: uniform(), active: [] };
  const K = EMOTIONS.length;
  // score each signal: quality * model confidence (how sure + how separated)
  const scored = active.map((c) => {
    const conf = confidenceOf(c.probs);
    const q = clamp(c.quality, 0, 1);
    const prior = c.name === 'face' ? 1.0 : (c.name === 'voice' ? 1.0 : 0.9);
    const score = (Math.pow(q, 1.1) * (0.25 + 0.75 * conf)) * prior;
    return { ...c, conf, score, top: argmax(c.probs) };
  });
  // If only one signal is meaningful, trust it directly (but keep probs).
  if (scored.length === 1) return { probs: scored[0].probs.slice(), active: scored };

  // Agreement boost: when face+voice pick same top emotion, boost both (more certain).
  const topCounts = {};
  for (const s of scored) topCounts[s.top] = (topCounts[s.top] || 0) + 1;
  for (const s of scored) { if (topCounts[s.top] > 1) s.score *= 1.15; }

  // Disagreement handling: if signals disagree, down-weight the weaker/less-confident one a bit.
  const best = scored.slice().sort((a,b)=>b.score-a.score)[0];
  for (const s of scored) {
    if (s.top !== best.top) {
      const gap = clamp(best.score - s.score, 0, 1);
      s.score *= (1 - 0.35 * gap);
    }
  }

  const wsum = scored.reduce((a,b)=>a+b.score, 0) || 1;
  // Blend in log-prob space (geometric mean) for sharper agreement, then normalize.
  const logp = new Array(K).fill(0);
  for (const s of scored) {
    const w = s.score / wsum;
    for (let k=0;k<K;k++) logp[k] += w * Math.log(Math.max(s.probs[k], 1e-6));
  }
  let maxl = -Infinity; for (const v of logp) if (v > maxl) maxl = v;
  const probs = logp.map(v => Math.exp(v - maxl));
  const ps = probs.reduce((a,b)=>a+b,0) || 1;
  for (let k=0;k<K;k++) probs[k] /= ps;

  // Final calibration: keep some softness to avoid overconfident wrong jumps.
  const finalConf = confidenceOf(probs);
  const temp = finalConf > 0.55 ? 1.10 : 1.0; // >1 softens, per the calibration intent above
  const out = softmax(probs.map(p=>Math.log(Math.max(p,1e-9))), temp);
  return { probs: out, active: scored };
}
/* DOM */
const $ = (id) => document.getElementById(id);
const setText = (el, v) => { if (el) el.textContent = v; };
const setClass = (el, c, on) => { if (el) el.classList.toggle(c, on); };
const setStyle = (el, k, v) => { if (el) el.style[k] = v; };
const el = {
  voiceWave: $("voice-wave"),
  btnViewCamera: $("btn-view-camera"), btnViewAvatar: $("btn-view-avatar"),
  cameraWrap: $("camera-wrap"), avatarWrap: $("avatar-wrap"), avatarCanvas: $("avatar-canvas"),
  video: $("video"), canvas: $("stage-canvas"),
  badgeState: $("badge-state"), topFaceAcc: $("top-face-acc"), topVoiceAcc: $("top-voice-acc"), stageBadge: $("stage-badge"), stageNote: $("stage-note"),
  btnStart: $("btn-start"), statusLine: $("status-line"),
  btnCamera: $("btn-camera"), btnMic: $("btn-mic"), btnRecord: $("btn-record"), micStatus: $("mic-status"),
  emotionEmoji: $("emotion-emoji"), emotionLabel: $("emotion-label"), emotionSub: $("emotion-sub"),
  lowConf: $("low-conf"), confidenceFill: $("confidence-fill"), conflict: $("conflict"), probBars: $("prob-bars"),
  chFaceLabel: $("ch-face-label"), chFaceQ: $("ch-face-q"), chFaceFill: $("ch-face-fill"),
  chVoiceLabel: $("ch-voice-label"), chVoiceQ: $("ch-voice-q"), chVoiceFill: $("ch-voice-fill"),
  chTextLabel: $("ch-text-label"), chTextQ: $("ch-text-q"), chTextFill: $("ch-text-fill"),
  textInput: $("text-input"), btnText: $("btn-text"), textInfo: $("text-info"),
  routerUrl: $("router-url"), btnHealth: $("btn-health"), routerMode: $("router-mode"), routerLang: $("router-lang"), routerStatus: $("router-status"),
  autoTranscribe: $("auto-transcribe"),
  avatarCapEmoji: $("avatar-cap-emoji"), avatarCapLabel: $("avatar-cap-label"),
};
const ctx = el.canvas.getContext("2d");

/* state */
const S = {
  cameraOn: false, micOn: false, modelLoading: false,
  faceOnly: false, voiceOnly: false, runtimeConfigLoaded: false,
  faceLandmarker: null, stream: null, micStream: null, audioCtx: null, analyser: null,
  vadLevel: 0, vadSmooth: 0, lastSpeechTs: -999, lastVoiceInferTs: -999,
  faceProbs: uniform(), faceQuality: 0,
  voiceProbs: uniform(), voiceQuality: 0,
  textProbs: uniform(), textQuality: 0, textAt: -999, textSnippet: "",
  fusedProbs: uniform(), displayedLabel: "neutral", emaProbs: null,
  hysteresis: new Hysteresis(),
  anchorX: new QOneEuro1D(), anchorY: new QOneEuro1D(),
  lastFrameTs: 0, lastVideoTime: -1, fps: 0, running: false,
  micBuf: null, recorder: null, recordedChunks: [], recording: false,
  autoTranscribeOn: false, autoTranscribeBusy: false,
};

function resetState() {
  S.faceProbs = uniform(); S.faceQuality = 0;
  S._faceGen = (S._faceGen || 0) + 1; S._lastFaceBackend = null; S._faceBackendOk = false;
  if (!S.micOn) { S.voiceProbs = uniform(); S.voiceQuality = 0; }
  S.textProbs = uniform(); S.textQuality = 0; S.textAt = -999; S.textSnippet = "";
  S.fusedProbs = uniform(); S.displayedLabel = "neutral"; S.emaProbs = null;
  S.hysteresis.reset(); S.anchorX.reset(); S.anchorY.reset();
  S.lastFrameTs = 0; S.lastVideoTime = -1; S.fps = 0; S.vadLevel = 0;
  if (!S.micOn) S.vadSmooth = 0;
}

function setStatus(node, msg, kind = "") { node.className = "status-box" + (kind ? " " + kind : ""); node.textContent = msg; }

function renderProbBars(probs, highlightTop = true) {
  const top = highlightTop ? argmax(probs) : -1;
  el.probBars.innerHTML = EMOTIONS.map((name, i) => {
    const p = probs[i] || 0;
    return `<div class="prob-row ${i === top ? "top" : ""}"><span>${name}</span><div class="track"><i style="width:${(p*100).toFixed(1)}%"></i></div><b>${Math.round(p*100)}%</b></div>`;
  }).join("");
}


let _viewMode = 'camera';
function setViewMode(mode) {
  _viewMode = mode;
  const cam = mode === 'camera';
  if (el.cameraWrap) el.cameraWrap.style.display = cam ? '' : 'none';
  if (el.avatarWrap) el.avatarWrap.style.display = cam ? 'none' : '';
  if (el.btnViewCamera) el.btnViewCamera.classList.toggle('active', cam);
  if (el.btnViewAvatar) el.btnViewAvatar.classList.toggle('active', !cam);
  if (window.__avatar) {
    window.__avatar.setVisible(!cam);
    if (!cam) window.__avatar.resize();
  }
  if (!cam) updateAvatarCaption(S.displayedLabel || "neutral");
  try {
    const u = new URL(location.href);
    if (cam) u.searchParams.delete("view"); else u.searchParams.set("view", "avatar");
    history.replaceState(null, "", u);
  } catch (e) { /* ignore */ }
}

function updateAvatarCaption(label) {
  const name = label || "neutral";
  if (el.avatarCapEmoji) el.avatarCapEmoji.textContent = EMOJI[name] || "\uD83D\uDE42";
  if (el.avatarCapLabel) el.avatarCapLabel.textContent = name;
}
function pushEmotionToAvatar(label) {
  try {
    if (window.__avatar && typeof window.__avatar.setEmotion === 'function') {
      window.__avatar.setEmotion(label);
    }
  } catch (e) { /* ignore */ }
  updateAvatarCaption(label);
}
function updateUI() {
  const hasSignal = S.cameraOn || S.micOn || S.textQuality > 0.05;
  const shown = S.emaProbs || S.fusedProbs;
  const top = argmax(shown);
  const conf = shown[top];
  // Uniform probs (all channels inactive) carry no signal: show neutral, not tie-broken "anger".
  const uniformSignal = conf <= 1 / EMOTIONS.length + 0.01;
  const label = S.displayedLabel || EMOTIONS[top];
  const mood = describeMood(shown);
  pushEmotionToAvatar((hasSignal && !uniformSignal) ? label : "neutral");
  if (hasSignal && !uniformSignal) {
    el.emotionEmoji.textContent = mood.emoji;
    el.emotionLabel.textContent = mood.label;
    el.emotionSub.textContent = `base: ${label} (7 emotions)  confidence ${Math.round(conf * 100)}%  ${conf < 0.42 ? "uncertain" : "stable"}`;
    el.confidenceFill.style.width = `${(conf * 100).toFixed(1)}%`;
    el.lowConf.classList.toggle("hidden", conf >= 0.42);
    el.conflict.classList.toggle("hidden", !S.conflict);
    renderProbBars(shown, true);
  } else {
    el.emotionEmoji.textContent = "";
    el.emotionLabel.textContent = "neutral";
    el.emotionSub.textContent = "confidence 0%";
    el.confidenceFill.style.width = "0%";
    el.lowConf.classList.add("hidden");
    el.conflict.classList.add("hidden");
    renderProbBars(zeroVec(EMOTIONS.length), false);
  }

  const fTop = argmax(S.faceProbs);
  const fLabel = EMOTIONS[fTop];
  // Header metrics are live top-class confidence, not guaranteed real-world accuracy.
  if (el.topFaceAcc) el.topFaceAcc.textContent = S.cameraOn && S.faceQuality > 0.02 ? `${Math.round((S.faceProbs[fTop] || 0) * 100)}%` : "off";
  el.chFaceLabel.textContent = S.cameraOn ? (MOOD[fLabel]?.label || fLabel) : "waiting";
  el.chFaceQ.textContent = S.cameraOn ? `quality ${S.faceQuality.toFixed(2)}` : "camera off";
  el.chFaceFill.style.width = `${(S.cameraOn ? S.faceProbs[fTop] : 0) * 100}%`;
  el.chFaceFill.style.opacity = String(0.25 + 0.75 * S.faceQuality);
  if (el.faceEmoji) el.faceEmoji.textContent = S.cameraOn ? (EMOJI[fLabel] || "\uD83D\uDE10") : "\uD83D\uDCF7";

  const vTop = argmax(S.voiceProbs);
  const voiceActive = S.voiceQuality > 0.08;
  if (el.topVoiceAcc) el.topVoiceAcc.textContent = S.micOn && voiceActive ? `${Math.round((S.voiceProbs[vTop] || 0) * 100)}%` : (S.micOn ? "waiting" : "off");
  const vLabel = EMOTIONS[vTop];
  el.chVoiceLabel.textContent = S.micOn ? (voiceActive ? (MOOD[vLabel]?.label || vLabel) : "listening...") : "off";
  el.chVoiceQ.textContent = S.micOn ? `signal ${S.voiceQuality.toFixed(2)}` : "mic off";
  el.chVoiceFill.style.width = `${(voiceActive ? S.voiceProbs[vTop] : 0) * 100}%`;
  el.chVoiceFill.style.opacity = voiceActive ? "1" : "0.25";
  if (el.voiceEmoji) el.voiceEmoji.textContent = S.micOn ? (voiceActive ? (EMOJI[vLabel] || "\uD83C\uDF99\uFE0F") : "\uD83C\uDF99\uFE0F") : "\uD83D\uDD07";

  const tTop = argmax(S.textProbs);
  const textActive = S.textQuality > 0.05;
  const tLabel = EMOTIONS[tTop];
  el.chTextLabel.textContent = textActive ? (MOOD[tLabel]?.label || tLabel) : "none";
  el.chTextQ.textContent = textActive ? "active" : "no words yet";
  el.chTextFill.style.width = `${(textActive ? S.textProbs[tTop] : 0) * 100}%`;
  el.chTextFill.style.opacity = textActive ? "1" : "0.25";
  if (el.textEmoji) el.textEmoji.textContent = textActive ? (EMOJI[tLabel] || "\uD83D\uDCAC") : "\uD83D\uDCAC";

  if (el.avatarBubble) {
    const show = !el.avatarToggle || el.avatarToggle.checked;
    el.avatarBubble.style.display = show ? "block" : "none";
    if (show) {
      el.avatarEmoji.textContent = mood.emoji;
      el.avatarLabel.textContent = mood.label;
      el.avatarSub.textContent = "predicted emotion (not face mirror)";
    }
  }

  const live = S.cameraOn || S.micOn;
  el.badgeState.textContent = live ? "Live" : "Off";
  setClass(el.badgeState, "badge-ok", live);
  setClass(el.stageBadge, "is-live", S.cameraOn);
}
function drawIdle() {
  const w = el.canvas.width, h = el.canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#0d0d0f";
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "#fafafa";
  ctx.font = "500 18px -apple-system, BlinkMacSystemFont, Inter, Segoe UI, sans-serif";
  const msg = "Camera inactive";
  ctx.fillText(msg, w / 2 - ctx.measureText(msg).width / 2, h / 2 - 8);
  ctx.fillStyle = "#71717a";
  ctx.font = "13px -apple-system, BlinkMacSystemFont, Inter, Segoe UI, sans-serif";
  const msg2 = "Press Start to enable local camera and microphone inference";
  ctx.fillText(msg2, w / 2 - ctx.measureText(msg2).width / 2, h / 2 + 18);
}

function estimateLumaFromVideo(video) {
  const sw = 64, sh = 36;
  if (!S._lumaCanvas) { S._lumaCanvas = document.createElement("canvas"); S._lumaCanvas.width = sw; S._lumaCanvas.height = sh; S._lumaCtx = S._lumaCanvas.getContext("2d", { willReadFrequently: true }); }
  S._lumaCtx.drawImage(video, 0, 0, sw, sh);
  const d = S._lumaCtx.getImageData(0, 0, sw, sh).data;
  let sum = 0, n = 0;
  for (let i = 0; i < d.length; i += 16) { sum += (0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]) / 255; n++; }
  return sum / Math.max(n, 1);
}

async function ensureFaceLandmarker() {
  if (S.faceLandmarker) return S.faceLandmarker;
  if (S.modelLoading) { while (S.modelLoading) await new Promise(r => setTimeout(r, 100)); return S.faceLandmarker; }
  S.modelLoading = true;
  el.stageNote.textContent = "Loading face model (local MediaPipe)...";
  try {
    await loadMediaPipe();
    const fileset = await FilesetResolver.forVisionTasks("./vendor/mediapipe/wasm");
    try {
      S.faceLandmarker = await FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: "./models/face_landmarker.task", delegate: "GPU" },
        runningMode: "VIDEO", numFaces: 1, outputFaceBlendshapes: true,
      });
    } catch (e) {
      S.faceLandmarker = await FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: "./models/face_landmarker.task", delegate: "CPU" },
        runningMode: "VIDEO", numFaces: 1, outputFaceBlendshapes: true,
      });
    }
    el.stageNote.textContent = "Face model ready.";
    return S.faceLandmarker;
  } catch (e) {
    console.error(e);
    el.stageNote.textContent = "Face model not loaded. See web/README.md to download MediaPipe files.";
    setStatus(el.textInfo, "Face model failed to load. Replay/download MediaPipe assets (web/README.md). Camera can still show, but no face emotion.", "err");
    return null;
  } finally {
    S.modelLoading = false;
  }
}

async function startCamera() {
  if (S.voiceOnly) { setStatus(el.textInfo, "Voice-only mode is enabled in start_demo.py.", "warn"); return; }
  resetState();
  try {
    S.stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: "user" }, audio: false });
    el.video.srcObject = S.stream;
    await el.video.play();
    S.cameraOn = true; S.running = true;
    el.btnCamera.textContent = "Stop camera";
    el.stageBadge.textContent = "Camera on";
    el.stageNote.textContent = "Loading face model...";
    updateUI();
    await ensureFaceLandmarker();
    kickFrameLoop();
  } catch (e) {
    console.error(e);
    el.stageNote.textContent = "Camera permission denied or unavailable.";
    setStatus(el.textInfo, "Camera unavailable: " + (e.message || e), "err");
    stopCamera();
  }
}

function stopCamera() {
  S.running = false; S.cameraOn = false;
  // Camera off: hard-zero the face channel so no stale face emotion can leak into fusion.
  S.faceProbs = uniform(); S.faceQuality = 0; S.faceBox = null; S.faceCoverage = 0;
  S._faceGen = (S._faceGen || 0) + 1; // invalidate any in-flight face backend result
  S._lastFaceBackend = null; S._faceBackendOk = false;
  if (S.stream) { for (const t of S.stream.getTracks()) t.stop(); S.stream = null; }
  el.video.srcObject = null;
  el.btnCamera.textContent = "Start camera";
  el.stageBadge.textContent = "Off";
  el.stageNote.textContent = "Press Start";
  drawIdle(); updateUI();
}

// Fusion/display tick extracted from the camera loop so it keeps running
// (voice-only) when the camera is off or no usable face is present.
function fuseTick(now, speaking) {
  // Time-based (dt-scaled) decay: fuseTick runs per animation frame, so a fixed
  // per-call multiplier would be frame-rate dependent. Reference rate is 30 fps.
  const fdt = S._lastFuseTs ? Math.min(0.5, Math.max(0.001, now - S._lastFuseTs)) : 1 / 60;
  S._lastFuseTs = now;
  const frames30 = fdt * 30;
  // voice tone decay when not speaking (faster after pause to avoid stale voice steering)
  if (!speaking) {
    const sinceSpeech = now - (S.lastSpeechTs || -999);
    const decayBase = sinceSpeech > 1.2 ? 0.88 : 0.95;
    S.voiceQuality = Math.max(0, S.voiceQuality * Math.pow(decayBase, frames30));
    if (S.voiceQuality < 0.06) { S.voiceQuality = 0; S.voiceProbs = uniform(); S._lastVoiceBackend = null; }
  }

  // text expiry
  const textAge = now - S.textAt;
  if (S.textAt < 0 || textAge > 10) { S.textQuality = Math.max(0, S.textQuality * Math.pow(0.96, frames30)); if (S.textQuality < 0.02) S.textQuality = 0; }
  else { S.textQuality = clamp(1.0 - Math.max(0, textAge - 6) / 4, 0, 1) * 0.95; }

  // fuse (face channel contributes only when quality > 0.02; zeroed when camera off/covered)
  const fused = fuse([
    { name: "face", probs: S.faceProbs, quality: S.voiceOnly ? 0 : S.faceQuality },
    { name: "voice", probs: S.voiceProbs, quality: S.faceOnly ? 0 : S.voiceQuality },
    { name: "text", probs: S.textProbs, quality: S.textQuality },
  ]);
  S.fusedProbs = fused.probs;
  const out = S.hysteresis.step(fused.probs, now);
  S.emaProbs = out.pHat;
  S.displayedLabel = EMOTIONS[out.label];

  // conflict
  const vt = valence(S.textProbs);
  const va = valence(S.voiceQuality > 0.2 ? S.voiceProbs : S.faceProbs);
  S.conflict = S.textQuality > 0.25 && Math.max(S.voiceQuality, S.faceQuality) > 0.25 && Math.abs(vt - va) > 0.45;
}

function renderVoiceOnlyFrame() {
  const now = performance.now() / 1000;
  S.faceQuality = 0; S.faceProbs = uniform(); S.faceCoverage = 0;
  const speaking = !S.faceOnly && S.vadSmooth > 0.22;
  fuseTick(now, speaking);
  el.stageNote.textContent = S.micOn ? (speaking ? "Voice active (camera off)" : "Listening (camera off)") : "Press Start";
  updateUI();
}

function kickFrameLoop() {
  if (!S._frameLoopActive) { S._frameLoopActive = true; requestAnimationFrame(processFrame); }
}

function processFrame() {
  S._frameLoopActive = true;
  let cont = false;
  try {
    if (S.cameraOn && S.running) {
      cont = true;
      const v = el.video;
      if (v.readyState >= 2 && v.currentTime !== S.lastVideoTime) {
        S.lastVideoTime = v.currentTime;
        renderLiveFrame();
      } else if (S.micOn) {
        // Video frame stalled: keep fusion/display alive on voice + last face state.
        fuseTick(performance.now() / 1000, S.vadSmooth > 0.22);
        updateUI();
      }
    } else if (S.micOn) {
      cont = true;
      renderVoiceOnlyFrame();
    }
  } catch (e) {
    console.warn(e);
    cont = !!(S.cameraOn || S.micOn);
  }
  if (cont) requestAnimationFrame(processFrame);
  else S._frameLoopActive = false;
}

function renderLiveFrame() {
  const v = el.video;
  const w = el.canvas.width, h = el.canvas.height;
  ctx.save();
  ctx.clearRect(0, 0, w, h);
  ctx.translate(w, 0); ctx.scale(-1, 1);
  ctx.drawImage(v, 0, 0, w, h);
  ctx.restore();

  const luma = estimateLumaFromVideo(v);
  const now = performance.now() / 1000;
  const dt = S.lastFrameTs ? Math.min(0.1, now - S.lastFrameTs) : 1 / 30;
  S.lastFrameTs = now;

  let found = 0;
  let faceLm = null;
  let poseVec = zeroVec(BLENDSHAPE_NAMES.length);
  let anchor = { x: 0.5, y: 0.5 };
  if (S.faceLandmarker) {
    try {
      const res = S.faceLandmarker.detectForVideo(v, performance.now());
      const face = res.faceLandmarks && res.faceLandmarks[0];
      const bs = res.faceBlendshapes && res.faceBlendshapes[0] && res.faceBlendshapes[0].categories;
      if (bs) { poseVec = faceVector(bs); found = 1.0; }
      if (face && face.length) {
        faceLm = face;
        let minX = 1, minY = 1, maxX = 0, maxY = 0;
        for (const p of face) {
          const px = p.x ?? 0, py = p.y ?? 0;
          if (px < minX) minX = px; if (px > maxX) maxX = px;
          if (py < minY) minY = py; if (py > maxY) maxY = py;
        }
        S.faceBox = { x: minX, y: minY, w: maxX - minX, h: maxY - minY };
        const nose = face[1] || face[4] || face[0];
        anchor = { x: 1 - (nose.x ?? 0.5), y: nose.y ?? 0.5 };
        found = Math.max(found, 0.9);
      } else { S.faceBox = null; }
      if (!face) { found = 0; S.faceBox = null; }
    } catch (e) { console.warn(e); }
  }

  const speaking = !S.faceOnly && S.vadSmooth > 0.22;
  // Coverage gate: no face, tiny/off-frame mesh, or half-covered face (low landmark
  // visibility) -> face channel hard-zeroed; voice alone drives fusion in real time.
  const coverage = faceCoverageScore(S.faceBox, faceLm);
  S.faceCoverage = coverage;
  const faceUsable = found >= 0.2 && coverage >= 0.35;
  let fq = faceUsable ? clamp(found, 0, 1) * (0.25 + 0.75 * clamp(luma / 0.55, 0, 1)) * (0.25 + 0.75 * coverage) : 0;
  if (speaking) fq *= 0.85; // mouth motion less reliable while speaking
  S.faceQuality = fq;

  if (!faceUsable) {
    S.faceProbs = uniform();
    S.faceModelName = found < 0.2 ? 'no face' : 'face covered';
    S._lastFaceBackend = null; // discard stale backend probs from a previously visible face
  } else if (S._faceBackendOk && S._lastFaceBackend && Array.isArray(S._lastFaceBackend.probs)) {
    S.faceProbs = S._lastFaceBackend.probs;
    S.faceModelName = S._lastFaceBackend.model || 'BEiT-Large';
  } else {
    const faceModel = speaking ? FACE_MODEL_SAFE : FACE_MODEL;
    const faceInput = speaking ? FACE_MODEL_SAFE.input_names.map((n) => poseVec[BLENDSHAPE_NAMES.indexOf(n)] || 0) : poseVec;
    S.faceProbs = mlpProbs(faceModel, faceInput, true);
    S.faceModelName = 'blendshape MLP (fallback)';
  }
  // Fold model confidence into face quality so uncertain face frames don't dominate.
  const faceConf = confidenceOf(S.faceProbs);
  S.faceQuality = clamp(S.faceQuality * (0.45 + 0.55 * faceConf), 0, 1);
  // trigger async backend update (rate-limited inside); skip when no usable face in frame
  if (faceUsable) {
    const gen = S._faceGen || 0;
    predictFaceBackend().then((j) => { if (j && j.ok && (S._faceGen || 0) === gen && S.cameraOn) { S._lastFaceBackend = j; S._faceBackendOk = true; } }).catch(() => {});
  }

  fuseTick(now, speaking);

  // draw overlay
  const ax = S.anchorX.step(anchor.x, dt, luma);
  const ay = S.anchorY.step(anchor.y, dt, luma);
  ctx.save();
  ctx.strokeStyle = "rgba(250, 250, 250, 0.65)"; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(ax * w - 12, ay * h); ctx.lineTo(ax * w + 12, ay * h); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(ax * w, ay * h - 12); ctx.lineTo(ax * w, ay * h + 12); ctx.stroke();
  ctx.beginPath(); ctx.arc(ax * w, ay * h, 20, 0, Math.PI * 2); ctx.stroke();
  ctx.restore();

  const label = S.displayedLabel;
  const conf = (S.emaProbs || S.fusedProbs)[argmax(S.emaProbs || S.fusedProbs)];
  const mood = describeMood(S.emaProbs || S.fusedProbs);
  const txt = `${mood.emoji ? mood.emoji + " " : ""}${mood.label} (${Math.round(conf * 100)}%)`;
  ctx.font = "600 15px -apple-system, BlinkMacSystemFont, Inter, Segoe UI, sans-serif";
  const tw = ctx.measureText(txt).width;
  ctx.fillStyle = "rgba(9, 9, 11, 0.78)";
  roundRect(14, h - 48, tw + 22, 34, 7); ctx.fill();
  ctx.fillStyle = "#fafafa"; ctx.fillText(txt, 25, h - 26);

  if (!faceUsable) {
    ctx.fillStyle = "#f59e0b"; ctx.font = "600 13px -apple-system, BlinkMacSystemFont, Inter, Segoe UI, sans-serif";
    ctx.fillText(found < 0.2 ? "No face detected" : "Face covered — voice only", 18, 46);
  }
  // small status
  ctx.fillStyle = "rgba(228, 228, 231, 0.75)"; ctx.font = "11.5px -apple-system, BlinkMacSystemFont, Inter, Segoe UI, sans-serif";
  const info = `face ${S.faceQuality.toFixed(2)} cov ${(S.faceCoverage || 0).toFixed(2)}  ·  voice ${S.micOn ? S.voiceQuality.toFixed(2) : "off"}`;
  ctx.fillText(info, w - ctx.measureText(info).width - 14, h - 14);

  el.stageNote.textContent = !faceUsable ? (found < 0.2 ? "No face detected — voice only" : "Face covered — voice only") : (speaking ? "Voice active" : "Tracking face" + (S.micOn ? " · Mic active" : ""));
  updateUI();
}

function roundRect(x, y, w, h, r) {
  r = Math.min(r, w / 2, h / 2); ctx.beginPath(); ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}
/* mic / voice tone */
async function startMic() {
  if (S.faceOnly) { setStatus(el.textInfo, "Face-only mode is enabled in start_demo.py.", "warn"); return; }
  if (S.micOn) return;
  try {
    S.micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        // Emotion path needs raw dynamics: NS/AGC flatten loudness/prosody cues the SER model uses.
        noiseSuppression: false,
        autoGainControl: false,
        channelCount: 1
      },
      video: false
    });
    S.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (S.audioCtx.state === 'suspended') S.audioCtx.resume().catch(() => {});
    const src = S.audioCtx.createMediaStreamSource(S.micStream);
    // simple noise cleanup: high-pass removes low rumble, compressor smooths levels
    const highpass = S.audioCtx.createBiquadFilter();
    highpass.type = 'highpass';
    highpass.frequency.value = 120;
    const compressor = S.audioCtx.createDynamicsCompressor();
    compressor.threshold.value = -40;
    compressor.knee.value = 20;
    compressor.ratio.value = 4;
    compressor.attack.value = 0.01;
    compressor.release.value = 0.2;
    S.analyser = S.audioCtx.createAnalyser();
    S.analyser.fftSize = 1024;
    src.connect(highpass);
    highpass.connect(compressor);
    compressor.connect(S.analyser);
    // processor to capture raw samples for recording
    const processor = S.audioCtx.createScriptProcessor(4096, 1, 1);
    S._proc = processor;
    S._rawChunks = [];
    S._capturing = false;
    processor.onaudioprocess = (e) => {
      const input = e.inputBuffer.getChannelData(0);
      if (S._capturing) S._rawChunks.push(new Float32Array(input));
      // keep a rolling buffer (~6 seconds) for "record last N seconds" if wanted
      S._rolling = S._rolling || [];
      S._rolling.push(new Float32Array(input));
      // trim to ~6s
      const maxChunks = Math.ceil((S.audioCtx.sampleRate * 6) / 4096);
      if (S._rolling.length > maxChunks) S._rolling.splice(0, S._rolling.length - maxChunks);
    };
    // RAW tap for capture (emotion + transcribe): bypass highpass/compressor, which
    // feed only the analyser/VAD display path above.
    src.connect(processor);
    processor.connect(S.audioCtx.destination); // required in some browsers
    S.micOn = true;
    S._micSource = src;
    el.btnMic.textContent = "Stop mic";
    el.btnRecord.disabled = false;
    if (el.micStatus) el.micStatus.textContent = "Mic on";
    if (el.statusLine) el.statusLine.textContent = S.cameraOn ? "Running (camera + mic)." : "Running (mic only).";
    pumpVad();
    scheduleVoicePredict();
    kickFrameLoop(); // ensure fusion/display tick runs even in mic-only mode
  } catch (e) {
    console.error(e);
    setStatus(el.textInfo, "Mic unavailable: " + (e.message || e) + ". Face and typed text still work.", "err");
  }
}

function stopMic() {
  S.micOn = false;
  S.autoTranscribeOn = false;
  if (el.autoTranscribe) el.autoTranscribe.checked = false;
  if (S._voiceTimer) { clearInterval(S._voiceTimer); S._voiceTimer = null; }
  drawVoiceWave();
  S.autoTranscribeOn = false;
  if (el.autoTranscribe) el.autoTranscribe.checked = false;
  if (S.micStream) { for (const t of S.micStream.getTracks()) t.stop(); S.micStream = null; }
  if (S._proc) { try { S._proc.disconnect(); } catch {} S._proc = null; }
  if (S.audioCtx) { S.audioCtx.close().catch(() => {}); S.audioCtx = null; }
  S.analyser = null; S.vadLevel = 0; S.vadSmooth = 0; S.voiceQuality = 0; S._capturing = false;
  S._rolling = []; // drop prior-session audio so a restart never predicts on stale speech
  el.btnMic.textContent = "Start mic";
  el.btnRecord.disabled = true;
  el.micStatus.textContent = "Mic off (voice tone not used)";
  updateUI();
}


function drawVoiceWave() {
  const c = el.voiceWave;
  if (!c) return;
  const g = c.getContext('2d');
  const w = c.width, h = c.height;
  g.clearRect(0,0,w,h);
  // mid line
  g.strokeStyle = 'rgba(120,150,200,0.25)';
  g.lineWidth = 1;
  g.beginPath(); g.moveTo(0,h/2); g.lineTo(w,h/2); g.stroke();

  if (!S.micOn || !S._rolling || !S._rolling.length) {
    g.strokeStyle = 'rgba(120,160,255,0.35)';
    g.lineWidth = 2;
    g.beginPath(); g.moveTo(0,h/2); g.lineTo(w,h/2); g.stroke();
    return;
  }
  const chunk = (S._lastWaveBuf && S._lastWaveBuf.length) ? S._lastWaveBuf : (S._rolling[S._rolling.length - 1]);
  if (!chunk || !chunk.length) return;
  const step = Math.max(1, Math.floor(chunk.length / w));
  g.strokeStyle = '#79b7ff';
  g.lineWidth = 2.5;
  g.shadowColor = 'rgba(121,183,255,0.35)';
  g.shadowBlur = 6;
  g.beginPath();
  for (let x=0; x<w; x++) {
    const i = Math.min(chunk.length-1, Math.floor(x*step));
    const v = Math.max(-1, Math.min(1, chunk[i] || 0));
    const y = (0.5 - v * 0.45) * h;
    if (x===0) g.moveTo(x,y); else g.lineTo(x,y);
  }
  g.stroke();
  g.shadowBlur = 0;
}
function pumpVad() {
  if (!S.analyser || !S.micOn) return;
  const buf = new Float32Array(S.analyser.fftSize);
  S.analyser.getFloatTimeDomainData(buf);
  S._lastWaveBuf = buf;
  let sum = 0; for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
  const rms = Math.sqrt(sum / buf.length);
  const db = 20 * Math.log10(rms + 1e-8);
  const level = clamp((db + 55) / 35, 0, 1);
  S.vadSmooth = S.vadSmooth * 0.85 + level * 0.15;
  S.vadLevel = S.vadSmooth;
  const now = performance.now() / 1000;
  if (S.vadSmooth > 0.22) S.lastSpeechTs = now;
  // v3: ONE voice model is wav2vec2 SER ONNX on backend (no prosody MLP).
  // VAD only adjusts quality when silent.
  if (S.vadSmooth < 0.08) S.voiceQuality = Math.max(0, S.voiceQuality * 0.97);
  drawVoiceWave();
  setTimeout(pumpVad, 60);
}

// Proper resampling via OfflineAudioContext (sinc interpolation in Chrome) --
// replaces nearest-neighbour decimation, which aliased 48k->16k audio.
async function resampleTo16k(samples, sr) {
  if (sr === 16000) return samples;
  const outLen = Math.max(1, Math.ceil(samples.length * 16000 / sr));
  const ctx = new OfflineAudioContext(1, outLen, 16000);
  const buf = ctx.createBuffer(1, samples.length, sr);
  buf.getChannelData(0).set(samples);
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(ctx.destination);
  src.start();
  const rendered = await ctx.startRendering();
  return rendered.getChannelData(0);
}
function encodeWav(float32Chunks, sampleRate) {
  // merge
  let len = 0; for (const c of float32Chunks) len += c.length;
  const merged = new Float32Array(len);
  let off = 0; for (const c of float32Chunks) { merged.set(c, off); off += c.length; }
  // resample to 16k
  const targetRate = 16000;
  const ratio = sampleRate / targetRate;
  const outLen = Math.floor(merged.length / ratio);
  const pcm = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const idx = Math.floor(i * ratio);
    const s = clamp(merged[idx] || 0, -1, 1);
    pcm[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
  }
  const buffer = new ArrayBuffer(44 + pcm.length * 2);
  const view = new DataView(buffer);
  const writeStr = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
  writeStr(0, "RIFF"); view.setUint32(4, 36 + pcm.length * 2, true); writeStr(8, "WAVE");
  writeStr(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, targetRate, true); view.setUint32(28, targetRate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  writeStr(36, "data"); view.setUint32(40, pcm.length * 2, true);
  new Int16Array(buffer, 44).set(pcm);
  return new Blob([buffer], { type: "audio/wav" });
}

async function recordAndTranscribe(opts = {}) {
  const auto = !!opts.auto;
  if (!S.micOn) {
    if (auto) return;
    await startMic();
    if (!S.micOn) return;
  }
  if (S._capturing) return;
  const recSr = S.audioCtx ? S.audioCtx.sampleRate : 48000; // capture rate before any mic stop during the 4 s wait
  S._capturing = true;
  S._rawChunks = [];
  if (!auto) { el.btnRecord.disabled = true; el.btnRecord.textContent = "Recording 4s..."; }
  setStatus(el.textInfo, auto ? "Auto-transcribing: recording 4s..." : "Recording 4 seconds... speak now.", "");
  await new Promise(r => setTimeout(r, 4000));
  S._capturing = false;
  const chunks = S._rawChunks.slice();
  S._rawChunks = [];
  if (!auto) { el.btnRecord.textContent = "Record 4s & transcribe"; el.btnRecord.disabled = false; }
  if (!chunks.length) { if (!auto) setStatus(el.textInfo, "No audio captured.", "warn"); return; }
  let _len = 0; for (const c of chunks) _len += c.length;
  const _merged = new Float32Array(_len); let _off = 0;
  for (const c of chunks) { _merged.set(c, _off); _off += c.length; }
  const wav = encodeWav([await resampleTo16k(_merged, recSr)], 16000);
  await sendAudioToRouter(wav, "mic-recording.wav");
}

async function autoTranscribeLoop() {
  if (S.autoTranscribeBusy) return;
  S.autoTranscribeBusy = true;
  try {
    while (S.autoTranscribeOn && S.micOn) {
      await recordAndTranscribe({ auto: true });
      // small gap before next chunk
      await new Promise(r => setTimeout(r, 500));
    }
  } finally {
    S.autoTranscribeBusy = false;
  }
}
/* router + text */
function applyText(text, source) {
  const t = (text || "").trim();
  if (!t) return;
  const res = textProbs(t);
  S.textProbs = res.probs;
  S.textQuality = res.ok ? 0.95 : 0.15;
  S.textSnippet = t.length > 140 ? t.slice(0, 137) + "..." : t;
  S.textAt = performance.now() / 1000;
  const top = EMOTIONS[argmax(res.probs)];
  const conf = Math.round(Math.max(...res.probs) * 100);
  setStatus(el.textInfo, `Words (${source}): "${S.textSnippet}"  ${top} (${conf}%).`, "ok");
  updateUI();
}

async function checkRouter() {
  const base = el.routerUrl.value.replace(/\/+$/, "");
  setStatus(el.routerStatus, "Checking router...");
  try {
    const r = await fetch(`${base}/api/health`, { method: "GET" });
    const d = await r.json();
    const ok = r.ok;
    let msg = `Router ${d.status || "?"}. Default provider: ${d.default_provider || "?"}.`;
    if (d.hex) msg += d.hex.reachable ? ` Hex reachable (${d.hex.hex_version || "?"}).` : ` Hex not reachable: ${d.hex.error || "not running"}.`;
    if (d.mock_enabled) msg += " Mock mode ON.";
    try {
      const rm = await fetch(`${base}/api/models`);
      const m = await rm.json();
      const ic = m.controllers?.indic; const fc = m.controllers?.foreign;
      msg += ` Indic: ${ic?.model || "?"} (${ic?.available ? "available" : "missing"}). Foreign: ${fc?.model || "?"} (${fc?.available ? "available" : "missing"}).`;
    } catch {}
    setStatus(el.routerStatus, msg, ok ? "ok" : "warn");
  } catch (e) {
    setStatus(el.routerStatus, "Router not reachable at " + base + ". Start it with: python -m speech_router.server (mock: set AFFECTAR_SPEECH_MOCK=1).", "err");
  }
}

async function sendAudioToRouter(blob, filename) {
  const base = el.routerUrl.value.replace(/\/+$/, "");
  const fd = new FormData();
  fd.append("file", blob, filename || "audio.wav");
  fd.append("mode", el.routerMode.value);
  fd.append("language", el.routerLang.value || "");
  setStatus(el.routerStatus, `Sending audio to router (${el.routerMode.value}, lang=${el.routerLang.value || "auto"})...`);
  setStatus(el.textInfo, "Transcribing audio via local router...", "");
  try {
    const r = await fetch(`${base}/api/transcribe`, { method: "POST", body: fd });
    const d = await r.json();
    if (!r.ok) {
      const detail = d.detail || d;
      const msg = detail.message || detail.code || JSON.stringify(detail);
      setStatus(el.routerStatus, `Router error ${r.status}: ${msg}`, "err");
      setStatus(el.textInfo, `Transcription failed: ${msg}`, "err");
      return;
    }
    setStatus(el.routerStatus, `Transcribed (${d.route}, ${d.model}, ${d.latency_ms} ms).`, "ok");
    if (d.transcript) {
      applyText(d.transcript, `router/${d.model}/${d.language || "?"}`);
    } else {
      setStatus(el.textInfo, `Router returned empty transcript (${d.model}). Try speaking louder or check model/language.`, "warn");
    }
  } catch (e) {
    setStatus(el.routerStatus, "Could not reach router: " + e.message, "err");
    setStatus(el.textInfo, "Transcription failed: router not reachable. Start: python -m speech_router.server", "err");
  }
}

/* fixed modality mode from start_demo.py */
async function loadRuntimeConfig() {
  try {
    const base = (el.routerUrl?.value || "http://127.0.0.1:8790").replace(/\/+$/, "");
    const r = await fetch(`${base}/api/config`);
    const c = await r.json();
    S.faceOnly = !!c.face_only;
    S.voiceOnly = !!c.voice_only;
    S.runtimeConfigLoaded = true;
    if (el.statusLine && (S.faceOnly || S.voiceOnly)) {
      el.statusLine.textContent = S.faceOnly ? "Configured face-only mode." : "Configured voice-only mode.";
    }
    updateUI();
  } catch (e) {
    // Default remains face + voice if the backend config is temporarily unavailable.
    S.runtimeConfigLoaded = false;
  }
}

/* events */
async function startAll() {
  if (S._startingAll) return;
  if (!S.runtimeConfigLoaded) await loadRuntimeConfig();
  S._startingAll = true;
  try {
    if (!S.voiceOnly && !S.cameraOn) await startCamera();
    if (!S.faceOnly && !S.micOn) await startMic();
    const active = S.cameraOn || S.micOn;
    if (el.btnStart) {
      el.btnStart.textContent = active ? "Stop" : "Start";
      el.btnStart.classList.toggle("is-active", active);
    }
    if (el.statusLine) {
      if (S.cameraOn && S.micOn) el.statusLine.textContent = "Running (camera + mic).";
      else if (S.cameraOn) el.statusLine.textContent = "Running (camera only; mic unavailable).";
      else if (S.micOn) el.statusLine.textContent = "Running (mic only; camera unavailable).";
      else el.statusLine.textContent = "Could not start camera or mic.";
    }
    updateUI();
  } finally { S._startingAll = false; }
}
function stopAll() {
  try { stopMic(); } catch {}
  try { stopCamera(); } catch {}
  try { resetState(); } catch {} // clear stale text/fused/display state (loop is stopping)
  if (el.btnStart) {
    el.btnStart.textContent = "Start";
    el.btnStart.classList.remove("is-active");
  }
  if (el.statusLine) el.statusLine.textContent = "Stopped.";
  updateUI();
}
if (el.btnStart) el.btnStart.addEventListener("click", () => { (S.cameraOn || S.micOn) ? stopAll() : startAll(); });
if (el.btnViewCamera) el.btnViewCamera.addEventListener("click", () => setViewMode('camera'));
if (el.btnViewAvatar) el.btnViewAvatar.addEventListener("click", () => setViewMode('avatar'));
if (el.btnCamera) el.btnCamera.addEventListener("click", () => { if (S.cameraOn) stopCamera(); else startCamera(); });
if (el.btnMic) el.btnMic.addEventListener("click", () => { if (S.micOn) stopMic(); else startMic(); });
if (el.btnRecord) el.btnRecord.addEventListener("click", () => recordAndTranscribe({ auto: false }));
if (el.autoTranscribe) el.autoTranscribe.addEventListener("change", () => {
  S.autoTranscribeOn = !!el.autoTranscribe.checked;
  if (S.autoTranscribeOn) {
    if (!S.micOn) startMic().then(() => { if (S.micOn) autoTranscribeLoop(); });
    else autoTranscribeLoop();
  }
});
if (el.btnText) el.btnText.addEventListener("click", () => applyText(el.textInput?.value, "typed"));
if (el.textInput) el.textInput.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); applyText(el.textInput.value, "typed"); } });
if (el.btnHealth) el.btnHealth.addEventListener("click", checkRouter);

renderProbBars(zeroVec(EMOTIONS.length), false);
window.addEventListener("avatar-ready", () => {
  try {
    if (window.__avatar) {
      window.__avatar.setEmotion(S.displayedLabel || "neutral");
      if (_viewMode === 'avatar') { window.__avatar.setVisible(true); window.__avatar.resize(); }
    }
  } catch (e) { /* ignore */ }
});
drawIdle();
if (el.autoTranscribe) S.autoTranscribeOn = !!el.autoTranscribe.checked;
if (new URLSearchParams(location.search).get("view") === "avatar") setViewMode("avatar");
else updateAvatarCaption(S.displayedLabel || "neutral");
updateUI();
loadRuntimeConfig();
console.log("AffectAR live ready");

