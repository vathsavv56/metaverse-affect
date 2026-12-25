/* ===================== constants & model runtime ===================== */
let FaceLandmarker = null;
let FilesetResolver = null;
async function loadMediaPipe() {
  if (FaceLandmarker && FilesetResolver) return;
  const mod = await import("./vendor/mediapipe/vision_bundle.mjs");
  FaceLandmarker = mod.FaceLandmarker;
  FilesetResolver = mod.FilesetResolver;
}
const EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"];
const EMOJI = { anger: "😠", disgust: "🤢", fear: "😨", joy: "😄", neutral: "😐", sadness: "😢", surprise: "😲" };
const VALENCE_W = { joy: 1, anger: -1, disgust: -1, fear: -1, sadness: -1, neutral: 0, surprise: 0 };
const FACE_MODEL = window.FACE_MODEL_FULL_BASE;
const FACE_MODEL_SAFE = window.FACE_MODEL_SAFE;
const TEXT_MODEL = window.TEXT_MODEL_GOEMOTIONS;
const PROSODY_MODEL = window.PROSODY_MODEL;
const BLENDSHAPE_NAMES = FACE_MODEL.input_names;

const SR = 16000;
const FRAME_MS = 33; // ~30 fps
const REPLAY_DURATION = 24.0;
const FPS_SMOOTH = 0.9;

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
function lerp(a, b, t) { return a + (b - a) * t; }
function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
function softmax(arr, temp = 1) {
  const t = Math.max(temp, 1e-3);
  let m = -Infinity;
  for (const v of arr) if (v / t > m) m = v / t;
  let s = 0;
  const out = arr.map((v) => { const e = Math.exp(v / t - m); s += e; return e; });
  return out.map((v) => v / s);
}
function argmax(arr) { let bi = 0; for (let i = 1; i < arr.length; i++) if (arr[i] > arr[bi]) bi = i; return bi; }
function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
function entropyNorm(p) {
  let h = 0;
  for (const v of p) { const c = Math.max(v, 1e-12); h -= c * Math.log(c); }
  return h / Math.log(p.length);
}
function valence(p) { let v = 0; for (let i = 0; i < EMOTIONS.length; i++) v += (VALENCE_W[EMOTIONS[i]] || 0) * p[i]; return v; }

/* ===================== tiny MLP runtime (matches affectar) ===================== */
function mlpForward(model, xVec) {
  const mean = model.mean, scale = model.scale;
  let h = xVec.map((v, i) => (v - mean[i]) / (Math.abs(scale[i]) < 1e-12 ? 1 : scale[i]));
  for (let l = 0; l < model.weights.length; l++) {
    const W = model.weights[l]; // [in x out]
    const b = model.biases[l];
    const outDim = b.length;
    const next = new Array(outDim).fill(0);
    for (let j = 0; j < outDim; j++) {
      let s = b[j];
      for (let i = 0; i < h.length; i++) s += h[i] * W[i][j];
      next[j] = (l < model.weights.length - 1) ? Math.max(0, s) : s; // ReLU hidden, linear out
    }
    h = next;
  }
  return h;
}
function mlpProbs(model, xVec, calibrated = true) {
  const logits = mlpForward(model, xVec);
  return softmax(logits, calibrated ? (model.temperature || 1) : 1);
}
function zeroVec(n) { return new Array(n).fill(0); }
function faceVector(blendshapes) {
  // blendshapes: array of {categoryName, score} or name->score
  const byName = {};
  if (Array.isArray(blendshapes)) {
    for (const b of blendshapes) byName[b.categoryName || b.name] = b.score ?? b.value ?? 0;
  } else {
    Object.assign(byName, blendshapes || {});
  }
  return BLENDSHAPE_NAMES.map((n) => Number(byName[n] || 0));
}

/* ===================== text scorer (mirrors affectar/text.py) ===================== */
const TOKEN_RE = /[A-Za-z0-9_']+|[^\w\s]/gu;
function tokenize(text) { return (String(text || "").toLowerCase().match(TOKEN_RE) || []); }
function cleanSpeaker(text) { return String(text || "").replace(/^(?:[A-Za-z]+(?:\s+[A-Za-z]+)?):\s*/, "").trim(); }
function textProbs(text) {
  const toks = tokenize(cleanSpeaker(text));
  if (!toks.length) return { probs: uniform(), logits: zeroVec(EMOTIONS.length), ok: false };
  // unigrams + bigrams like sklearn word analyzer on our token pattern
  const counts = new Map();
  const feats = [];
  for (const t of toks) feats.push(t);
  for (let i = 0; i < toks.length - 1; i++) feats.push(toks[i] + " " + toks[i + 1]);
  for (const f of feats) counts.set(f, (counts.get(f) || 0) + 1);
  const vocab = TEXT_MODEL.vocab;
  const idf = TEXT_MODEL.idf;
  // build sparse TF-IDF vector (sublinear_tf=True, norm=l2)
  const entries = [];
  let norm2 = 0;
  for (const [term, tf] of counts) {
    const idx = vocab[term];
    if (idx === undefined) continue;
    const w = (1 + Math.log(tf)) * idf[idx];
    entries.push([idx, w]);
    norm2 += w * w;
  }
  const norm = Math.sqrt(norm2) || 1;
  const logits = TEXT_MODEL.intercept.slice();
  for (const [idx, w] of entries) {
    const x = w / norm;
    for (let c = 0; c < logits.length; c++) logits[c] += TEXT_MODEL.coef[c][idx] * x;
  }
  const probs = softmax(logits, TEXT_MODEL.temperature || 1);
  return { probs, logits, ok: entries.length > 0 };
}
function uniform() { const p = 1 / EMOTIONS.length; return EMOTIONS.map(() => p); }

/* ===================== filters ===================== */
function smoothingFactor(dt, cutoff) {
  const r = 2 * Math.PI * Math.max(cutoff, 1e-4) * Math.max(dt, 1e-6);
  return r / (1 + r); // matches fixed affectar.filters
}
class OneEuro1D {
  constructor({ minCutoff = 1.0, beta = 0.0, dCutoff = 1.0 } = {}) {
    this.minCutoff = minCutoff; this.beta = beta; this.dCutoff = dCutoff; this.reset();
  }
  reset() { this.xHat = null; this.dxHat = 0; this.prevX = null; }
  step(x, dt) {
    if (this.xHat === null) { this.xHat = x; this.prevX = x; this.dxHat = 0; return x; }
    const dx = (x - this.prevX) / Math.max(dt, 1e-6);
    const ad = smoothingFactor(dt, this.dCutoff);
    this.dxHat = ad * dx + (1 - ad) * this.dxHat;
    const fc = this.minCutoff + this.beta * Math.abs(this.dxHat);
    const a = smoothingFactor(dt, fc);
    this.xHat = a * x + (1 - a) * this.xHat;
    this.prevX = x;
    return this.xHat;
  }
}
class QualityAwareOneEuro1D {
  constructor({ f0 = 3.0, beta = 60.0, dCutoff = 1.0, lRef = 0.55, kappa = 0.15, k = 2.2, noiseFn = null } = {}) {
    this.f0 = f0; this.beta = beta; this.dCutoff = dCutoff; this.lRef = lRef; this.kappa = kappa; this.k = k;
    this.noiseFn = noiseFn || ((L) => 0.003 + 0.0126 * Math.pow(1 - clamp(L, 0, 1), 2)); // from tracking_sim calibration (normalised units/s)
    this.reset();
  }
  reset() { this.xHat = null; this.dxHat = 0; this.prevX = null; }
  cutoff(luma, dxHatAbs) {
    const L = clamp(luma, 0, 1);
    const fMin = this.f0 * clamp(L / this.lRef, this.kappa, 1.0);
    const sigma = this.noiseFn(L);
    return fMin + this.beta * Math.max(0, dxHatAbs - this.k * sigma);
  }
  step(x, dt, luma) {
    if (this.xHat === null) { this.xHat = x; this.prevX = x; this.dxHat = 0; return x; }
    const dx = (x - this.prevX) / Math.max(dt, 1e-6);
    const ad = smoothingFactor(dt, this.dCutoff);
    this.dxHat = ad * dx + (1 - ad) * this.dxHat;
    const fc = this.cutoff(luma, Math.abs(this.dxHat));
    const a = smoothingFactor(dt, fc);
    this.xHat = a * x + (1 - a) * this.xHat;
    this.prevX = x;
    return this.xHat;
  }
}
class VecFilter {
  constructor(kind, n, opts = {}) {
    this.kind = kind; this.n = n; this.opts = opts;
    this.filters = Array.from({ length: n }, () => kind === "quality" ? new QualityAwareOneEuro1D(opts) : new OneEuro1D(opts));
  }
  reset() { for (const f of this.filters) f.reset(); }
  step(v, dt, luma) {
    return v.map((x, i) => {
      const f = this.filters[i];
      if (this.kind === "none") return x;
      return this.kind === "quality" ? f.step(x, dt, luma) : f.step(x, dt);
    });
  }
  stepScalar(i, x, dt, luma) {
    const f = this.filters[i];
    if (this.kind === "none") return x;
    return this.kind === "quality" ? f.step(x, dt, luma) : f.step(x, dt);
  }
}

/* ===================== hysteresis ===================== */
class Hysteresis {
  constructor({ tau = 0.45, delta = 0.12, hold = 0.30 } = {}) {
    this.tau = tau; this.delta = delta; this.hold = hold; this.reset();
  }
  reset() { this.pHat = null; this.label = null; this.candidate = null; this.candSince = null; this.flips = 0; this.lastT = null; }
  step(p, t) {
    if (!this.pHat || this.lastT === null) { this.pHat = p.slice(); this.label = argmax(p); this.lastT = t; return { label: this.label, pHat: this.pHat.slice() }; }
    const dt = Math.max(t - this.lastT, 1e-6);
    const lam = Math.exp(-dt / Math.max(this.tau, 1e-3));
    this.pHat = this.pHat.map((v, i) => lam * v + (1 - lam) * p[i]);
    this.lastT = t;
    const top = argmax(this.pHat);
    if (this.label === null) this.label = top;
    if (top !== this.label) {
      const sorted = this.pHat.slice().sort((a, b) => b - a);
      const lead = sorted[0] - sorted[1];
      if (lead >= this.delta) {
        if (this.candidate !== top) { this.candidate = top; this.candSince = t; }
        if (this.candSince !== null && (t - this.candSince) >= this.hold - 1e-9) {
          this.label = top; this.flips++; this.candidate = null; this.candSince = null;
        }
      } else { this.candidate = null; this.candSince = null; }
    } else { this.candidate = null; this.candSince = null; }
    return { label: this.label, pHat: this.pHat.slice() };
  }
}

/* ===================== fusion ===================== */
function fuse(channels, mode) {
  // channels: [{probs, quality, name}]
  const active = channels.filter((c) => c && c.probs && c.quality > 0.001);
  if (!active.length) return { probs: uniform(), weights: [], active: [] };
  const M = active.length;
  const K = EMOTIONS.length;
  const ws = active.map((c) => {
    const H = entropyNorm(c.probs);
    const q = clamp(c.quality, 0, 1);
    if (mode === "equal") return 1;
    if (mode === "entropy") return Math.pow(1 - H, 1) + 1e-4;
    if (mode === "quality") return q + 1e-4;
    // quality_entropy (proposed)
    return q * Math.pow(1 - H, 1) + 1e-4;
  });
  const wsum = ws.reduce((a, b) => a + b, 0) || 1;
  const probs = new Array(K).fill(0);
  for (let m = 0; m < M; m++) {
    const w = ws[m] / wsum;
    for (let k = 0; k < K; k++) probs[k] += w * active[m].probs[k];
    active[m].weight = w;
  }
  return { probs, active };
}/* ===================== scripted replay scenario ===================== */
const BLEND = (() => { const o = {}; for (const n of BLENDSHAPE_NAMES) o[n] = 0; return o; })();
function B(overrides = {}) { return Object.assign({}, BLEND, overrides); }

// Hand-crafted blendshape poses that produce usable outputs from the real face model.
// (The paper reports real RAF-DB metrics honestly; this replay demonstrates the pipeline.)
const POSES = {
  neutral: B({ eyeBlinkLeft: 0.02, eyeBlinkRight: 0.02, mouthClose: 0.05 }),
  joy: B({ mouthSmileLeft: 0.95, mouthSmileRight: 0.95, cheekSquintLeft: 0.05, cheekSquintRight: 0.05 }),
  sadness: B({ browInnerUp: 0.55, mouthFrownLeft: 0.85, mouthFrownRight: 0.85, eyeLookDownLeft: 0.15, eyeLookDownRight: 0.15 }),
  surprise: B({ browInnerUp: 0.45, browOuterUpLeft: 0.75, browOuterUpRight: 0.75, eyeWideLeft: 0.85, eyeWideRight: 0.85, jawOpen: 0.35 }),
  // weaker/ambiguous faces used to show low-confidence + fusion behavior
  anger_face: B({ browDownLeft: 0.85, browDownRight: 0.85, mouthPressLeft: 0.45, mouthPressRight: 0.45, eyeSquintLeft: 0.25, eyeSquintRight: 0.25 }),
  speaking_neutral: B({ jawOpen: 0.18, mouthClose: 0.05, eyeBlinkLeft: 0.01, eyeBlinkRight: 0.01 }),
};

const SCENARIO = [
  { t0: 0,  t1: 4,  label: "neutral / bright",      pose: POSES.neutral,   luma: 0.62, found: 0.98, yaw: 0.0,  speech: 0.0,  noise: 0.008, text: "",                                     textEvent: null },
  { t0: 4,  t1: 8,  label: "joy / bright",          pose: POSES.joy,       luma: 0.60, found: 0.99, yaw: 0.0,  speech: 0.0,  noise: 0.008, text: "I am so happy to see you!",            textEvent: 4.2 },
  { t0: 8,  t1: 11, label: "sadness / dim light",   pose: POSES.sadness,   luma: 0.16, found: 0.96, yaw: 0.0,  speech: 0.0,  noise: 0.055, text: "I feel sad and lonely today.",         textEvent: 8.2 },
  { t0: 11, t1: 14, label: "speaking (VAD gate)",   pose: POSES.anger_face,luma: 0.58, found: 0.98, yaw: 0.0,  speech: 0.92, noise: 0.010, text: "This is terrible and I am angry.",     textEvent: 11.2 },
  { t0: 14, t1: 17, label: "surprise / bright",     pose: POSES.surprise,  luma: 0.60, found: 0.99, yaw: 0.0,  speech: 0.0,  noise: 0.008, text: "Wow, I did not expect that!",          textEvent: 14.2 },
  { t0: 17, t1: 20, label: "occlusion / look away", pose: POSES.neutral,   luma: 0.56, found: 0.12, yaw: 42.0, speech: 0.0,  noise: 0.008, text: "The meeting starts at 3 pm in room B.",textEvent: 17.2 },
  { t0: 20, t1: 24, label: "sarcasm-style mismatch",pose: POSES.sadness,   luma: 0.58, found: 0.97, yaw: 0.0,  speech: 0.35, noise: 0.012, text: "Oh great, that is just wonderful.",    textEvent: 20.2 },
];

function scenarioAt(t) {
  const tt = ((t % REPLAY_DURATION) + REPLAY_DURATION) % REPLAY_DURATION;
  return SCENARIO.find((s) => tt >= s.t0 && tt < s.t1) || SCENARIO[SCENARIO.length - 1];
}
function smoothstep(x) { x = clamp(x, 0, 1); return x * x * (3 - 2 * x); }
function poseAt(t) {
  const s = scenarioAt(t);
  const idx = SCENARIO.indexOf(s);
  const prev = SCENARIO[Math.max(0, idx - 1)];
  // blend poses over 0.35s at boundaries
  const blend = smoothstep((t - s.t0) / 0.35);
  const from = prev.pose;
  const to = s.pose;
  const out = {};
  for (const n of BLENDSHAPE_NAMES) out[n] = lerp(from[n] || 0, to[n] || 0, blend);
  // natural blink every ~3.5s
  const blink = Math.exp(-Math.pow(((t % 3.5) - 0.15) / 0.06, 2)) * 0.85;
  out.eyeBlinkLeft = Math.max(out.eyeBlinkLeft, blink);
  out.eyeBlinkRight = Math.max(out.eyeBlinkRight, blink);
  // speaking jaw motion
  if (s.speech > 0.1) {
    const talk = (Math.sin(t * 14) * 0.5 + 0.5) * 0.25 * s.speech;
    out.jawOpen = Math.max(out.jawOpen, talk);
    out.mouthClose = Math.max(0, out.mouthClose - talk * 0.3);
  }
  return out;
}
function lumaAt(t) { const s = scenarioAt(t); return s.luma; }
function qualityFaceAt(t) { const s = scenarioAt(t); const found = s.found; const luma = s.luma; return clamp(found * (0.35 + 0.65 * clamp(luma / 0.55, 0, 1)), 0, 1); }
function yawAt(t) { const s = scenarioAt(t); return s.yaw + Math.sin(t * 0.7) * 1.5; }
function noiseSigma(luma) { return 0.003 + 0.0126 * Math.pow(1 - clamp(luma, 0, 1), 2); }
function noisyPoseVec(t) {
  const pose = poseAt(t);
  const s = scenarioAt(t);
  const luma = s.luma;
  // deterministic pseudo-noise based on frame
  const seed = Math.floor(t * 30);
  function rand(i) { const x = Math.sin(seed * 127.1 + i * 311.7) * 43758.5453; return x - Math.floor(x) - 0.5; }
  const sigma = noiseSigma(luma) * 18 * (s.noise / 0.008); // scaled to blendshape range
  const v = BLENDSHAPE_NAMES.map((n, i) => clamp((pose[n] || 0) + rand(i) * sigma, 0, 1));
  // occlusion: zero mouth/eye region partially when not found
  if (s.found < 0.5) {
    for (let i = 0; i < BLENDSHAPE_NAMES.length; i++) {
      const n = BLENDSHAPE_NAMES[i];
      if (n !== "_neutral") v[i] *= 0.15;
    }
  }
  return v;
}
function trueAnchor(t) {
  // normalized anchor x/y in [0,1] for tracking metrics
  const s = scenarioAt(t);
  const baseX = 0.5 + Math.sin(t * 0.35) * 0.035;
  const baseY = 0.48 + Math.cos(t * 0.22) * 0.015;
  const talking = s.speech > 0.1 ? Math.sin(t * 10) * 0.002 : 0;
  return { x: baseX, y: baseY + talking, yaw: yawAt(t) };
}
function noisyAnchor(t) {
  const a = trueAnchor(t);
  const s = scenarioAt(t);
  const luma = s.luma;
  const sig = (0.00055 + 0.00235 * Math.pow(1 - luma, 2)) * (s.found < 0.5 ? 3.2 : 1.0); // normalized
  const seed = Math.floor(t * 30);
  function rand(i) { const x = Math.sin(seed * 269.5 + i * 183.3) * 43758.5453; return x - Math.floor(x) - 0.5; }
  return { x: a.x + rand(1) * sig, y: a.y + rand(2) * sig, yaw: a.yaw + rand(3) * sig * 120 };
}
/* ===================== DOM ===================== */
const $ = (id) => document.getElementById(id);
const el = {
  video: $("video"), canvas: $("stage-canvas"),
  modeReplay: $("mode-replay"), modeLive: $("mode-live"),
  toggleProposed: $("toggle-proposed"), pipelineName: $("pipeline-name"),
  stageBadge: $("stage-badge"), stageNote: $("stage-note"),
  qLumaFill: $("q-luma-fill"), qLumaVal: $("q-luma-val"),
  qFaceFill: $("q-face-fill"), qFaceVal: $("q-face-val"),
  qVadFill: $("q-vad-fill"), qVadVal: $("q-vad-val"),
  liveWarning: $("live-warning"),
  btnStart: $("btn-start"), btnPause: $("btn-pause"), btnReset: $("btn-reset"),
  progressFill: $("replay-progress-fill"), progress: $("replay-progress"),
  emotionEmoji: $("emotion-emoji"), emotionLabel: $("emotion-label"), emotionSub: $("emotion-sub"),
  lowConf: $("low-conf"), confidenceFill: $("confidence-fill"),
  valenceMarker: $("valence-marker"), valenceVal: $("valence-val"),
  conflict: $("conflict"), probBars: $("prob-bars"),
  chFaceLabel: $("ch-face-label"), chFaceQ: $("ch-face-q"), chFaceFill: $("ch-face-fill"),
  chVoiceLabel: $("ch-voice-label"), chVoiceQ: $("ch-voice-q"), chVoiceFill: $("ch-voice-fill"),
  chTextLabel: $("ch-text-label"), chTextQ: $("ch-text-q"), chTextFill: $("ch-text-fill"),
  channelFoot: $("channel-foot"),
  metricFps: $("metric-fps"), metricFlips: $("metric-flips"), metricJitter: $("metric-jitter"),
  metricLag: $("metric-lag"), metricLatency: $("metric-latency"), metricFaceSize: $("metric-face-size"),
  btnBenchmark: $("btn-benchmark"), benchmarkOut: $("benchmark-out"),
  routerUrl: $("router-url"), btnHealth: $("btn-health"), routerStatus: $("router-status"),
  routerMode: $("router-mode"), routerLang: $("router-lang"), wavFile: $("wav-file"), btnWav: $("btn-wav"),
  textInput: $("text-input"), btnText: $("btn-text"), textInfo: $("text-info"),
  badgeMode: $("badge-mode"),
};
const ctx = el.canvas.getContext("2d");

/* ===================== state ===================== */
const state = {
  mode: "replay", // replay | live
  proposed: true,
  running: false,
  paused: false,
  replayT: 0,
  lastWall: 0,
  fps: 0,
  lastInferMs: 0,
  // channels
  faceProbs: uniform(),
  faceQuality: 0,
  voiceProbs: uniform(),
  voiceQuality: 0,
  textProbs: uniform(),
  textQuality: 0,
  textLabel: "none",
  textSnippet: "",
  textAt: -999,
  // fusion / output
  fusedProbs: uniform(),
  fusedLabel: "neutral",
  displayedLabel: "neutral",
  conflict: false,
  valence: 0,
  // tracking filters
  anchorFilter: null,
  anchorFilterBaseline: null,
  anchorFilterProposed: null,
  anchorHistRaw: [],
  anchorHistFilt: [],
  anchorHistTrue: [],
  // emotion smoothing
  hysteresis: new Hysteresis({ tau: 0.45, delta: 0.12, hold: 0.30 }),
  emaProbs: null,
  baselineFlips: 0,
  baselineLastLabel: null,
  // live
  faceLandmarker: null,
  faceLandmarkerLoading: false,
  stream: null,
  audioCtx: null,
  analyser: null,
  micSource: null,
  micStream: null,
  vadLevel: 0,
  vadSpeaking: false,
  lastSpeechTs: -999,
  lastVoiceInferTs: -999,
  // router
  router: { ok: null, info: null },
  // misc
  lastFrameTs: 0,
  lastScenario: null,
  speechEnergy: 0,
};

function resetRuntime() {
  state.faceProbs = uniform(); state.faceQuality = 0;
  state.voiceProbs = uniform(); state.voiceQuality = 0;
  // keep text until reset? reset fully
  state.textProbs = uniform(); state.textQuality = 0; state.textLabel = "none"; state.textSnippet = ""; state.textAt = -999;
  state.fusedProbs = uniform(); state.fusedLabel = "neutral"; state.displayedLabel = "neutral";
  state.conflict = false; state.valence = 0;
  state.hysteresis.reset(); state.emaProbs = null; state.baselineFlips = 0; state.baselineLastLabel = null;
  state.anchorFilterBaseline = new VecFilter("fixed", 2, { minCutoff: 1.0, beta: 1.0, dCutoff: 1.0 }); // T2-style baseline
  state.anchorFilterProposed = new VecFilter("quality", 2, { f0: 3.0, beta: 60.0, dCutoff: 1.0, lRef: 0.55, kappa: 0.15, k: 2.2, noiseFn: noiseSigma });
  state.anchorHistRaw = []; state.anchorHistFilt = []; state.anchorHistTrue = [];
  state.fps = 0; state.lastInferMs = 0; state.lastFrameTs = 0; state.lastScenario = null; state.speechEnergy = 0;
}

function currentAnchorFilter() {
  return state.proposed ? state.anchorFilterProposed : state.anchorFilterBaseline;
}

/* ===================== UI helpers ===================== */
function setStatus(node, msg, kind = "") {
  node.className = "status-box" + (kind ? " " + kind : "");
  node.textContent = msg;
}
function setStatusHTML(node, html, kind = "") {
  node.className = "status-box" + (kind ? " " + kind : "");
  node.innerHTML = html;
}
function pct(x) { return Math.round(clamp(x, 0, 1) * 100); }
function fmt(x, digits = 2) { return Number(x).toFixed(digits); }
/* ===================== rendering ===================== */
function renderProbBars(probs) {
  const top = argmax(probs);
  el.probBars.innerHTML = EMOTIONS.map((name, i) => {
    const p = probs[i] || 0;
    return `<div class="prob-row ${i === top ? "top" : ""}">
      <span>${name}</span>
      <div class="track"><i style="width:${(p * 100).toFixed(1)}%"></i></div>
      <b>${Math.round(p * 100)}%</b>
    </div>`;
  }).join("");
}

function updateDashboard() {
  const probs = state.fusedProbs;
  const top = argmax(probs);
  const conf = probs[top];
  const label = state.proposed ? state.displayedLabel : EMOTIONS[top];
  const shownProbs = state.proposed && state.emaProbs ? state.emaProbs : probs;
  const shownTop = argmax(shownProbs);
  const shownConf = shownProbs[shownTop];
  const shownLabel = state.proposed ? state.displayedLabel : EMOTIONS[shownTop];
  const v = valence(shownProbs);

  el.emotionEmoji.textContent = EMOJI[shownLabel] || "😐";
  el.emotionLabel.textContent = shownLabel;
  el.emotionSub.textContent = `confidence ${Math.round(shownConf * 100)}% · valence ${v >= 0 ? "+" : ""}${v.toFixed(2)}`;
  el.confidenceFill.style.width = `${(shownConf * 100).toFixed(1)}%`;
  el.lowConf.classList.toggle("hidden", shownConf >= 0.42);
  el.valenceMarker.style.left = `${((v + 1) / 2) * 100}%`;
  el.valenceVal.textContent = `${v >= 0 ? "+" : ""}${v.toFixed(2)}`;
  el.conflict.classList.toggle("hidden", !state.conflict);
  renderProbBars(shownProbs);

  // channels
  const faceTop = argmax(state.faceProbs);
  el.chFaceLabel.textContent = EMOTIONS[faceTop];
  el.chFaceQ.textContent = `q ${state.faceQuality.toFixed(2)}`;
  el.chFaceFill.style.width = `${(state.faceProbs[faceTop] * 100).toFixed(1)}%`;
  el.chFaceFill.style.opacity = String(0.25 + 0.75 * clamp(state.faceQuality, 0, 1));

  const voiceTop = argmax(state.voiceProbs);
  const voiceActive = state.voiceQuality > 0.08;
  el.chVoiceLabel.textContent = voiceActive ? EMOTIONS[voiceTop] : "silent";
  el.chVoiceQ.textContent = `q ${state.voiceQuality.toFixed(2)}`;
  el.chVoiceFill.style.width = `${(voiceActive ? state.voiceProbs[voiceTop] : 0) * 100}%`;
  el.chVoiceFill.style.opacity = voiceActive ? "1" : "0.25";

  const textTop = argmax(state.textProbs);
  const textActive = state.textQuality > 0.05;
  el.chTextLabel.textContent = textActive ? EMOTIONS[textTop] : "no text";
  el.chTextQ.textContent = `q ${state.textQuality.toFixed(2)}`;
  el.chTextFill.style.width = `${(textActive ? state.textProbs[textTop] : 0) * 100}%`;
  el.chTextFill.style.opacity = textActive ? "1" : "0.25";

  const active = [state.faceQuality > 0.05 ? "face" : null, voiceActive ? "voice" : null, textActive ? "text" : null].filter(Boolean);
  el.channelFoot.textContent = active.length ? `Active: ${active.join(" + ")}. ${state.proposed ? "Quality + entropy weighting on." : "Equal weighting (baseline)."}` : "No active signal.";

  // metrics
  el.metricFps.textContent = state.fps > 0 ? state.fps.toFixed(1) : "–";
  const flipsPerMin = state.mode === "replay"
    ? (state.baselineFlips / Math.max(state.replayT, 1e-3)) * 60
    : (state.hysteresis.flips / Math.max((performance.now() - (state._runStartWall || performance.now())) / 1000, 1e-3)) * 60;
  const flipsDisplay = state.proposed ? (state.hysteresis.flips / Math.max(state.replayT || 1e-3, 1e-3)) * 60 : flipsPerMin;
  // We'll compute flips/min properly in benchmark; here show live counter
  el.metricFlips.textContent = state.proposed ? `${((state.hysteresis.flips / Math.max(state.replayT, 0.1)) * 60).toFixed(1)}` : `${((state.baselineFlips / Math.max(state.replayT, 0.1)) * 60).toFixed(1)}`;
  el.metricLatency.textContent = state.lastInferMs > 0 ? `${state.lastInferMs.toFixed(1)} ms` : "–";
  el.metricFaceSize.textContent = state.faceLandmarker ? "face_landmarker.task" : (state.mode === "live" ? "loading…" : "3.6 MB model");

  // tracking metrics (replay only, meaningful)
  if (state.anchorHistRaw.length > 30) {
    const m = computeTrackingMetrics(state.anchorHistRaw, state.anchorHistFilt, state.anchorHistTrue);
    el.metricJitter.textContent = `${m.jitterPx.toFixed(2)} px`;
    el.metricLag.textContent = `${m.lagMs.toFixed(0)} ms`;
  } else {
    el.metricJitter.textContent = "–";
    el.metricLag.textContent = "–";
  }

  // stage note
  const s = scenarioAt(state.replayT);
  if (state.mode === "replay") {
    el.stageBadge.textContent = `REPLAY · ${s.label}`;
    el.stageNote.textContent = state.proposed ? "Proposed: Q-OneEuro + gating + Q/E fusion + hysteresis" : "Baseline: fixed filter + equal fusion + no hysteresis";
  } else {
    el.stageBadge.textContent = `LIVE · ${state.faceLandmarker ? "model ready" : "loading model…"}`;
    el.stageNote.textContent = state.proposed ? "Proposed pipeline on live camera" : "Baseline pipeline on live camera";
  }
  el.badgeMode.textContent = state.mode === "replay" ? "Replay demo" : "Live camera";

  // quality bars
  const luma = state.mode === "replay" ? lumaAt(state.replayT) : (state._liveLuma || 0);
  el.qLumaFill.style.width = `${clamp(luma, 0, 1) * 100}%`;
  el.qLumaVal.textContent = luma.toFixed(2);
  el.qFaceFill.style.width = `${clamp(state.faceQuality, 0, 1) * 100}%`;
  el.qFaceVal.textContent = state.faceQuality.toFixed(2);
  el.qVadFill.style.width = `${clamp(state.voiceQuality, 0, 1) * 100}%`;
  el.qVadVal.textContent = state.voiceQuality.toFixed(2);
}

function computeTrackingMetrics(raw, filt, truth) {
  // use last ~8s window
  const n = Math.min(raw.length, filt.length, truth.length);
  const start = Math.max(0, n - 240);
  const r = raw.slice(start, n);
  const f = filt.slice(start, n);
  const tr = truth.slice(start, n);
  if (f.length < 30) return { jitterPx: 0, lagMs: 0 };
  // jitter on "still" segments: use frames where true motion is tiny
  let stillSum = 0, stillN = 0;
  for (let i = 2; i < f.length; i++) {
    const dv = Math.hypot(tr[i].x - tr[i - 1].x, tr[i].y - tr[i - 1].y);
    if (dv < 0.0004) { // still
      // jitter around local mean
      const w0 = Math.max(0, i - 10), w1 = i + 1;
      let mx = 0, my = 0; for (let j = w0; j < w1; j++) { mx += f[j].x; my += f[j].y; }
      mx /= (w1 - w0); my /= (w1 - w0);
      const dx = (f[i].x - mx) * 1280, dy = (f[i].y - my) * 720;
      stillSum += dx * dx + dy * dy; stillN++;
    }
  }
  const jitterPx = stillN > 5 ? Math.sqrt(stillSum / stillN) : 0;
  // lag via cross-correlation on moving segments (x axis)
  let bestLag = 0, bestScore = -Infinity;
  const maxLag = 15; // frames
  for (let lag = -maxLag; lag <= maxLag; lag++) {
    let s = 0, c = 0;
    for (let i = maxLag; i < f.length - maxLag; i++) {
      const dv = Math.hypot(tr[i].x - tr[i - 1].x, tr[i].y - tr[i - 1].y);
      if (dv < 0.00035) continue; // only moving
      const j = i + lag;
      if (j < 0 || j >= tr.length) continue;
      // compare filtered vs true (want alignment)
      s += -Math.pow((f[i].x - tr[j].x) * 1280, 2);
      c++;
    }
    if (c > 10 && s / c > bestScore) { bestScore = s / c; bestLag = lag; }
  }
  const lagMs = bestLag * FRAME_MS;
  return { jitterPx, lagMs };
}
/* ===================== canvas drawing ===================== */
function drawScene({ pose, anchor, luma, found, label, conf, proposed, modeLabel }) {
  const w = el.canvas.width, h = el.canvas.height;
  ctx.clearRect(0, 0, w, h);
  // background
  const g = ctx.createLinearGradient(0, 0, 0, h);
  const dim = clamp(1 - luma, 0, 1);
  g.addColorStop(0, `rgb(${Math.round(18 + 18 * luma)}, ${Math.round(24 + 18 * luma)}, ${Math.round(42 + 20 * luma)})`);
  g.addColorStop(1, `rgb(${Math.round(7 + 10 * luma)}, ${Math.round(10 + 10 * luma)}, ${Math.round(20 + 16 * luma)})`);
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, w, h);

  // subtle grid
  ctx.strokeStyle = "rgba(255,255,255,0.04)";
  ctx.lineWidth = 1;
  for (let x = 0; x < w; x += 80) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
  for (let y = 0; y < h; y += 80) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }

  // vignette for dim
  if (dim > 0.35) {
    const vg = ctx.createRadialGradient(w * 0.5, h * 0.45, 80, w * 0.5, h * 0.5, w * 0.6);
    vg.addColorStop(0, "rgba(0,0,0,0)");
    vg.addColorStop(1, `rgba(0,0,0,${0.15 + dim * 0.55})`);
    ctx.fillStyle = vg; ctx.fillRect(0, 0, w, h);
  }

  // draw avatar/face
  const cx = anchor.x * w;
  const cy = anchor.y * h;
  const scale = Math.min(w, h) * 0.34;

  // glow ring
  const ringColor = proposed ? "rgba(79,140,255,0.35)" : "rgba(255,176,32,0.35)";
  const glow = ctx.createRadialGradient(cx, cy, scale * 0.6, cx, cy, scale * 1.3);
  glow.addColorStop(0, ringColor);
  glow.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = glow;
  ctx.beginPath(); ctx.arc(cx, cy, scale * 1.25, 0, Math.PI * 2); ctx.fill();

  // head
  ctx.save();
  ctx.translate(cx, cy);
  const yawRad = (anchor.yaw || 0) * Math.PI / 180 * 0.35;
  ctx.transform(Math.cos(yawRad), 0, Math.sin(yawRad) * 0.25, 1, 0, 0);
  const headGrad = ctx.createLinearGradient(-scale * 0.5, -scale, scale * 0.5, scale);
  headGrad.addColorStop(0, "#f4d7bf");
  headGrad.addColorStop(1, "#d8a98a");
  ctx.fillStyle = found < 0.5 ? "rgba(180,160,150,0.45)" : headGrad;
  ctx.strokeStyle = found < 0.5 ? "rgba(255,255,255,0.18)" : "rgba(60,35,25,0.35)";
  ctx.lineWidth = 2.5;
  roundRect(-scale * 0.72, -scale * 0.88, scale * 1.44, scale * 1.72, scale * 0.58);
  ctx.fill(); ctx.stroke();

  // ears
  ctx.fillStyle = found < 0.5 ? "rgba(180,160,150,0.35)" : "#e6c2a8";
  ctx.beginPath(); ctx.ellipse(-scale * 0.74, -scale * 0.05, scale * 0.10, scale * 0.16, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  ctx.beginPath(); ctx.ellipse(scale * 0.74, -scale * 0.05, scale * 0.10, scale * 0.16, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

  const p = pose || {};
  const smile = ((p.mouthSmileLeft || 0) + (p.mouthSmileRight || 0)) / 2;
  const frown = ((p.mouthFrownLeft || 0) + (p.mouthFrownRight || 0)) / 2;
  const jawOpen = p.jawOpen || 0;
  const browInner = p.browInnerUp || 0;
  const browDown = ((p.browDownLeft || 0) + (p.browDownRight || 0)) / 2;
  const eyeWide = ((p.eyeWideLeft || 0) + (p.eyeWideRight || 0)) / 2;
  const blink = ((p.eyeBlinkLeft || 0) + (p.eyeBlinkRight || 0)) / 2;
  const sneer = ((p.noseSneerLeft || 0) + (p.noseSneerRight || 0)) / 2;
  const eyeSquint = ((p.eyeSquintLeft || 0) + (p.eyeSquintRight || 0)) / 2;

  // eyebrows
  ctx.strokeStyle = "#5a3a2a";
  ctx.lineWidth = 4.5;
  ctx.lineCap = "round";
  const browY = -scale * 0.36 - browInner * scale * 0.08 + browDown * scale * 0.06;
  const browLiftOuter = ((p.browOuterUpLeft || 0) + (p.browOuterUpRight || 0)) / 2;
  // left brow
  ctx.beginPath();
  ctx.moveTo(-scale * 0.42, browY + browDown * scale * 0.02);
  ctx.quadraticCurveTo(-scale * 0.24, browY - scale * 0.08 - browInner * scale * 0.05, -scale * 0.08, browY + scale * 0.02 - browLiftOuter * scale * 0.05);
  ctx.stroke();
  // right brow
  ctx.beginPath();
  ctx.moveTo(scale * 0.42, browY + browDown * scale * 0.02);
  ctx.quadraticCurveTo(scale * 0.24, browY - scale * 0.08 - browInner * scale * 0.05, scale * 0.08, browY + scale * 0.02 - browLiftOuter * scale * 0.05);
  ctx.stroke();

  // eyes
  function drawEye(ex, ey, blinkV, wideV, squintV) {
    const open = clamp(0.14 + wideV * 0.10 - blinkV * 0.18 - squintV * 0.06, 0.01, 0.28);
    ctx.fillStyle = "#fff";
    ctx.beginPath(); ctx.ellipse(ex, ey, scale * 0.13, scale * open, 0, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#5a3a2a"; ctx.lineWidth = 2; ctx.stroke();
    if (open > 0.04) {
      ctx.fillStyle = "#3a6ea5";
      ctx.beginPath(); ctx.arc(ex, ey + open * scale * 0.1, scale * 0.055, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#1a1a1a";
      ctx.beginPath(); ctx.arc(ex, ey + open * scale * 0.1, scale * 0.028, 0, Math.PI * 2); ctx.fill();
    }
  }
  const eyeY = -scale * 0.12 + browDown * scale * 0.03;
  drawEye(-scale * 0.24, eyeY, p.eyeBlinkLeft || 0, p.eyeWideLeft || 0, p.eyeSquintLeft || 0);
  drawEye(scale * 0.24, eyeY, p.eyeBlinkRight || 0, p.eyeWideRight || 0, p.eyeSquintRight || 0);

  // nose
  ctx.strokeStyle = "rgba(80,45,35,0.55)";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(0, -scale * 0.18);
  ctx.lineTo(-scale * 0.05, scale * 0.18 + sneer * scale * 0.02);
  ctx.quadraticCurveTo(0, scale * 0.24, scale * 0.05, scale * 0.18 + sneer * scale * 0.02);
  ctx.stroke();

  // mouth
  const mouthY = scale * 0.42;
  const mouthW = scale * (0.28 + smile * 0.08 - frown * 0.04);
  const curve = (smile - frown) * scale * 0.18;
  const openH = jawOpen * scale * 0.22;
  ctx.strokeStyle = "#7a3f3a";
  ctx.lineWidth = 3.5;
  ctx.beginPath();
  ctx.moveTo(-mouthW, mouthY);
  ctx.quadraticCurveTo(0, mouthY + curve - openH * 0.2, mouthW, mouthY);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(-mouthW, mouthY);
  ctx.quadraticCurveTo(0, mouthY + curve + openH + 0.01, mouthW, mouthY);
  ctx.stroke();
  if (openH > 2) {
    ctx.fillStyle = "rgba(70,20,20,0.75)";
    ctx.beginPath();
    ctx.moveTo(-mouthW * 0.9, mouthY + curve * 0.15);
    ctx.quadraticCurveTo(0, mouthY + curve + openH, mouthW * 0.9, mouthY + curve * 0.15);
    ctx.quadraticCurveTo(0, mouthY + curve - openH * 0.15, -mouthW * 0.9, mouthY + curve * 0.15);
    ctx.fill();
  }

  ctx.restore();

  // occlusion / quality overlay
  if (found < 0.5) {
    ctx.fillStyle = "rgba(12, 18, 32, 0.28)";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(255, 176, 32, 0.9)";
    ctx.lineWidth = 2;
    ctx.setLineDash([8, 6]);
    ctx.strokeRect(cx - scale * 0.95, cy - scale * 1.05, scale * 1.9, scale * 2.1);
    ctx.setLineDash([]);
    ctx.fillStyle = "rgba(255,176,32,0.95)";
    ctx.font = "bold 16px Inter, sans-serif";
    ctx.fillText("occlusion / look-away", cx - scale * 0.8, cy - scale * 1.15);
  }

  // anchor marker
  ctx.strokeStyle = proposed ? "#7fd0ff" : "#ffd27a";
  ctx.lineWidth = 2;
  const ax = anchor.x * w, ay = anchor.y * h - scale * 1.05;
  ctx.beginPath(); ctx.moveTo(ax - 10, ay); ctx.lineTo(ax + 10, ay); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(ax, ay - 10); ctx.lineTo(ax, ay + 10); ctx.stroke();
  ctx.beginPath(); ctx.arc(ax, ay, 16, 0, Math.PI * 2); ctx.stroke();

  // label chip on canvas
  ctx.font = "bold 15px Inter, sans-serif";
  const txt = `${EMOJI[label] || "😐"} ${label}  ${Math.round(conf * 100)}%`;
  const tw = ctx.measureText(txt).width;
  const bx = 18, by = h - 22;
  ctx.fillStyle = "rgba(8,12,24,0.72)";
  roundRect(bx - 10, by - 22, tw + 20, 32, 10); ctx.fill();
  ctx.fillStyle = "#ffffff";
  ctx.fillText(txt, bx, by);

  // mode label
  ctx.fillStyle = "rgba(220,230,245,0.7)";
  ctx.font = "12px Inter, sans-serif";
  ctx.fillText(modeLabel, w - ctx.measureText(modeLabel).width - 18, h - 14);
}

function roundRect(x, y, w, h, r) {
  r = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}
/* ===================== pipeline ===================== */
function faceQualityFrom(luma, found, speaking) {
  // quality combines light + face presence; speaking slightly lowers face trust in proposed mode
  let q = clamp(found, 0, 1) * (0.25 + 0.75 * clamp(luma / 0.55, 0, 1));
  if (state.proposed && speaking) q *= 0.72; // mouth/jaw less reliable while speaking
  return clamp(q, 0, 1);
}

function runPipeline({ poseVec, anchorRaw, luma, found, speaking, vadLevel, t, dt, sourceLabel }) {
  // 1) filter anchor
  const filt = currentAnchorFilter();
  const fx = filt.stepScalar(0, anchorRaw.x, dt, luma);
  const fy = filt.stepScalar(1, anchorRaw.y, dt, luma);
  const anchorF = { x: fx, y: fy, yaw: anchorRaw.yaw };

  // 2) face model (speech-safe when speaking in proposed mode)
  const t0 = performance.now();
  const faceModel = (state.proposed && speaking) ? FACE_MODEL_SAFE : FACE_MODEL;
  const faceInput = (state.proposed && speaking)
    ? FACE_MODEL_SAFE.input_names.map((n) => poseVec[BLENDSHAPE_NAMES.indexOf(n)] || 0)
    : poseVec;
  const faceProbs = mlpProbs(faceModel, faceInput, true);
  state.lastInferMs = performance.now() - t0;
  state.faceProbs = faceProbs;
  state.faceQuality = faceQualityFrom(luma, found, state.proposed && speaking);

  // 3) voice (prosody) quality follows VAD; only active while speaking
  const voiceActive = vadLevel > 0.18 || speaking;
  state.voiceQuality = voiceActive ? clamp(0.35 + vadLevel * 0.65, 0, 1) : 0;
  if (!voiceActive) {
    // decay toward uniform slowly
    state.voiceProbs = state.voiceProbs.map((p, i) => p * 0.92 + (1 / EMOTIONS.length) * 0.08);
  }

  // 4) text expires after 8 seconds (keeps demo readable)
  const textAge = t - state.textAt;
  if (state.textAt < 0 || textAge > 8.0) {
    state.textQuality = Math.max(0, state.textQuality * 0.9 - 0.01);
    if (state.textQuality < 0.02) { state.textQuality = 0; state.textLabel = "none"; }
  } else {
    state.textQuality = clamp(1.0 - Math.max(0, textAge - 4.0) / 4.0, 0, 1) * 0.95;
  }

  // 5) fusion
  const mode = state.proposed ? "quality_entropy" : "equal";
  const channels = [
    { name: "face", probs: state.faceProbs, quality: state.faceQuality },
    { name: "voice", probs: state.voiceProbs, quality: state.voiceQuality },
    { name: "text", probs: state.textProbs, quality: state.textQuality },
  ];
  const fused = fuse(channels, mode);
  state.fusedProbs = fused.probs;
  state.fusedLabel = EMOTIONS[argmax(fused.probs)];

  // 6) hysteresis / baseline flips
  if (state.proposed) {
    const out = state.hysteresis.step(fused.probs, t);
    state.emaProbs = out.pHat;
    state.displayedLabel = EMOTIONS[out.label];
  } else {
    const raw = EMOTIONS[argmax(fused.probs)];
    if (state.baselineLastLabel !== null && raw !== state.baselineLastLabel) state.baselineFlips++;
    state.baselineLastLabel = raw;
    state.emaProbs = fused.probs.slice();
    state.displayedLabel = raw;
  }

  // 7) conflict: only when both text and (voice or face) are active
  const vt = valence(state.textProbs);
  const va = valence(state.voiceQuality > 0.2 ? state.voiceProbs : state.faceProbs);
  const otherQ = Math.max(state.voiceQuality, state.faceQuality);
  state.conflict = state.textQuality > 0.25 && otherQ > 0.25 && Math.abs(vt - va) > 0.45;
  state.valence = valence(state.emaProbs || fused.probs);

  // tracking history
  if (state.mode === "replay") {
    const trueA = trueAnchor(t);
    state.anchorHistRaw.push(anchorRaw);
    state.anchorHistFilt.push(anchorF);
    state.anchorHistTrue.push(trueA);
    if (state.anchorHistRaw.length > 600) { state.anchorHistRaw.shift(); state.anchorHistFilt.shift(); state.anchorHistTrue.shift(); }
  }

  return { anchorF, shownLabel: state.displayedLabel, shownConf: (state.emaProbs || fused.probs)[argmax(state.emaProbs || fused.probs)] };
}
/* ===================== replay loop ===================== */
function setReplayControls(running) {
  el.btnStart.textContent = running ? (state.paused ? "Resume" : "Running…") : "Start replay";
  el.btnStart.disabled = running && !state.paused;
  el.btnPause.disabled = !running;
  el.btnPause.textContent = state.paused ? "Resume" : "Pause";
}

function stepReplayFrame(dtWall) {
  if (!state.running || state.paused || state.mode !== "replay") return;
  state.replayT += dtWall;
  if (state.replayT >= REPLAY_DURATION) {
    state.replayT = REPLAY_DURATION;
    state.running = false;
    state.paused = false;
    setReplayControls(false);
    el.stageNote.textContent = "Replay finished. Run again or switch to Live camera.";
  }
  const t = state.replayT;
  const s = scenarioAt(t);
  const pose = poseAt(t);
  const poseVec = noisyPoseVec(t);
  const luma = s.luma;
  const anchorRaw = noisyAnchor(t);
  const speaking = s.speech > 0.1;
  const vad = speaking ? (0.55 + 0.35 * Math.abs(Math.sin(t * 8))) : 0.02;

  // fire text events once
  if (s.textEvent !== null && state.lastScenario !== s && t >= s.textEvent) {
    applyText(s.text, "replay script");
    state.lastScenario = s;
  }
  if (state.lastScenario && state.lastScenario !== s) state.lastScenario = null;

  // update prosody when speaking (synthetic but uses real prosody model on plausible features)
  if (speaking) {
    updateVoiceFromScenario(s, t);
  } else {
    state.voiceQuality = Math.max(0, state.voiceQuality * 0.85);
  }

  const out = runPipeline({ poseVec, anchorRaw, luma, found: s.found, speaking, vadLevel: vad, t, dt: 1 / 30, sourceLabel: "replay" });

  // draw
  drawScene({ pose, anchor: out.anchorF, luma, found: s.found, label: out.shownLabel, conf: out.shownConf, proposed: state.proposed, modeLabel: `${state.proposed ? "Proposed" : "Baseline"} · ${s.label}` });
  // progress
  el.progressFill.style.width = `${(t / REPLAY_DURATION) * 100}%`;
  el.progress.textContent = `${t.toFixed(1)} / ${REPLAY_DURATION.toFixed(1)} s`;
}

function updateVoiceFromScenario(s, t) {
  // Build a small deterministic prosody feature vector aligned to the scenario emotion.
  // Features: [log_rms_mean, log_rms_std, zcr_mean, zcr_std, centroid_mean, centroid_std, rolloff85_mean, flatness_mean, flux_mean, flux_std, bandwidth_mean, spectral_entropy_mean]
  // Use model mean as base then nudge by scenario.
  const base = PROSODY_MODEL.mean.slice();
  const f = base.slice();
  const nudge = (i, v) => { f[i] = base[i] + v * (PROSODY_MODEL.scale[i] || 1); };
  if (s.label.includes("speaking")) { // angry/tense voice
    nudge(0, 0.8); nudge(2, 0.6); nudge(4, 0.7); nudge(8, 0.9); nudge(10, 0.6);
  } else if (s.label.includes("mismatch")) { // flat/negative prosody (sarcasm-style)
    nudge(0, -0.4); nudge(2, -0.2); nudge(4, -0.3); nudge(6, -0.2); nudge(10, -0.2);
  }
  // slight temporal jitter
  for (let i = 0; i < f.length; i++) f[i] += Math.sin(t * 3 + i) * 0.03 * (PROSODY_MODEL.scale[i] || 1);
  state.voiceProbs = mlpProbs(PROSODY_MODEL, f, true);
}

let rafId = null;
function loop(now) {
  rafId = requestAnimationFrame(loop);
  if (!state.lastWall) { state.lastWall = now; return; }
  const dtWall = Math.min(0.1, (now - state.lastWall) / 1000);
  state.lastWall = now;
  // fps
  const inst = 1 / Math.max(dtWall, 1e-3);
  state.fps = state.fps ? (state.fps * FPS_SMOOTH + inst * (1 - FPS_SMOOTH)) : inst;

  if (state.mode === "replay") {
    stepReplayFrame(dtWall);
  } else {
    // live mode is driven by video frames; we still refresh dashboard
    // but run a lightweight idle draw when no video
    if (!state.running) {
      drawIdleLive();
    }
  }
  updateDashboard();
}

function drawIdleLive() {
  const w = el.canvas.width, h = el.canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#0a1020"; ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "#93a0b8"; ctx.font = "16px Inter, sans-serif";
  const msg = state.faceLandmarkerLoading ? "Loading MediaPipe face landmarker…" : "Press Start to open your camera.";
  ctx.fillText(msg, w / 2 - ctx.measureText(msg).width / 2, h / 2);
}
/* ===================== live camera ===================== */
async function ensureFaceLandmarker() {
  if (state.faceLandmarker) return state.faceLandmarker;
  if (state.faceLandmarkerLoading) {
    // wait
    while (state.faceLandmarkerLoading) await new Promise((r) => setTimeout(r, 100));
    return state.faceLandmarker;
  }
  state.faceLandmarkerLoading = true;
  el.stageNote.textContent = "Loading MediaPipe face landmarker (local)…";
  try {
    const fileset = await FilesetResolver.forVisionTasks("./vendor/mediapipe/wasm");
    state.faceLandmarker = await FaceLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: "./models/face_landmarker.task", delegate: "GPU" },
      runningMode: "VIDEO",
      numFaces: 1,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: false,
    });
    el.stageNote.textContent = "Face landmarker ready.";
    return state.faceLandmarker;
  } catch (e) {
    console.error("FaceLandmarker GPU failed, retrying CPU", e);
    try {
      await loadMediaPipe();
      const fileset = await FilesetResolver.forVisionTasks("./vendor/mediapipe/wasm");
      state.faceLandmarker = await FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: "./models/face_landmarker.task", delegate: "CPU" },
        runningMode: "VIDEO",
        numFaces: 1,
        outputFaceBlendshapes: true,
      });
      el.stageNote.textContent = "Face landmarker ready (CPU).";
      return state.faceLandmarker;
    } catch (e2) {
      el.stageNote.textContent = "Face landmarker failed to load. See console.";
      throw e2;
    }
  } finally {
    state.faceLandmarkerLoading = false;
  }
}

async function startLive() {
  resetRuntime();
  state.mode = "live";
  state.running = true;
  state.paused = false;
  state.replayT = 0;
  state._runStartWall = performance.now();
  el.liveWarning.classList.add("hidden");
  try {
    await ensureFaceLandmarker();
  } catch (e) {
    setStatus(el.routerStatus, "Live mode needs the local MediaPipe files. Run a local web server in web/ and reload.", "err");
    // still continue with camera? no.
  }
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: "user" }, audio: false });
    el.video.srcObject = state.stream;
    await el.video.play();
  } catch (e) {
    console.error(e);
    el.stageNote.textContent = "Camera permission denied or unavailable.";
    state.running = false;
    return;
  }
  startMic();
  requestVideoFrame();
}

function stopLive() {
  state.running = false;
  if (state.stream) { for (const tr of state.stream.getTracks()) tr.stop(); state.stream = null; }
  el.video.srcObject = null;
  stopMic();
}

async function startMic() {
  try {
    state.micStream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true }, video: false });
    state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    state.analyser = state.audioCtx.createAnalyser();
    state.analyser.fftSize = 1024;
    state.micSource = state.audioCtx.createMediaStreamSource(state.micStream);
    state.micSource.connect(state.analyser);
    state._micBuf = new Float32Array(state.analyser.fftSize);
    state._vadSmooth = 0;
    pumpAudio();
  } catch (e) {
    console.warn("mic unavailable", e);
    el.textInfo.textContent = "Mic unavailable (optional). Face + typed/transcribed text still work.";
  }
}

function stopMic() {
  if (state.micStream) { for (const tr of state.micStream.getTracks()) tr.stop(); state.micStream = null; }
  if (state.audioCtx) { state.audioCtx.close().catch(() => {}); state.audioCtx = null; }
  state.analyser = null; state.micSource = null;
}

function pumpAudio() {
  if (!state.analyser || state.mode !== "live") return;
  state.analyser.getFloatTimeDomainData(state._micBuf);
  let sum = 0; for (let i = 0; i < state._micBuf.length; i++) sum += state._micBuf[i] * state._micBuf[i];
  const rms = Math.sqrt(sum / state._micBuf.length);
  const db = 20 * Math.log10(rms + 1e-8);
  // map roughly -55..-20 dB to 0..1
  const level = clamp((db + 55) / 35, 0, 1);
  state._vadSmooth = state._vadSmooth * 0.85 + level * 0.15;
  state.vadLevel = state._vadSmooth;
  const speakingNow = state._vadSmooth > 0.22;
  if (speakingNow) state.lastSpeechTs = performance.now() / 1000;
  state.vadSpeaking = (performance.now() / 1000 - state.lastSpeechTs) < 0.5;

  // occasionally compute prosody from recent mic buffer when speaking
  const now = performance.now() / 1000;
  if (state.vadSpeaking && (now - state.lastVoiceInferTs) > 0.8 && window.AudioFeatures) {
    state.lastVoiceInferTs = now;
    try {
      // collect a short frame approximation from analyser waveform
      const buf = new Float32Array(state._micBuf.length);
      state.analyser.getFloatTimeDomainData(buf);
      // resample to 16k-ish length by simple decimation ratio
      const srcRate = state.audioCtx.sampleRate || 48000;
      const ratio = srcRate / 16000;
      const outN = Math.floor(buf.length / ratio);
      const ds = new Float32Array(outN);
      for (let i = 0; i < outN; i++) ds[i] = buf[Math.floor(i * ratio)] || 0;
      const feats = window.AudioFeatures.extract(ds, 16000);
      state.voiceProbs = mlpProbs(PROSODY_MODEL, feats, true);
      state.voiceQuality = clamp(0.35 + state._vadSmooth * 0.65, 0, 1);
    } catch (e) { /* ignore */ }
  } else if (!state.vadSpeaking) {
    state.voiceQuality = Math.max(0, state.voiceQuality * 0.92);
  }
  if (state.mode === "live" && state.running) setTimeout(pumpAudio, 60);
}

let lastVideoTime = -1;
async function requestVideoFrame() {
  if (state.mode !== "live" || !state.running) return;
  const v = el.video;
  if (v.readyState >= 2 && v.currentTime !== lastVideoTime) {
    lastVideoTime = v.currentTime;
    await processLiveFrame();
  }
  requestAnimationFrame(requestVideoFrame);
}

function estimateLumaFromVideo(video) {
  // sample downscaled frame
  const sw = 64, sh = 36;
  if (!state._lumaCanvas) { state._lumaCanvas = document.createElement("canvas"); state._lumaCanvas.width = sw; state._lumaCanvas.height = sh; state._lumaCtx = state._lumaCanvas.getContext("2d", { willReadFrequently: true }); }
  const c = state._lumaCtx;
  c.drawImage(video, 0, 0, sw, sh);
  const d = c.getImageData(0, 0, sw, sh).data;
  let sum = 0, n = 0;
  for (let i = 0; i < d.length; i += 16) { sum += (0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]) / 255; n++; }
  return sum / Math.max(n, 1);
}

async function processLiveFrame() {
  const v = el.video;
  const w = el.canvas.width, h = el.canvas.height;
  // draw video mirrored
  ctx.save();
  ctx.clearRect(0, 0, w, h);
  ctx.translate(w, 0); ctx.scale(-1, 1);
  ctx.drawImage(v, 0, 0, w, h);
  ctx.restore();

  const luma = estimateLumaFromVideo(v);
  state._liveLuma = luma;
  const t = performance.now() / 1000;
  const dt = state.lastFrameTs ? Math.min(0.1, t - state.lastFrameTs) : 1 / 30;
  state.lastFrameTs = t;

  let found = 0;
  let poseVec = zeroVec(BLENDSHAPE_NAMES.length);
  let anchorRaw = { x: 0.5, y: 0.5, yaw: 0 };
  let yaw = 0;
  if (state.faceLandmarker) {
    try {
      const res = state.faceLandmarker.detectForVideo(v, performance.now());
      const face = res.faceLandmarks && res.faceLandmarks[0];
      const bs = res.faceBlendshapes && res.faceBlendshapes[0] && res.faceBlendshapes[0].categories;
      if (bs) {
        poseVec = faceVector(bs);
        found = 1.0;
      }
      if (face && face.length) {
        // approximate anchor from nose tip (1) / face center
        const nose = face[1] || face[4] || face[0];
        const leftEye = face[33] || nose;
        const rightEye = face[263] || nose;
        const cx = (nose.x ?? 0.5);
        const cy = (nose.y ?? 0.5);
        // mirrored x for display anchor consistency
        anchorRaw = { x: 1 - cx, y: cy, yaw: (rightEye.z - leftEye.z) * 180 || 0 };
        yaw = anchorRaw.yaw;
        found = Math.max(found, 0.9);
      }
      if (!face) found = 0;
    } catch (e) {
      console.warn("detect error", e);
    }
  }

  // mouth quality proxy (when speaking, use safe model)
  const speaking = state.vadSpeaking;
  const out = runPipeline({ poseVec, anchorRaw, luma, found, speaking, vadLevel: state.vadLevel, t, dt, sourceLabel: "live" });

  // overlay: anchor + label (drawn over video)
  ctx.save();
  ctx.strokeStyle = state.proposed ? "#7fd0ff" : "#ffd27a";
  ctx.lineWidth = 2.5;
  const ax = out.anchorF.x * w, ay = out.anchorF.y * h;
  ctx.beginPath(); ctx.moveTo(ax - 14, ay); ctx.lineTo(ax + 14, ay); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(ax, ay - 14); ctx.lineTo(ax, ay + 14); ctx.stroke();
  ctx.beginPath(); ctx.arc(ax, ay, 22, 0, Math.PI * 2); ctx.stroke();
  ctx.restore();

  // small label chip
  const conf = out.shownConf;
  const label = out.shownLabel;
  const txt = `${EMOJI[label] || "😐"} ${label}  ${Math.round(conf * 100)}%  ${state.proposed ? "(proposed)" : "(baseline)"}`;
  ctx.font = "bold 16px Inter, sans-serif";
  const tw = ctx.measureText(txt).width;
  ctx.fillStyle = "rgba(8,12,24,0.72)";
  roundRect(14, h - 46, tw + 20, 34, 10); ctx.fill();
  ctx.fillStyle = "#fff";
  ctx.fillText(txt, 24, h - 24);

  if (found < 0.2) {
    ctx.fillStyle = "rgba(255,176,32,0.95)";
    ctx.font = "bold 15px Inter, sans-serif";
    ctx.fillText("No face detected — quality gated", 18, 34);
  }
}
/* ===================== text + router ===================== */
function applyText(text, source) {
  const t = (text || "").trim();
  if (!t) return;
  const res = textProbs(t);
  state.textProbs = res.probs;
  state.textQuality = res.ok ? 0.95 : 0.15;
  state.textLabel = EMOTIONS[argmax(res.probs)];
  state.textSnippet = t.length > 120 ? t.slice(0, 117) + "…" : t;
  state.textAt = state.mode === "replay" ? state.replayT : performance.now() / 1000;
  const top = EMOTIONS[argmax(res.probs)];
  const conf = Math.round(Math.max(...res.probs) * 100);
  el.textInfo.className = "status-box ok";
  el.textInfo.textContent = `Text (${source}): “${state.textSnippet}” → ${top} (${conf}%).`;
}

async function checkRouter() {
  const base = el.routerUrl.value.replace(/\/+$/, "");
  setStatus(el.routerStatus, "Checking router…");
  try {
    const r = await fetch(`${base}/api/health`, { method: "GET" });
    const d = await r.json();
    const ok = r.ok && (d.status === "ok" || d.status === "degraded");
    let msg = `Router ${d.status || "?"} · ${d.mode || "?"} mode · default ${d.default_provider || "?"}.`;
    if (d.hex) {
      msg += d.hex.reachable ? ` Hex reachable (${d.hex.hex_version || "?"}, ${ (d.hex.models || []).length } models).` : ` Hex unavailable: ${d.hex.error || "not running"}.`;
    }
    if (d.mock_enabled) msg += " Mock enabled.";
    setStatus(el.routerStatus, msg, ok ? "ok" : "warn");
    // also fetch models
    try {
      const rm = await fetch(`${base}/api/models`);
      const m = await rm.json();
      const ic = m.controllers?.indic; const fc = m.controllers?.foreign;
      const extra = ` Indic: ${ic?.model || "?"} (${ic?.available ? "available" : "missing"}). Foreign: ${fc?.model || "?"} (${fc?.available ? "available" : "missing"}).`;
      setStatus(el.routerStatus, msg + extra, ok ? "ok" : "warn");
    } catch {}
  } catch (e) {
    setStatus(el.routerStatus, `Router not reachable at ${base}. Start it: python -m speech_router.server (then keep this page open; router is local).`, "err");
  }
}

async function sendAudioToRouter(file) {
  const base = el.routerUrl.value.replace(/\/+$/, "");
  const fd = new FormData();
  fd.append("file", file, file.name || "audio.wav");
  fd.append("mode", el.routerMode.value);
  fd.append("language", el.routerLang.value || "");
  setStatus(el.routerStatus, `Transcribing ${file.name || "audio"} via router (${el.routerMode.value}, lang=${el.routerLang.value || "auto"})…`);
  try {
    const r = await fetch(`${base}/api/transcribe`, { method: "POST", body: fd });
    const d = await r.json();
    if (!r.ok) {
      const detail = d.detail || d;
      setStatus(el.routerStatus, `Router error ${r.status}: ${detail.message || detail.code || JSON.stringify(detail)}`, "err");
      return;
    }
    setStatus(el.routerStatus, `Transcript (${d.route}, ${d.model}, ${d.latency_ms} ms): “${d.transcript || "(empty)"}”`, "ok");
    if (d.transcript) applyText(d.transcript, `Hex ${d.model}`);
  } catch (e) {
    setStatus(el.routerStatus, `Could not reach router: ${e.message}`, "err");
  }
}

/* ===================== benchmark (replay both modes) ===================== */
function runOneBenchmark(proposed) {
  // Simulate the full 24s replay deterministically without drawing.
  const saved = {
    proposed: state.proposed, replayT: state.replayT, running: state.running, paused: state.paused,
    mode: state.mode, faceProbs: state.faceProbs, faceQuality: state.faceQuality,
    voiceProbs: state.voiceProbs, voiceQuality: state.voiceQuality, textProbs: state.textProbs,
    textQuality: state.textQuality, textAt: state.textAt, textLabel: state.textLabel,
  };
  resetRuntime();
  state.mode = "replay";
  state.proposed = proposed;
  const raw = [], filt = [], truth = [];
  const labels = [];
  let prevScenario = null;
  for (let i = 0; i < Math.round(REPLAY_DURATION * 30); i++) {
    const t = i / 30;
    const s = scenarioAt(t);
    const poseVec = noisyPoseVec(t);
    const luma = s.luma;
    const anchorRaw = noisyAnchor(t);
    const speaking = s.speech > 0.1;
    const vad = speaking ? (0.55 + 0.35 * Math.abs(Math.sin(t * 8))) : 0.02;
    if (s.textEvent !== null && prevScenario !== s && t >= s.textEvent) {
      const tr = textProbs(s.text);
      state.textProbs = tr.probs; state.textQuality = tr.ok ? 0.95 : 0.15; state.textAt = t; state.textLabel = EMOTIONS[argmax(tr.probs)];
      prevScenario = s;
    }
    if (prevScenario && prevScenario !== s) prevScenario = null;
    if (speaking) {
      const base = PROSODY_MODEL.mean.slice(); const f = base.slice();
      const nudge = (idx, v) => { f[idx] = base[idx] + v * (PROSODY_MODEL.scale[idx] || 1); };
      if (s.label.includes("speaking")) { nudge(0,0.8); nudge(2,0.6); nudge(4,0.7); nudge(8,0.9); nudge(10,0.6); }
      else if (s.label.includes("mismatch")) { nudge(0,-0.4); nudge(2,-0.2); nudge(4,-0.3); nudge(6,-0.2); nudge(10,-0.2); }
      for (let j = 0; j < f.length; j++) f[j] += Math.sin(t * 3 + j) * 0.03 * (PROSODY_MODEL.scale[j] || 1);
      state.voiceProbs = mlpProbs(PROSODY_MODEL, f, true);
    } else {
      state.voiceQuality = Math.max(0, state.voiceQuality * 0.85);
    }
    const out = runPipeline({ poseVec, anchorRaw, luma, found: s.found, speaking, vadLevel: vad, t, dt: 1 / 30, sourceLabel: "bench" });
    raw.push(anchorRaw); filt.push(out.anchorF); truth.push(trueAnchor(t));
    labels.push(out.shownLabel);
  }
  const tm = computeTrackingMetrics(raw, filt, truth);
  let flips = 0;
  for (let i = 1; i < labels.length; i++) if (labels[i] !== labels[i - 1]) flips++;
  const flipsPerMin = flips / (REPLAY_DURATION / 60);
  // restore
  Object.assign(state, saved);
  state.proposed = saved.proposed;
  // restore filters/hysteresis were reset; easiest to reset runtime for current mode
  return { jitterPx: tm.jitterPx, lagMs: tm.lagMs, flipsPerMin, flips };
}

function runBenchmark() {
  state.running = false; state.paused = false;
  setReplayControls(false);
  el.benchmarkOut.textContent = "Running replay in both modes…";
  setTimeout(() => {
    const base = runOneBenchmark(false);
    const prop = runOneBenchmark(true);
    // restore a clean runtime for current view
    const keepMode = state.mode;
    const keepProposed = state.proposed;
    resetRuntime();
    state.mode = keepMode; state.proposed = keepProposed;
    state.replayT = 0; state.running = false; state.paused = false;
    setReplayControls(false);
    el.benchmarkOut.innerHTML = `
      <table class="bench-table" aria-label="Baseline vs proposed replay metrics">
        <thead><tr><th>Metric</th><th>Baseline</th><th>Proposed</th></tr></thead>
        <tbody>
          <tr><td>Pose jitter (px)</td><td class="${base.jitterPx <= prop.jitterPx ? 'better' : 'worse'}">${base.jitterPx.toFixed(2)}</td><td class="${prop.jitterPx < base.jitterPx ? 'better' : 'worse'}">${prop.jitterPx.toFixed(2)}</td></tr>
          <tr><td>Pose lag (ms)</td><td class="${Math.abs(base.lagMs) <= Math.abs(prop.lagMs) ? 'better' : 'worse'}">${base.lagMs.toFixed(0)}</td><td class="${Math.abs(prop.lagMs) < Math.abs(base.lagMs) ? 'better' : 'worse'}">${prop.lagMs.toFixed(0)}</td></tr>
          <tr><td>Label flips / min</td><td class="${base.flipsPerMin <= prop.flipsPerMin ? 'better' : 'worse'}">${base.flipsPerMin.toFixed(1)}</td><td class="${prop.flipsPerMin < base.flipsPerMin ? 'better' : 'worse'}">${prop.flipsPerMin.toFixed(1)}</td></tr>
        </tbody>
      </table>
      <div class="muted" style="margin-top:6px">Same 24 s scripted replay (bright/dim/speech/occlusion/mismatch). Proposed uses Q-OneEuro + VAD-safe face + Q/E fusion + hysteresis.</div>`;
  }, 30);
}
/* ===================== events & boot ===================== */
function setMode(mode) {
  if (state.mode === mode) return;
  if (state.mode === "live") stopLive();
  state.mode = mode;
  resetRuntime();
  state.running = false; state.paused = false; state.replayT = 0;
  el.modeReplay.classList.toggle("active", mode === "replay");
  el.modeLive.classList.toggle("active", mode === "live");
  el.liveWarning.classList.toggle("hidden", mode !== "live");
  el.btnStart.textContent = mode === "replay" ? "Start replay" : "Start camera";
  el.btnStart.disabled = false;
  el.btnPause.disabled = mode !== "replay";
  el.btnPause.textContent = "Pause";
  el.progressFill.style.width = "0%";
  el.progress.textContent = "0.0 / 24.0 s";
  drawIdle();
}

function drawIdle() {
  if (state.mode === "replay") {
    drawScene({ pose: POSES.neutral, anchor: { x: 0.5, y: 0.48, yaw: 0 }, luma: 0.55, found: 1, label: "neutral", conf: 0.2, proposed: state.proposed, modeLabel: "Ready — press Start replay" });
  } else {
    drawIdleLive();
  }
}

el.modeReplay.addEventListener("click", () => setMode("replay"));
el.modeLive.addEventListener("click", () => setMode("live"));

el.toggleProposed.addEventListener("change", () => {
  state.proposed = el.toggleProposed.checked;
  el.pipelineName.textContent = state.proposed ? "Proposed" : "Baseline";
  // keep run but reset smoothing/filter state for a fair visual switch
  state.hysteresis.reset();
  state.emaProbs = null;
  state.baselineFlips = 0;
  state.baselineLastLabel = null;
  if (state.anchorFilterBaseline) state.anchorFilterBaseline.reset();
  if (state.anchorFilterProposed) state.anchorFilterProposed.reset();
  state.anchorHistRaw = []; state.anchorHistFilt = []; state.anchorHistTrue = [];
});

el.btnStart.addEventListener("click", async () => {
  if (state.mode === "replay") {
    if (state.running && state.paused) { state.paused = false; setReplayControls(true); return; }
    resetRuntime();
    state.mode = "replay";
    state.proposed = el.toggleProposed.checked;
    state.running = true;
    state.paused = false;
    state.replayT = 0;
    state._runStartWall = performance.now();
    setReplayControls(true);
  } else {
    if (state.running) { stopLive(); el.btnStart.textContent = "Start camera"; return; }
    el.btnStart.textContent = "Starting…";
    await startLive();
    el.btnStart.textContent = state.running ? "Stop camera" : "Start camera";
  }
});

el.btnPause.addEventListener("click", () => {
  if (state.mode !== "replay" || !state.running) return;
  state.paused = !state.paused;
  setReplayControls(true);
});

el.btnReset.addEventListener("click", () => {
  if (state.mode === "live") { stopLive(); el.btnStart.textContent = "Start camera"; }
  resetRuntime();
  state.proposed = el.toggleProposed.checked;
  state.running = false; state.paused = false; state.replayT = 0;
  setReplayControls(false);
  el.progressFill.style.width = "0%"; el.progress.textContent = "0.0 / 24.0 s";
  drawIdle();
  updateDashboard();
});

el.btnText.addEventListener("click", () => applyText(el.textInput.value, "typed"));
el.textInput.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); applyText(el.textInput.value, "typed"); } });
el.btnHealth.addEventListener("click", checkRouter);
el.btnWav.addEventListener("click", () => el.wavFile.click());
el.wavFile.addEventListener("change", () => { const f = el.wavFile.files && el.wavFile.files[0]; if (f) sendAudioToRouter(f); el.wavFile.value = ""; });
el.btnBenchmark.addEventListener("click", runBenchmark);

// boot
resetRuntime();
renderProbBars(uniform());
drawIdle();
updateDashboard();
requestAnimationFrame(loop);
console.log("AffectAR ready. Face model:", FACE_MODEL?.input_names?.length, "inputs;", "Text vocab:", Object.keys(TEXT_MODEL?.vocab || {}).length);
