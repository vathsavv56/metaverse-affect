import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";

/* Expression presets using the Wolf3D/ARKit shapes present on these heads.
   Values are intentionally strong (0..1) so every emotion reads clearly on the avatar. */
const EMOTIONS = {
  neutral: {},

  happy: {
    mouthSmileLeft: 1.0, mouthSmileRight: 1.0,
    mouthDimpleLeft: 0.8, mouthDimpleRight: 0.8,
    cheekSquintLeft: 0.75, cheekSquintRight: 0.75,
    eyeSquintLeft: 0.45, eyeSquintRight: 0.45,
    jawOpen: 0.30, mouthFunnel: 0.08,
    mouthUpperUpLeft: 0.35, mouthUpperUpRight: 0.35,
    browOuterUpLeft: 0.15, browOuterUpRight: 0.15,
  },

  sad: {
    browInnerUp: 1.0,
    browDownLeft: 0.12, browDownRight: 0.12,
    eyeSquintLeft: 0.30, eyeSquintRight: 0.30,
    eyesLookDown: 0.35,
    mouthFrownLeft: 0.95, mouthFrownRight: 0.95,
    mouthStretchLeft: 0.15, mouthStretchRight: 0.15,
    mouthPressLeft: 0.30, mouthPressRight: 0.30,
    mouthClose: 0.20,
    cheekSquintLeft: 0.10, cheekSquintRight: 0.10,
  },

  angry: {
    browDownLeft: 1.0, browDownRight: 1.0,
    browInnerUp: 0.15,
    eyeSquintLeft: 0.65, eyeSquintRight: 0.65,
    cheekSquintLeft: 0.30, cheekSquintRight: 0.30,
    noseSneerLeft: 0.80, noseSneerRight: 0.80,
    mouthFrownLeft: 0.65, mouthFrownRight: 0.65,
    mouthPressLeft: 0.60, mouthPressRight: 0.60,
    mouthShrugLower: 0.45,
    mouthClose: 0.55,
    jawForward: 0.25,
    jawOpen: 0.06,
  },

  surprised: {
    eyeWideLeft: 1.0, eyeWideRight: 1.0,
    browInnerUp: 0.90,
    browOuterUpLeft: 1.0, browOuterUpRight: 1.0,
    jawOpen: 0.80,
    mouthFunnel: 0.40,
    mouthUpperUpLeft: 0.25, mouthUpperUpRight: 0.25,
    mouthLowerDownLeft: 0.20, mouthLowerDownRight: 0.20,
    mouthStretchLeft: 0.10, mouthStretchRight: 0.10,
    cheekSquintLeft: 0.10, cheekSquintRight: 0.10,
  },

  disgusted: {
    noseSneerLeft: 1.0, noseSneerRight: 1.0,
    mouthShrugUpper: 0.75,
    mouthUpperUpLeft: 0.55, mouthUpperUpRight: 0.55,
    mouthLowerDownLeft: 0.40, mouthLowerDownRight: 0.40,
    mouthFrownLeft: 0.40, mouthFrownRight: 0.40,
    mouthPressLeft: 0.30, mouthPressRight: 0.30,
    browDownLeft: 0.60, browDownRight: 0.60,
    browInnerUp: 0.25,
    eyeSquintLeft: 0.45, eyeSquintRight: 0.45,
    cheekSquintLeft: 0.30, cheekSquintRight: 0.30,
    mouthPucker: 0.15,
  },

  fear: {
    eyeWideLeft: 1.0, eyeWideRight: 1.0,
    browInnerUp: 1.0,
    browOuterUpLeft: 0.85, browOuterUpRight: 0.85,
    browDownLeft: 0.15, browDownRight: 0.15,
    mouthStretchLeft: 0.85, mouthStretchRight: 0.85,
    mouthFrownLeft: 0.30, mouthFrownRight: 0.30,
    mouthLowerDownLeft: 0.25, mouthLowerDownRight: 0.25,
    jawOpen: 0.38,
    mouthFunnel: 0.10,
    cheekSquintLeft: 0.15, cheekSquintRight: 0.15,
  },
};

const MAP = {
  joy: "happy", happy: "happy",
  anger: "angry", angry: "angry",
  sadness: "sad", sad: "sad",
  disgust: "disgusted", disgusted: "disgusted",
  surprise: "surprised", surprised: "surprised",
  fear: "fear",
  neutral: "neutral",
};

const BLEND_SPEED = 11; // exponential smoothing rate (1/s)
const MODEL_VERSION = "6";

/* Premade avatars from the open-source TalkingHead project:
   https://github.com/met4citizen/TalkingHead/tree/main/avatars
   Each one is a single GLB with ARKit blendshapes. Check each author's licence
   (Avaturn / Avatar SDK: non-commercial; Ready Player Me: CC BY-NC; MPFB: CC0). */
export const AVATARS = [
  { id: "avaturn", label: "Avaturn (realistic)", file: "./assets/avatar/avaturn.glb", credit: "Avaturn · ARKit" },
  { id: "avatarsdk", label: "Avatar SDK (realistic)", file: "./assets/avatar/avatarsdk.glb", credit: "Avatar SDK · ARKit" },
  { id: "brunette", label: "Brunette (RPM)", file: "./assets/avatar/brunette.glb", credit: "Ready Player Me · ARKit" },
  { id: "mpfb", label: "MPFB (MakeHuman)", file: "./assets/avatar/mpfb.glb", credit: "MakeHuman · ARKit", faceOffset: 0.09, dist: 0.86 },
  { id: "vroid", label: "VRoid (anime)", file: "./assets/avatar/vroid.glb", credit: "VRoid · ARKit", faceOffset: 0.085, dist: 0.82 },
];

/* Names used by the presets, plus blink. */
const MORPH_NAMES = (() => {
  const s = new Set(["eyeBlinkLeft", "eyeBlinkRight"]);
  Object.values(EMOTIONS).forEach((preset) => Object.keys(preset).forEach((k) => s.add(k)));
  return [...s];
})();

/* A few heads lack a combined shape; drive the split left/right shapes instead. */
const WEIGHT_ALIASES = {
  eyesLookDown: ["eyeLookDownLeft", "eyeLookDownRight"],
};

function assetUrl(file) {
  return `${file}?v=${MODEL_VERSION}`;
}

function makeBackdrop() {
  const c = document.createElement("canvas");
  c.width = c.height = 512;
  const g = c.getContext("2d");
  const grd = g.createRadialGradient(256, 190, 20, 256, 240, 380);
  grd.addColorStop(0, "#3b4d7d");
  grd.addColorStop(0.45, "#1e2a48");
  grd.addColorStop(1, "#090d18");
  g.fillStyle = grd;
  g.fillRect(0, 0, 512, 512);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function disposeRoot(root) {
  if (!root) return;
  root.traverse((obj) => {
    if (!obj.isMesh) return;
    if (obj.geometry) obj.geometry.dispose();
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    mats.forEach((mat) => {
      if (!mat) return;
      for (const key in mat) {
        const val = mat[key];
        if (val && val.isTexture) val.dispose();
      }
      mat.dispose();
    });
  });
}

export async function initAvatar(canvas, options = {}) {
  const scene = new THREE.Scene();
  scene.background = makeBackdrop();

  /* Studio-style lighting so facial geometry and expressions are easy to read. */
  const hemi = new THREE.HemisphereLight(0xffffff, 0x334155, 0.95);
  scene.add(hemi);
  const key = new THREE.DirectionalLight(0xfff4e6, 2.5);
  key.position.set(1.6, 2.4, 2.6);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0xcfe0ff, 1.0);
  fill.position.set(-2.2, 1.8, 1.4);
  scene.add(fill);
  const rim = new THREE.DirectionalLight(0x9ec5ff, 2.0);
  rim.position.set(-0.5, 2.2, -2.2);
  scene.add(rim);

  const camera = new THREE.PerspectiveCamera(32, canvas.clientWidth / Math.max(canvas.clientHeight, 1), 0.05, 100);
  camera.position.set(0, 1.63, 0.85);

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.target.set(0, 1.61, 0);
  controls.minDistance = 0.5;
  controls.maxDistance = 2.0;
  controls.minPolarAngle = Math.PI * 0.34;
  controls.maxPolarAngle = Math.PI * 0.66;
  controls.rotateSpeed = 0.65;
  controls.enablePan = false;

  let currentRoot = null;
  let faceMeshes = [];
  let headBones = [];
  let spineBones = [];
  let currentAvatarIndex = 0;
  let faceY = 1.61;
  let faceDist = 0.85;
  let targetEmotion = "neutral";
  let visible = false;
  let ready = false;
  let loadBusy = false;

  /* Current smoothed morph weights. */
  const weights = Object.create(null);
  MORPH_NAMES.forEach((n) => { weights[n] = 0; });

  const loader = new GLTFLoader();
  loader.setMeshoptDecoder(MeshoptDecoder);

  /* Work out where the face is so every avatar gets a comparable head-and-shoulders shot. */
  function prepareRoot(root, cfg) {
    const faces = [], heads = [], spines = [];
    let best = null;
    root.traverse((child) => {
      if (child.isMesh) {
        child.frustumCulled = false;
        if (child.morphTargetDictionary && child.morphTargetInfluences) {
          faces.push(child);
          const count = Object.keys(child.morphTargetDictionary).length;
          if (!best || count > best.count) best = { mesh: child, count };
        }
      } else if (child.isBone) {
        if (child.name === "Head") { child.userData.baseQuat = child.quaternion.clone(); heads.push(child); }
        if (child.name === "Spine2") { child.userData.baseQuat = child.quaternion.clone(); spines.push(child); }
      }
    });

    let y = null, dist = cfg.dist || 0.85;
    if (best && best.count > 0) {
      const box = new THREE.Box3().setFromObject(best.mesh);
      const h = box.max.y - box.min.y, w = box.max.x - box.min.x;
      /* A plausible head-sized box (whole-body or quantised meshes fail this). */
      if (h > 0.12 && h < 0.60 && w > 0.08 && w < 0.45) {
        y = (box.min.y + box.max.y) / 2;
        dist = cfg.dist || THREE.MathUtils.clamp(h * 2.55, 0.70, 1.05);
      }
    }
    if (y === null) {
      if (heads.length) {
        const hp = new THREE.Vector3();
        heads[0].getWorldPosition(hp);
        y = hp.y + (cfg.faceOffset || 0.09);
      } else {
        y = 1.61;
      }
    }
    return { faces, heads, spines, y, dist };
  }

  /* Load a new avatar next to the current one, then swap and dispose the old model. */
  async function loadAvatarIndex(index) {
    if (loadBusy) return false;
    const cfg = AVATARS[index];
    if (!cfg) return false;
    loadBusy = true;
    let newRoot = null;
    try {
      const gltf = await loader.loadAsync(assetUrl(cfg.file));
      newRoot = gltf.scene;
      scene.add(newRoot);
      scene.updateMatrixWorld(true);
      const info = prepareRoot(newRoot, cfg);

      const oldRoot = currentRoot;
      currentRoot = newRoot;
      newRoot = null; // ownership transferred
      if (oldRoot) {
        scene.remove(oldRoot);
        disposeRoot(oldRoot);
      }
      faceMeshes = info.faces;
      headBones = info.heads;
      spineBones = info.spines;
      faceY = info.y;
      faceDist = info.dist;
      currentAvatarIndex = index;

      /* Start the new face from neutral and blend toward the active expression. */
      MORPH_NAMES.forEach((n) => { weights[n] = 0; });
      scene.updateMatrixWorld(true);
      camera.position.set(0, faceY + 0.015, faceDist);
      controls.target.set(0, faceY, 0);
      controls.update();
      applyWeights(0);
      renderer.render(scene, camera);
      return true;
    } catch (err) {
      if (newRoot) {
        scene.remove(newRoot);
        disposeRoot(newRoot);
      }
      throw err;
    } finally {
      loadBusy = false;
    }
  }

  /* Blink state (additive, independent of expression). */
  let blinkValue = 0, blinkPhase = "wait", blinkTimer = 0, nextBlinkAt = 2.2 + Math.random() * 2.5;
  function updateBlink(delta) {
    if (blinkPhase === "wait") {
      blinkTimer += delta;
      if (blinkTimer >= nextBlinkAt) { blinkPhase = "closing"; blinkTimer = 0; nextBlinkAt = 2.4 + Math.random() * 3.5; }
    }
    if (blinkPhase === "closing") {
      blinkValue = Math.min(1, blinkValue + delta * 12);
      if (blinkValue >= 1) blinkPhase = "opening";
    } else if (blinkPhase === "opening") {
      blinkValue = Math.max(0, blinkValue - delta * 7);
      if (blinkValue <= 0) blinkPhase = "wait";
    }
    return blinkValue;
  }

  function applyWeights(blink) {
    faceMeshes.forEach((mesh) => {
      const dict = mesh.morphTargetDictionary;
      const inf = mesh.morphTargetInfluences;
      if (!dict || !inf) return;
      for (let i = 0; i < MORPH_NAMES.length; i++) {
        const name = MORPH_NAMES[i];
        const w = weights[name] || 0;
        const idx = dict[name];
        if (idx !== undefined) {
          inf[idx] = w;
        } else {
          const aliases = WEIGHT_ALIASES[name];
          if (aliases) {
            for (let a = 0; a < aliases.length; a++) {
              const ai = dict[aliases[a]];
              if (ai !== undefined) inf[ai] = w;
            }
          }
        }
      }
      const bl = dict.eyeBlinkLeft, br = dict.eyeBlinkRight, ec = dict.eyesClosed;
      if (bl !== undefined) inf[bl] = Math.max(weights.eyeBlinkLeft || 0, blink);
      if (br !== undefined) inf[br] = Math.max(weights.eyeBlinkRight || 0, blink);
      if (ec !== undefined) inf[ec] = Math.max(weights.eyesClosed || 0, blink);
    });
  }

  const _headEuler = new THREE.Euler();
  const _spineEuler = new THREE.Euler();
  const _q = new THREE.Quaternion();

  let prev = performance.now();
  function frame(now) {
    requestAnimationFrame(frame);
    if (!visible || !currentRoot) return;
    const dt = Math.min(0.05, Math.max(0, (now - prev) / 1000));
    prev = now;
    const t = now / 1000;

    /* Subtle idle life; kept small so the expression stays front-and-center.
       Rotate relative to each bone's rest quaternion so rigs with non-zero rest
       rotations (RPM, MPFB, VRoid) are not twisted. */
    const ry = Math.sin(t * 0.55) * 0.05;
    const rx = Math.sin(t * 0.40) * 0.022;
    const rz = Math.sin(t * 0.50) * 0.012;
    _headEuler.set(rx, ry, rz);
    _q.setFromEuler(_headEuler);
    headBones.forEach((b) => { b.quaternion.copy(b.userData.baseQuat).multiply(_q); });
    const sx = Math.sin(t * 0.7) * 0.025;
    _spineEuler.set(sx, 0, 0);
    _q.setFromEuler(_spineEuler);
    spineBones.forEach((b) => { b.quaternion.copy(b.userData.baseQuat).multiply(_q); });

    /* Smoothly blend all morph weights toward the target expression. */
    const preset = EMOTIONS[targetEmotion] || {};
    const k = 1 - Math.exp(-BLEND_SPEED * dt);
    for (let i = 0; i < MORPH_NAMES.length; i++) {
      const name = MORPH_NAMES[i];
      const tgt = preset[name] || 0;
      weights[name] += (tgt - weights[name]) * k;
    }

    const blink = updateBlink(dt);
    applyWeights(blink);

    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (w && h && (canvas.width !== Math.floor(w * renderer.getPixelRatio()) || canvas.height !== Math.floor(h * renderer.getPixelRatio()))) {
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }
    controls.update();
    renderer.render(scene, camera);
  }
  requestAnimationFrame(frame);

  /* Initial avatar: ?avatar=<id> in the URL, otherwise the first entry. */
  let initialIndex = 0;
  if (options.avatar !== undefined && options.avatar !== null) {
    const found = AVATARS.findIndex((a) => a.id === options.avatar);
    if (found >= 0) initialIndex = found;
  }
  await loadAvatarIndex(initialIndex);
  ready = true;

  function setEmotion(name) {
    const mapped = MAP[name] || "neutral";
    if (mapped === targetEmotion) return;
    targetEmotion = mapped;
  }
  function setVisible(v) {
    visible = !!v;
    if (visible) {
      prev = performance.now();
      resize();
      renderer.render(scene, camera);
    }
  }
  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  function resetView() {
    controls.target.set(0, faceY, 0);
    camera.position.set(0, faceY + 0.015, faceDist);
    controls.update();
  }
  async function setAvatar(idOrIndex) {
    let index = typeof idOrIndex === "number" ? idOrIndex : AVATARS.findIndex((a) => a.id === idOrIndex);
    if (index < 0) index = 0;
    index = ((index % AVATARS.length) + AVATARS.length) % AVATARS.length;
    if (index === currentAvatarIndex) return true;
    return loadAvatarIndex(index);
  }
  function nextAvatar(dir = 1) {
    return setAvatar(currentAvatarIndex + dir);
  }

  return {
    setEmotion, setVisible, resize, ready: () => ready, resetView,
    getEmotion: () => targetEmotion,
    avatars: AVATARS,
    getAvatar: () => AVATARS[currentAvatarIndex],
    getAvatarIndex: () => currentAvatarIndex,
    setAvatar,
    nextAvatar,
    isLoading: () => loadBusy,
  };
}
