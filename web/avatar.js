import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const EMOTIONS = {
  neutral: {},
  happy: {
    mouthSmileLeft: 0.4, mouthSmileRight: 0.4,
    mouthUpperUpLeft: 0.15, mouthUpperUpRight: 0.15,
    jawOpen: 0.05,
    cheekSquintLeft: 0.5, cheekSquintRight: 0.5,
    eyeSquintLeft: 0.4, eyeSquintRight: 0.4,
  },
  sad: {
    mouthFrownLeft: 0.6, mouthFrownRight: 0.6,
    mouthStretchLeft: 0.1, mouthStretchRight: 0.1,
    browInnerUp: 0.85,
    browDownLeft: 0.1, browDownRight: 0.1,
    eyeSquintLeft: 0.25, eyeSquintRight: 0.25,
    cheekSquintLeft: 0.15, cheekSquintRight: 0.15,
  },
  angry: {
    browDownLeft: 0.85, browDownRight: 0.85,
    browInnerUp: 0.2,
    noseSneerLeft: 0.4, noseSneerRight: 0.4,
    eyeSquintLeft: 0.6, eyeSquintRight: 0.6,
    cheekSquintLeft: 0.25, cheekSquintRight: 0.25,
    mouthFrownLeft: 0.25, mouthFrownRight: 0.25,
    mouthPressLipLowerLeft: 0.2, mouthPressLipLowerRight: 0.2,
  },
  surprised: {
    jawOpen: 0.62,
    mouthFunnel: 0.15,
    mouthStretchLeft: 0.1, mouthStretchRight: 0.1,
    eyeWideLeft: 0.9, eyeWideRight: 0.9,
    browOuterUpLeft: 0.9, browOuterUpRight: 0.9,
    browInnerUp: 0.7,
  },
  disgusted: {
    noseSneerLeft: 0.8, noseSneerRight: 0.8,
    mouthShrugUpper: 0.4,
    mouthFrownLeft: 0.3, mouthFrownRight: 0.3,
    mouthLowerDownLeft: 0.2, mouthLowerDownRight: 0.2,
    browDownLeft: 0.35, browDownRight: 0.35,
    eyeSquintLeft: 0.3, eyeSquintRight: 0.3,
    cheekSquintLeft: 0.2, cheekSquintRight: 0.2,
  },
  fear: {
    eyeWideLeft: 0.9, eyeWideRight: 0.9,
    browInnerUp: 0.9,
    browOuterUpLeft: 0.55, browOuterUpRight: 0.55,
    browDownLeft: 0.15, browDownRight: 0.15,
    mouthStretchLeft: 0.55, mouthStretchRight: 0.55,
    mouthFrownLeft: 0.2, mouthFrownRight: 0.2,
    jawOpen: 0.28,
  }
};

const MAP = { joy: "happy", anger: "angry", sadness: "sad", disgust: "disgusted", surprise: "surprised", fear: "fear", neutral: "neutral" };

function setMorph(meshes, name, value) {
  meshes.forEach((mesh) => {
    const idx = mesh.morphTargetDictionary?.[name];
    if (idx !== undefined) mesh.morphTargetInfluences[idx] = Math.max(0, Math.min(1, value));
  });
}
function applyEmotion(meshes, name) {
  meshes.forEach((mesh) => { if (mesh.morphTargetInfluences) mesh.morphTargetInfluences.fill(0); });
  const preset = EMOTIONS[name] ?? {};
  Object.entries(preset).forEach(([k, v]) => setMorph(meshes, k, v));
}

export async function initAvatar(canvas) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x1a1a2e);

  const ambient = new THREE.AmbientLight(0xffffff, 0.7);
  scene.add(ambient);
  const dir = new THREE.DirectionalLight(0xffffff, 1.8);
  dir.position.set(2, 2, 5);
  scene.add(dir);
  const fill = new THREE.DirectionalLight(0xffffff, 0.8);
  fill.position.set(-3, 1, 2);
  scene.add(fill);

  const camera = new THREE.PerspectiveCamera(35, canvas.clientWidth / Math.max(canvas.clientHeight,1), 0.1, 100);
  camera.position.set(0, 1.58, 1.05);

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, 1.52, 0);
  controls.minDistance = 0.6;
  controls.maxDistance = 3;
  controls.enablePan = false;

  const faceMeshes = [];
  const headBones = [];
  const spineBones = [];
  let currentEmotion = "neutral";
  let targetEmotion = "neutral";
  let blend = 1;
  let visible = false;
  let ready = false;

  const MODEL_PARTS = [
    "SK_Kate_Face_Bare.glb",
    "SK_Kate_Body_Bare.glb",
    "SK_Kate_Torso_Bare.glb",
    "SK_Kate_Legs_Bare.glb",
    "SK_Kate_Feet_Bare.glb",
    "SK_Kate_Glasses.glb",
  ];
  const loader = new GLTFLoader();
  function loadModel(name) {
    return new Promise((resolve, reject) => {
      loader.load(`./assets/avatar/${name}`, (glb) => {
        glb.scene.traverse((child) => {
          if (child.isMesh) {
            child.castShadow = true;
            child.frustumCulled = false;
            if (child.morphTargetDictionary) faceMeshes.push(child);
          }
          if (child.isBone) {
            if (child.name === 'Head') headBones.push(child);
            if (child.name === 'Spine2') spineBones.push(child);
          }
        });
        scene.add(glb.scene);
        resolve();
      }, undefined, reject);
    });
  }

  await Promise.all(MODEL_PARTS.map(loadModel));
  ready = true;
  applyEmotion(faceMeshes, "neutral");

  // blink state
  let blinkProgress = 0, blinkPhase = 'wait', blinkTimer = 0, nextBlinkAt = 2.5 + Math.random()*3;
  function updateBlink(delta) {
    if (blinkPhase === 'wait') {
      blinkTimer += delta;
      if (blinkTimer >= nextBlinkAt) { blinkPhase = 'closing'; blinkTimer = 0; nextBlinkAt = 2.5 + Math.random()*3.5; }
      return;
    }
    if (blinkPhase === 'closing') { blinkProgress = Math.min(1, blinkProgress + delta*10); if (blinkProgress>=1) blinkPhase='opening'; }
    else { blinkProgress = Math.max(0, blinkProgress - delta*5); if (blinkProgress<=0) blinkPhase='wait'; }
    // apply blink on top (don't override expression eye closes except blink)
    setMorph(faceMeshes, 'eyeBlinkLeft', Math.max(blinkProgress, EMOTIONS[targetEmotion]?.eyeBlinkLeft || 0));
    setMorph(faceMeshes, 'eyeBlinkRight', Math.max(blinkProgress, EMOTIONS[targetEmotion]?.eyeBlinkRight || 0));
  }

  let prev = performance.now();
  function frame(now) {
    requestAnimationFrame(frame);
    if (!visible) return;
    const dt = Math.min(0.05, (now - prev) / 1000);
    prev = now;
    const t = now / 1000;
    // idle
    const ry = Math.sin(t * 0.6) * 0.10;
    const rx = Math.sin(t * 0.4) * 0.05;
    const rz = Math.sin(t * 0.5) * 0.03;
    headBones.forEach((b)=>{ b.rotation.y = ry; b.rotation.x = rx; b.rotation.z = rz; });
    spineBones.forEach((b)=>{ b.rotation.x = Math.sin(t*0.7)*0.04; });

    // smooth emotion transition
    if (blend < 1) {
      blend = Math.min(1, blend + dt * 2.5);
      // interpolate by applying target then scaling via manual blend: simple approach
      // apply target preset fully (simple + stable)
      applyEmotion(faceMeshes, targetEmotion);
    }
    updateBlink(dt);

    // resize
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (w && h && (canvas.width !== Math.floor(w*renderer.getPixelRatio()) || canvas.height !== Math.floor(h*renderer.getPixelRatio()))) {
      renderer.setSize(w, h, false);
      camera.aspect = w/h; camera.updateProjectionMatrix();
    }
    controls.update();
    renderer.render(scene, camera);
  }
  requestAnimationFrame(frame);

  function setEmotion(name) {
    const mapped = MAP[name] || "neutral";
    if (mapped === targetEmotion) return;
    targetEmotion = mapped;
    currentEmotion = mapped;
    blend = 0;
    applyEmotion(faceMeshes, targetEmotion);
  }
  function setVisible(v) {
    visible = !!v;
    if (visible) { prev = performance.now(); renderer.render(scene, camera); }
  }
  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w,h,false);
    camera.aspect = w/h; camera.updateProjectionMatrix();
  }

  return { setEmotion, setVisible, resize, ready: () => ready };
}
