"""Extract MediaPipe Face Landmarker blendshapes for RAF-DB and RAVDESS Actor_01.

Outputs (in artifacts/):
  rafdb_blendshapes_{clean,glasses,bar,dim}.npz
  ravdess_actor01_blendshapes.npz

MediaPipe category order was verified to match affectar.constants.BLENDSHAPE_NAMES.
"""

from __future__ import annotations

import io
import json
import multiprocessing as mp
import os
import subprocess
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np
import pyarrow.parquet as pq
import requests
import soundfile as sf
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from affectar.constants import BLENDSHAPE_NAMES, EMOTIONS, RAVDESS_EMOTIONS  # noqa: E402

DATA = Path(os.environ.get("AFFECTAR_DATA", Path.home() / "job" / "data"))
ART = ROOT / "artifacts"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_PATH = DATA / "face_landmarker.task"
RAF_LABELS = {1: "surprise", 2: "fear", 3: "disgust", 4: "joy", 5: "sadness", 6: "anger", 7: "neutral"}
CONDITIONS = ["clean", "glasses", "bar", "dim"]
N_TRAIN_PER_CLASS = 250
N_TEST_PER_CLASS = 70


def ensure_model() -> None:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(MODEL_URL, timeout=120)
        r.raise_for_status()
        MODEL_PATH.write_bytes(r.content)
        print("downloaded face_landmarker.task", len(r.content))


def make_landmarker():
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    opts = vision.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(MODEL_PATH)),
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1,
        running_mode=vision.RunningMode.IMAGE,
    )
    return mp, vision.FaceLandmarker.create_from_options(opts)


_MP = None
_LM = None


def _init_worker(model_path: str) -> None:
    global _MP, _LM, MODEL_PATH
    MODEL_PATH = Path(model_path)
    _MP, _LM = make_landmarker()


def _detect(mp_mod, lm, rgb: np.ndarray) -> tuple[list[float], float, float]:
    mp_img = mp_mod.Image(image_format=mp_mod.ImageFormat.SRGB, data=np.ascontiguousarray(rgb, dtype=np.uint8))
    res = lm.detect(mp_img)
    if not res.face_blendshapes:
        return [0.0] * 52, 0.0, 0.0
    scores = [float(c.score) for c in res.face_blendshapes[0]]
    yaw = 0.0
    if res.facial_transformation_matrixes:
        M = np.asarray(res.facial_transformation_matrixes[0]).reshape(4, 4)
        yaw = float(np.degrees(np.arctan2(M[0, 2], M[2, 2])))
    return scores, 1.0, yaw


def apply_condition(img: Image.Image, cond: str) -> Image.Image:
    img = img.convert("RGB")
    if cond == "clean":
        return img
    w, h = img.size
    if cond == "glasses":
        out = img.copy()
        d = ImageDraw.Draw(out, "RGBA")
        lw = max(3, int(0.07 * h))
        d.rounded_rectangle([int(0.16 * w), int(0.33 * h), int(0.44 * w), int(0.50 * h)],
                            radius=max(2, int(0.05 * h)), fill=(15, 15, 18, 235), outline=(5, 5, 5, 255), width=2)
        d.rounded_rectangle([int(0.56 * w), int(0.33 * h), int(0.84 * w), int(0.50 * h)],
                            radius=max(2, int(0.05 * h)), fill=(15, 15, 18, 235), outline=(5, 5, 5, 255), width=2)
        d.line([int(0.44 * w), int(0.40 * h), int(0.56 * w), int(0.40 * h)], fill=(5, 5, 5, 255), width=max(2, lw // 2))
        return out.filter(ImageFilter.GaussianBlur(0.4))
    if cond == "bar":
        out = img.copy()
        d = ImageDraw.Draw(out, "RGBA")
        d.rectangle([0, int(0.31 * h), w, int(0.49 * h)], fill=(8, 8, 10, 242))
        return out
    if cond == "dim":
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = np.clip(arr, 0, 1) ** 2.6
        rng = np.random.default_rng(7)
        arr = np.clip(arr + rng.normal(0, 0.025, arr.shape).astype(np.float32), 0, 1)
        return Image.fromarray((arr * 255).astype(np.uint8))
    raise ValueError(cond)


def _detect_job(args: tuple[int, bytes, str]) -> tuple[int, list[float], float, float, float]:
    idx, raw, cond = args
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    img2 = apply_condition(img, cond)
    rgb = np.asarray(img2, dtype=np.uint8)
    a0 = rgb.astype(np.float32) / 255.0
    luma = float((0.2126 * a0[..., 0] + 0.7152 * a0[..., 1] + 0.0722 * a0[..., 2]).mean())
    scores, found, yaw = _detect(_MP, _LM, rgb)
    return idx, scores, found, yaw, luma


def extract_rafdb(force: bool = False) -> None:
    if not force and all((ART / f"rafdb_blendshapes_{c}.npz").exists() for c in CONDITIONS):
        print("[skip] RAF-DB blendshapes exist")
        return
    rng = np.random.default_rng(42)
    selected: list[tuple[str, int, bytes, int]] = []
    for split, per_class in [("train", N_TRAIN_PER_CLASS), ("test", N_TEST_PER_CLASS)]:
        t = pq.read_table(DATA / "rafdb" / f"{split}.parquet")
        labels = np.asarray(t["label"].to_pylist())
        imgs = t["image"].to_pylist()
        for lab in range(1, 8):
            idxs = np.where(labels == lab)[0]
            pick = rng.choice(idxs, size=min(per_class, len(idxs)), replace=False)
            for i in pick:
                selected.append((split, lab, imgs[int(i)]["bytes"], int(i)))
    print(f"RAF-DB images: {len(selected)} (train {N_TRAIN_PER_CLASS}/class, test <= {N_TEST_PER_CLASS}/class)")
    jobs, meta = [], []
    for split, lab, raw, _ in selected:
        for cond in (CONDITIONS if split == "test" else ["clean"]):
            jobs.append((len(meta), raw, cond))
            meta.append({"split": split, "label": lab, "cond": cond})
    print(f"Detection jobs: {len(jobs)}")
    scores = np.zeros((len(jobs), 52), dtype=np.float32)
    found = np.zeros(len(jobs), dtype=np.float32)
    yaw = np.zeros(len(jobs), dtype=np.float32)
    luma = np.zeros(len(jobs), dtype=np.float32)
    ctx = mp.get_context("fork")
    with ctx.Pool(4, initializer=_init_worker, initargs=(str(MODEL_PATH),)) as pool:
        for n, (idx, sc, fd, yw, lm) in enumerate(pool.imap_unordered(_detect_job, jobs, chunksize=16), 1):
            scores[idx], found[idx], yaw[idx], luma[idx] = sc, fd, yw, lm
            if n % 400 == 0:
                print(f"  {n}/{len(jobs)}", flush=True)
    for cond in CONDITIONS:
        idx_tr = [i for i, m in enumerate(meta) if m["cond"] == cond and m["split"] == "train"]
        idx_te = [i for i, m in enumerate(meta) if m["cond"] == cond and m["split"] == "test"]
        sel = idx_tr + idx_te
        y = np.asarray([EMOTIONS.index(RAF_LABELS[meta[i]["label"]]) for i in sel], dtype=np.int64)
        split = np.asarray(["train"] * len(idx_tr) + ["test"] * len(idx_te))
        np.savez_compressed(
            ART / f"rafdb_blendshapes_{cond}.npz", X=scores[sel], y=y, split=split,
            found=found[sel], yaw=yaw[sel], luma=luma[sel], names=np.asarray(BLENDSHAPE_NAMES),
        )
        print(f"[save] {cond}: train={len(idx_tr)} test={len(idx_te)} "
              f"found_train={found[idx_tr].mean():.3f} found_test={found[idx_te].mean():.3f}")


def extract_ravdess(force: bool = False) -> None:
    out = ART / "ravdess_actor01_blendshapes.npz"
    if out.exists() and not force:
        print("[skip] RAVDESS Actor_01 blendshapes exist")
        return
    zpath = DATA / "ravdess" / "Video_Speech_Actor_01.zip"
    exdir = DATA / "ravdess" / "actor01"
    if not exdir.exists() or not any(exdir.rglob("*.mp4")):
        exdir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(exdir)
    mp4s = sorted(exdir.rglob("Actor_01/*.mp4"))
    speech = []
    for p in mp4s:
        parts = p.stem.split("-")
        if len(parts) != 7:
            continue
        modality, vocal, emo = parts[0], parts[1], parts[2]
        if modality in ("01", "02") and vocal == "01" and emo in RAVDESS_EMOTIONS:
            speech.append((p, parts))
    print(f"RAVDESS Actor_01 speech clips: {len(speech)}")
    mp_mod, lm = make_landmarker()
    step = 3  # sample every 3rd frame (~10 fps)
    all_X, all_found, all_vad = [], [], []
    clip_ids, clip_labels, frame_clip, clip_names, clip_fps = [], [], [], [], []
    for ci, (path, parts) in enumerate(speech):
        emo = RAVDESS_EMOTIONS[parts[2]]
        clip_ids.append(ci)
        clip_labels.append(EMOTIONS.index(emo))
        clip_names.append(path.name)
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        clip_fps.append(float(fps))
        # audio VAD via ffmpeg pipe
        try:
            raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1",
                                  "-ar", "16000", "-f", "f32le", "pipe:1"], capture_output=True, check=True).stdout
            audio = np.frombuffer(raw, dtype=np.float32)
        except Exception:
            audio = np.zeros(1, dtype=np.float32)
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
                h, w = frame.shape[:2]
                scale = 480.0 / max(w, 1)
                small = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                sc, fd, _ = _detect(mp_mod, lm, rgb)
                t = frame_idx / fps
                a0, a1 = int(t * 16000), int((t + step / fps) * 16000)
                seg = audio[a0:a1] if a1 <= len(audio) else audio[max(0, min(a0, len(audio) - 1)):]
                rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) if len(seg) else 0.0
                all_X.append(sc)
                all_found.append(fd)
                all_vad.append(rms)
                frame_clip.append(ci)
            frame_idx += 1
        cap.release()
        if (ci + 1) % 10 == 0:
            print(f"  clip {ci + 1}/{len(speech)}", flush=True)
    vad = np.asarray(all_vad, dtype=np.float32)
    # normalise each clip's RMS between its 20th and 90th percentile -> speech activity in [0, 1]
    vad_n = np.zeros_like(vad)
    frame_clip_arr = np.asarray(frame_clip)
    for ci in range(len(speech)):
        m = frame_clip_arr == ci
        v = vad[m]
        lo, hi = np.percentile(v, 20), np.percentile(v, 90)
        vad_n[m] = np.clip((v - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    ART.mkdir(exist_ok=True)
    np.savez_compressed(out, X=np.asarray(all_X, dtype=np.float32), found=np.asarray(all_found, dtype=np.float32),
                        vad=vad_n, frame_clip=frame_clip_arr, clip_labels=np.asarray(clip_labels, dtype=np.int64),
                        clip_names=np.asarray(clip_names), clip_fps=np.asarray(clip_fps, dtype=np.float32),
                        classes=np.asarray(EMOTIONS))
    print(f"[save] RAVDESS Actor_01: {len(speech)} clips, {len(all_X)} frames, found={np.mean(all_found):.3f}")


def main() -> None:
    ensure_model()
    ART.mkdir(exist_ok=True)
    force = "--force" in sys.argv
    if "--ravdess-only" not in sys.argv:
        extract_rafdb(force or "--rafdb-only" in sys.argv)
    if "--rafdb-only" not in sys.argv:
        extract_ravdess(force)


if __name__ == "__main__":
    main()
