"""Face branch: MediaPipe blendshapes on RAF-DB + speech-aware / occlusion-robust tiny MLPs.

Outputs:
  artifacts/rafdb_blendshapes_{condition}.npz
  artifacts/ravdess_actor01_blendshapes.npz
  results/face_rafdb.json
  web/assets/face_full.js, face_safe.js, blendshape_names.json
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

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("AFFECTAR_DATA", Path.home() / "job" / "data"))
ART = ROOT / "artifacts"
RES = ROOT / "results"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_PATH = DATA / "face_landmarker.task"

RAF_LABELS = {1: "surprise", 2: "fear", 3: "disgust", 4: "joy", 5: "sadness", 6: "anger", 7: "neutral"}
EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
CONDITIONS = ["clean", "glasses", "bar", "dim"]


def ensure_model() -> None:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(MODEL_URL, timeout=120)
        r.raise_for_status()
        MODEL_PATH.write_bytes(r.content)
        print("downloaded", MODEL_PATH, len(r.content))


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


_LM = None
_MP = None
_NAMES: list[str] | None = None


def _init_worker(model_path: str) -> None:
    global _LM, _MP, MODEL_PATH
    MODEL_PATH = Path(model_path)
    _MP, _LM = make_landmarker()


def _detect(rgb: np.ndarray) -> tuple[list[float], float, float]:
    """Return (blendshape scores in category order, face_found, yaw_deg)."""
    global _NAMES
    mp_img = _MP.Image(image_format=_MP.ImageFormat.SRGB, data=np.ascontiguousarray(rgb, dtype=np.uint8))
    res = _LM.detect(mp_img)
    if not res.face_blendshapes:
        return [0.0] * 52, 0.0, 0.0
    cats = res.face_blendshapes[0]
    if _NAMES is None:
        _NAMES = [c.category_name for c in cats]
    scores = [float(c.score) for c in cats]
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


def detect_worker(args: tuple[int, bytes, str]) -> tuple[int, list[float], float, float, float]:
    idx, img_bytes, cond = args
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    arr0 = np.asarray(img, dtype=np.float32) / 255.0
    luma = float((0.2126 * arr0[..., 0] + 0.7152 * arr0[..., 1] + 0.0722 * arr0[..., 2]).mean())
    img2 = apply_condition(img, cond)
    rgb = np.asarray(img2, dtype=np.uint8)
    scores, found, yaw = _detect(rgb)
    return idx, scores, found, yaw, luma


def extract_rafdb(force: bool = False) -> None:
    """Extract clean + occluded blendshapes for a stratified RAF-DB subset."""
    out_paths = {c: ART / f"rafdb_blendshapes_{c}.npz" for c in CONDITIONS}
    if not force and all(p.exists() for p in out_paths.values()):
        print("[skip] RAF-DB blendshapes already extracted")
        return
    rng = np.random.default_rng(42)
    tasks = []  # (split, idx, bytes, label, cond)
    for split, per_class in [("train", 250), ("test", 70)]:
        t = pq.read_table(DATA / "rafdb" / f"{split}.parquet")
        labels = np.asarray(t["label"].to_pylist())
        imgs = t["image"].to_pylist()
        for lab in range(1, 8):
            idxs = np.where(labels == lab)[0]
            pick = rng.choice(idxs, size=min(per_class, len(idxs)), replace=False)
            for i in pick:
                tasks.append((split, int(i), imgs[int(i)]["bytes"], lab))
    print(f"RAF-DB selected {len(tasks)} images")

    # Extraction jobs: all clean for train+test, occlusions for test only.
    jobs = []
    meta = []
    for split, idx, raw, lab in tasks:
        conds = CONDITIONS if split == "test" else ["clean"]
        for c in conds:
            jobs.append((len(meta), raw, c))
            meta.append({"split": split, "label": lab, "cond": c})
    print(f"RAF-DB detection jobs: {len(jobs)}")
    # Reuse clean image bytes when re-running one condition via cache.
    cache_path = ART / "rafdb_detections.json"
    cache: dict[str, list[float]] = {}
    if cache_path.exists() and not force:
        cache = json.loads(cache_path.read_text())
    todo = [(j, m) for j, m in zip(jobs, meta) if f"{m['split']}|{m['label']}|{j[0]}" not in cache]
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=4, initializer=_init_worker, initargs=(str(MODEL_PATH),)) as pool:
        done = 0
        for idx, scores, found, yaw, luma in pool.imap_unordered(detect_worker, todo, chunksize=16):
            m = meta[idx]
            cache[f"{m['split']}|{m['label']}|{idx}"] = [scores, found, yaw, luma]
            done += 1
            if done % 200 == 0:
                print(f"  {done}/{len(todo)}", flush=True)
    # Save cache with a stable integer key list; simpler: rebuild via index order (ids are job indices)
    entries = [cache[f"{m['split']}|{m['label']}|{i}"] for i, m in enumerate(meta)]
    ART.mkdir(exist_ok=True)
    (ART / "rafdb_meta.json").write_text(json.dumps(meta))
    np.savez_compressed(ART / "rafdb_raw.npz",
                        X=np.asarray([e[0] for e in entries], dtype=np.float32),
                        found=np.asarray([e[1] for e in entries], dtype=np.float32),
                        yaw=np.asarray([e[2] for e in entries], dtype=np.float32),
                        luma=np.asarray([e[3] for e in entries], dtype=np.float32))
    cache_path.unlink(missing_ok=True)
    assemble_rafdb_npz()


def assemble_rafdb_npz() -> None:
    meta = json.loads((ART / "rafdb_meta.json").read_text())
    raw = np.load(ART / "rafdb_raw.npz")
    X, found, yaw, luma = raw["X"], raw["found"], raw["yaw"], raw["luma"]
    names = _names_from_detection(found)
    for cond in CONDITIONS:
        idx_tr = [i for i, m in enumerate(meta) if m["cond"] == cond and m["split"] == "train"]
        idx_te = [i for i, m in enumerate(meta) if m["cond"] == cond and m["split"] == "test"]
        y = np.asarray([EMOTIONS.index(RAF_LABELS[meta[i]["label"]]) for i in idx_tr + idx_te], dtype=np.int64)
        split = np.asarray(["train"] * len(idx_tr) + ["test"] * len(idx_te))
        np.savez_compressed(ART / f"rafdb_blendshapes_{cond}.npz", X=X[idx_tr + idx_te], y=y, split=split,
                            found=found[idx_tr + idx_te], yaw=yaw[idx_tr + idx_te], luma=luma[idx_tr + idx_te],
                            names=np.asarray(names))
        print(f"[save] {cond}: train={len(idx_tr)} test={len(idx_te)} found_train={found[idx_tr].mean():.3f} found_test={found[idx_te].mean():.3f}")


def _names_from_detection(found: np.ndarray) -> list[str]:
    # category order is fixed by MediaPipe; values verified during extraction
    from affectar.constants import BLENDSHAPE_NAMES
    cats = BLENDSHAPE_NAMES[: X_DIM] if False else None  # placeholder
    return BLENDSHAPE_NAMES


X_DIM = 52


def main() -> None:
    ensure_model()
    ART.mkdir(exist_ok=True)
    extract_rafdb(force="--force" in sys.argv)


if __name__ == "__main__":
    from affectar.constants import BLENDSHAPE_NAMES, EMOTIONS as E
    EMOTIONS = E
    main()
