import os, json
from pathlib import Path
import numpy as np
from collections import Counter

ART = Path(__file__).resolve().parents[1] / "artifacts"
d = np.load(ART / "ravdess_actor01_blendshapes.npz", allow_pickle=True)
print({k: (d[k].shape, d[k].dtype) for k in d.files})
names = d["clip_names"]
print("n_clips", len(names))
labs = d["clip_labels"]
print("clip label counts", Counter(np.asarray(d["classes"])[labs].tolist()))
emo = [n.split("-")[2] for n in names]
voc = [n.split("-")[1] for n in names]
mod = [n.split("-")[0] for n in names]
print("emo token", Counter(emo))
print("vocal", Counter(voc), "modality", Counter(mod))
print("examples", list(names[:6]))
print("fps", Counter(d["clip_fps"].tolist()))
print("frames per clip", Counter(Counter(d["frame_clip"].tolist()).values()))
print("vad min/mean/max", float(d["vad"].min()), float(d["vad"].mean()), float(d["vad"].max()))

# RAF-DB summary
for c in ["clean", "glasses", "bar", "dim"]:
    z = np.load(ART / f"rafdb_blendshapes_{c}.npz")
    print(c, {k: z[k].shape for k in z.files}, "found", float(z["found"].mean()))
    print("  labels", Counter(z["y"].tolist()), "luma mean", float(z["luma"].mean()))
