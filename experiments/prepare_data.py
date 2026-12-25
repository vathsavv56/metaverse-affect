"""Download the public datasets used by AffectAR into $AFFECTAR_DATA (default ~/job/data).

All datasets are public or public mirrors of public datasets:
  - GoEmotions (Google Research, Apache-2.0) TSV files
  - RAF-DB Kaggle mirror (7 emotions, 12,271 train / 3,068 test images)
  - MELD audio mirror (ajyy/MELD_audio) + label CSVs
  - MUStARD test mirror (macabdul9/SarcasmDetection_Mustard, 200 examples)
  - RAVDESS Actor_01 video zip (Zenodo record 1188976), optional
"""

from __future__ import annotations

import argparse
import os
import shutil
import tarfile
import zipfile
from pathlib import Path

import requests

DATA = Path(os.environ.get("AFFECTAR_DATA", Path.home() / "job" / "data"))
HF = "https://huggingface.co/datasets"


def download(url: str, dest: Path, min_bytes: int = 1000) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[skip] {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    print(f"[get ] {url} -> {dest}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)
    print(f"       {dest.stat().st_size / 1e6:.1f} MB")
    return dest


def goemotions() -> None:
    base = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/"
    for split in ("train", "dev", "test"):
        download(base + f"{split}.tsv", DATA / "goemotions" / f"{split}.tsv")
    download(base + "ekman_mapping.json", DATA / "goemotions" / "ekman_mapping.json")


def rafdb() -> None:
    for split in ("train", "test"):
        download(
            f"{HF}/elipaluma/RAF-DB_Kaggle/resolve/main/data/{split}-00000-of-00001.parquet",
            DATA / "rafdb" / f"{split}.parquet",
        )


def meld() -> None:
    base = f"{HF}/ajyy/MELD_audio/resolve/main"
    for split in ("dev", "test", "train"):
        download(f"{base}/{split}.csv", DATA / "meld" / f"{split}.csv")
    for split in ("dev", "test"):
        tar_path = DATA / "meld" / f"{split}.tar.gz"
        download(f"{base}/archive/{split}.tar.gz", tar_path, min_bytes=10_000_000)
        out = DATA / "meld" / split
        if not out.exists() or not any(out.iterdir()):
            out.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar_path, "r:gz") as tf:
                tf.extractall(out, filter="data")
            print(f"[tar ] extracted {split} -> {out}")


def mustard() -> None:
    download(
        f"{HF}/macabdul9/SarcasmDetection_Mustard/resolve/main/data/test-00000-of-00001.parquet",
        DATA / "mustard" / "test.parquet",
    )


def ravdess_actor01() -> None:
    dest = DATA / "ravdess" / "Video_Speech_Actor_01.zip"
    if dest.exists():
        return
    for cand in (DATA / "actor01.zip", Path.home() / "job" / "data" / "actor01.zip"):
        if cand.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cand, dest)
            print(f"[copy] {cand} -> {dest}")
            return
    download("https://zenodo.org/api/records/1188976/files/Video_Speech_Actor_01.zip/content", dest, min_bytes=10_000_000)
    with zipfile.ZipFile(dest) as zf:
        zf.extractall(dest.parent / "actor01")
    print(f"[zip ] extracted -> {dest.parent / 'actor01'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None,
                    choices=["goemotions", "rafdb", "meld", "mustard", "ravdess"])
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    fns = {"goemotions": goemotions, "rafdb": rafdb, "meld": meld, "mustard": mustard, "ravdess": ravdess_actor01}
    for name in (args.only or list(fns)):
        fns[name]()
    print("data dir:", DATA)


if __name__ == "__main__":
    main()
