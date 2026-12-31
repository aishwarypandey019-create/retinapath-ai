"""Extract DDR DR_grading images for chosen splits, crop + resize to 512 (reuses the EyeQ extraction helpers).
Usage: python src/data/extract_ddr.py --splits valid test"""
import argparse
import glob
import io
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_eyeq import MultiVolume, process      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/ddr")
    ap.add_argument("--out", default="data/processed/ddr512")
    ap.add_argument("--splits", nargs="+", default=["valid", "test"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    parts = sorted(glob.glob(f"{a.src}/DDR-dataset.zip.0??"))
    z = zipfile.ZipFile(io.BufferedReader(MultiVolume(parts), 1 << 20))
    info = {i.filename: i for i in z.infolist()}
    root = "DDR-dataset/DR_grading"
    os.makedirs(a.out, exist_ok=True)
    for split in a.splits:
        labels = z.read(f"{root}/{split}.txt").decode()
        (Path(a.out) / f"{split}.txt").write_text(labels)
        names = [l.split()[0] for l in labels.splitlines() if l.strip()][:a.limit]
        todo = [n for n in names if f"{root}/{split}/{n}" in info]
        print(f"{split}: {len(todo)} of {len(names)} images found in the archive", flush=True)
        todo.sort(key=lambda n: info[f"{root}/{split}/{n}"].header_offset)      # archive order is fastest
        out_dir = Path(a.out) / split
        out_dir.mkdir(parents=True, exist_ok=True)
        todo = [n for n in todo if not (out_dir / (n.rsplit(".", 1)[0] + ".jpg")).exists()]
        print(f"{len(todo)} still to extract", flush=True)
        with ThreadPoolExecutor(a.workers) as pool, tqdm(total=len(todo), mininterval=30) as bar:
            for k in range(0, len(todo), 64):
                batch = todo[k:k + 64]
                items = [(z.read(info[f"{root}/{split}/{n}"]), str(out_dir / (n.rsplit(".", 1)[0] + ".jpg")))
                         for n in batch]
                list(pool.map(process, items))
                bar.update(len(batch))
        print(f"{split}: {len(list(out_dir.glob('*.jpg')))} images in {out_dir}", flush=True)
    print("ALL DONE")


if __name__ == "__main__":
    main()
