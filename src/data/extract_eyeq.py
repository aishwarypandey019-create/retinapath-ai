"""Extract EyeQ images from the EyePACS split-zip archives (Kaggle), crop + resize to 512.
Usage: python src/data/extract_eyeq.py --labels <dir with Label_EyeQ_*.csv> --out /kaggle/working/eyeq512
"""
import argparse, bisect, glob, io, os, shutil, zipfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

SIZE = 512


class MultiVolume(io.RawIOBase):
    """Presents name.zip.001, .002, ... as one seekable file."""
    def __init__(self, paths):
        self.files = [open(p, "rb") for p in paths]
        self.sizes = [os.path.getsize(p) for p in paths]
        self.starts = np.cumsum([0] + self.sizes[:-1]).tolist()
        self.total = sum(self.sizes)
        self.pos = 0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        if whence == 0: self.pos = off
        elif whence == 1: self.pos += off
        else: self.pos = self.total + off
        return self.pos
    def readinto(self, b):
        mv, want, n = memoryview(b), len(b), 0
        while n < want and self.pos < self.total:
            i = bisect.bisect_right(self.starts, self.pos) - 1
            off = self.pos - self.starts[i]
            take = min(self.sizes[i] - off, want - n)
            self.files[i].seek(off)
            k = self.files[i].readinto(mv[n:n + take])
            if not k: break
            n += k; self.pos += k
        return n


def open_zip(base, prefix):
    parts = sorted(glob.glob(f"{base}/{prefix}.zip.0*"))
    print(prefix, "volumes:", len(parts), flush=True)
    return zipfile.ZipFile(io.BufferedReader(MultiVolume(parts), buffer_size=1 << 20))


def prep(img):
    """Crop black borders, pad to square, resize."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(g > 10)
    if len(ys) > 0:
        img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = img.shape[:2]
    s = max(h, w)
    canvas = np.zeros((s, s, 3), dtype=img.dtype)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return cv2.resize(canvas, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def process(item):
    data, dst = item
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return 0
    cv2.imwrite(dst, prep(img), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return 1


def extract(z, wanted, out_dir, workers=4, chunk=64):
    os.makedirs(out_dir, exist_ok=True)
    infos = [i for i in z.infolist() if i.filename.lower().endswith((".jpeg", ".jpg"))]
    index = {os.path.basename(i.filename): i for i in infos}
    todo = [w for w in wanted if w in index]
    todo.sort(key=lambda w: index[w].header_offset)      # archive order = fast sequential reads
    print(f"{len(todo)} of {len(wanted)} wanted images found in the archive", flush=True)
    todo = [w for w in todo if not os.path.exists(os.path.join(out_dir, w.rsplit(".", 1)[0] + ".jpg"))]
    print(f"{len(todo)} still to extract", flush=True)
    done = 0
    with ThreadPoolExecutor(workers) as pool, tqdm(total=len(todo), mininterval=30) as bar:
        for k in range(0, len(todo), chunk):
            batch = todo[k:k + chunk]
            items = [(z.read(index[w]), os.path.join(out_dir, w.rsplit(".", 1)[0] + ".jpg")) for w in batch]
            done += sum(pool.map(process, items))
            bar.update(len(batch))
    return done


def verify(out, labels_dir):
    for split in ["train", "test"]:
        df = pd.read_csv(f"{labels_dir}/Label_EyeQ_{split}.csv")
        have = {n.rsplit(".", 1)[0] for n in os.listdir(f"{out}/{split}")} if os.path.isdir(f"{out}/{split}") else set()
        wanted = df["image"].str.rsplit(".", n=1).str[0]
        bad = 0
        for n in list(have)[:300]:
            im = cv2.imread(f"{out}/{split}/{n}.jpg")
            if im is None or im.shape[:2] != (SIZE, SIZE):
                bad += 1
        print(f"VERIFY {split}: {len(have)} files, {(~wanted.isin(have)).sum()} missing vs CSV, {bad}/300 bad", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/kaggle/input/competitions/diabetic-retinopathy-detection")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--limit", type=int, default=None, help="only first N images per split (quick test)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    for split in a.splits:
        df = pd.read_csv(f"{a.labels}/Label_EyeQ_{split}.csv")
        shutil.copy(f"{a.labels}/Label_EyeQ_{split}.csv", a.out)
        names = df["image"].tolist()[:a.limit] if a.limit else df["image"].tolist()
        z = open_zip(a.base, split)
        extract(z, names, f"{a.out}/{split}")
        z.close()
    verify(a.out, a.labels)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
