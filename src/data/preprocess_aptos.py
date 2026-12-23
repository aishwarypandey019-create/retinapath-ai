"""Crop black borders, pad to square and resize APTOS train images to 512, then pack into one tar.
Usage: python src/data/preprocess_aptos.py --src <aptos dir> --out /kaggle/working/aptos512
"""
import argparse, os, shutil, subprocess
from concurrent.futures import ThreadPoolExecutor

import cv2
import pandas as pd
from tqdm import tqdm

from extract_eyeq import prep   # same preprocessing as EyeQ


def work(job):
    src, dst = job
    img = cv2.imread(src)
    if img is None:
        return 0
    cv2.imwrite(dst, prep(img), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tmp", default="/tmp/aptos512_imgs")
    a = ap.parse_args()

    df = pd.read_csv(f"{a.src}/train.csv")
    os.makedirs(f"{a.tmp}/train", exist_ok=True)
    jobs = [(f"{a.src}/train_images/{i}.png", f"{a.tmp}/train/{i}.jpg") for i in df["id_code"]]
    with ThreadPoolExecutor(4) as pool:
        ok = sum(tqdm(pool.map(work, jobs), total=len(jobs), mininterval=30))
    print(f"processed {ok} of {len(jobs)} images", flush=True)

    os.makedirs(a.out, exist_ok=True)
    shutil.copy(f"{a.src}/train.csv", a.out)
    subprocess.run(["tar", "-cf", f"{a.out}/train.tar", "-C", a.tmp, "train"], check=True)
    for f in sorted(os.listdir(a.out)):
        print(f, round(os.path.getsize(f"{a.out}/{f}") / 1e6, 1), "MB")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
