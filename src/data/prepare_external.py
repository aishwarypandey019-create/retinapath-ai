"""Prepare IDRiD and Messidor-2 at 512px, copy the DDR valid/test images, write one labels.csv.
Run from the repo root:  python src/data/prepare_external.py"""
import argparse
import shutil
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
from extract_eyeq import prep                                  # noqa: E402
from eval_external import idrid_items, messidor2_items         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed/external512")
    ap.add_argument("--ddr", default="data/processed/ddr512")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    out = Path(a.out)
    rows = []

    for ds, items in [("idrid", idrid_items("data/raw/idrid")), ("messidor2", messidor2_items("data/raw/messidor2"))]:
        d = out / ds
        d.mkdir(parents=True, exist_ok=True)
        for iid, y, path in items[:a.limit]:
            iid = iid.replace("_", "") if ds == "idrid" else iid       # Messidor keeps m0012_L so both eyes group together
            dst = d / f"{iid}.jpg"
            if not dst.exists():
                img = cv2.imread(str(path))
                if img is None:
                    print("cannot read", path)
                    continue
                cv2.imwrite(str(dst), prep(img), [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({"image_id": iid, "dataset": ds, "y": y, "file": f"{ds}/{iid}.jpg"})
        print(ds, "done", flush=True)

    for split in ("valid", "test"):
        d = out / "ddr" / split
        d.mkdir(parents=True, exist_ok=True)
        lines = [l for l in (Path(a.ddr) / f"{split}.txt").read_text().splitlines() if l.strip()][:a.limit]
        for line in lines:
            name, y = line.split()
            src = Path(a.ddr) / split / (name.rsplit(".", 1)[0] + ".jpg")
            if not src.exists():
                print("missing", src)
                continue
            if not (d / src.name).exists():
                shutil.copy(src, d / src.name)
            rows.append({"image_id": f"ddr{split[0]}{src.stem}", "dataset": f"ddr_{split}", "y": int(y),
                         "file": f"ddr/{split}/{src.name}"})
        print("ddr", split, "done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "labels.csv", index=False)
    print(df.groupby("dataset")["y"].agg(images="size", referable=lambda s: int(((s >= 2) & (s <= 4)).sum()),
                                         ungradable=lambda s: int((s == 5).sum())))


if __name__ == "__main__":
    main()
