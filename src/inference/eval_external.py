"""Run the deployed pipeline on an external dataset (idrid or messidor2) and save probabilities (CPU).
Run from the repo root:  python src/inference/eval_external.py --dataset messidor2"""
import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from pipeline import GRADES, RetinaPath             # noqa: E402
from train_baseline import tier_table               # noqa: E402


def idrid_items(root):
    base = Path(root) / "grading" / "B. Disease Grading"
    items = []
    for tag, csv, folder in [("tr", "a. IDRiD_Disease Grading_Training Labels.csv", "a. Training Set"),
                             ("te", "b. IDRiD_Disease Grading_Testing Labels.csv", "b. Testing Set")]:
        df = pd.read_csv(base / "2. Groundtruths" / csv).dropna(how="all").dropna(axis=1, how="all")
        for name, grade in zip(df["Image name"], df["Retinopathy grade"]):
            items.append((f"{tag}_{name}", int(grade), base / "1. Original Images" / folder / f"{name}.jpg"))
    return items


def messidor2_items(root):
    root = Path(root)
    pairs = pd.read_csv(root / "messidor-2.csv", sep=";")
    pairs.columns = [c.strip() for c in pairs.columns]
    lab = pd.read_csv(root / "messidor_data.csv")
    lab.index = lab["image_id"].str.strip().str.lower()
    items = []
    for i, (left, right) in enumerate(zip(pairs["left"].str.strip(), pairs["right"].str.strip())):
        for side, name in (("L", left), ("R", right)):
            key = name.lower()
            if key not in lab.index or lab.loc[key, "adjudicated_gradable"] != 1:
                continue                                   # the 4 ungradable images have no grade
            items.append((f"m{i:04d}_{side}", int(lab.loc[key, "adjudicated_dr_grade"]), root / "IMAGES" / name))
    return items


LOADERS = {"idrid": idrid_items, "messidor2": messidor2_items}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(LOADERS), default="idrid")
    ap.add_argument("--root", default=None)
    ap.add_argument("--out_probs", default=None)
    ap.add_argument("--out_signal", default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    ds = a.dataset
    root = a.root or f"data/raw/{ds}"
    out_probs = a.out_probs or f"results/preds/probs_{ds}_base_s42.csv"
    out_signal = a.out_signal or f"results/preds/signal_{ds}.csv"

    items = LOADERS[ds](root)[:a.limit]
    print(f"{ds}: {len(items)} images", flush=True)
    pipe = RetinaPath()
    probs, signal = [], []
    for i, (iid, y, path) in enumerate(items):
        bgr = cv2.imread(str(path))
        if bgr is None:
            print("cannot read", path)
            continue
        r = pipe.analyze(bgr, cam=False)
        row = {"image_id": iid, "dataset": ds, "tier": r["quality_tier"], "y": y}
        row.update({f"p{k}": r["grade_probs"][g] for k, g in enumerate(GRADES)})
        row["p_ref"] = r["p_referable"]
        probs.append(row)
        signal.append({"image_id": iid, "dataset": ds, "split": "external_test",
                       "p_good": r["quality"]["Good"], "p_usable": r["quality"]["Usable"],
                       "p_reject": r["quality"]["Reject"]})
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(items)} done", flush=True)

    df = pd.DataFrame(probs)
    Path(out_probs).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_probs, index=False)
    pd.DataFrame(signal).to_csv(out_signal, index=False)
    df["referable"] = (df["y"] >= 2).astype(int)
    c = df.groupby("tier")["referable"].agg(n="size", referable="sum")
    c["healthy"] = c["n"] - c["referable"]
    print(f"saved {len(df)} images\n{c}")
    print(tier_table(df, ds).to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
