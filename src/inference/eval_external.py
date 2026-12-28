"""Run the deployed pipeline on IDRiD and save probabilities (CPU). Run from the repo root."""
import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from pipeline import GRADES, TIERS, RetinaPath      # noqa: E402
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/idrid")
    ap.add_argument("--out_probs", default="results/preds/probs_idrid_base_s42.csv")
    ap.add_argument("--out_signal", default="results/preds/signal_idrid.csv")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    items = idrid_items(a.root)[:a.limit]
    pipe = RetinaPath()
    probs, signal = [], []
    for i, (iid, y, path) in enumerate(items):
        bgr = cv2.imread(str(path))
        if bgr is None:
            print("cannot read", path)
            continue
        r = pipe.analyze(bgr, cam=False)
        row = {"image_id": iid, "dataset": "idrid", "tier": r["quality_tier"], "y": y}
        row.update({f"p{k}": r["grade_probs"][g] for k, g in enumerate(GRADES)})
        row["p_ref"] = r["p_referable"]
        probs.append(row)
        signal.append({"image_id": iid, "dataset": "idrid", "split": "external_test",
                       "p_good": r["quality"]["Good"], "p_usable": r["quality"]["Usable"],
                       "p_reject": r["quality"]["Reject"]})
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(items)} done", flush=True)

    df = pd.DataFrame(probs)
    Path(a.out_probs).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out_probs, index=False)
    pd.DataFrame(signal).to_csv(a.out_signal, index=False)
    print(f"saved {len(df)} images")
    print(df["tier"].value_counts().to_dict())
    print(tier_table(df, "idrid").to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
