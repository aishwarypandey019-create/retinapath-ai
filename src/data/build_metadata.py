"""Build the master metadata table.
Schema: image_id, dataset, path, dr_grade, quality_label, patient_id, split
Usage: python src/data/build_metadata.py --aptos <folder with train.csv + train_images/>
"""
import argparse, os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
COLS = ["image_id", "dataset", "path", "dr_grade", "quality_label", "patient_id", "split"]


def load_aptos(root):
    root = Path(root)
    csv = root / "train.csv"
    if not csv.exists():
        print(f"[skip] {csv} not found")
        return None
    df = pd.read_csv(csv)
    out = pd.DataFrame({
        "image_id": df["id_code"],
        "dataset": "aptos2019",
        "path": df["id_code"].map(lambda x: str(root / "train_images" / f"{x}.png")),
        "dr_grade": df["diagnosis"],
        "quality_label": pd.NA,       # APTOS has no quality labels
        "patient_id": df["id_code"],  # no patient IDs given: one image = one patient
    })
    out["role"] = "development"
    return out


# Later: load_eyeq(), load_messidor2(), load_idrid(), load_ddr()
# External test sets must set out["role"] = "external_test".


def assign_splits(df):
    df["split"] = "external_test"
    dev = df[df["role"] == "development"]
    for name, sub in dev.groupby("dataset"):
        pat = sub.drop_duplicates("patient_id")[["patient_id", "dr_grade"]]
        tr, rest = train_test_split(pat, test_size=0.30, random_state=SEED, stratify=pat["dr_grade"])
        va, te = train_test_split(rest, test_size=0.50, random_state=SEED, stratify=rest["dr_grade"])
        for split, p in [("train", tr), ("val", va), ("test", te)]:
            m = (df["dataset"] == name) & df["patient_id"].isin(p["patient_id"])
            df.loc[m, "split"] = split
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aptos", default="data/raw/aptos2019")
    ap.add_argument("--out", default="data/metadata/metadata.csv")
    a = ap.parse_args()

    parts = [p for p in [load_aptos(a.aptos)] if p is not None]
    if not parts:
        raise SystemExit("No datasets found")
    df = pd.concat(parts, ignore_index=True)

    ok = df["path"].map(os.path.exists)
    if (~ok).any():
        print(f"[warn] dropping {(~ok).sum()} rows with missing image files")
    df = assign_splits(df[ok].reset_index(drop=True))

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    df[COLS].to_csv(out, index=False)
    print(f"Saved {len(df)} rows -> {out}")
    print(df.groupby(["dataset", "split"]).size())


if __name__ == "__main__":
    main()
