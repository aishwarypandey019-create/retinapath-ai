"""Build the master metadata table.
Schema: image_id, dataset, path, dr_grade, quality_label, patient_id, split
Usage: python src/data/build_metadata.py --aptos <dir> --eyeq <dir> --out <csv>
"""
import argparse, os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
COLS = ["image_id", "dataset", "path", "dr_grade", "quality_label", "patient_id", "split"]
QUALITY = {0: "Good", 1: "Usable", 2: "Reject"}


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
        "path": df["id_code"].map(lambda x: str(root / "train" / f"{x}.jpg") if (root / "train").exists() else str(root / "train_images" / f"{x}.png")),
        "dr_grade": df["diagnosis"],
        "quality_label": pd.NA,       # APTOS has no quality labels
        "patient_id": df["id_code"],  # no patient IDs given: one image = one patient
    })
    out["role"] = "development"
    out["official_split"] = pd.NA
    return out


def load_eyeq(root):
    """root contains Label_EyeQ_train.csv, Label_EyeQ_test.csv, train/, test/ (512px jpgs)."""
    root = Path(root)
    parts = []
    for official in ["train", "test"]:
        csv = root / f"Label_EyeQ_{official}.csv"
        if not csv.exists():
            print(f"[skip] {csv} not found")
            continue
        df = pd.read_csv(csv)
        stem = df["image"].str.rsplit(".", n=1).str[0]
        out = pd.DataFrame({
            "image_id": stem,
            "dataset": "eyeq",
            "path": stem.map(lambda s: str(root / official / f"{s}.jpg")),
            "dr_grade": df["DR_grade"],
            "quality_label": df["quality"].map(QUALITY),
            "patient_id": stem.str.split("_").str[0],   # 10009_left / 10009_right -> 10009
        })
        out["role"] = "development"
        out["official_split"] = official
        parts.append(out)
    return pd.concat(parts, ignore_index=True) if parts else None


def _patients(sub):
    # one row per patient; stratify on the worst grade across that patient's images
    return sub.groupby("patient_id", as_index=False)["dr_grade"].max()


def _mark(df, name, patient_ids, split):
    df.loc[(df["dataset"] == name) & df["patient_id"].isin(patient_ids), "split"] = split


def assign_splits(df):
    df["split"] = "external_test"
    for name, sub in df[df["role"] == "development"].groupby("dataset"):
        if name == "eyeq":
            df.loc[sub.index[sub["official_split"] == "test"], "split"] = "test"
            pat = _patients(sub[sub["official_split"] == "train"])
            tr, va = train_test_split(pat, test_size=0.15, random_state=SEED, stratify=pat["dr_grade"])
            _mark(df, name, tr["patient_id"], "train")
            _mark(df, name, va["patient_id"], "val")
        else:
            pat = _patients(sub)
            tr, rest = train_test_split(pat, test_size=0.30, random_state=SEED, stratify=pat["dr_grade"])
            va, te = train_test_split(rest, test_size=0.50, random_state=SEED, stratify=rest["dr_grade"])
            _mark(df, name, tr["patient_id"], "train")
            _mark(df, name, va["patient_id"], "val")
            _mark(df, name, te["patient_id"], "test")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aptos", default=None)
    ap.add_argument("--eyeq", default=None)
    ap.add_argument("--out", default="data/metadata/metadata.csv")
    a = ap.parse_args()

    parts = []
    if a.aptos:
        parts.append(load_aptos(a.aptos))
    if a.eyeq:
        parts.append(load_eyeq(a.eyeq))
    parts = [p for p in parts if p is not None]
    if not parts:
        raise SystemExit("No datasets found. Pass --aptos and/or --eyeq")
    df = pd.concat(parts, ignore_index=True)

    ok = df["path"].map(os.path.exists)
    if (~ok).any():
        print(f"[warn] dropping {(~ok).sum()} rows with missing image files")
    df = assign_splits(df[ok].reset_index(drop=True))

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    df[COLS].to_csv(out, index=False)
    print(f"Saved {len(df)} rows -> {out}")
    print(df.groupby(["dataset", "split"]).size())
    # sanity check: no patient appears in two splits
    leak = df.groupby(["dataset", "patient_id"])["split"].nunique()
    print("patients in more than one split:", int((leak > 1).sum()))


if __name__ == "__main__":
    main()
