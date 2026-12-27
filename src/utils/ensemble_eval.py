"""Average several runs' probabilities and print the per-dataset / per-quality-tier table."""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
from train_baseline import tier_table  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--files", nargs="+", required=True)
ap.add_argument("--name", default="ens")
ap.add_argument("--out", default=None)
ap.add_argument("--save_probs", default=None)
a = ap.parse_args()

runs = [pd.read_csv(f).sort_values(["dataset", "image_id"]).reset_index(drop=True) for f in a.files]
d = runs[0].copy()
for r in runs[1:]:
    assert (r["image_id"].values == d["image_id"].values).all(), "runs cover different images"
P = np.mean([r[[f"p{k}" for k in range(5)]].values for r in runs], axis=0)
for k in range(5):
    d[f"p{k}"] = P[:, k]
t = pd.concat([tier_table(d[d["dataset"] == ds], f"{ds}_{a.name}") for ds in ["eyeq", "aptos2019"]],
              ignore_index=True)
print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
if a.out:
    t.to_csv(a.out, index=False)
if a.save_probs:
    d["p_ref"] = d[["p2", "p3", "p4"]].sum(axis=1)
    d.to_csv(a.save_probs, index=False)
