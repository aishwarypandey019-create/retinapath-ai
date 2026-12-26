"""Calibrate selective-prediction thresholds on validation data and export them for the app."""
import argparse
import json

import numpy as np

from selective_prototype import TIERS, threshold
from selective_v2 import load_ens


def clip(t):
    return -1.0 if t == -np.inf else (2.0 if t == np.inf else float(t))   # JSON-safe: never / always clear


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--signal", required=True)
    ap.add_argument("--dataset", default="eyeq")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.10, 0.05])
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    val = load_ens(a.val, a.signal, a.dataset)
    pos = val[val["ref"] == 1]
    out = {"meta": {"delta": a.delta, "dataset": a.dataset, "val_files": a.val,
                    "n_referable": {"all": int(len(pos)),
                                    **{t: int((pos["qtier"] == t).sum()) for t in TIERS}}}}
    for alpha in a.alphas:
        d = {"global": clip(threshold(pos["p_ref"], alpha, a.delta))}
        for t in TIERS:
            d[t] = clip(threshold(pos.loc[pos["qtier"] == t, "p_ref"], alpha, a.delta))
        out[f"alpha_{alpha:.2f}"] = d
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
