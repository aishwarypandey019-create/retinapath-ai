"""Temperature scaling (fitted on EyeQ validation) and calibration tables per dataset and quality tier."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

PC = [f"p{k}" for k in range(5)]


def softmax(Z):
    Z = Z - Z.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


def scaled(P, T):
    return softmax(np.log(np.clip(P, 1e-12, 1.0)) / T)     # log-probabilities = logits up to a per-image constant


def nll(P, y):
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).mean())


def ece(conf, hit, bins=15):
    idx = np.clip((conf * bins).astype(int), 0, bins - 1)
    return float(sum((idx == b).mean() * abs(conf[idx == b].mean() - hit[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


def table(d, T):
    rows = []
    for ds in sorted(d["dataset"].unique()):
        for tier in ["ALL", "Good", "Usable", "Reject"]:
            s = d[d["dataset"] == ds]
            s = s if tier == "ALL" else s[s["tier"] == tier]
            if len(s) < 30:
                continue
            y, P0 = s["y"].values, s[PC].values
            P1, ref = scaled(P0, T), (s["y"].values >= 2).astype(float)
            rows.append({"dataset": ds, "tier": tier, "n": len(s),
                         "nll_before": nll(P0, y), "nll_after": nll(P1, y),
                         "ece5_before": ece(P0.max(1), (P0.argmax(1) == y).astype(float)),
                         "ece5_after": ece(P1.max(1), (P1.argmax(1) == y).astype(float)),
                         "ece_ref_before": ece(P0[:, 2:].sum(1), ref),
                         "ece_ref_after": ece(P1[:, 2:].sum(1), ref)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--save_val", default=None)
    ap.add_argument("--save_test", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--out_json", default=None)
    a = ap.parse_args()

    val, test = pd.read_csv(a.val), pd.read_csv(a.test)
    fit = val[val["dataset"] == "eyeq"]
    T = minimize_scalar(lambda t: nll(scaled(fit[PC].values, t), fit["y"].values),
                        bounds=(0.3, 10.0), method="bounded").x
    print(f"fitted temperature T = {T:.3f} (T > 1 means the model was overconfident)")
    tab = table(test, T)
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if a.out:
        tab.to_csv(a.out, index=False)
    if a.out_json:
        json.dump({"temperature": float(T), "fitted_on": a.val}, open(a.out_json, "w"), indent=2)
    for d, path in [(val, a.save_val), (test, a.save_test)]:
        if path:
            d = d.copy()
            d[PC] = scaled(d[PC].values, T)
            d["p_ref"] = d[["p2", "p3", "p4"]].sum(axis=1)
            d.to_csv(path, index=False)


if __name__ == "__main__":
    main()
