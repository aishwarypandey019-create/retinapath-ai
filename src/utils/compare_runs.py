"""Paired patient-cluster bootstrap comparison of two runs (B minus A), per quality tier.
Usage: python src/utils/compare_runs.py --a probs_base_s42_test.csv --b probs_film_aux_s42_test.csv --dataset eyeq"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score, roc_curve

NAMES = ["QWK", "ref_AUC", "ref_sens", "sens@90spec"]


def wm(y, P, w):
    pred, ref, pr = P.argmax(1), (y >= 2).astype(int), P[:, 2:].sum(1)
    try:
        qwk = cohen_kappa_score(y, pred, weights="quadratic", sample_weight=w)
        auc = roc_auc_score(ref, pr, sample_weight=w)
        sens = (w * ((pr >= 0.5) & (ref == 1))).sum() / (w * (ref == 1)).sum()
        fpr, tpr, _ = roc_curve(ref, pr, sample_weight=w)
        s90 = float(np.interp(0.10, fpr, tpr))   # sensitivity at 90% specificity
        return np.array([qwk, auc, sens, s90])
    except Exception:
        return np.full(4, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="control run, e.g. base")
    ap.add_argument("--b", required=True, help="new run, e.g. film_aux")
    ap.add_argument("--dataset", default="eyeq")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    A, B = pd.read_csv(a.a), pd.read_csv(a.b)
    d = A.merge(B, on=["image_id", "dataset", "y", "tier"], suffixes=("_a", "_b"))
    d = d[d["dataset"] == a.dataset].reset_index(drop=True)
    print(f"{len(d)} paired images from {a.dataset}")
    y = d["y"].values
    Pa = d[[f"p{k}_a" for k in range(5)]].values
    Pb = d[[f"p{k}_b" for k in range(5)]].values
    pid, uniq = pd.factorize(d["image_id"].str.split("_").str[0])
    npat = len(uniq)
    rng = np.random.default_rng(0)
    masks = {"ALL": np.ones(len(d), bool)}
    for t in ["Good", "Usable", "Reject"]:
        masks[t] = (d["tier"] == t).values

    diffs = {t: [] for t in masks}
    for _ in range(a.boot):
        w = rng.multinomial(npat, np.full(npat, 1 / npat))[pid].astype(float)
        for t, m in masks.items():
            diffs[t].append(wm(y[m], Pb[m], w[m]) - wm(y[m], Pa[m], w[m]))

    rows = []
    for t, m in masks.items():
        ea, eb = wm(y[m], Pa[m], np.ones(m.sum())), wm(y[m], Pb[m], np.ones(m.sum()))
        D = np.array(diffs[t])
        for i, nme in enumerate(NAMES):
            lo, hi = np.nanpercentile(D[:, i], [2.5, 97.5])
            rows.append({"tier": t, "n": int(m.sum()), "metric": nme, "A": ea[i], "B": eb[i],
                         "diff_B-A": eb[i] - ea[i], "CI_low": lo, "CI_high": hi,
                         "CI_excludes_0": bool(lo > 0 or hi < 0)})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if a.out:
        out.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
