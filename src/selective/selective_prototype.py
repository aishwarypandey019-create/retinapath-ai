"""Prototype: risk-controlled selective prediction, with and without the quality signal.
Risk = miss rate = share of referable cases (grade >= 2) that are automatically cleared.
Thresholds are calibrated on validation with a Clopper-Pearson upper bound, then checked on test."""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import beta

TIERS = ["Good", "Usable", "Reject"]


def load(path, sig, dataset):
    d = pd.read_csv(path)
    d = d[d["dataset"] == dataset]
    s = pd.read_csv(sig)[["image_id", "dataset", "p_good", "p_usable", "p_reject"]]
    d = d.merge(s, on=["image_id", "dataset"], how="left")
    assert d["p_good"].notna().all(), "missing quality signal for some images"
    d["qtier"] = np.array(TIERS)[d[["p_good", "p_usable", "p_reject"]].values.argmax(1)]  # deployment-time tier
    d["ref"] = (d["y"] >= 2).astype(int)
    return d.reset_index(drop=True)


def threshold(pos_scores, alpha, delta):
    """Largest t such that 'clear if score < t' keeps the miss-rate upper bound <= alpha."""
    pos = np.sort(np.asarray(pos_scores))
    n = len(pos)
    if n == 0:
        return -np.inf
    best = -1
    for k in range(n + 1):
        ub = beta.ppf(1 - delta, k + 1, n - k) if k < n else 1.0
        if ub <= alpha:
            best = k
        else:
            break
    if best < 0:
        return -np.inf
    return np.inf if best >= n else float(pos[best])


def policy_thresholds(val, test, alpha, delta, mode):
    """Return (per-row clearing threshold for test, recapture mask for test)."""
    t = np.full(len(test), -np.inf)
    recap = np.zeros(len(test), bool)
    if mode == "global":
        t[:] = threshold(val.loc[val["ref"] == 1, "p_ref"], alpha, delta)
    else:
        for tier in TIERS:
            rows = (test["qtier"] == tier).values
            if mode == "tier+recapture" and tier == "Reject":
                recap |= rows
                continue
            pos = val.loc[(val["ref"] == 1) & (val["qtier"] == tier), "p_ref"]
            t[rows] = threshold(pos, alpha, delta)
            if mode == "tier+gated" and tier == "Reject":
                recap |= rows & (test["p_ref"].values < t)   # retake only if it would have been cleared
    return t, recap


def evaluate(test, t, recap):
    cleared = (test["p_ref"].values < t) & ~recap
    ref = test["ref"].values == 1
    row = {"cleared_%": 100 * cleared.mean(),
           "flagged_%": 100 * (~cleared & ~recap).mean(),
           "recapture_%": 100 * recap.mean(),
           "miss_all": (cleared & ref).sum() / ref.sum()}
    for tier in TIERS:                                    # true quality tier (EyeQ labels)
        m = (test["tier"] == tier).values & ref
        row[f"miss_{tier}"] = (cleared & m).sum() / max(m.sum(), 1)
    for tier in TIERS:                                    # predicted tier: what the policy calibrates on
        m = (test["qtier"] == tier).values & ref
        row[f"pmiss_{tier}"] = (cleared & m).sum() / max(m.sum(), 1)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--signal", required=True)
    ap.add_argument("--dataset", default="eyeq")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.10, 0.05])
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    val, test = load(a.val, a.signal, a.dataset), load(a.test, a.signal, a.dataset)
    print(f"val {len(val)} images ({int(val['ref'].sum())} referable), "
          f"test {len(test)} images ({int(test['ref'].sum())} referable)")
    rows = []
    for alpha in a.alphas:
        for mode in ["global", "tier", "tier+recapture"]:
            t, recap = policy_thresholds(val, test, alpha, a.delta, mode)
            rows.append({"alpha": alpha, "policy": mode, **evaluate(test, t, recap)})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if a.out:
        out.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
