"""Selective prediction v2: ensembles, calibration on part of the test set, cross-dataset calibration."""
import argparse

import numpy as np
import pandas as pd

from selective_prototype import TIERS, evaluate, policy_thresholds

PC = [f"p{k}" for k in range(5)]


def load_ens(paths, sig, dataset):
    runs = []
    for p in paths:
        d = pd.read_csv(p)
        runs.append(d[d["dataset"] == dataset].sort_values("image_id").reset_index(drop=True))
    d = runs[0].copy()
    for r in runs[1:]:
        assert (r["image_id"].values == d["image_id"].values).all(), "runs cover different images"
    d[PC] = np.mean([r[PC].values for r in runs], axis=0)       # ensemble = mean probability
    d["p_ref"] = d[["p2", "p3", "p4"]].sum(axis=1)
    s = pd.read_csv(sig)[["image_id", "dataset", "p_good", "p_usable", "p_reject"]]
    d = d.merge(s, on=["image_id", "dataset"], how="left")
    assert d["p_good"].notna().all(), "missing quality signal for some images"
    d["qtier"] = np.array(TIERS)[d[["p_good", "p_usable", "p_reject"]].values.argmax(1)]
    d["ref"] = (d["y"] >= 2).astype(int)
    return d.reset_index(drop=True)


def split_by_patient(d, frac, seed):
    pid = d["image_id"].str.split("_").str[0]
    u = pid.unique()
    chosen = set(np.random.default_rng(seed).choice(u, size=int(len(u) * frac), replace=False))
    m = pid.isin(chosen).values
    return d[m].reset_index(drop=True), d[~m].reset_index(drop=True)


def run(cal, ev, alphas, delta):
    neg = ev["ref"].values == 0
    rows = []
    for alpha in alphas:
        for mode in ["global", "tier", "tier+recapture", "tier+gated"]:
            t, recap = policy_thresholds(cal, ev, alpha, delta, mode)
            r = evaluate(ev, t, recap)
            cleared = (ev["p_ref"].values < t) & ~recap
            r["neg_cleared"] = (cleared & neg).sum() / neg.sum()
            for tier in TIERS:                       # false-referral burden per true quality tier
                m = neg & (ev["tier"] == tier).values
                r[f"negclr_{tier}"] = (cleared & m).sum() / max(m.sum(), 1)
            r["viol_all"] = float(r["miss_all"] > alpha)
            r["viol_tier"] = float(max(r["pmiss_Good"], r["pmiss_Usable"], r["pmiss_Reject"]) > alpha)
            rows.append({"alpha": alpha, "policy": mode, **r})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", nargs="+", default=None, help="validation probability CSV(s); several = ensemble")
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--signal", required=True)
    ap.add_argument("--calib", choices=["val", "test_split"], default="val")
    ap.add_argument("--cal_dataset", default="eyeq")
    ap.add_argument("--test_dataset", default="eyeq")
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.10, 0.05])
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    test = load_ens(a.test, a.signal, a.test_dataset)
    rows = []
    if a.calib == "val":
        assert a.val, "--val is required with --calib val"
        cal = load_ens(a.val, a.signal, a.cal_dataset)
        print(f"calibrate on {a.cal_dataset} val: {len(cal)} images, {int(cal['ref'].sum())} referable | "
              f"evaluate on {a.test_dataset} test: {len(test)} images, {int(test['ref'].sum())} referable")
        rows = run(cal, test, a.alphas, a.delta)
    else:
        assert a.cal_dataset == a.test_dataset, "test_split calibration needs the same dataset"
        for rep in range(a.repeats):
            cal, ev = split_by_patient(test, a.frac, rep)
            if rep == 0:
                print(f"calibration part: {len(cal)} images ({int(cal['ref'].sum())} referable), "
                      f"evaluation part: {len(ev)} images, {a.repeats} random patient splits")
            rows += run(cal, ev, a.alphas, a.delta)
    df = pd.DataFrame(rows)
    out = df.groupby(["alpha", "policy"], sort=False).mean().reset_index()
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if a.out:
        out.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
