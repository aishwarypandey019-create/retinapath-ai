"""How many labelled referable cases from a new site restore the risk guarantee?
Source thresholds come from one dataset's validation set; target cases come from another dataset."""
import argparse

import numpy as np
import pandas as pd

from selective_prototype import threshold
from selective_v2 import load_ens, split_by_patient


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--signal", required=True)
    ap.add_argument("--src_dataset", default="aptos2019")
    ap.add_argument("--tgt_dataset", default="eyeq")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--sizes", type=int, nargs="+", default=[25, 50, 100, 200, 400])
    ap.add_argument("--repeats", type=int, default=100)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    src = load_ens([a.src_val], a.signal, a.src_dataset)
    tgt = load_ens([a.test], a.signal, a.tgt_dataset)
    t_src = threshold(src.loc[src["ref"] == 1, "p_ref"], a.alpha, a.delta)
    rows = []
    for rep in range(a.repeats):
        pool, ev = split_by_patient(tgt, 0.5, rep)
        ref = ev["ref"].values == 1
        pos_pool = pool.loc[pool["ref"] == 1, "p_ref"]
        for n in [0] + a.sizes:
            if n == 0:
                t = t_src                                   # no target labels: source thresholds only
            else:
                t = threshold(pos_pool.sample(n, random_state=rep * 1000 + n), a.alpha, a.delta)
            cleared = ev["p_ref"].values < t
            miss = (cleared & ref).sum() / ref.sum()
            rows.append({"n_target_referable": n, "cleared_%": 100 * cleared.mean(), "miss": miss,
                         "viol": float(miss > a.alpha)})
    out = pd.DataFrame(rows).groupby("n_target_referable").mean().reset_index()
    print(f"alpha={a.alpha}, source={a.src_dataset} val, target={a.tgt_dataset} test, {a.repeats} random splits")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if a.out:
        out.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
