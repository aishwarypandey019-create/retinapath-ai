"""External evaluation: 3-seed ensembles per model family, per dataset and quality tier, plus the DDR ungradable check."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from train_baseline import tier_table      # noqa: E402

PC = [f"p{k}" for k in range(5)]
DATASETS = ["idrid", "messidor2", "ddr_valid", "ddr_test"]


def ensemble(fam, d):
    runs = [pd.read_csv(f"{d}/probs_ext_{fam}_s{s}.csv").sort_values(["dataset", "image_id"]).reset_index(drop=True)
            for s in (42, 43, 44)]
    e = runs[0].copy()
    for r in runs[1:]:
        assert (r["image_id"].values == e["image_id"].values).all(), "runs cover different images"
    P = np.mean([r[PC].values for r in runs], axis=0)
    e[PC] = P
    e["p_ref"] = P[:, 2:].sum(1)
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/preds/ext")
    ap.add_argument("--out", default="results/tables")
    a = ap.parse_args()

    tabs = []
    for fam in ("b0", "cnx"):
        e = ensemble(fam, a.dir)
        e.to_csv(f"{a.dir}/probs_ext_{fam}_ens3.csv", index=False)
        for ds in DATASETS:
            t = tier_table(e[e["dataset"] == ds], ds)
            t.insert(0, "model", f"{fam}_ens3")
            tabs.append(t)
    tab = pd.concat(tabs, ignore_index=True)
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    tab.to_csv(f"{a.out}/external_ens3_tier_table.csv", index=False)

    q = pd.read_csv(f"{a.dir}/quality_ext.csv")
    rows = []
    print("\n=== DDR: does the quality model flag the images experts called ungradable? ===")
    for ds in ("ddr_valid", "ddr_test"):
        s = q[q["dataset"] == ds]
        ung = (s["y"] == 5).values
        share = pd.crosstab(np.where(ung, "ungradable", "gradable"), s["tier"].values, normalize="index")
        print(f"\n{ds}: {int(ung.sum())} ungradable, {int((~ung).sum())} gradable (share predicted in each tier)")
        print(share.round(3).to_string())
        for name, score in (("p_reject", s["p_reject"]), ("1-p_good", 1 - s["p_good"])):
            auc = roc_auc_score(ung, score)
            print(f"   AUC for separating ungradable from gradable using {name}: {auc:.3f}")
            rows.append({"dataset": ds, "score": name, "auc": auc, "n_ungradable": int(ung.sum())})
    pd.DataFrame(rows).to_csv(f"{a.out}/ddr_ungradable_check.csv", index=False)


if __name__ == "__main__":
    main()
