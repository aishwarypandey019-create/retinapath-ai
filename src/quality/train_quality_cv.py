"""3-fold cross-fitted quality model.
Out-of-fold quality probabilities for EyeQ train images; fold-averaged probabilities for
EyeQ val/test and APTOS. Output: quality_signal.csv"""
import argparse, os, time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from train_quality import C2I, EyeQ, make_tf, predict


def probs(model, df, a, dev):
    ld = DataLoader(EyeQ(df, make_tf(a.img, False)), batch_size=a.bs * 2, shuffle=False,
                    num_workers=a.workers, pin_memory=(dev == "cuda"))
    return predict(model, ld, dev)[0]


def fit(tr_df, va_df, a, dev, path):
    tr = DataLoader(EyeQ(tr_df, make_tf(a.img, True)), batch_size=a.bs, shuffle=True,
                    num_workers=a.workers, pin_memory=(dev == "cuda"), drop_last=True)
    va = DataLoader(EyeQ(va_df, make_tf(a.img, False)), batch_size=a.bs, shuffle=False,
                    num_workers=a.workers, pin_memory=(dev == "cuda"))
    model = timm.create_model(a.arch, pretrained=True, num_classes=3).to(dev)
    counts = tr_df["quality_label"].map(C2I).value_counts().sort_index().values
    w = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(tr))
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
    best = -1.0
    for ep in range(a.epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev, enabled=(dev == "cuda")):
                out = model(x)
            loss = crit(out.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        P, Y = predict(model, va, dev)
        f1 = f1_score(Y, P.argmax(1), average="macro")
        print(f"  epoch {ep + 1}/{a.epochs} loss {tot / n:.4f} val_acc {(P.argmax(1) == Y).mean():.4f} "
              f"val_macroF1 {f1:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), path)
    model.load_state_dict(torch.load(path, map_location=dev))
    return model


def report(name, P, d):
    y = d["quality_label"].map(C2I).values
    print(f"{name}: acc {(P.argmax(1) == y).mean():.4f} macroF1 {f1_score(y, P.argmax(1), average='macro'):.4f}",
          flush=True)


def frame(d, P, src):
    o = d[["image_id", "dataset", "split"]].copy()
    o[["p_good", "p_usable", "p_reject"]] = P
    o["source"] = src
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--img", type=int, default=384)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="samples per split (smoke test)")
    a = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    print("device:", dev, flush=True)

    meta = pd.read_csv(a.meta)
    ey = meta[meta["dataset"] == "eyeq"]
    tr_all = ey[ey["split"] == "train"].reset_index(drop=True)
    va_df = ey[ey["split"] == "val"].reset_index(drop=True)
    te_df = ey[ey["split"] == "test"].reset_index(drop=True)
    ap_df = meta[meta["dataset"] == "aptos2019"].reset_index(drop=True).assign(quality_label="Good")
    if a.limit:
        s = lambda d: d.sample(min(len(d), a.limit), random_state=0).reset_index(drop=True)
        tr_all, va_df, te_df, ap_df = s(tr_all), s(va_df), s(te_df), s(ap_df)
    print({"eyeq_train": len(tr_all), "eyeq_val": len(va_df), "eyeq_test": len(te_df),
           "aptos": len(ap_df)}, flush=True)

    pat = tr_all.assign(q=tr_all["quality_label"].map(C2I)).groupby("patient_id", as_index=False)["q"].max()
    skf = StratifiedKFold(a.folds, shuffle=True, random_state=42)
    oof = np.zeros((len(tr_all), 3))
    sums = {"val": np.zeros((len(va_df), 3)), "test": np.zeros((len(te_df), 3)),
            "aptos": np.zeros((len(ap_df), 3))}
    others = {"val": va_df, "test": te_df, "aptos": ap_df}

    for k, (_, hold) in enumerate(skf.split(pat["patient_id"], pat["q"])):
        hold_ids = set(pat["patient_id"].iloc[hold])
        m = tr_all["patient_id"].isin(hold_ids).values
        print(f"=== fold {k + 1}/{a.folds}: train {int((~m).sum())}, held-out {int(m.sum())} ===", flush=True)
        model = fit(tr_all[~m], va_df, a, dev, f"{a.out}/qfold{k}.pth")
        oof[m] = probs(model, tr_all[m], a, dev)
        report(f"fold {k + 1} out-of-fold", oof[m], tr_all[m])
        for n, d in others.items():
            sums[n] += probs(model, d, a, dev)
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()

    mean = {n: s / a.folds for n, s in sums.items()}
    report("ALL out-of-fold (EyeQ train)", oof, tr_all)
    report("fold-mean on EyeQ val", mean["val"], va_df)
    report("fold-mean on EyeQ test", mean["test"], te_df)

    out = pd.concat([frame(tr_all, oof, "oof"), frame(va_df, mean["val"], "fold_mean"),
                     frame(te_df, mean["test"], "fold_mean"), frame(ap_df, mean["aptos"], "fold_mean")])
    out.to_csv(f"{a.out}/quality_signal.csv", index=False)
    print("saved", len(out), "rows -> quality_signal.csv")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
