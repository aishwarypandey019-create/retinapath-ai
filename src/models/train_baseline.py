"""Baseline DR grading (5 classes) on EyeQ + APTOS, evaluated overall and per image-quality tier."""
import argparse, json, os, time

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
NAN = float("nan")


def make_tf(size, train):
    aug = [A.Resize(size, size)]
    if train:
        aug += [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5),
                A.Rotate(limit=30, border_mode=cv2.BORDER_CONSTANT, p=0.5),
                A.RandomBrightnessContrast(0.1, 0.1, p=0.5)]
    aug += [A.Normalize(MEAN, STD), ToTensorV2()]
    return A.Compose(aug)


class DR(Dataset):
    def __init__(self, df, tf):
        self.paths = df["path"].tolist()
        self.y = df["dr_grade"].astype(int).tolist()
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(self.paths[i]), cv2.COLOR_BGR2RGB)
        return self.tf(image=img)["image"], self.y[i]


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    P, Y = [], []
    for x, y in loader:
        with torch.autocast(device_type=dev, enabled=(dev == "cuda")):
            p = model(x.to(dev, non_blocking=True)).float().softmax(1)
        P.append(p.cpu().numpy())
        Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)


def metrics(y, P):
    pred = P.argmax(1)
    ref = (y >= 2).astype(int)          # referable DR = moderate or worse
    p_ref = P[:, 2:].sum(1)
    m = {"n": int(len(y)), "acc": float((pred == y).mean()), "qwk": NAN,
         "ref_auc": NAN, "ref_sens": NAN, "ref_spec": NAN}
    if len(set(y)) > 1:
        m["qwk"] = float(cohen_kappa_score(y, pred, weights="quadratic"))
    if ref.min() != ref.max():
        m["ref_auc"] = float(roc_auc_score(ref, p_ref))
        pr = (p_ref >= 0.5).astype(int)
        tp = ((pr == 1) & (ref == 1)).sum()
        fn = ((pr == 0) & (ref == 1)).sum()
        tn = ((pr == 0) & (ref == 0)).sum()
        fp = ((pr == 1) & (ref == 0)).sum()
        m["ref_sens"] = float(tp / max(tp + fn, 1))
        m["ref_spec"] = float(tn / max(tn + fp, 1))
    return m


def tier_table(dfp, name):
    rows = []
    for tier in ["ALL", "Good", "Usable", "Reject"]:
        sub = dfp if tier == "ALL" else dfp[dfp["tier"] == tier]
        if len(sub) == 0:
            continue
        m = metrics(sub["y"].values, sub[[f"p{k}" for k in range(5)]].values)
        m.update({"dataset": name, "tier": tier})
        rows.append(m)
    return pd.DataFrame(rows)[["dataset", "tier", "n", "acc", "qwk", "ref_auc", "ref_sens", "ref_spec"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--quality_csv", default=None, help="predicted quality for datasets without labels")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--img", type=int, default=512)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="samples per split (smoke test)")
    a = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    print("device:", dev, flush=True)

    df = pd.read_csv(a.meta)
    df = df[df["dataset"].isin(["eyeq", "aptos2019"])].copy()
    df["tier"] = df["quality_label"]                      # EyeQ: true labels
    if a.quality_csv and os.path.exists(a.quality_csv):   # APTOS: predicted by the quality model
        q = pd.read_csv(a.quality_csv)[["image_id", "quality_pred"]]
        df = df.merge(q, on="image_id", how="left")
        df["tier"] = df["tier"].fillna(df["quality_pred"])
    df["tier"] = df["tier"].fillna("Unknown")

    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ["train", "val", "test"]}
    if a.limit:
        parts = {s: d.sample(min(len(d), a.limit), random_state=0).reset_index(drop=True)
                 for s, d in parts.items()}
    print({s: len(d) for s, d in parts.items()}, flush=True)

    def loader(s, train):
        return DataLoader(DR(parts[s], make_tf(a.img, train)), batch_size=a.bs, shuffle=train,
                          num_workers=a.workers, pin_memory=(dev == "cuda"), drop_last=train)

    tr, va, te = loader("train", True), loader("val", False), loader("test", False)

    model = timm.create_model(a.arch, pretrained=True, num_classes=5).to(dev)
    counts = np.bincount(parts["train"]["dr_grade"].astype(int), minlength=5).clip(min=1)
    w = torch.tensor((counts.sum() / (5 * counts)) ** 0.5, dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(tr))
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))

    best, best_path = -2.0, f"{a.out}/baseline_{a.arch}.pth"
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
        m = metrics(Y, P)
        score = m["qwk"] if m["qwk"] == m["qwk"] else -1.0
        print(f"epoch {ep + 1}/{a.epochs} loss {tot / n:.4f} val_qwk {m['qwk']:.4f} "
              f"val_ref_auc {m['ref_auc']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if score > best:
            best = score
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=dev))
    tabs = []
    for name, ld in [("val", va), ("test", te)]:
        P, Y = predict(model, ld, dev)
        d = parts[name]
        dfp = d[["image_id", "dataset", "tier"]].copy()
        dfp["y"] = Y
        for k in range(5):
            dfp[f"p{k}"] = P[:, k]
        dfp["p_ref"] = P[:, 2:].sum(1)
        dfp.to_csv(f"{a.out}/baseline_probs_{name}.csv", index=False)
        for ds in ["eyeq", "aptos2019"]:
            sub = dfp[dfp["dataset"] == ds]
            if len(sub):
                tabs.append(tier_table(sub, f"{ds}_{name}"))
    tab = pd.concat(tabs, ignore_index=True)
    print("\n=== RESULTS BY DATASET AND QUALITY TIER ===")
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)
    tab.to_csv(f"{a.out}/baseline_tier_table.csv", index=False)
    json.dump({"best_val_qwk": best, "table": tab.to_dict(orient="records")},
              open(f"{a.out}/baseline_results.json", "w"), indent=2)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
