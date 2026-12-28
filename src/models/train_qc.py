"""Quality-conditioned DR grading. Variants: base | aux | film | film_aux."""
import argparse, json, os, time

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from train_baseline import make_tf, metrics, tier_table   # same transforms and metrics as the baseline

QC = {"Good": 0, "Usable": 1, "Reject": 2}
PQ = ["p_good", "p_usable", "p_reject"]


class DRQ(Dataset):
    def __init__(self, df, tf):
        self.paths = df["path"].tolist()
        self.y = df["dr_grade"].astype(int).tolist()
        self.q = df[PQ].values.astype("float32")
        self.yq = df["q_target"].astype(int).tolist()
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(self.paths[i]), cv2.COLOR_BGR2RGB)
        return self.tf(image=img)["image"], self.q[i], self.y[i], self.yq[i]


class QCNet(nn.Module):
    def __init__(self, arch, film, aux, hid=64):
        super().__init__()
        self.backbone = timm.create_model(arch, pretrained=True, num_classes=0)
        f = self.backbone.num_features
        self.film = None
        if film:
            self.film = nn.Sequential(nn.Linear(3, hid), nn.ReLU(), nn.Linear(hid, 2 * f))
            nn.init.zeros_(self.film[2].weight)     # starts out identical to the baseline
            nn.init.zeros_(self.film[2].bias)
        self.head = nn.Linear(f, 5)
        self.qhead = nn.Linear(f, 3) if aux else None

    def forward(self, x, q):
        h = self.backbone(x)
        if self.film is not None:
            g, b = self.film(q).chunk(2, dim=1)
            h = h * (1 + g) + b
        return self.head(h), (self.qhead(h) if self.qhead is not None else None)


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    P, Y = [], []
    for x, q, y, _ in loader:
        with torch.autocast(device_type=dev, enabled=False):
            out, _ = model(x.to(dev, non_blocking=True), q.to(dev))
        P.append(out.float().softmax(1).cpu().numpy())
        Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--signal", required=True, help="quality_signal.csv from train_quality_cv.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", choices=["base", "aux", "film", "film_aux"], default="film_aux")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--img", type=int, default=512)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--aux_w", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="samples per split (smoke test)")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.variant}_s{a.seed}" + ("" if a.arch == "efficientnet_b0" else f"_{a.arch}")
    print("device:", dev, "| variant:", a.variant, "| seed:", a.seed, flush=True)

    df = pd.read_csv(a.meta)
    df = df[df["dataset"].isin(["eyeq", "aptos2019"])].copy()
    sig = pd.read_csv(a.signal)[["image_id", "dataset"] + PQ]
    df = df.merge(sig, on=["image_id", "dataset"], how="left")
    assert df[PQ].notna().all().all(), "some images have no quality signal"
    pred_name = np.array(["Good", "Usable", "Reject"])[df[PQ].values.argmax(1)]
    df["tier"] = np.where(df["dataset"] == "eyeq", df["quality_label"], pred_name)   # EyeQ: true, APTOS: predicted
    df["q_target"] = [QC[t] for t in df["tier"]]

    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ["train", "val", "test"]}
    if a.limit:
        parts = {s: d.sample(min(len(d), a.limit), random_state=0).reset_index(drop=True)
                 for s, d in parts.items()}
    print({s: len(d) for s, d in parts.items()}, flush=True)

    def loader(s, train):
        return DataLoader(DRQ(parts[s], make_tf(a.img, train)), batch_size=a.bs, shuffle=train,
                          num_workers=a.workers, pin_memory=(dev == "cuda"), drop_last=train)

    tr, va, te = loader("train", True), loader("val", False), loader("test", False)

    model = QCNet(a.arch, film=a.variant in ("film", "film_aux"),
                  aux=a.variant in ("aux", "film_aux")).to(dev)
    counts = np.bincount(parts["train"]["dr_grade"].astype(int), minlength=5).clip(min=1)
    w = torch.tensor((counts.sum() / (5 * counts)) ** 0.5, dtype=torch.float32, device=dev)
    crit, crit_q = nn.CrossEntropyLoss(weight=w), nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(tr))
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))

    best, best_path = -2.0, f"{a.out}/qc_{tag}.pth"
    for ep in range(a.epochs):
        model.train()
        t0, tot, n, bad = time.time(), 0.0, 0, 0
        for x, q, y, yq in tr:
            x, q = x.to(dev, non_blocking=True), q.to(dev)
            y, yq = y.to(dev), yq.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev, enabled=(dev == "cuda")):
                out, qout = model(x, q)
            loss = crit(out.float(), y)
            if qout is not None:
                loss = loss + a.aux_w * crit_q(qout.float(), yq)
            if not torch.isfinite(loss):
                bad += 1
                sched.step()
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        P, Y = predict(model, va, dev)
        m = metrics(Y, P)
        score = m["qwk"] if m["qwk"] == m["qwk"] else -1.0
        print(f"epoch {ep + 1}/{a.epochs} loss {tot / max(n, 1):.4f} val_qwk {m['qwk']:.4f} "
              f"val_ref_auc {m['ref_auc']:.4f} skipped {bad} ({time.time() - t0:.0f}s)", flush=True)
        if score > best:
            best = score
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=dev))
    tabs = []
    for name, ld in [("val", va), ("test", te)]:
        P, Y = predict(model, ld, dev)
        dfp = parts[name][["image_id", "dataset", "tier"]].copy()
        dfp["y"] = Y
        for k in range(5):
            dfp[f"p{k}"] = P[:, k]
        dfp["p_ref"] = P[:, 2:].sum(1)
        dfp.to_csv(f"{a.out}/probs_{tag}_{name}.csv", index=False)
        for ds in ["eyeq", "aptos2019"]:
            sub = dfp[dfp["dataset"] == ds]
            if len(sub):
                tabs.append(tier_table(sub, f"{ds}_{name}"))
    tab = pd.concat(tabs, ignore_index=True)
    tab.insert(0, "seed", a.seed)
    tab.insert(0, "variant", a.variant)
    print("\n=== RESULTS BY DATASET AND QUALITY TIER ===")
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)
    tab.to_csv(f"{a.out}/tier_table_{tag}.csv", index=False)
    json.dump({"variant": a.variant, "seed": a.seed, "best_val_qwk": best,
               "table": tab.to_dict(orient="records")}, open(f"{a.out}/results_{tag}.json", "w"), indent=2)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
