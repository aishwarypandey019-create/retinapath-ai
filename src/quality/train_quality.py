"""Train the retinal image-quality model (Good / Usable / Reject) on EyeQ."""
import argparse, json, os, time

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

CLASSES = ["Good", "Usable", "Reject"]
C2I = {c: i for i, c in enumerate(CLASSES)}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def make_tf(size, train):
    # No blur / brightness / noise augmentation: those would change the quality label itself.
    aug = [A.Resize(size, size)]
    if train:
        aug += [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5),
                A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, p=0.5)]
    aug += [A.Normalize(MEAN, STD), ToTensorV2()]
    return A.Compose(aug)


class EyeQ(Dataset):
    def __init__(self, df, tf):
        self.paths = df["path"].tolist()
        self.y = df["quality_label"].map(C2I).tolist()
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--epochs", type=int, default=8)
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

    df = pd.read_csv(a.meta)
    df = df[df["dataset"] == "eyeq"]
    parts = {s: df[df["split"] == s] for s in ["train", "val", "test"]}
    if a.limit:
        parts = {s: d.sample(min(len(d), a.limit), random_state=0) for s, d in parts.items()}

    def loader(s, train):
        return DataLoader(EyeQ(parts[s], make_tf(a.img, train)), batch_size=a.bs, shuffle=train,
                          num_workers=a.workers, pin_memory=(dev == "cuda"), drop_last=train)

    tr, va, te = loader("train", True), loader("val", False), loader("test", False)

    model = timm.create_model(a.arch, pretrained=True, num_classes=3).to(dev)
    counts = parts["train"]["quality_label"].map(C2I).value_counts().sort_index().values
    w = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(tr))
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))

    best, best_path = -1.0, f"{a.out}/quality_{a.arch}.pth"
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
        acc = (P.argmax(1) == Y).mean()
        print(f"epoch {ep + 1}/{a.epochs} loss {tot / n:.4f} val_acc {acc:.4f} val_macroF1 {f1:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=dev))
    res = {"best_val_macro_f1": best}
    for name, ld, d in [("val", va, parts["val"]), ("test", te, parts["test"])]:
        P, Y = predict(model, ld, dev)
        pred = P.argmax(1)
        print(f"\n=== {name.upper()} ===")
        print(classification_report(Y, pred, target_names=CLASSES, digits=4))
        cm = confusion_matrix(Y, pred)
        print("confusion matrix (rows = true, cols = predicted):\n", cm, flush=True)
        res[name] = {"accuracy": float((pred == Y).mean()),
                     "macro_f1": float(f1_score(Y, pred, average="macro")),
                     "confusion_matrix": cm.tolist()}
        out = pd.DataFrame(P, columns=[f"p_{c.lower()}" for c in CLASSES])
        out.insert(0, "image_id", d["image_id"].values)
        out["true"] = [CLASSES[i] for i in Y]
        out.to_csv(f"{a.out}/quality_probs_{name}.csv", index=False)
    json.dump(res, open(f"{a.out}/quality_results.json", "w"), indent=2)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
