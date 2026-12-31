"""Run 6 DR graders (3 B0 + 3 ConvNeXt) and the 3 quality-fold models on the external datasets (Kaggle GPU).
Writes probs_ext_<model>.csv (gradable images only; columns image_id,dataset,tier,y,p0..p4,p_ref)
and quality_ext.csv (all images, including DDR ungradable ones)."""
import argparse
import glob
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from train_baseline import tier_table                       # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
TIERS = ["Good", "Usable", "Reject"]


def find(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not hits:
        raise SystemExit(f"not found under /kaggle/input: {pattern}")
    return hits[0]


def tens(rgb, size):
    if rgb.shape[0] != size:
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class Ext(Dataset):
    def __init__(self, df, root):
        self.files = [str(Path(root) / f) for f in df["file"]]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        rgb = cv2.cvtColor(cv2.imread(self.files[i]), cv2.COLOR_BGR2RGB)
        return tens(rgb, 512), tens(rgb, 384)


class Grader(nn.Module):
    def __init__(self, arch):
        super().__init__()
        self.backbone = timm.create_model(arch, pretrained=False, num_classes=0)
        self.head = nn.Linear(self.backbone.num_features, 5)

    def forward(self, x):
        return self.head(self.backbone(x))


def load_grader(arch, path, dev):
    m = Grader(arch)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.to(dev).eval()


def load_quality(path, dev):
    m = timm.create_model("efficientnet_b0", pretrained=False, num_classes=3)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.to(dev).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print("device:", dev, flush=True)

    labels = Path(find("labels.csv"))
    df = pd.read_csv(labels).head(a.limit).reset_index(drop=True)
    print(df.groupby("dataset").size().to_dict(), flush=True)

    graders = {}
    for s in (42, 43, 44):
        graders[f"b0_s{s}"] = load_grader("efficientnet_b0", find(f"qc_base_s{s}.pth"), dev)
        graders[f"cnx_s{s}"] = load_grader("convnext_tiny", find(f"qc_base_s{s}_convnext_tiny.pth"), dev)
    qs = [load_quality(find(f"qfold{k}.pth"), dev) for k in range(3)]
    print("loaded", len(graders), "graders and", len(qs), "quality models", flush=True)

    loader = DataLoader(Ext(df, labels.parent), batch_size=a.bs, shuffle=False, num_workers=a.workers)
    P = {k: [] for k in graders}
    Q = []
    with torch.no_grad():
        for i, (x512, x384) in enumerate(loader):
            x512, x384 = x512.to(dev, non_blocking=True), x384.to(dev, non_blocking=True)
            for k, m in graders.items():
                P[k].append(m(x512).float().softmax(1).cpu().numpy())
            Q.append(np.mean([q(x384).float().softmax(1).cpu().numpy() for q in qs], axis=0))
            if (i + 1) % 20 == 0:
                print(f"{(i + 1) * a.bs}/{len(df)} images", flush=True)

    Q = np.concatenate(Q)
    qdf = df[["image_id", "dataset", "y"]].copy()
    qdf[["p_good", "p_usable", "p_reject"]] = Q
    qdf["tier"] = np.array(TIERS)[Q.argmax(1)]
    qdf.to_csv(out / "quality_ext.csv", index=False)
    ok = (df["y"] <= 4).values                                  # y == 5 is DDR "ungradable": quality file only
    for k, plist in P.items():
        Pk = np.concatenate(plist)
        d = qdf[["image_id", "dataset", "tier", "y"]].copy()
        for j in range(5):
            d[f"p{j}"] = Pk[:, j]
        d["p_ref"] = Pk[:, 2:].sum(1)
        d[ok].to_csv(out / f"probs_ext_{k}.csv", index=False)
        if k in ("b0_s42", "cnx_s42"):
            for ds in sorted(d["dataset"].unique()):
                sub = d[ok & (d["dataset"] == ds).values]
                if len(sub):
                    print(f"\n{k}", tier_table(sub, ds).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
