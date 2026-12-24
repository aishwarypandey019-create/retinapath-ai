"""Predict image quality (Good / Usable / Reject) for images listed in the metadata table."""
import argparse

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import timm
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

CLASSES = ["Good", "Usable", "Reject"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Imgs(Dataset):
    def __init__(self, paths, size):
        self.paths = paths
        self.tf = A.Compose([A.Resize(size, size), A.Normalize(MEAN, STD), ToTensorV2()])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(self.paths[i]), cv2.COLOR_BGR2RGB)
        return self.tf(image=img)["image"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="+", default=["aptos2019"])
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--img", type=int, default=384)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(a.meta)
    df = df[df["dataset"].isin(a.datasets)].reset_index(drop=True)
    model = timm.create_model(a.arch, pretrained=False, num_classes=3)
    model.load_state_dict(torch.load(a.weights, map_location="cpu"))
    model.to(dev).eval()

    loader = DataLoader(Imgs(df["path"].tolist(), a.img), batch_size=a.bs, num_workers=a.workers)
    P = []
    with torch.no_grad():
        for x in loader:
            with torch.autocast(device_type=dev, enabled=(dev == "cuda")):
                p = model(x.to(dev)).float().softmax(1)
            P.append(p.cpu().numpy())
    P = np.concatenate(P)

    out = df[["image_id", "dataset", "split"]].copy()
    out[["p_good", "p_usable", "p_reject"]] = P
    out["quality_pred"] = [CLASSES[i] for i in P.argmax(1)]
    out.to_csv(a.out, index=False)
    print(out.groupby(["dataset", "quality_pred"]).size())
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
