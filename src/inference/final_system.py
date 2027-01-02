"""Final deployed system: 3 ConvNeXt-Tiny graders (temperature-scaled), 3-fold quality model, calibrated thresholds.
Run from the repo root:  python src/inference/final_system.py --image <file> [--out demo.png]"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import DISCLAIMER, GRADES, MESSAGES, SIZE, TIERS, overlay, prep, to_tensor   # noqa: E402


class Grader(nn.Module):
    def __init__(self, arch):
        super().__init__()
        self.backbone = timm.create_model(arch, pretrained=False, num_classes=0)
        self.head = nn.Linear(self.backbone.num_features, 5)

    def forward(self, x):
        return self.head(self.backbone(x))


def load_sd(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def gradcam(g, x):
    """Grad-CAM on the referable-DR probability (grades 2-4)."""
    g.zero_grad()
    feats = g.backbone.forward_features(x)
    feats.retain_grad()
    probs = g.head(g.backbone.forward_head(feats)).softmax(1)
    probs[0, 2:].sum().backward()
    w = feats.grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * feats).sum(1))[0].detach().numpy()
    cam = cv2.resize(cam, (SIZE, SIZE))
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


class FinalSystem:
    def __init__(self, models_dir="models", seeds=(42, 43, 44), alpha="0.10", policy="gated",
                 thresholds="configs/thresholds_cnx3cal.json", temperature="configs/temperature_cnx3.json"):
        self.graders = []
        for s in seeds:
            g = Grader("convnext_tiny")
            g.load_state_dict(load_sd(f"{models_dir}/qc_base_s{s}_convnext_tiny.pth"))
            self.graders.append(g.eval())
        self.qs = []
        for k in range(3):
            q = timm.create_model("efficientnet_b0", pretrained=False, num_classes=3)
            q.load_state_dict(load_sd(f"{models_dir}/qfold{k}.pth"))
            self.qs.append(q.eval())
        self.T = float(json.load(open(temperature))["temperature"])
        self.th = json.load(open(thresholds))[f"alpha_{alpha}"]
        self.policy = policy

    def _decide(self, tier, p_ref):
        if tier == "Reject" and self.policy == "recapture_all":
            return "recapture"
        if p_ref < self.th[tier]:                               # would be cleared automatically
            return "recapture" if tier == "Reject" else "auto_negative"
        return "refer"

    def analyze(self, bgr, cam=True):
        rgb = cv2.cvtColor(prep(bgr), cv2.COLOR_BGR2RGB)
        _, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        rgb = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)     # same JPEG round-trip as training
        x = to_tensor(rgb, SIZE)
        with torch.no_grad():
            q = np.mean([m(to_tensor(rgb, 384)).softmax(1)[0].numpy() for m in self.qs], axis=0)
            P = np.mean([g(x).softmax(1)[0].numpy() for g in self.graders], axis=0)
        tier = TIERS[int(q.argmax())]
        Pc = softmax(np.log(np.clip(P, 1e-12, 1.0)) / self.T)                        # temperature scaling
        p_ref = float(Pc[2:].sum())
        decision = self._decide(tier, p_ref)
        heat = overlay(rgb, gradcam(self.graders[0], x)) if cam else None            # heatmap from the first grader
        note = (" Image quality is low, so a repeat image is also recommended."
                if tier == "Reject" and decision == "refer" else "")
        return {"quality": {t: float(v) for t, v in zip(TIERS, q)}, "quality_tier": tier,
                "grade_probs": {g: float(v) for g, v in zip(GRADES, Pc)}, "grade": GRADES[int(Pc.argmax())],
                "p_referable": p_ref, "decision": decision, "message": MESSAGES[decision] + note,
                "disclaimer": DISCLAIMER, "image": rgb, "heatmap": heat}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--alpha", default="0.10")
    ap.add_argument("--policy", choices=["gated", "recapture_all"], default="gated")
    ap.add_argument("--no_cam", action="store_true")
    a = ap.parse_args()
    bgr = cv2.imread(a.image)
    if bgr is None:
        raise SystemExit(f"cannot read image: {a.image}")
    res = FinalSystem(alpha=a.alpha, policy=a.policy).analyze(bgr, cam=not a.no_cam)
    if a.out and res["heatmap"] is not None:
        cv2.imwrite(a.out, cv2.cvtColor(np.hstack([res["image"], res["heatmap"]]), cv2.COLOR_RGB2BGR))
    print(json.dumps({k: v for k, v in res.items() if k not in ("image", "heatmap")}, indent=2))


if __name__ == "__main__":
    main()
