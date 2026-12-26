"""Inference pipeline: fundus image -> quality, DR grade, referral decision, Grad-CAM heatmap (CPU)."""
import argparse
import json

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn

TIERS = ["Good", "Usable", "Reject"]
GRADES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
SIZE = 512
MESSAGES = {
    "auto_negative": "No referable diabetic retinopathy detected by the automated analysis. "
                     "Continue routine screening per local guidelines.",
    "refer": "Possible referable diabetic retinopathy. Refer for expert review.",
    "recapture": "Image quality is too low for a reliable automated result. Please recapture the image.",
}
DISCLAIMER = "Decision-support research prototype. Not a medical device and not a diagnosis."


def prep(img):
    """Crop black borders, pad to square, resize (same as src/data/extract_eyeq.py)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(g > 10)
    if len(ys) > 0:
        img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = img.shape[:2]
    s = max(h, w)
    canvas = np.zeros((s, s, 3), dtype=img.dtype)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return cv2.resize(canvas, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def to_tensor(rgb, size):
    if rgb.shape[0] != size:
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)


def overlay(rgb, cam):
    hm = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(rgb, 0.6, cv2.cvtColor(hm, cv2.COLOR_BGR2RGB), 0.4, 0)


class Grader(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
        self.head = nn.Linear(self.backbone.num_features, 5)

    def forward(self, x):
        return self.head(self.backbone(x))


class RetinaPath:
    def __init__(self, models_dir="models", thresholds="configs/thresholds_base_s42.json",
                 alpha="0.10", policy="gated"):
        self.q = timm.create_model("efficientnet_b0", pretrained=False, num_classes=3)
        self.q.load_state_dict(torch.load(f"{models_dir}/quality_efficientnet_b0.pth",
                                          map_location="cpu", weights_only=True))
        self.g = Grader()
        self.g.load_state_dict(torch.load(f"{models_dir}/qc_base_s42.pth",
                                          map_location="cpu", weights_only=True))
        self.q.eval()
        self.g.eval()
        self.th = json.load(open(thresholds))[f"alpha_{alpha}"]
        self.policy = policy

    def _decide(self, tier, p_ref):
        if tier == "Reject" and self.policy == "recapture_all":
            return "recapture"
        if p_ref < self.th[tier]:                        # would be cleared automatically
            return "recapture" if tier == "Reject" else "auto_negative"
        return "refer"

    def _gradcam(self, x):
        """Grad-CAM on the referable-DR probability (sum of grades 2-4)."""
        self.g.zero_grad()
        feats = self.g.backbone.forward_features(x)
        feats.retain_grad()
        probs = self.g.head(self.g.backbone.forward_head(feats)).softmax(1)
        probs[0, 2:].sum().backward()
        w = feats.grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * feats).sum(1))[0].detach().numpy()
        cam = cv2.resize(cam, (SIZE, SIZE))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return probs.detach()[0].numpy(), cam

    def analyze(self, bgr, cam=True):
        rgb = cv2.cvtColor(prep(bgr), cv2.COLOR_BGR2RGB)
        _, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        rgb = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)   # same JPEG round-trip as training
        with torch.no_grad():
            q = self.q(to_tensor(rgb, 384)).softmax(1)[0].numpy()
        tier = TIERS[int(q.argmax())]
        x = to_tensor(rgb, SIZE)
        if cam:
            probs, heat = self._gradcam(x)
        else:
            with torch.no_grad():
                probs = self.g(x).softmax(1)[0].numpy()
            heat = None
        p_ref = float(probs[2:].sum())
        decision = self._decide(tier, p_ref)
        return {"quality": {t: float(v) for t, v in zip(TIERS, q)}, "quality_tier": tier,
                "grade_probs": {g: float(v) for g, v in zip(GRADES, probs)},
                "grade": GRADES[int(probs.argmax())], "p_referable": p_ref,
                "decision": decision,
                "message": MESSAGES[decision] + (" Image quality is low, so a repeat image is also recommended."
                                                 if tier == "Reject" and decision == "refer" else ""),
                "disclaimer": DISCLAIMER,
                "image": rgb, "heatmap": None if heat is None else overlay(rgb, heat)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default=None, help="save preprocessed image | Grad-CAM overlay as one PNG")
    ap.add_argument("--alpha", default="0.10")
    ap.add_argument("--policy", choices=["gated", "recapture_all"], default="gated")
    a = ap.parse_args()

    bgr = cv2.imread(a.image)
    if bgr is None:
        raise SystemExit(f"cannot read image: {a.image}")
    res = RetinaPath(alpha=a.alpha, policy=a.policy).analyze(bgr)
    if a.out:
        both = np.hstack([res["image"], res["heatmap"]])
        cv2.imwrite(a.out, cv2.cvtColor(both, cv2.COLOR_RGB2BGR))
    print(json.dumps({k: v for k, v in res.items() if k not in ("image", "heatmap")}, indent=2))


if __name__ == "__main__":
    main()
