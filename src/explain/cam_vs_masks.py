"""Do Grad-CAM heatmaps land on expert-marked lesions? (IDRiD segmentation set, single B0 grader, CPU)
Run from the repo root:  python src/explain/cam_vs_masks.py"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
from pipeline import SIZE, RetinaPath, overlay, to_tensor   # noqa: E402

LESIONS = {"MA": "1. Microaneurysms", "HE": "2. Haemorrhages", "EX": "3. Hard Exudates", "SE": "4. Soft Exudates"}
yy, xx = np.mgrid[:SIZE, :SIZE]
PRIOR = np.exp(-(((xx - SIZE / 2) ** 2 + (yy - SIZE / 2) ** 2) / (2 * (0.35 * SIZE) ** 2)))   # "centre" baseline


def geometry(bgr):
    """Same crop / pad / resize as pipeline.prep, as a function that can also be applied to the masks."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(g > 10)
    box = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1) if len(ys) else (0, g.shape[0], 0, g.shape[1])

    def apply(a, interp):
        a = a[box[0]:box[1], box[2]:box[3]]
        h, w = a.shape[:2]
        s = max(h, w)
        canvas = np.zeros((s, s) + a.shape[2:], dtype=a.dtype)
        canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = a
        return cv2.resize(canvas, (SIZE, SIZE), interpolation=interp)
    return apply


def load_masks(seg_root, split, name):
    out = {}
    for key, folder in LESIONS.items():
        p = seg_root / "2. All Segmentation Groundtruths" / split / folder / f"{name}_{key}.tif"
        if p.exists():
            m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if m is not None and m.max() > 0:
                out[key] = m
    return out


def pixel_auc(mask, score, retina):
    y, s = mask[retina], score[retina]
    if y.sum() == 0 or y.all():
        return np.nan
    return roc_auc_score(y, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg_root", default="data/raw/idrid/seg/A. Segmentation")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="results/tables/cam_vs_masks_b0_s42.csv")
    ap.add_argument("--fig", default="results/figures/demo_cam_vs_masks.png")
    a = ap.parse_args()
    seg_root = Path(a.seg_root)

    pipe = RetinaPath()
    rows, tiles, found = [], [], {k: 0 for k in LESIONS}
    todo = [(s, f) for s in ["a. Training Set", "b. Testing Set"]
            for f in sorted((seg_root / "1. Original Images" / s).glob("*.jpg"))][:a.limit]
    for i, (split, f) in enumerate(todo):
        masks = load_masks(seg_root, split, f.stem)
        if not masks:
            continue
        for k in masks:
            found[k] += 1
        bgr = cv2.imread(str(f))
        apply = geometry(bgr)
        rgb = cv2.cvtColor(apply(bgr, cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        retina = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) > 10
        _, cam = pipe._gradcam(to_tensor(rgb, SIZE))
        m = {k: apply(v, cv2.INTER_NEAREST) > 0 for k, v in masks.items()}
        m["ANY"] = np.any(list(m.values()), axis=0)
        peak = np.unravel_index(cam.argmax(), cam.shape)
        for k, mk in m.items():
            near = cv2.dilate(mk.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))) > 0
            rows.append({"lesion": k, "hit_exact": bool(mk[peak]), "hit_tol": bool(near[peak]),
                         "chance_tol": near[retina].mean(), "auc_cam": pixel_auc(mk, cam, retina),
                         "auc_centre": pixel_auc(mk, PRIOR, retina)})
        if len(tiles) < 4:
            t = overlay(rgb, cam).copy()
            cs, _ = cv2.findContours(m["ANY"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(t, cs, -1, (0, 255, 0), 1)
            tiles.append(t)
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(todo)} images done", flush=True)

    print("mask files found per lesion type:", found)
    df = pd.DataFrame(rows)
    out = df.groupby("lesion").agg(images=("hit_tol", "size"), hit_exact=("hit_exact", "mean"),
                                   hit_tol=("hit_tol", "mean"), chance_tol=("chance_tol", "mean"),
                                   auc_cam=("auc_cam", "mean"), auc_centre=("auc_centre", "mean")).reset_index()
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    if tiles:
        Path(a.fig).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(a.fig, cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))
        print("saved", a.fig)


if __name__ == "__main__":
    main()
