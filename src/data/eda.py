"""Exploratory analysis. Usage: python src/data/eda.py --meta <csv> --figs <dir>"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--meta", default="data/metadata/metadata.csv")
ap.add_argument("--figs", default="results/figures")
a = ap.parse_args()

df = pd.read_csv(a.meta)
fig_dir = Path(a.figs); fig_dir.mkdir(parents=True, exist_ok=True)
G = {0: "No DR", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Proliferative"}

counts = df.groupby(["dataset", "dr_grade"]).size().unstack(fill_value=0)
print(counts)
counts.T.plot(kind="bar", figsize=(7, 4))
plt.xticks(range(5), [G[i] for i in range(5)], rotation=20)
plt.ylabel("Images"); plt.title("DR grade distribution"); plt.tight_layout()
plt.savefig(fig_dir / "grade_distribution.png", dpi=150); plt.close()

fig, axes = plt.subplots(5, 4, figsize=(10, 12))
for g in range(5):
    sub = df[df["dr_grade"] == g]
    for j, (_, r) in enumerate(sub.sample(min(4, len(sub)), random_state=0).iterrows()):
        axes[g, j].imshow(cv2.cvtColor(cv2.imread(r["path"]), cv2.COLOR_BGR2RGB))
        axes[g, j].axis("off")
        if j == 0:
            axes[g, j].set_title(G[g], loc="left", fontsize=10)
plt.tight_layout(); plt.savefig(fig_dir / "sample_grid.png", dpi=120); plt.close()

rows = []
for name, sub in df.groupby("dataset"):
    for p in sub.sample(min(200, len(sub)), random_state=0)["path"]:
        h, w = cv2.imread(p).shape[:2]
        rows.append({"dataset": name, "h": h, "w": w})
print(pd.DataFrame(rows).groupby("dataset").describe().T)
print("Figures saved to", fig_dir)
