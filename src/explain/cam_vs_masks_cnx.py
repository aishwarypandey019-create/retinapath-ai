"""Grad-CAM vs IDRiD lesion masks for the ConvNeXt grader (seed 42). Run from the repo root."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
import cam_vs_masks as cm            # noqa: E402
import final_system as fs            # noqa: E402


class ConvNeXtCam:
    def __init__(self):
        self.g = fs.Grader("convnext_tiny")
        self.g.load_state_dict(fs.load_sd("models/qc_base_s42_convnext_tiny.pth"))
        self.g.eval()

    def _gradcam(self, x):
        return None, fs.gradcam(self.g, x)


if __name__ == "__main__":
    if "--out" not in sys.argv:
        sys.argv += ["--out", "results/tables/cam_vs_masks_cnx_s42.csv"]
    if "--fig" not in sys.argv:
        sys.argv += ["--fig", "results/figures/demo_cam_vs_masks_cnx.png"]
    cm.RetinaPath = ConvNeXtCam
    cm.main()
