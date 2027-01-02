"""RetinaPath AI web app. Run from the repo root:  streamlit run app/streamlit_app.py"""
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)                                    # models/ and configs/ are found relative to the repo root
sys.path.insert(0, str(ROOT / "src" / "inference"))
from final_system import FinalSystem              # noqa: E402
from pipeline import DISCLAIMER, RetinaPath       # noqa: E402
from report import build_report                   # noqa: E402

st.set_page_config(page_title="RetinaPath AI", page_icon="👁️", layout="wide")


@st.cache_resource
def load(alpha, policy):
    try:
        return FinalSystem(alpha=alpha, policy=policy), "ConvNeXt-Tiny ensemble (3 graders) + 3-fold quality model"
    except FileNotFoundError:
        return RetinaPath(alpha=alpha, policy=policy), "single EfficientNet-B0 (fallback: some model files are missing)"


st.title("RetinaPath AI")
st.caption("Quality-aware diabetic retinopathy screening support")
st.warning(DISCLAIMER)

with st.sidebar:
    alpha = st.selectbox("Target miss rate for automatic clearing", ["0.10", "0.05"],
                         help="Lower = safer, but more cases are sent for review.")
    policy = st.radio("Poor-quality images", ["gated", "recapture_all"],
                      format_func=lambda p: {"gated": "Recapture unless clearly referable",
                                             "recapture_all": "Always recapture"}[p])
    pid = st.text_input("Patient / image ID (optional)")
    st.caption("Images are processed in memory and are not stored.")

file = st.file_uploader("Upload a fundus photograph", type=["jpg", "jpeg", "png"])
if file:
    bgr = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        st.error("Could not read this image file.")
        st.stop()
    with st.spinner("Analysing (the first run loads the models)..."):
        system, system_name = load(alpha, policy)
        res = system.analyze(bgr)

    {"auto_negative": st.success, "refer": st.error, "recapture": st.warning}[res["decision"]](res["message"])
    c1, c2 = st.columns(2)
    c1.image(res["image"], caption="Preprocessed image")
    c2.image(res["heatmap"], caption="Grad-CAM (one of the graders): regions that influenced the referable-DR score")
    if res["quality_tier"] == "Reject":
        st.info("Image quality is low: the grade and heatmap are shown for transparency only.")

    a, b = st.columns(2)
    a.subheader("Image quality")
    a.metric("Assessed tier", res["quality_tier"])
    a.bar_chart(pd.Series(res["quality"]))
    b.subheader("DR grade")
    b.metric("Most likely grade", res["grade"])
    b.metric("Referable DR probability", f"{res['p_referable']:.1%}")
    b.bar_chart(pd.Series(res["grade_probs"]))
    st.caption(f"Model: {system_name}")

    st.download_button("Download PDF report", build_report(res, pid, alpha, policy),
                       file_name=f"retinapath_report_{datetime.now():%Y%m%d_%H%M%S}.pdf",
                       mime="application/pdf")
else:
    st.info("Upload a fundus image (JPG or PNG) to begin.")
