"""PDF screening report (ReportLab)."""
import io
from datetime import datetime
from xml.sax.saxutils import escape

import cv2
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

LABEL = {"auto_negative": "NO REFERRAL NEEDED (automated result)",
         "refer": "REFER FOR EXPERT REVIEW", "recapture": "RECAPTURE THE IMAGE"}


def _img(rgb, w_cm):
    _, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return Image(io.BytesIO(buf.tobytes()), width=w_cm * cm, height=w_cm * cm)


def _table(header, rows, widths=None):
    t = Table([header] + rows, colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                           ("GRID", (0, 0), (-1, -1), 0.4, colors.grey)]))
    return t


def build_report(res, patient_id="", alpha="0.10", policy="gated"):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm)
    s = getSampleStyleSheet()
    pid = escape(patient_id) if patient_id else "not provided"
    cap = s["BodyText"]
    el = [Paragraph("RetinaPath AI: Diabetic Retinopathy Screening Report", s["Title"]),
          Paragraph(f"Date: {datetime.now():%Y-%m-%d %H:%M} | Patient / image ID: {pid}", s["Normal"]),
          Spacer(1, 0.4 * cm),
          Paragraph(f"<b>Recommendation: {LABEL[res['decision']]}</b>", s["Heading2"]),
          Paragraph(escape(res["message"]), s["Normal"]), Spacer(1, 0.4 * cm),
          Table([[_img(res["image"], 8), _img(res["heatmap"], 8)],
                 [Paragraph("Preprocessed image", cap),
                  Paragraph("Grad-CAM: regions that influenced the referable-DR score", cap)]]),
          Spacer(1, 0.4 * cm), Paragraph("Image quality", s["Heading3"]),
          _table(["Tier", "Probability"], [[k, f"{v:.1%}"] for k, v in res["quality"].items()], [4 * cm, 4 * cm]),
          Paragraph(f"Assessed tier: <b>{res['quality_tier']}</b>", s["Normal"]), Spacer(1, 0.3 * cm),
          Paragraph("DR grading", s["Heading3"]),
          _table(["Grade", "Probability"], [[k, f"{v:.1%}"] for k, v in res["grade_probs"].items()], [4 * cm, 4 * cm]),
          Paragraph(f"Most likely grade: <b>{res['grade']}</b>. Probability of referable DR "
                    f"(moderate or worse): <b>{res['p_referable']:.1%}</b>.", s["Normal"]),
          Spacer(1, 0.3 * cm)]
    if res["quality_tier"] == "Reject":
        el.append(Paragraph("Note: image quality is low. The grade and heatmap are shown for transparency "
                            "only and are not reliable.", s["Normal"]))
    el += [Paragraph("Method and limits", s["Heading3"]),
           Paragraph(f"An ensemble of three ConvNeXt-Tiny DR graders (temperature-scaled probabilities) and three image-quality models, trained on EyeQ and APTOS 2019. "
                     f"Automatic clearing uses a threshold calibrated on validation data for a target miss rate "
                     f"of {alpha} (90% confidence); poor-quality policy: {policy}. Heatmaps are coarse and show "
                     f"model attention, not lesion outlines. Performance on other cameras and populations has "
                     f"not been established.", s["Normal"]),
           Spacer(1, 0.3 * cm), Paragraph(f"<i>{escape(res['disclaimer'])}</i>", s["Normal"])]
    doc.build(el)
    return buf.getvalue()
