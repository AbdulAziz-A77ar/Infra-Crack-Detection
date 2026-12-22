"""Make a one-page PDF inspection report."""
from datetime import datetime
from fpdf import FPDF
from PIL import Image


def make_report(original_rgb, marked_rgb, m, location="", structure="", element=""):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, "Crack Inspection Report", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.set_font("Helvetica", size=11)
    pdf.cell(0, 8, f"Date: {datetime.now():%d %b %Y, %H:%M}    Location: {location or '-'}",
             new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Structure: {structure or '-'}    Element: {element or '-'}",
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    # two images side by side
    y = pdf.get_y()
    pdf.image(Image.fromarray(original_rgb), x=10, y=y, w=90)
    pdf.image(Image.fromarray(marked_rgb), x=110, y=y, w=90)
    img_h = 90 * original_rgb.shape[0] / original_rgb.shape[1]
    pdf.set_y(y + img_h + 2)
    pdf.cell(95, 6, "Original image", align="C")
    pdf.cell(95, 6, "Detected cracks", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # measurement table
    rows = [
        ("Number of cracks", m["crack_count"]),
        ("Crack area", f'{m["area_percent"]} % of image'),
        ("Total crack length", f'{m.get("length_mm", m["length_px"])} {"mm" if "length_mm" in m else "px"}'),
        ("Maximum crack width", f'{m.get("max_width_mm", m["max_width_px"])} {"mm" if "max_width_mm" in m else "px"}'),
        ("Severity", m["severity"]),
    ]
    pdf.set_font("Helvetica", size=11)
    for k, v in rows:
        pdf.cell(70, 8, k, border=1)
        pdf.cell(0, 8, str(v), border=1, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 11)
    pdf.multi_cell(0, 7, "Recommended action: " + m["action"])
    pdf.ln(2)
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(0, 5, "Generated automatically by the AI Crack Detection System. "
                         "Results support, but do not replace, inspection by a qualified engineer.")
    return bytes(pdf.output())
