"""AI Crack Detection System - Streamlit web app.  Run: streamlit run app.py"""
import os
import tempfile
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

from drone import detect_tiled, scan_video
from report import make_report
from severity import CRITICAL, STRUCTURES, measure_cracks

HISTORY = "history.csv"
COLORS = {"None": "green", "Low": "green", "Medium": "orange", "High": "red"}

st.set_page_config(page_title="AI Crack Detection", page_icon="🧱", layout="wide")


@st.cache_resource
def load_model():
    return YOLO("best.pt")


def detect(model, img_rgb, conf):
    res = model.predict(img_rgb, conf=conf, verbose=False)[0]
    h, w = img_rgb.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    if res.masks is not None:
        for poly in res.masks.xy:          # polygons already in original image size
            if len(poly):
                cv2.fillPoly(mask, [poly.astype(np.int32)], 1)
    marked = res.plot()[:, :, ::-1]       # BGR -> RGB
    return mask, np.ascontiguousarray(marked)


def show_result(img, mask, marked, name):
    """Show images, severity, measurements; save to history; offer the PDF."""
    m = measure_cracks(mask, mm_per_px or None, structure)
    c1, c2 = st.columns(2)
    c1.image(img, caption="Original")
    c2.image(marked, caption="Detected cracks")

    st.markdown(f"### Severity: :{COLORS[m['severity']]}[{m['severity']}]")
    st.info(m["action"])
    k = st.columns(4)
    k[0].metric("Cracks", m["crack_count"])
    k[1].metric("Area", f"{m['area_percent']} %")
    unit = "mm" if mm_per_px else "px"
    k[2].metric("Length", f"{m.get('length_mm', m['length_px'])} {unit}")
    k[3].metric("Max width", f"{m.get('max_width_mm', m['max_width_px'])} {unit}")

    row = {"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "structure": structure, "element": element,
           "location": location, "file": name, **m}
    if st.session_state.get("last_saved") != name + str(m):
        pd.DataFrame([row]).to_csv(HISTORY, mode="a", index=False, header=not os.path.exists(HISTORY))
        st.session_state["last_saved"] = name + str(m)

    st.download_button("📄 Download PDF report", make_report(img, marked, m, location, structure, element),
                       file_name="crack_report.pdf", mime="application/pdf")


page = st.sidebar.radio("Menu", ["Inspect", "Drone inspection", "History", "About"])
conf = st.sidebar.slider("Detection confidence", 0.05, 0.9, 0.25, 0.05)
mm_per_px = st.sidebar.number_input("Scale (mm per pixel, 0 = unknown)", 0.0, 10.0, 0.0, 0.01)
structure = st.sidebar.selectbox("Structure type", list(STRUCTURES))
element = st.sidebar.selectbox("Part of the structure", STRUCTURES[structure])
location = st.sidebar.text_input("Location / structure name")
if structure in CRITICAL:
    st.sidebar.warning("Critical structure: severity is graded one level stricter.")

if page == "Inspect":
    st.title("🧱 AI Infrastructure Crack Detection")
    src = st.radio("Image source", ["Upload photo", "Use camera"], horizontal=True)
    file = st.file_uploader("Photo of a wall, road or bridge", ["jpg", "jpeg", "png"]) \
        if src == "Upload photo" else st.camera_input("Take a photo")

    if file:
        img = np.array(Image.open(file).convert("RGB"))
        with st.spinner("Detecting cracks..."):
            mask, marked = detect(load_model(), img, conf)
        show_result(img, mask, marked, getattr(file, "name", "camera"))

elif page == "Drone inspection":
    st.title("🚁 Drone Inspection")
    mode = st.radio("Drone data", ["Drone photo (high resolution)", "Drone video"], horizontal=True)

    if mode.startswith("Drone photo"):
        file = st.file_uploader("Photo taken by the drone", ["jpg", "jpeg", "png"])
        if file:
            img = np.array(Image.open(file).convert("RGB"))
            st.caption(f"Image size: {img.shape[1]} x {img.shape[0]} px. "
                       "It is cut into 640 px tiles so thin cracks are not lost.")
            with st.spinner("Scanning tiles..."):
                mask, marked = detect_tiled(load_model(), img, conf)
            show_result(img, mask, marked, file.name)

    else:
        file = st.file_uploader("Video from the drone", ["mp4", "mov", "avi"])
        every = st.slider("Check one frame every ... seconds", 0.5, 5.0, 1.0, 0.5)
        if file and st.button("Scan video"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(file.read())
            bar = st.progress(0.0, "Scanning video...")
            model = load_model()
            found = scan_video(tmp.name, lambda f: detect(model, f, conf), every,
                               lambda p: bar.progress(p, "Scanning video..."))
            os.remove(tmp.name)
            bar.empty()
            for f in found:
                f["m"] = measure_cracks(f["mask"], mm_per_px or None, structure)
            st.session_state["found"] = found

        found = st.session_state.get("found")
        if found is not None:
            if not found:
                st.success("No cracks found in this video.")
            else:
                st.warning(f"Cracks found in {len(found)} checked frames.")
                order = {"High": 0, "Medium": 1, "Low": 2, "None": 3}
                found.sort(key=lambda f: (order[f["m"]["severity"]], -f["m"]["area_percent"]))
                st.dataframe(pd.DataFrame([{"time in video (s)": f["time_s"], "severity": f["m"]["severity"],
                                            "area %": f["m"]["area_percent"], "cracks": f["m"]["crack_count"]}
                                           for f in found]))
                cols = st.columns(3)
                for c, f in zip(cols, found[:3]):
                    c.image(f["marked"], caption=f"{f['time_s']} s - {f['m']['severity']}")
                pick = st.selectbox("Open a frame for the full report",
                                    range(len(found)), format_func=lambda i: f"{found[i]['time_s']} s")
                f = found[pick]
                show_result(f["frame"], f["mask"], f["marked"], f"{file.name if file else 'video'} @ {f['time_s']}s")

elif page == "History":
    st.title("Inspection history")
    if os.path.exists(HISTORY):
        df = pd.read_csv(HISTORY)
        st.dataframe(df)
        st.bar_chart(df["severity"].value_counts())
        if "structure" in df:
            st.subheader("Inspections by structure type")
            st.bar_chart(df["structure"].value_counts())
    else:
        st.write("No inspections yet.")

else:
    st.title("About this project")
    st.write("Detects and measures cracks in concrete, walls, roads and bridges, from phone "
             "photos or drone photos and videos, using a YOLO26 "
             "segmentation model trained on the Ultralytics Crack Segmentation dataset "
             "(4,029 images). Built with Python, OpenCV and Streamlit.")
    st.subheader("Infrastructure covered")
    st.write("Buildings, roads and pavements, bridges and flyovers, water tanks, dams and canals, "
             "tunnels and culverts, retaining walls and heritage masonry: any concrete, asphalt "
             "or masonry surface a camera or drone can see.")
    st.subheader("Not covered")
    st.write("Cracks inside the material (needs ultrasonic or X-ray testing), underwater parts, "
             "steel corrosion and weld cracks, and buried pipes. Severity levels are project rules, "
             "not an official code; a qualified engineer must confirm every result.")
