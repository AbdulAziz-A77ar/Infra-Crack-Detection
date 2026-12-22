"""Drone support: tiled detection for big drone photos, and frame-by-frame scanning of drone videos."""
import cv2
import numpy as np


def detect_tiled(model, img_rgb, conf=0.25, tile=640, overlap=0.2):
    """Cut a large drone photo (e.g. 4000x3000) into 640 px tiles so thin cracks stay visible.
    Returns a full-size crack mask and a marked copy of the image."""
    h, w = img_rgb.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    step = int(tile * (1 - overlap))
    ys = list(range(0, max(h - tile, 0) + 1, step)) or [0]
    xs = list(range(0, max(w - tile, 0) + 1, step)) or [0]
    if ys[-1] + tile < h:
        ys.append(h - tile)                       # cover the bottom edge
    if xs[-1] + tile < w:
        xs.append(w - tile)                       # cover the right edge
    for y in ys:
        for x in xs:
            crop = img_rgb[y:y + tile, x:x + tile]
            res = model.predict(crop, conf=conf, verbose=False)[0]
            if res.masks is None:
                continue
            for poly in res.masks.xy:
                if len(poly):
                    pts = (poly + [x, y]).astype(np.int32)   # tile -> full-image coordinates
                    cv2.fillPoly(mask, [pts], 1)
    marked = img_rgb.copy()
    marked[mask > 0] = (0.4 * marked[mask > 0] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(marked, contours, -1, (255, 0, 0), max(2, w // 800))
    return mask, marked


def scan_video(video_path, detect_fn, every_sec=1.0, progress=None):
    """Check one frame every `every_sec` seconds of a drone video.
    detect_fn(frame_rgb) -> (mask, marked). Returns a list of frames that contain cracks."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    gap = max(1, int(fps * every_sec))
    found, i = [], 0
    while True:
        ok = cap.grab()                            # grab is fast; decode only the frames we check
        if not ok:
            break
        if i % gap == 0:
            ok, frame = cap.retrieve()
            if ok:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mask, marked = detect_fn(rgb)
                if mask.any():
                    found.append({"time_s": round(i / fps, 1), "frame": rgb, "mask": mask, "marked": marked})
            if progress:
                progress(min(i / total, 1.0))
        i += 1
    cap.release()
    return found
