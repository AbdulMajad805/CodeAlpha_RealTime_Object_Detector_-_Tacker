"""
Streamlit App — Real-Time Object Detection & Tracking
YOLOv8n + DeepSORT Tracker + OpenCV
Run locally  : streamlit run app.py
Deployed on  : Streamlit Cloud (video upload only)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import cv2
import numpy as np
import streamlit as st
import tempfile
import time

from utils.draw import draw_bounding_boxes, draw_info_panel

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Object Detection & Tracking",
    page_icon="🎯",
    layout="wide",
)

st.title("🎯 Real-Time Object Detection & Tracking")
st.caption("YOLOv8n  ·  DeepSORT Tracker (Kalman + Appearance Model)  ·  OpenCV")

# ── Detect if running on Streamlit Cloud ─────────────────────────────────────
IS_CLOUD = os.environ.get("STREAMLIT_SHARING_MODE") == "streamlit_sharing" \
           or os.environ.get("HOME") == "/home/appuser"

# ── Load model once (cached) ──────────────────────────────────────────────────
@st.cache_resource
def load_model():
    from ultralytics import YOLO
    return YOLO("yolov8n.pt")

@st.cache_resource
def load_tracker(max_age):
    from deep_sort_realtime.deepsort_tracker import DeepSort
    return DeepSort(
        max_age=max_age,
        n_init=1,
        max_cosine_distance=0.4,
        nn_budget=100,
        embedder="mobilenet",
        half=False,           # FP32 for cloud CPU compatibility
        bgr=True,
    )

with st.spinner("⏳ Loading YOLOv8n model — please wait..."):
    model = load_model()

st.success("Model ready!", icon="✅")

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Settings")

source_type = st.sidebar.radio(
    "Video source",
    ["📁 Upload a video file", "🎥 Webcam (live)"],
)

conf_threshold = st.sidebar.slider(
    "Confidence threshold", 0.1, 0.9, 0.4, 0.05
)

max_age = st.sidebar.slider(
    "Track max age (frames)", 5, 60, 30, 5
)

show_hud = st.sidebar.checkbox("Show FPS / stats overlay", value=True)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**How to use:**\n"
    "1. Choose source\n"
    "2. Adjust settings\n"
    "3. Upload video or start webcam\n"
    "4. Press Stop to end\n\n"
    "---\n"
    "**ℹ️ Deployment note:**\n\n"
    "📁 Video upload — works everywhere\n\n"
    "🎥 Webcam — local only"
)


# ── Core: process one frame ───────────────────────────────────────────────────
def process_frame(frame, tracker, conf_thresh):
    results = model(frame, verbose=False)[0]

    raw_dets  = []
    det_count = 0

    for box in results.boxes:
        conf = float(box.conf[0])
        if conf < conf_thresh:
            continue
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cls_id   = int(box.cls[0])
        cls_name = model.names.get(cls_id, "object")
        w = x2 - x1
        h = y2 - y1
        raw_dets.append(([x1, y1, w, h], conf, cls_name))
        det_count += 1

    tracks = tracker.update_tracks(raw_dets, frame=frame)

    track_array  = []
    track_labels = {}

    for trk in tracks:
        if not trk.is_confirmed():
            continue
        tid      = trk.track_id
        ltrb     = trk.to_ltrb()
        x1, y1, x2, y2 = ltrb
        cls_name = trk.get_det_class() or "object"
        track_array.append([x1, y1, x2, y2, float(tid)])
        track_labels[int(tid)] = cls_name

    tracks_np = (
        np.array(track_array, dtype=float).reshape(-1, 5)
        if track_array else np.empty((0, 5))
    )
    return tracks_np, track_labels, det_count


# ── Shared stream loop ────────────────────────────────────────────────────────
def run_stream(cap, source_label=""):
    tracker = load_tracker(max_age)

    col1, col2 = st.columns([3, 1])
    with col1:
        stframe = st.empty()
    with col2:
        st.markdown("### 📊 Live stats")
        fps_box   = st.empty()
        det_box   = st.empty()
        track_box = st.empty()
        frame_box = st.empty()

    stop = st.button("⏹ Stop", type="primary", key=f"stop_{source_label}")

    fps_log, frame_idx = [], 0

    while cap.isOpened() and not stop:
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            st.info("✅ Video finished.")
            break

        frame_idx += 1
        tracks_np, track_labels, det_count = process_frame(
            frame, tracker, conf_threshold
        )
        frame = draw_bounding_boxes(frame, tracks_np, track_labels)

        elapsed = time.perf_counter() - t0
        fps_log.append(1.0 / max(elapsed, 1e-6))
        if len(fps_log) > 30:
            fps_log.pop(0)
        avg_fps = sum(fps_log) / len(fps_log)

        if show_hud:
            frame = draw_info_panel(
                frame, fps=avg_fps,
                num_detections=det_count,
                num_tracks=len(tracks_np),
                frame_idx=frame_idx,
            )

        stframe.image(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            channels="RGB",
            use_container_width=True,
        )

        if frame_idx % 5 == 0:
            fps_box.metric("FPS",             f"{avg_fps:.1f}")
            det_box.metric("Detections",      det_count)
            track_box.metric("Active tracks", len(tracks_np))
            frame_box.metric("Frame",         frame_idx)

    cap.release()


# ══════════════════════════════════════════════════════════════════════════════
#  VIDEO FILE MODE
# ══════════════════════════════════════════════════════════════════════════════
if source_type == "📁 Upload a video file":
    st.info(
        "📁 **Video upload works on Streamlit Cloud and locally.**  "
        "Upload any `.mp4 / .avi / .mov / .mkv` file below.",
        icon="✅",
    )
    uploaded = st.file_uploader(
        "Upload a video", type=["mp4", "avi", "mov", "mkv"]
    )
    if uploaded:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded.read())
        tfile.flush()
        cap = cv2.VideoCapture(tfile.name)
        run_stream(cap, source_label="file")


# ══════════════════════════════════════════════════════════════════════════════
#  WEBCAM MODE
# ══════════════════════════════════════════════════════════════════════════════
else:
    if IS_CLOUD:
        # ── Running on Streamlit Cloud — webcam not available ──────────────
        st.warning(
            "🎥 **Webcam is not available on Streamlit Cloud.**\n\n"
            "The app is running on a remote server which has no access "
            "to your physical webcam.\n\n"
            "**To use webcam:** clone the repo and run locally:\n"
            "```bash\n"
            "git clone https://github.com/YOUR_USERNAME/YOUR_REPO\n"
            "cd YOUR_REPO\n"
            "pip install -r requirements.txt\n"
            "streamlit run app.py\n"
            "```\n\n"
            "Or switch to **📁 Upload a video file** above — it works here!",
            icon="⚠️",
        )
    else:
        # ── Running locally — webcam works ────────────────────────────────
        st.info(
            "🎥 **Webcam mode — running locally.**  "
            "Click Start to begin.",
            icon="✅",
        )
        if st.button("▶ Start webcam", type="primary"):
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error(
                    "❌ Cannot open webcam. "
                    "Make sure it is connected and not used by another app."
                )
            else:
                run_stream(cap, source_label="webcam")