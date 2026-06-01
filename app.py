"""
Streamlit App — Real-Time Object Detection & Tracking
======================================================
✅ Real-time video input via webcam or video file (OpenCV)
✅ Pre-trained YOLOv8n model for object detection
✅ Per-frame detection with bounding boxes
✅ DeepSORT algorithm for object tracking
✅ Labels and tracking IDs displayed in real time
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import cv2
import numpy as np
import streamlit as st
import tempfile
import time
import colorsys

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Object Detection & Tracking",
    page_icon="🎯",
    layout="wide",
)

st.title("🎯 Real-Time Object Detection & Tracking")
st.caption("YOLOv8n  ·  DeepSORT (Kalman Filter + Hungarian Algorithm)  ·  OpenCV")

IS_CLOUD = os.environ.get("HOME") == "/home/appuser"

# ── Load model and tracker (cached) ──────────────────────────────────────────
@st.cache_resource
def load_model():
    from ultralytics import YOLO
    return YOLO("yolov8n.pt")

@st.cache_resource
def load_deepsort():
    from deep_sort_realtime.deepsort_tracker import DeepSort
    return DeepSort(
        max_age=60,               # track survives 60 frames without detection
        n_init=2,                 # confirm track after 2 hits
        max_cosine_distance=0.5,  # appearance similarity threshold
        nn_budget=100,
        embedder="mobilenet",     # lightweight appearance model
        half=False,               # CPU safe
        bgr=True,                 # OpenCV BGR frames
    )

with st.spinner("⏳ Loading model..."):
    model      = load_model()
    deepsort   = load_deepsort()

st.success("✅ YOLOv8n + DeepSORT ready!", icon="✅")

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Settings")

source_type = st.sidebar.radio(
    "Video source",
    ["📁 Upload a video file", "🎥 Webcam (live)"],
)

conf_threshold = st.sidebar.slider(
    "Confidence threshold", 0.1, 0.9, 0.5, 0.05,
    help="Higher = fewer but more accurate detections"
)

show_hud = st.sidebar.checkbox("Show FPS / stats overlay", value=True)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "### 🧠 How it works\n"
    "1. **OpenCV** reads each frame\n"
    "2. **YOLOv8n** detects objects\n"
    "3. **DeepSORT** assigns track IDs\n"
    "4. Results displayed in real time\n\n"
    "---\n"
    "📁 Video upload → works on cloud\n\n"
    "🎥 Webcam → local only"
)

# ── Unique color per track ID ─────────────────────────────────────────────────
def get_color(tid: int):
    hue = (tid * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return (int(b * 255), int(g * 255), int(r * 255))

# ── Draw bounding box + label for each track ─────────────────────────────────
def draw_track(frame, x1, y1, x2, y2, tid, label, conf):
    color = get_color(tid)

    # Main bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Corner accents
    acc = min(20, (x2-x1)//4, (y2-y1)//4)
    for (sx, sy, dx, dy) in [
        (x1,y1, 1, 1),(x2,y1,-1, 1),
        (x1,y2, 1,-1),(x2,y2,-1,-1)
    ]:
        cv2.line(frame, (sx,sy), (sx+dx*acc, sy), color, 3)
        cv2.line(frame, (sx,sy), (sx, sy+dy*acc), color, 3)

    # Label badge: #ID  class  confidence
    badge = f"#{tid}  {label}  {conf:.0%}"
    font  = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), bl = cv2.getTextSize(badge, font, 0.55, 1)
    by1 = max(y1 - th - bl - 8, 0)
    ov  = frame.copy()
    cv2.rectangle(ov, (x1, by1), (x1+tw+12, y1), color, -1)
    cv2.addWeighted(ov, 0.75, frame, 0.25, 0, frame)
    cv2.putText(frame, badge, (x1+6, y1-bl-2),
                font, 0.55, (255,255,255), 1, cv2.LINE_AA)

# ── HUD: FPS / stats panel ────────────────────────────────────────────────────
def draw_hud(frame, fps, n_det, n_trk, frame_idx):
    ov = frame.copy()
    cv2.rectangle(ov, (0,0), (250,110), (10,10,10), -1)
    cv2.addWeighted(ov, 0.65, frame, 0.35, 0, frame)
    for i, (txt, col) in enumerate([
        (f"FPS       : {fps:5.1f}", (0,220,120)),
        (f"Detections: {n_det:3d}",  (0,180,255)),
        (f"Tracks    : {n_trk:3d}",  (255,180,0)),
        (f"Frame     : {frame_idx:5d}", (200,200,200)),
    ]):
        cv2.putText(frame, txt, (12, 22+i*22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)
    return frame

# ── Process one frame: YOLO detect → DeepSORT track → draw ───────────────────
def process_frame(frame, conf_thresh):

    # ── STEP 1: YOLOv8n detection (OpenCV frame input) ──────────────────────
    results  = model(frame, verbose=False)[0]
    raw_dets = []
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
        # DeepSORT input format: ([x, y, w, h], confidence, class_name)
        raw_dets.append(([x1, y1, w, h], conf, cls_name))
        det_count += 1

    # ── STEP 2: DeepSORT tracking update ────────────────────────────────────
    tracks = deepsort.update_tracks(raw_dets, frame=frame)

    # ── STEP 3: Draw bounding boxes with track IDs and labels ───────────────
    active_tracks = 0
    for trk in tracks:
        if not trk.is_confirmed():
            continue
        active_tracks += 1
        tid      = int(trk.track_id)
        x1,y1,x2,y2 = [int(v) for v in trk.to_ltrb()]
        cls_name = trk.get_det_class() or "object"
        conf     = trk.get_det_conf() or 0.0
        if conf is None:
            conf = 0.0
        draw_track(frame, x1, y1, x2, y2, tid, cls_name, conf)

    return frame, det_count, active_tracks

# ── Shared stream loop ────────────────────────────────────────────────────────
def run_stream(cap, source_label=""):
    col1, col2 = st.columns([3, 1])
    with col1:
        stframe = st.empty()
    with col2:
        st.markdown("### 📊 Live Stats")
        fps_box   = st.empty()
        det_box   = st.empty()
        trk_box   = st.empty()
        frm_box   = st.empty()

    stop     = st.button("⏹ Stop", type="primary", key=f"stop_{source_label}")
    fps_log  = []
    frame_idx = 0

    while cap.isOpened() and not stop:
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            st.info("✅ Stream ended.")
            break

        frame_idx += 1

        # Run detection + tracking + drawing
        frame, det_count, trk_count = process_frame(frame, conf_threshold)

        # FPS
        elapsed = time.perf_counter() - t0
        fps_log.append(1.0 / max(elapsed, 1e-6))
        if len(fps_log) > 30:
            fps_log.pop(0)
        avg_fps = sum(fps_log) / len(fps_log)

        # HUD overlay
        if show_hud:
            frame = draw_hud(frame, avg_fps, det_count, trk_count, frame_idx)

        # Display frame
        stframe.image(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            channels="RGB",
            use_container_width=True,
        )

        # Update stats panel
        if frame_idx % 5 == 0:
            fps_box.metric("FPS",             f"{avg_fps:.1f}")
            det_box.metric("Detections",      det_count)
            trk_box.metric("Active Tracks",   trk_count)
            frm_box.metric("Frame",           frame_idx)

    cap.release()


# ══════════════════════════════════════════════════════════════════════════════
#  VIDEO FILE MODE  —  works on Streamlit Cloud + locally
# ══════════════════════════════════════════════════════════════════════════════
if source_type == "📁 Upload a video file":
    st.info(
        "📁 Upload any `.mp4 / .avi / .mov / .mkv` file. "
        "Works on Streamlit Cloud and locally.",
        icon="✅",
    )
    uploaded = st.file_uploader("Upload a video", type=["mp4","avi","mov","mkv"])
    if uploaded:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded.read())
        tfile.flush()
        run_stream(cv2.VideoCapture(tfile.name), source_label="file")


# ══════════════════════════════════════════════════════════════════════════════
#  WEBCAM MODE  —  local only
# ══════════════════════════════════════════════════════════════════════════════
else:
    if IS_CLOUD:
        st.warning(
            "🎥 **Webcam is not available on Streamlit Cloud.**\n\n"
            "Run locally to use webcam:\n"
            "```bash\n"
            "git clone https://github.com/AbdulMajad805/CodeAlpha_RealTime_Object_Detector_-_Tacker\n"
            "cd CodeAlpha_RealTime_Object_Detector_-_Tacker\n"
            "pip install -r requirements.txt\n"
            "streamlit run app.py\n"
            "```\n"
            "Or switch to **📁 Upload a video file** above.",
            icon="⚠️",
        )
    else:
        st.info("🎥 Running locally — webcam available.", icon="✅")
        if st.button("▶ Start webcam", type="primary"):
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("❌ Cannot open webcam.")
            else:
                run_stream(cap, source_label="webcam")