# 🎯 Real-Time Object Detection & Tracking

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple)
![DeepSORT](https://img.shields.io/badge/Tracker-DeepSORT-green)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red?logo=streamlit)
![OpenCV](https://img.shields.io/badge/Video-OpenCV-blue?logo=opencv)
![License](https://img.shields.io/badge/License-MIT-yellow)

A real-time object detection and tracking web app built with **YOLOv8**, **DeepSORT**, and **Streamlit**.

---

## 🚀 Live Demo

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://YOUR-APP-URL.streamlit.app)

> **Note:** Webcam mode is only available when running locally.
> Video file upload works on the live demo.

---

## ✨ Features

- 🎥 **Real-time webcam** detection and tracking *(local only)*
- 📁 **Video file upload** — works on cloud and locally
- 🤖 **YOLOv8n** — detects 80 object classes (COCO dataset)
- 🔁 **DeepSORT** — appearance-based tracking with persistent IDs
- 🎨 **Unique color per track ID** using golden-ratio HSV
- 📊 **Live stats** — FPS, detections, active tracks, frame count
- ⚙️ **Adjustable settings** — confidence threshold, track max age

---

## 🖥️ Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/AbdulMajad805/CodeAlpha_RealTime_Object_Detector_-_Tacker
cd CodeAlpha_RealTime_Object_Detector_-_Tacker

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

Open your browser at `http://localhost:8501`

---

## 📁 Project Structure

```
object-detection-tracking/
├── app.py                  ← Streamlit app (entry point)
├── requirements.txt        ← Python dependencies
├── packages.txt            ← System dependencies (for Streamlit Cloud)
├── .gitignore
├── README.md
├── tracker/
│   ├── __init__.py
│   └── sort_tracker.py     ← SORT algorithm (Kalman + Hungarian)
└── utils/
    ├── __init__.py
    ├── draw.py             ← Bounding boxes + HUD drawing
    └── colors.py           ← Per-track unique colors
```

---

## 🧠 How It Works

```
Webcam / Video file
        │
        ▼
   YOLOv8n model
   (80 COCO classes)
        │
        ▼
   DeepSORT Tracker
   (Kalman filter + Appearance model)
        │
        ▼
   Draw bounding boxes
   Labels + Track IDs
        │
        ▼
   Streamlit display
```

---

## ⚙️ Tech Stack

| Component | Library |
|---|---|
| Object Detection | Ultralytics YOLOv8n |
| Object Tracking | DeepSORT (deep-sort-realtime) |
| Video Processing | OpenCV |
| Web UI | Streamlit |
| Kalman Filter | filterpy |
| Assignment | scipy (Hungarian algorithm) |

---

## 🌐 Deploy on Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app**
4. Select your repo → `app.py`
5. Click **Deploy**

Streamlit Cloud reads `requirements.txt` and `packages.txt` automatically.

---

## 👨‍💻 Author

Built as part of a **CodeAlpha Internship** project.

---

## 📄 License

MIT License — free to use and modify.