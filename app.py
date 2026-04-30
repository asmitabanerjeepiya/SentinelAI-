"""
SentinelAI — Smart Surveillance System with Incident Explanation
-----------------------------------------------------------------
Streamlit + OpenCV + Ultralytics YOLOv8 + Ollama (local, free LLM).
No cv2.imshow — frames are shown with st.image only.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np
import requests
import streamlit as st
from ultralytics import YOLO


# =============================================================================
# YOLO — COCO person class only (id = 0)
# =============================================================================
@st.cache_resource
def load_yolo(weights: str = "yolov8n.pt") -> YOLO:
    """Load YOLOv8n; weights download automatically on first use."""
    return YOLO(weights)


def detect_persons(
    frame: np.ndarray,
    model: YOLO,
    conf: float,
) -> list[tuple[int, int, int, int, float]]:
    """Return list of (px1, py1, px2, py2, confidence) for class person only."""
    res = model.predict(frame, classes=[0], conf=conf, verbose=False)
    out: list[tuple[int, int, int, int, float]] = []
    if not res or res[0].boxes is None or len(res[0].boxes) == 0:
        return out
    for b in res[0].boxes:
        x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().tolist()
        cf = float(b.conf[0].cpu().numpy())
        out.append((int(x1), int(y1), int(x2), int(y2), cf))
    return out


def is_intrusion(
    px1: int, py1: int, px2: int, py2: int, x1: int, y1: int, x2: int, y2: int
) -> bool:
    """Restricted zone: person bbox fully inside rectangle (per specification)."""
    return px1 > x1 and py1 > y1 and px2 < x2 and py2 < y2


def annotate_frame(
    frame: np.ndarray,
    dets: list[tuple[int, int, int, int, float]],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> tuple[np.ndarray, bool]:
    """Draw zone + boxes; intrusion boxes use a different color."""
    img = frame.copy()
    # Spec: red rectangle for restricted zone
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)

    any_inside = False
    for px1, py1, px2, py2, score in dets:
        inside = is_intrusion(px1, py1, px2, py2, x1, y1, x2, y2)
        if inside:
            any_inside = True
            color = (0, 165, 255)  # BGR orange — intrusion highlight
        else:
            color = (0, 255, 0)
        cv2.rectangle(img, (px1, py1), (px2, py2), color, 2)
        cv2.putText(
            img,
            f"person {score:.2f}",
            (px1, max(py1 - 6, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return img, any_inside


# =============================================================================
# Ollama — JSON incident log → human-readable report (no paid APIs)
# =============================================================================
def generate_report_from_ollama(
    incidents: list[dict[str, Any]],
    model_name: str,
    host: str = "http://127.0.0.1:11434",
) -> str:
    """Input: incident log (JSON-serializable). Output: short natural-language report."""
    if not incidents:
        return "No suspicious incidents detected"

    prompt = (
        "Write a concise security incident summary (2–4 sentences) for operators. "
        "Use only facts from the JSON below.\n\n"
        f"{json.dumps(incidents, indent=2)}"
    )
    try:
        r = requests.post(
            f"{host.rstrip('/')}/api/generate",
            json={"model": model_name, "prompt": prompt, "stream": False},
            timeout=120,
        )
        r.raise_for_status()
        text = (r.json().get("response") or "").strip()
        return text or "(Empty response from Ollama.)"
    except requests.exceptions.ConnectionError:
        return (
            "Ollama is not reachable. Install from https://ollama.com and run "
            "`ollama serve`, then `ollama pull " + model_name + "`."
        )
    except requests.exceptions.RequestException as e:
        return f"Ollama request failed: {e}"


# =============================================================================
# Session helpers
# =============================================================================
def ss_init() -> None:
    defaults = {
        "cap": None,
        "tmp_path": None,
        "upload_sig": None,
        "frame_i": 0,
        "frame_w": 640,
        "frame_h": 480,
        "incidents": [],
        "zone_start_frame": None,
        "prev_intrusion": False,
        "loiter_logged_visit": False,
        "ai_text": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def close_video() -> None:
    cap = st.session_state.get("cap")
    if cap is not None:
        try:
            cap.release()
        except Exception:
            pass
        st.session_state.cap = None
    p = st.session_state.get("tmp_path")
    if p and os.path.isfile(p):
        try:
            os.remove(p)
        except OSError:
            pass
    st.session_state.tmp_path = None


def main() -> None:
    st.set_page_config(page_title="SentinelAI", page_icon="🛡️", layout="wide")
    ss_init()

    st.title("🛡️ SentinelAI — Smart Surveillance System")
    st.caption("Incident explanation • YOLOv8 • Restricted zone • Ollama")

    # ----- Sidebar (order: upload → confidence → loitering → zone → model) -----
    st.sidebar.header("Controls")
    up = st.sidebar.file_uploader(
        "Upload video",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        help="Local file only; processed with OpenCV (MP4, AVI, etc.).",
    )
    conf = st.sidebar.slider(
        "Detection confidence",
        0.05,
        0.95,
        0.35,
        0.05,
        help="Higher = stricter detection (fewer boxes, higher confidence required).",
    )
    loitering_threshold = st.sidebar.slider(
        "Loitering Threshold (sec)",
        5,
        60,
        20,
        help="Time inside the zone (video time) before a loitering event is logged.",
    )

    ollama_model = st.sidebar.selectbox(
        "Ollama model (optional)",
        ["llama3.2:3b", "mistral", "llama3.2"],
        index=0,
        help="Must be installed locally, e.g. ollama pull llama3.2:3b",
    )

    fw = max(int(st.session_state.frame_w), 1)
    fh = max(int(st.session_state.frame_h), 1)
    st.sidebar.markdown("**Restricted zone**")
    x1 = st.sidebar.slider(
        "x1 (Left)",
        0,
        fw,
        min(100, fw),
        help="Left boundary of the restricted rectangle.",
    )
    y1 = st.sidebar.slider(
        "y1 (Top)",
        0,
        fh,
        min(100, fh),
        help="Top boundary.",
    )
    x2 = st.sidebar.slider(
        "x2 (Right)",
        0,
        fw,
        min(600, fw),
        help="Right boundary.",
    )
    y2 = st.sidebar.slider(
        "y2 (Bottom)",
        0,
        fh,
        min(400, fh),
        help="Bottom boundary.",
    )

    autoplay = st.sidebar.checkbox(
        "Auto-advance frames (real-time playback)",
        value=True,
        help="Uncheck to pause and use the frame slider in the main area.",
    )

    with st.expander("📘 Guidelines & How to Use"):
        st.markdown(
            """
### Input source
Upload a video from the sidebar. Frames are read with **OpenCV** and displayed in the main area (no separate desktop window).

### YOLO model
**YOLOv8** (`yolov8n.pt`, COCO-pretrained) detects **people only** (class id **0**).

### Detection confidence
**Higher** = stricter: the model must be more confident before drawing a person box.

### Loitering threshold
Seconds of **continuous presence** inside the restricted zone (video time) before a **loitering** incident is recorded.

### Restricted zone (important)
- **x1, y1** and **x2, y2** define the red rectangle corners.
- Sliders use the **current frame width and height** so values stay in range.
- The box updates as the video plays or when you move sliders.

### How to use sliders
Adjust sliders while playback runs; align the red box with a door, corridor, or sensitive area.

### Quick test tip
Set the zone to cover most of the frame to verify detections and alerts quickly.
            """
        )

    # ----- Load uploaded video -----
    if up is None:
        if st.session_state.get("cap") is not None:
            close_video()
            st.session_state.upload_sig = None
        st.info("Upload a video file to begin.")
        st.subheader("🤖 AI Incident Report")
        st.write("No suspicious incidents detected")
        return

    blob = up.getvalue()
    sig = hash(blob)
    if st.session_state.upload_sig != sig:
        close_video()
        st.session_state.upload_sig = sig
        ext = os.path.splitext(up.name)[1] or ".mp4"
        fd, path = tempfile.mkstemp(suffix=ext)
        os.close(fd)
        with open(path, "wb") as f:
            f.write(blob)
        st.session_state.tmp_path = path
        st.session_state.cap = cv2.VideoCapture(path)
        st.session_state.frame_i = 0
        st.session_state.incidents = []
        st.session_state.zone_start_frame = None
        st.session_state.prev_intrusion = False
        st.session_state.loiter_logged_visit = False
        st.session_state.ai_text = None
        c = st.session_state.cap
        if c.isOpened():
            ok, fr = c.read()
            if ok and fr is not None:
                st.session_state.frame_h, st.session_state.frame_w = fr.shape[:2]
            c.set(cv2.CAP_PROP_POS_FRAMES, 0)

    cap = st.session_state.cap
    if not cap or not cap.isOpened():
        st.error("Could not open video.")
        return

    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0

    main_left, main_right = st.columns([3, 1])
    with main_right:
        if not autoplay and n_frames > 0:
            st.session_state.frame_i = st.slider(
                "Frame index",
                0,
                max(n_frames - 1, 0),
                min(st.session_state.frame_i, max(n_frames - 1, 0)),
            )
        st.metric("Frame", f"{st.session_state.frame_i + 1} / {max(n_frames, 1)}")
        st.caption(f"Video ~{fps:.1f} FPS")

    cap.set(cv2.CAP_PROP_POS_FRAMES, st.session_state.frame_i)
    ok, frame = cap.read()
    if not ok or frame is None:
        st.warning("End of stream; restarting from frame 0.")
        st.session_state.frame_i = 0
        st.rerun()

    h, w = frame.shape[:2]
    st.session_state.frame_w = w
    st.session_state.frame_h = h

    # Clamp sliders to frame (in case dimensions changed)
    x1 = int(np.clip(x1, 0, w - 1))
    y1 = int(np.clip(y1, 0, h - 1))
    x2 = int(np.clip(x2, 0, w - 1))
    y2 = int(np.clip(y2, 0, h - 1))

    model = load_yolo("yolov8n.pt")
    dets = detect_persons(frame, model, conf)
    vis, intrusion_now = annotate_frame(frame, dets, x1, y1, x2, y2)

    # ----- Loitering: simple timer using video frame index (no multi-ID tracking) -----
    cur = st.session_state.frame_i
    if intrusion_now:
        if st.session_state.zone_start_frame is None:
            st.session_state.zone_start_frame = cur
        elif cur < st.session_state.zone_start_frame:
            st.session_state.zone_start_frame = cur
        t_sec = (cur - st.session_state.zone_start_frame) / max(fps, 1e-6)
        if t_sec >= loitering_threshold and not st.session_state.loiter_logged_visit:
            st.session_state.loiter_logged_visit = True
            st.session_state.incidents.append(
                {
                    "event": "loitering",
                    "time": datetime.now(timezone.utc).isoformat(),
                    "duration": round(float(t_sec), 1),
                }
            )
    else:
        st.session_state.zone_start_frame = None
        st.session_state.loiter_logged_visit = False

    # Intrusion edge (log once per entry)
    if intrusion_now and not st.session_state.prev_intrusion:
        st.session_state.incidents.append(
            {
                "event": "intrusion",
                "time": datetime.now(timezone.utc).isoformat(),
                "duration": 0.0,
            }
        )
    st.session_state.prev_intrusion = intrusion_now

    rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)

    # ----- Main: video (st.image), alerts, log, AI report -----
    with main_left:
        st.subheader("🎥 Video")
        st.image(rgb, use_container_width=True)

    st.subheader("🚨 Real-time alerts")
    if intrusion_now:
        st.warning("Person entered restricted zone")
        dur = 0.0
        if st.session_state.zone_start_frame is not None:
            dur = (cur - st.session_state.zone_start_frame) / max(fps, 1e-6)
        if dur >= loitering_threshold:
            st.error("Loitering detected")
    else:
        st.success("No intrusion on this frame.")

    st.subheader("📊 Incident Log")
    if st.session_state.incidents:
        st.json(st.session_state.incidents)
    else:
        st.caption("No incidents logged yet.")

    st.subheader("🤖 AI Incident Report")
    if st.session_state.incidents:
        if st.button("Generate report (Ollama)"):
            with st.spinner("Calling Ollama…"):
                st.session_state.ai_text = generate_report_from_ollama(
                    st.session_state.incidents, ollama_model
                )
        if st.session_state.ai_text:
            st.markdown(st.session_state.ai_text)
        else:
            st.caption("Click **Generate report (Ollama)** to create a summary.")
    else:
        st.write("No suspicious incidents detected")

    if autoplay and n_frames > 0:
        st.session_state.frame_i = (st.session_state.frame_i + 1) % n_frames
        time.sleep(min(1.0 / max(fps, 1.0), 0.12))
        st.rerun()


if __name__ == "__main__":
    main()
