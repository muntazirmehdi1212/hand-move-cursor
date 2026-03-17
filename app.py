"""
AI Hand Gesture Cursor Controller
Streamlit + streamlit-webrtc | Deploy FREE on Streamlit Cloud
No API key needed!
"""

import os
import time
import urllib.request
from collections import deque

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

import mediapipe as mp
from mediapipe import Image, ImageFormat
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="AI Hand Gesture Controller",
    page_icon="🖐",
    layout="wide",
)

# ── Download model ───────────────────────────────────────────
MODEL_PATH = "/tmp/hand_landmarker.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading MediaPipe model (first time only)..."):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    return HandLandmarker.create_from_options(options)

# ── Constants ────────────────────────────────────────────────
SCREEN_W        = 1920
SCREEN_H        = 1080
PINCH_THRESHOLD = 0.055
SMOOTH_FRAMES   = 6
CLICK_COOLDOWN  = 0.45
SCROLL_SCALE    = 900

GESTURE_COLORS = {
    "move":   (34,  197,  94),
    "click":  (59,  130, 246),
    "drag":   (249, 115,  22),
    "scroll": (168,  85, 247),
    "none":   (148, 163, 184),
}
GESTURE_LABELS = {
    "move": "☝ MOVE", "click": "👌 CLICK",
    "drag": "✊ DRAG", "scroll": "🖐 SCROLL", "none": "— WAITING",
}

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(0,17),(17,18),(18,19),(19,20),
]

# ── Gesture logic ────────────────────────────────────────────
def _euclidean(a, b):
    return np.hypot(a.x - b.x, a.y - b.y)

def _finger_up(lm, tip, pip):
    return lm[tip].y < lm[pip].y

def classify_gesture(lm):
    idx = _finger_up(lm, 8,  6)
    mid = _finger_up(lm, 12, 10)
    rng = _finger_up(lm, 16, 14)
    pnk = _finger_up(lm, 20, 18)
    pinch = _euclidean(lm[4], lm[8])
    n_up = sum([idx, mid, rng, pnk])
    if pinch < PINCH_THRESHOLD: return "click"
    if n_up == 4:               return "scroll"
    if idx and n_up == 1:       return "move"
    if n_up == 0:               return "drag"
    return "none"

def map_screen(nx, ny, margin=0.14):
    nx = float(np.clip((nx - margin) / (1 - 2*margin), 0, 1))
    ny = float(np.clip((ny - margin) / (1 - 2*margin), 0, 1))
    return int(nx * SCREEN_W), int(ny * SCREEN_H)

def draw_skeleton(frame, landmarks):
    h, w = frame.shape[:2]
    pts = [(int(l.x * w), int(l.y * h)) for l in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (100, 220, 100), 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(pts):
        r = 5 if i in (4, 8, 12, 16, 20) else 3
        cv2.circle(frame, (x, y), r, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), r, (50, 200, 50), 1, cv2.LINE_AA)

def annotate(frame, gesture, sx, sy, fps):
    color = GESTURE_COLORS[gesture]
    label = GESTURE_LABELS[gesture]
    h, w  = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 70), (10, 10, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    cv2.putText(frame, label,
                (14, 32), cv2.FONT_HERSHEY_DUPLEX, 0.85, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"Virtual cursor: ({sx:4d}, {sy:4d})",
                (14, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:.0f} FPS",
                (w-80, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100,230,100), 1, cv2.LINE_AA)

    dot_x = int(sx / SCREEN_W * w)
    dot_y = int(sy / SCREEN_H * h)
    cv2.circle(frame, (dot_x, dot_y), 16, color, 2, cv2.LINE_AA)
    cv2.circle(frame, (dot_x, dot_y),  5, color, -1, cv2.LINE_AA)
    return frame


# ── Video processor ──────────────────────────────────────────
class GestureProcessor(VideoProcessorBase):
    def __init__(self):
        self.detector     = load_model()
        self.active       = True
        self.x_buf        = deque(maxlen=SMOOTH_FRAMES)
        self.y_buf        = deque(maxlen=SMOOTH_FRAMES)
        self.last_click   = 0.0
        self.prev_norm_y  = None
        self._fps_t       = time.time()
        self._fps_n       = 0
        self.fps          = 0.0

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        h, w = img.shape[:2]

        # FPS
        self._fps_n += 1
        if time.time() - self._fps_t >= 1.0:
            self.fps    = self._fps_n
            self._fps_n = 0
            self._fps_t = time.time()

        if not self.active:
            cv2.putText(img, "PAUSED — toggle to activate",
                        (w//2-180, h//2), cv2.FONT_HERSHEY_DUPLEX,
                        0.8, (80,80,100), 2, cv2.LINE_AA)
            return av.VideoFrame.from_ndarray(img, format="bgr24")

        # Inference
        rgb    = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_img = Image(image_format=ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(mp_img)

        gesture = "none"
        sx = sy = 0

        if result.hand_landmarks:
            lm      = result.hand_landmarks[0]
            gesture = classify_gesture(lm)
            tip     = lm[8]

            # Smooth coords
            rx, ry = map_screen(tip.x, tip.y)
            self.x_buf.append(rx); self.y_buf.append(ry)
            sx = int(np.mean(self.x_buf))
            sy = int(np.mean(self.y_buf))

            draw_skeleton(img, lm)
            self.prev_norm_y = tip.y
        else:
            self.prev_norm_y = None

        img = annotate(img, gesture, sx, sy, self.fps)
        return av.VideoFrame.from_ndarray(img, format="bgr24")


# ════════════════════════════════════════════════════════════
#  STREAMLIT UI
# ════════════════════════════════════════════════════════════

st.markdown("""
<div style="text-align:center;padding:20px 0 10px">
  <h1 style="background:linear-gradient(90deg,#818cf8,#c084fc);
             -webkit-background-clip:text;-webkit-text-fill-color:transparent;
             font-size:2rem;font-weight:700;margin:0">
    🖐 AI Hand Gesture Cursor Controller
  </h1>
  <p style="color:#94a3b8;margin-top:8px">
    Control your cursor with hand gestures — no mouse, no API key needed.
  </p>
</div>
""", unsafe_allow_html=True)

col_cam, col_info = st.columns([3, 1])

with col_cam:
    ctx = webrtc_streamer(
        key="gesture",
        video_processor_factory=GestureProcessor,
        rtc_configuration=RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
        ),
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

with col_info:
    st.markdown("### ⚙️ Controls")
    active = st.toggle("Enable Gesture Control", value=True)
    if ctx.video_processor:
        ctx.video_processor.active = active

    st.markdown("---")
    st.markdown("### 📖 Gesture Guide")
    st.markdown("""
| Gesture | Action |
|---|---|
| ☝️ Index up | Move cursor |
| 👌 Pinch | Click |
| ✊ Fist | Drag |
| 🖐 Open palm | Scroll |
    """)

    st.markdown("---")
    st.markdown("### 💡 Tips")
    st.markdown("""
- Good lighting = better accuracy
- Keep hand 25–60 cm away
- Move slowly for precision
- Index finger up = move mode
    """)

    st.markdown("---")
    st.markdown("### 📐 How It Works")
    st.markdown("""
1. Webcam captures your hand
2. MediaPipe detects 21 landmarks
3. Gesture classifier reads fingers
4. Virtual cursor moves on screen
    """)
