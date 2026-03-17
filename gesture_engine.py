"""
gesture_engine.py
Uses MediaPipe Tasks API (0.10.30+) — no mp.solutions needed.
No pyautogui, no DISPLAY. Works on HuggingFace Spaces.
"""

import os
import time
import urllib.request
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
from mediapipe import Image, ImageFormat
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
    drawing_utils,
    drawing_styles,
)

# ── Download hand landmark model at startup ──────────────────
MODEL_PATH = "/tmp/hand_landmarker.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

if not os.path.exists(MODEL_PATH):
    print("Downloading MediaPipe hand model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model downloaded.")

# ── Build detector ───────────────────────────────────────────
_options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.72,
    min_hand_presence_confidence=0.65,
    min_tracking_confidence=0.65,
)
hands_model = HandLandmarker.create_from_options(_options)

# ── Constants ────────────────────────────────────────────────
SMOOTH_FRAMES   = 6
CLICK_COOLDOWN  = 0.45
PINCH_THRESHOLD = 0.055
SCROLL_SCALE    = 900
SCREEN_W        = 1920
SCREEN_H        = 1080

# ── State ────────────────────────────────────────────────────
_x_history:   deque = deque(maxlen=SMOOTH_FRAMES)
_y_history:   deque = deque(maxlen=SMOOTH_FRAMES)
_last_click:  float = 0.0
_is_dragging: bool  = False

GESTURE_COLORS = {
    "move":   (34,  197,  94),
    "click":  (59,  130, 246),
    "drag":   (249, 115,  22),
    "scroll": (168,  85, 247),
    "none":   (148, 163, 184),
}
GESTURE_LABELS = {
    "move": "MOVE", "click": "CLICK",
    "drag": "DRAG", "scroll": "SCROLL", "none": "WAITING",
}


# ── Helpers ──────────────────────────────────────────────────

def _euclidean(a, b) -> float:
    return np.hypot(a.x - b.x, a.y - b.y)

def _finger_extended(lm, tip, pip) -> bool:
    return lm[tip].y < lm[pip].y

def _smooth(rx, ry):
    _x_history.append(rx)
    _y_history.append(ry)
    return int(np.mean(_x_history)), int(np.mean(_y_history))

def map_to_screen(nx, ny, margin=0.14):
    nx = float(np.clip((nx - margin) / (1 - 2 * margin), 0, 1))
    ny = float(np.clip((ny - margin) / (1 - 2 * margin), 0, 1))
    return int(nx * SCREEN_W), int(ny * SCREEN_H)


# ── Classifier ───────────────────────────────────────────────

def classify_gesture(landmarks) -> str:
    """landmarks = list of NormalizedLandmark from Tasks API result"""
    lm     = landmarks
    idx_up = _finger_extended(lm, 8,  6)
    mid_up = _finger_extended(lm, 12, 10)
    rng_up = _finger_extended(lm, 16, 14)
    pnk_up = _finger_extended(lm, 20, 18)
    pinch  = _euclidean(lm[4], lm[8])
    n_up   = sum([idx_up, mid_up, rng_up, pnk_up])

    if pinch < PINCH_THRESHOLD: return "click"
    if n_up == 4:               return "scroll"
    if idx_up and n_up == 1:    return "move"
    if n_up == 0:               return "drag"
    return "none"


# ── Processor ────────────────────────────────────────────────

def apply_gesture(gesture, index_tip, frame_w, frame_h, prev_norm_y):
    global _last_click, _is_dragging
    sx, sy = map_to_screen(index_tip.x, index_tip.y)
    sx, sy = _smooth(sx, sy)
    now    = time.time()
    action_info = ""

    if gesture == "click" and now - _last_click > CLICK_COOLDOWN:
        _last_click = now
        action_info = "CLICKED"
    elif gesture == "drag":
        _is_dragging = True
        action_info  = "DRAGGING"
    elif gesture == "scroll" and prev_norm_y is not None:
        delta       = int((prev_norm_y - index_tip.y) * SCROLL_SCALE)
        action_info = f"SCROLL {'+' if delta>0 else ''}{delta}"
    else:
        _is_dragging = False

    return sx, sy, GESTURE_LABELS[gesture], GESTURE_COLORS[gesture], action_info


# ── Annotation ───────────────────────────────────────────────

def annotate_frame(frame, detection_result, gesture, sx, sy,
                   label, color, fps, action_info=""):
    """Draw landmarks using Tasks API drawing utils."""
    if detection_result and detection_result.hand_landmarks:
        from mediapipe.framework.formats import landmark_pb2
        for hand_lm in detection_result.hand_landmarks:
            # Convert to proto for drawing
            proto = landmark_pb2.NormalizedLandmarkList()
            proto.landmark.extend([
                landmark_pb2.NormalizedLandmark(x=l.x, y=l.y, z=l.z)
                for l in hand_lm
            ])
            drawing_utils.draw_landmarks(
                frame, proto,
                mp.solutions.hands.HAND_CONNECTIONS
                if hasattr(mp, 'solutions') else
                [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
                 (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),
                 (15,16),(13,17),(0,17),(17,18),(18,19),(19,20)],
            )

    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 72), (12, 12, 22), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.putText(frame, label,
                (16, 32), cv2.FONT_HERSHEY_DUPLEX, 0.8, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"Cursor: ({sx}, {sy})  {action_info}",
                (16, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:.0f} FPS",
                (w - 80, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (100, 220, 100), 1, cv2.LINE_AA)
    dot_x = int(sx / SCREEN_W * w)
    dot_y = int(sy / SCREEN_H * h)
    cv2.circle(frame, (dot_x, dot_y), 14, color, 2, cv2.LINE_AA)
    cv2.circle(frame, (dot_x, dot_y),  4, color, -1, cv2.LINE_AA)
    return frame
