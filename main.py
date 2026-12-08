TEAMMATE_PHONE = "201016350868"  # <--- PUT TEAMMATE NUMBER HERE
# Format: international, digits only, no "+" or "00".
# Egypt example: 0101 234 5678  ->  "201012345678"

# ================================================================================
#  Smart Driver Drowsiness Detection & Emergency Pull-Over System
#  main.py  -  Python 3.11 + OpenCV + MediaPipe 0.10.21 + PySerial
# ================================================================================
#  Left  panel : inside the car (driver = live face) + small camera view
#  Right panel : 2.5D road. Car cruises at 100 km/h; on Stage 3 it brakes to
#                0 km/h and steers onto the right shoulder. A circular live
#                driver avatar (top-right) glows Green / Orange / Red.
#
#  Stages sent to Arduino ('0'..'3'):
#    DEMO 5s  timer : Stage 1 @ 1.5 s | Stage 2 @ 3.0 s | Stage 3 @ 5.0 s  (default)
#    FULL 10s timer : Stage 1 @ 3.0 s | Stage 2 @ 6.0 s | Stage 3 @ 10.0 s
#  "Drowsy" = eyes closed (EAR < calibrated threshold) OR head tilted
#             (|pitch - calibrated pitch| > HEAD_DROP_DEG).
#
#  Keys (work with English AND Arabic keyboard layouts) + clickable buttons:
#    R / ق  reset              T / ف  quick test (Stage 1->2->3 in 3 s)
#    M / ة  122 call SIM/LIVE  G / ل  open GPS map
#    C / ؤ  re-calibrate       Q / ض / ESC  quit
#    W / ص  WhatsApp alert SIM/REAL      F / ب  timer DEMO 5s / FULL 10s
#    D / ي  demo of all features         V / ر  voice ON/OFF
#
#  Extra features: yawn detection, early fatigue warning, distraction (looking
#  away / no face), voice alerts, alarm sounds, seat + steering wheel vibration,
#  warning to nearby cars, delayed emergency call after pull-over.
# ================================================================================

import base64
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from datetime import datetime
from urllib.parse import quote, urlencode
import urllib.request

import cv2
import numpy as np

try:
    import winsound
except ImportError:
    winsound = None

try:
    import mediapipe as mp
    _ = mp.solutions.face_mesh          # removed in MediaPipe >= 0.10.30
except (ImportError, AttributeError):
    sys.exit("[FATAL] Need MediaPipe 0.10.21 with mp.solutions.\n"
             "        Run:  pip install -r requirements.txt   (on Python 3.11)")

try:
    import serial
    from serial.tools import list_ports
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False


# =============================================================================
#  CONFIGURATION
# =============================================================================
APP_TITLE = "Smart Driver Drowsiness Detection & Emergency Pull-Over System"
CAMERA_INDEX = 0
PANEL_W, PANEL_H = 640, 480
STATUS_H = 140

BAUD_RATE = 9600
MANUAL_PORT = None                    # e.g. "COM5" to skip auto-detect

TIMER_PROFILES = (("DEMO 5s", (1.5, 3.0, 5.0)),
                  ("FULL 10s", (3.0, 6.0, 10.0)))
DEFAULT_TIMER = 0                     # 0 = DEMO 5s
QUICK_TEST_S = 3.0                    # QUICK TEST runs Stage 1->2->3 in this time

EYES_OPEN_RESET_S = 0.5
HEAD_DROP_DEG = 20.0
CALIBRATION_S = 2.5
EAR_THRESHOLD_RATIO = 0.70
EAR_THRESHOLD_MIN, EAR_THRESHOLD_MAX = 0.15, 0.28
EAR_SMOOTHING = 0.5

CRUISE_KMH = 100.0
GAUGE_MAX_KMH = 140.0
BRAKE_DECEL = 4.5                     # m/s^2 -> 100 to 0 in ~6.2 s
SHOULDER_X = 3.3
LANE_CHANGE_S = 4.5

EMERGENCY_NUMBER = "122"
ALLOW_LIVE_CALL = False               # safety lock for exhibitions
GPS_LAT, GPS_LON = 30.3065, 31.7415
GPS_URL = f"https://maps.google.com/?q={GPS_LAT},{GPS_LON}"
PLACEHOLDER_PHONE = "201000000000"
LOG_FILE = "emergency_log.txt"

# MediaPipe Face Mesh landmark indices
RIGHT_EYE = [33, 160, 158, 133, 153, 144]           # EAR points p1..p6
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
IRIS_CENTERS = [468, 473]
CHIN = 152
POSE_IDS = [1, 152, 263, 33, 291, 61]
MODEL_3D = np.array([                 # x right, y DOWN, z away from camera (mm)
    [0.0, 0.0, 0.0],                  # nose tip
    [0.0, 330.0, 65.0],               # chin
    [225.0, -170.0, 135.0],           # left eye outer corner
    [-225.0, -170.0, 135.0],          # right eye outer corner
    [150.0, 150.0, 125.0],            # left mouth corner
    [-150.0, 150.0, 125.0],           # right mouth corner
], dtype=np.float64)

# Colours (BGR)
WHITE, BLACK = (255, 255, 255), (0, 0, 0)
GREEN, YELLOW, ORANGE, RED = (90, 215, 70), (0, 205, 255), (0, 140, 255), (50, 50, 235)
CYAN, GREY, DARK = (255, 210, 40), (160, 160, 165), (28, 28, 32)
WA_GREEN = (102, 211, 37)
STAGE_COLOURS = {0: GREEN, 1: YELLOW, 2: ORANGE, 3: RED}
STAGE_NAMES = {0: "NORMAL - DRIVER AWAKE", 1: "STAGE 1 - DROWSY",
               2: "STAGE 2 - WARNING", 3: "STAGE 3 - EMERGENCY"}
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_B = cv2.FONT_HERSHEY_DUPLEX


# =============================================================================
#  KEYBOARD: English + Arabic layouts
# =============================================================================
KEY_ACTIONS = "rtmgcqwfdv"
ARABIC_TO_LATIN = {"ق": "r", "ف": "t", "ة": "m", "ل": "g", "ؤ": "c", "ض": "q", "ص": "w", "ب": "f", "ي": "d", "ر": "v"}


def _build_keymap():
    km = {27: "q"}                                        # ESC
    for ch in KEY_ACTIONS:
        km[ord(ch)] = ch
        km[ord(ch.upper())] = ch
    for ar, en in ARABIC_TO_LATIN.items():
        km[ord(ar)] = en                                  # Unicode code point
        km[ar.encode("cp1256")[0]] = en                   # Windows Arabic code page byte
    return km


KEYMAP = _build_keymap()


def decode_key(code):
    """Map a cv2.waitKeyEx() code to an action letter, whatever the keyboard language."""
    if code is None or code < 0:
        return None
    for c in (code, code & 0xFFFF, code & 0xFF):
        if c in KEYMAP:
            return KEYMAP[c]
    return None


class WinKeyPoller:
    """Windows backup: reads PHYSICAL keys (virtual-key codes are the same on the
    Arabic and English layouts), only while our window has focus."""
    VK = {"r": 0x52, "t": 0x54, "m": 0x4D, "g": 0x47, "c": 0x43, "q": 0x51, "w": 0x57, "f": 0x46, "d": 0x44, "v": 0x56}

    def __init__(self, title):
        self.ok = False
        if os.name != "nt":
            return
        try:
            import ctypes
            self.ctypes = ctypes
            self.u32 = ctypes.windll.user32
            self.title = title
            self.down = {k: False for k in self.VK}
            self.ok = True
        except Exception:
            self.ok = False

    def poll(self):
        if not self.ok:
            return None
        try:
            buf = self.ctypes.create_unicode_buffer(512)
            self.u32.GetWindowTextW(self.u32.GetForegroundWindow(), buf, 512)
            focused = buf.value == self.title
            hit = None
            for k, vk in self.VK.items():
                d = focused and bool(self.u32.GetAsyncKeyState(vk) & 0x8000)
                if d and not self.down[k] and hit is None:
                    hit = k
                self.down[k] = d
            return hit
        except Exception:
            self.ok = False
            return None


# =============================================================================
#  ARDUINO: auto-detect + background serial link (never crashes the app)
# =============================================================================
KNOWN_VIDS = {0x2341: "Arduino (official)", 0x2A03: "Arduino.org", 0x1A86: "CH340 (Uno clone)",
              0x0403: "FTDI", 0x10C4: "CP210x"}


def find_arduino_port():
    """Return (device, description) of the first Arduino-like port, or (None, None)."""
    if not SERIAL_AVAILABLE:
        return None, None
    if MANUAL_PORT:
        return MANUAL_PORT, "manual"
    try:
        ports = list(list_ports.comports())
    except Exception:
        return None, None
    for p in ports:
        if p.vid in KNOWN_VIDS:
            return p.device, f"{KNOWN_VIDS[p.vid]} - {p.description}"
    for p in ports:
        text = f"{p.description or ''} {p.manufacturer or ''}".lower()
        if any(k in text for k in ("arduino", "ch340", "usb-serial", "usb serial")):
            return p.device, p.description
    return None, None


class ArduinoLink:
    """Own thread: sends stage char on change (+ every 1 s) and 'H' heartbeat every 250 ms."""

    def __init__(self):
        self.lock = threading.Lock()
        self.desired = "0"
        self.ser = None
        self.port = None
        self.status = "Searching for Arduino..."
        self.last_rx = ""
        self.running = True
        threading.Thread(target=self._worker, daemon=True).start()

    @property
    def connected(self):
        return self.ser is not None

    def set_stage(self, stage_char):
        with self.lock:
            self.desired = stage_char

    def _try_connect(self):
        if not SERIAL_AVAILABLE:
            self.status = "pyserial not installed -> SIMULATION"
            return
        port, desc = find_arduino_port()
        if port is None:
            self.status = "No Arduino found -> SIMULATION (retrying...)"
            return
        try:
            ser = serial.Serial(port, BAUD_RATE, timeout=0.05, write_timeout=0.5)
            self.status = f"Opening {port}... (Arduino auto-resets, wait 2 s)"
            time.sleep(2.0)
            self.ser, self.port = ser, port
            self.status = f"CONNECTED {port} ({desc})"
        except serial.SerialException as e:
            msg = str(e)
            if "Access is denied" in msg or "PermissionError" in msg or "busy" in msg.lower():
                self.status = f"{port} BUSY -> close Arduino IDE Serial Monitor!"
            else:
                self.status = f"Cannot open {port}: {msg[:60]}"

    def _drop(self, reason):
        try:
            if self.ser:
                self.ser.close()
        except Exception:
            pass
        self.ser = None
        self.status = f"{reason} -> SIMULATION (retrying...)"

    def _worker(self):
        last_sent, last_full, last_hb, next_try = None, 0.0, 0.0, 0.0
        while self.running:
            now = time.monotonic()
            if self.ser is None:
                if now >= next_try:
                    self._try_connect()
                    next_try = time.monotonic() + 3.0
                    last_sent = None
                time.sleep(0.1)
                continue
            try:
                with self.lock:
                    s = self.desired
                if s != last_sent or now - last_full > 1.0:
                    self.ser.write(s.encode("ascii"))
                    last_sent, last_full = s, now
                if now - last_hb >= 0.25:
                    self.ser.write(b"H")
                    last_hb = now
                if self.ser.in_waiting:
                    line = self.ser.readline().decode("ascii", errors="ignore").strip()
                    if line:
                        self.last_rx = line
                time.sleep(0.02)
            except (serial.SerialException, OSError) as e:
                self._drop(f"USB lost ({type(e).__name__})")

    def close(self):
        self.running = False
        try:
            if self.ser:
                self.ser.write(b"0")
                self.ser.flush()
                self.ser.close()
        except Exception:
            pass


# =============================================================================
#  COMPUTER VISION
# =============================================================================
def to_pixels(landmarks, ids, w, h):
    return np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in ids], dtype=np.float64)


def eye_aspect_ratio(pts):
    """EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)   (Soukupova & Cech, 2016)"""
    p1, p2, p3, p4, p5, p6 = pts
    horizontal = 2.0 * np.linalg.norm(p1 - p4)
    return (np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / horizontal if horizontal > 1e-6 else 0.0


def head_pitch(image_pts, w, h):
    """solvePnP -> rotation matrix -> pitch in degrees (+ = chin down)."""
    cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(MODEL_3D, image_pts, cam, np.zeros(4), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    return math.degrees(math.atan2(R[2, 1], R[2, 2]))


# =============================================================================
#  DROWSINESS STATE MACHINE
# =============================================================================
class DrowsinessMonitor:
    def __init__(self):
        self.timer_idx = DEFAULT_TIMER
        self.reset(full=True)

    @property
    def thresholds(self):
        return TIMER_PROFILES[self.timer_idx][1]

    @property
    def timer_name(self):
        return TIMER_PROFILES[self.timer_idx][0]

    def toggle_timer(self):
        self.timer_idx = (self.timer_idx + 1) % len(TIMER_PROFILES)

    def reset(self, full=False):
        self.drowsy_time = 0.0
        self.open_time = 0.0
        self.stage = 0
        self.latched = False
        self.quick = False
        if full:
            self.start_calibration()

    def start_quick_test(self):
        if not self.latched:
            self.quick = True

    def start_calibration(self):
        self.calibrating = True
        self.cal_ears, self.cal_pitches = [], []
        self.cal_elapsed = 0.0
        self.ear_threshold = 0.21
        self.base_pitch = 0.0

    def calibrate_step(self, ear, pitch, dt):
        self.cal_ears.append(ear)
        if pitch is not None:
            self.cal_pitches.append(pitch)
        self.cal_elapsed += dt
        if self.cal_elapsed >= CALIBRATION_S and len(self.cal_ears) > 10:
            self.ear_threshold = float(np.clip(np.median(self.cal_ears) * EAR_THRESHOLD_RATIO,
                                               EAR_THRESHOLD_MIN, EAR_THRESHOLD_MAX))
            self.base_pitch = float(np.median(self.cal_pitches)) if self.cal_pitches else 0.0
            self.calibrating = False

    def update(self, dt, face_found, eyes_closed, head_dropped):
        if self.latched:
            return 3
        t1, t2, t3 = self.thresholds
        if self.quick:
            self.drowsy_time += dt * t3 / QUICK_TEST_S     # Stage 3 exactly QUICK_TEST_S later
        elif not face_found:
            pass                                          # freeze timer
        elif eyes_closed or head_dropped:
            self.drowsy_time += dt
            self.open_time = 0.0
        else:
            self.open_time += dt
            if self.open_time >= EYES_OPEN_RESET_S:
                self.drowsy_time = 0.0
        t = self.drowsy_time
        self.stage = 3 if t >= t3 else 2 if t >= t2 else 1 if t >= t1 else 0
        if self.stage == 3:
            self.latched = True
            self.quick = False
        return self.stage


# =============================================================================
#  EXTRA FEATURES: settings
# =============================================================================
MOUTH = [78, 308, 13, 14]
MAR_THRESHOLD = 0.62              # mouth open ratio = yawn
YAWN_SEC = 1.6
PRE_DROWSY_EAR_MARGIN = 0.02      # "heavy eyes" = EAR < calibrated threshold + margin
PRE_DROWSY_BLINK_MIN_SEC = 0.75
PRE_DROWSY_WINDOW_SEC = 35.0
PRE_DROWSY_BLINK_COUNT = 5
PRE_DROWSY_HOLD_SEC = 1.6
HEAD_TURN_THRESHOLD = 0.18
DISTRACT_SEC = 3.0                # shorter = mirror check (ignored)
EMERGENCY_AFTER_PARK_S = 8.0      # after Stage 3: time to respond (R) before calling

# Optional real services (empty = simulation only)
WHATSAPP_PHONE_NUMBER_ID = ""
WHATSAPP_ACCESS_TOKEN = ""
TWILIO_ACCOUNT_SID = ""
TWILIO_AUTH_TOKEN = ""
TWILIO_FROM_NUMBER = ""
TWILIO_TO_NUMBER = ""


def head_turn_ratio(landmarks):
    """About 0.5 = looking ahead."""
    left, right, nose = landmarks[234].x, landmarks[454].x, landmarks[1].x
    return (nose - left) / ((right - left) + 1e-6)


class VoiceAssistant:
    """Speaks and beeps in background threads, so the video never freezes."""

    def __init__(self):
        self.enabled = True
        self.caption = ""
        self.caption_until = 0.0
        self.last = {}
        self.busy = threading.Lock()

    def say(self, key, message, cooldown=8.0, freq=800, urgent=False):
        now = time.monotonic()
        if now - self.last.get(key, -1e9) < cooldown:
            return
        if self.busy.locked() and not urgent:
            return                                   # try again next frame
        self.last[key] = now
        self.caption, self.caption_until = message, now + 4.0
        print("[VOICE]", message)
        if self.enabled:
            threading.Thread(target=self._speak, args=(message, freq), daemon=True).start()

    def beep(self, key, every, freq, ms):
        now = time.monotonic()
        if not self.enabled or winsound is None or now - self.last.get(key, -1e9) < every:
            return
        self.last[key] = now
        threading.Thread(target=winsound.Beep, args=(freq, ms), daemon=True).start()

    def _speak(self, message, freq):
        with self.busy:
            try:
                if winsound:
                    winsound.Beep(freq, 250)
                if os.name == "nt":                  # built-in Windows voice
                    safe = message.replace("'", "''")
                    cmd = ("Add-Type -AssemblyName System.Speech; "
                           "(New-Object System.Speech.Synthesis.SpeechSynthesizer)"
                           f".Speak('{safe}')")
                    subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                                   timeout=15, creationflags=0x08000000)
                else:
                    import pyttsx3
                    engine = pyttsx3.init()
                    engine.say(message)
                    engine.runAndWait()
            except Exception as e:
                print("[VOICE ERROR]", e)

    def reset(self):
        self.last = {}
        self.caption = ""


class FatigueDetector:
    """Yawning, early fatigue and distraction."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.mouth_t = self.turn_t = self.noface_t = self.heavy_t = 0.0
        self.closures = []
        self.yawning = self.pre_drowsy = self.distracted = False

    def update(self, dt, now, face_found, ear, ear_threshold, mar, turned):
        self.yawning = self.pre_drowsy = False
        if not face_found:
            self.noface_t += dt
            self.mouth_t = self.turn_t = self.heavy_t = 0.0
            self.distracted = self.noface_t >= DISTRACT_SEC
            return
        self.noface_t = 0.0
        self.turn_t = self.turn_t + dt if turned else 0.0
        self.distracted = self.turn_t >= DISTRACT_SEC
        if turned:
            self.mouth_t = self.heavy_t = 0.0
            return
        self.mouth_t = self.mouth_t + dt if mar > MAR_THRESHOLD else 0.0
        self.yawning = self.mouth_t >= YAWN_SEC
        if ear < ear_threshold + PRE_DROWSY_EAR_MARGIN:
            self.heavy_t += dt
        else:
            if self.heavy_t >= PRE_DROWSY_BLINK_MIN_SEC:
                self.closures.append(now)
            self.heavy_t = 0.0
        self.closures = [t for t in self.closures if now - t <= PRE_DROWSY_WINDOW_SEC]
        self.pre_drowsy = (self.heavy_t >= PRE_DROWSY_HOLD_SEC
                           or len(self.closures) >= PRE_DROWSY_BLINK_COUNT)


BREAK_MESSAGE = "Pre-sleep alert: You look tired, please take a break now."
SOS_MESSAGE = ("Emergency alert. The driver is unresponsive or severely drowsy. "
               "Please check immediately.")


def speak_alerts(voice, det, stage, emergency_sent):
    """Spoken sentences are the same as in the second program; other states beep."""
    if emergency_sent:
        voice.say("sos", SOS_MESSAGE, 12, 2000, True)
    elif stage == 3:
        voice.beep("s3", 1.2, 1550, 350)
    elif stage == 2:
        voice.beep("s2", 1.5, 1200, 320)
    elif stage == 1 or det.pre_drowsy:
        voice.say("tired", BREAK_MESSAGE, 20, 600)
    elif det.distracted:
        voice.beep("look", 5.0, 900, 200)
    elif det.yawning:
        voice.beep("yawn", 8.0, 750, 220)


# =============================================================================
#  EXTRA FEATURES: drawing
# =============================================================================
class CabinView:
    """Inside of the car: the person in front of the camera sits at the wheel."""
    HEAD_W, HEAD_H = 150, 184

    def __init__(self):
        big = np.zeros((self.HEAD_H * 4, self.HEAD_W * 4), np.float32)
        cv2.ellipse(big, (self.HEAD_W * 2, self.HEAD_H * 2), (self.HEAD_W * 2 - 4, self.HEAD_H * 2 - 4),
                    0, 0, 360, 1.0, -1)
        self.mask = cv2.resize(big, (self.HEAD_W, self.HEAD_H), interpolation=cv2.INTER_AREA)[:, :, None]
        self.crop = None
        k = np.linspace(0, 1, PANEL_H)[:, None]
        wall = np.array([52, 40, 36], np.float32) * (1 - k) + np.array([24, 20, 20], np.float32) * k
        self.base = np.repeat(wall[:, None, :], PANEL_W, axis=1).astype(np.uint8)

    def _face(self, frame, box):
        h, w = frame.shape[:2]
        if box is not None:
            x0, y0, x1, y1 = box
            target = np.array([(x0 + x1) / 2, (y0 + y1) / 2 - 0.04 * (y1 - y0), 1.3 * (y1 - y0)])
        else:
            target = np.array([w / 2, h / 2, h * 0.7])
        self.crop = target if self.crop is None else 0.75 * self.crop + 0.25 * target
        cx, cy, ch = self.crop
        ch = int(min(max(ch, 60), h))
        cw = int(ch * self.HEAD_W / self.HEAD_H)
        x = int(np.clip(cx - cw / 2, 0, w - cw))
        y = int(np.clip(cy - ch / 2, 0, h - ch))
        return cv2.resize(frame[y:y + ch, x:x + cw], (self.HEAD_W, self.HEAD_H))

    def render(self, frame, box, road, stage, vibrating, now):
        img = self.base.copy()
        dx = int(round(7 * math.sin(now * 55))) if vibrating else 0
        glow = STAGE_COLOURS[stage]

        # side windows showing the road moving outside
        view = cv2.resize(road[150:400, 120:520], (150, 150))
        for x0 in (18, PANEL_W - 168):
            img[40:190, x0:x0 + 150] = view
            rounded_rect(img, (x0 - 4, 36), (x0 + 154, 194), (70, 66, 72), 20, 8)

        # seat + headrest
        seat, edge = (66, 54, 50), glow if vibrating else (112, 94, 86)
        for p0, p1, r in (((258 + dx, 34), (382 + dx, 112), 28), ((196 + dx, 128), (444 + dx, 470), 60)):
            rounded_rect(img, p0, p1, seat, r)
            rounded_rect(img, p0, p1, edge, r, 4)
        for x in (236, 404):
            cv2.line(img, (x + dx, 170), (x + dx, 420), (96, 80, 74), 3, cv2.LINE_AA)

        # body, neck and seat belt
        torso = np.array([[212, 480], [228, 300], [270, 262], [370, 262], [412, 300], [428, 480]], np.int32)
        cv2.fillPoly(img, [torso], (140, 92, 46), cv2.LINE_AA)
        cv2.rectangle(img, (298, 232), (342, 270), (120, 150, 198), -1)
        cv2.line(img, (388, 278), (252, 460), (30, 30, 34), 18, cv2.LINE_AA)

        # head = live face from the camera
        hx, hy = 320 - self.HEAD_W // 2, 70
        face = self._face(frame, box)
        if box is None:
            face = (face * 0.4).astype(np.uint8)
        roi = img[hy:hy + self.HEAD_H, hx:hx + self.HEAD_W]
        roi[:] = (face * self.mask + roi * (1 - self.mask)).astype(np.uint8)
        cv2.ellipse(img, (320, hy + self.HEAD_H // 2), (self.HEAD_W // 2, self.HEAD_H // 2),
                    0, 0, 360, glow, 4, cv2.LINE_AA)

        # dashboard
        dash = np.array([[0, 480], [0, 392], [150, 366], [490, 366], [640, 392], [640, 480]], np.int32)
        cv2.fillPoly(img, [dash], (34, 30, 32), cv2.LINE_AA)
        cv2.polylines(img, [dash[1:5]], False, (96, 90, 96), 3, cv2.LINE_AA)

        # steering wheel, arms and hands
        wx, wy, r = 320 - dx, 392, 96
        for side in (-1, 1):
            hand = (wx + side * 82, wy - 48)
            cv2.line(img, (320 + side * 90, 306), hand, (140, 92, 46), 30, cv2.LINE_AA)
        cv2.circle(img, (wx, wy), r, (16, 16, 18), 24, cv2.LINE_AA)
        cv2.circle(img, (wx, wy), r + 13, glow if vibrating else (90, 86, 92), 3, cv2.LINE_AA)
        for ang in (5, 90, 175):
            a = math.radians(ang)
            cv2.line(img, (wx, wy), (int(wx + 88 * math.cos(a)), int(wy + 88 * math.sin(a))),
                     (52, 50, 56), 16, cv2.LINE_AA)
        cv2.circle(img, (wx, wy), 26, (70, 66, 74), -1, cv2.LINE_AA)
        for side in (-1, 1):
            cv2.circle(img, (wx + side * 82, wy - 48), 18, (120, 150, 198), -1, cv2.LINE_AA)

        # vibration marks
        if vibrating:
            for cx_, cy_ in ((168, 280), (472, 280), (190, 405), (450, 405)):
                side = -1 if cx_ < 320 else 1
                for k in range(3):
                    x = cx_ + side * k * 14 + dx
                    cv2.line(img, (x, cy_ - 22 + 4 * k), (x, cy_ + 22 - 4 * k), YELLOW, 4, cv2.LINE_AA)
            label = "SEAT + STEERING WHEEL VIBRATING"
            glass_panel(img, 160, 444, 480, 474, alpha=0.8, radius=12)
            text_centered(img, label, 320, 464, 0.48, glow, 1, FONT_B)
        elif stage == 1:
            text(img, "z Z z", (402, 100), 0.9, YELLOW, 2, FONT_B)
        return img


def draw_car_warning_waves(img, road, now):
    """Rings around the car: warning the nearby cars."""
    cam_x = road.car_x * 0.55
    x, y = road._proj(road.car_x, road.CAR_Z, cam_x, 0.8)
    for i in range(3):
        k = (now * 0.9 + i / 3.0) % 1.0
        c = tuple(int(v * (1 - 0.6 * k)) for v in (0, 170, 255))
        cv2.ellipse(img, (x, y), (int(80 + 130 * k), int(45 + 60 * k)), 0, 0, 360, c, 2, cv2.LINE_AA)
    text_centered(img, "WARNING NEARBY CARS", 332, 150, 0.55, YELLOW, 1, FONT_B, True)


def draw_info_banner(img, label, y, colour):
    (tw, _), _ = cv2.getTextSize(label, FONT, 0.42, 1)
    cx = 332
    glass_panel(img, cx - tw // 2 - 10, y, cx + tw // 2 + 10, y + 28, alpha=0.78, radius=12)
    text_centered(img, label, cx, y + 19, 0.42, colour)


def short_lines(message, width=40):
    lines, cur = [], ""
    for word in message.split():
        if cur and len(cur) + len(word) + 1 > width:
            lines.append(cur)
            cur = word
        else:
            cur = (cur + " " + word).strip()
    return lines + [cur]


# =============================================================================
#  DRAWING HELPERS
# =============================================================================
def text(img, s, org, scale=0.5, colour=WHITE, thick=1, font=FONT, shadow=True):
    if shadow:
        cv2.putText(img, s, org, font, scale, BLACK, thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, font, scale, colour, thick, cv2.LINE_AA)


def text_centered(img, s, cx, y, scale, colour, thick=1, font=FONT, shadow=False):
    (tw, _), _ = cv2.getTextSize(s, font, scale, thick)
    text(img, s, (int(cx - tw / 2), y), scale, colour, thick, font, shadow)


def rounded_rect(img, p0, p1, colour, radius=8, thickness=-1):
    x0, y0 = p0
    x1, y1 = p1
    r = max(1, min(radius, (x1 - x0) // 2, (y1 - y0) // 2))
    if thickness < 0:
        cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), colour, -1)
        cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), colour, -1)
        for c in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
            cv2.circle(img, c, r, colour, -1, cv2.LINE_AA)
    else:
        for a, b in (((x0 + r, y0), (x1 - r, y0)), ((x0 + r, y1), (x1 - r, y1)),
                     ((x0, y0 + r), (x0, y1 - r)), ((x1, y0 + r), (x1, y1 - r))):
            cv2.line(img, a, b, colour, thickness, cv2.LINE_AA)
        for c, ang in (((x0 + r, y0 + r), 180), ((x1 - r, y0 + r), 270), ((x1 - r, y1 - r), 0), ((x0 + r, y1 - r), 90)):
            cv2.ellipse(img, c, (r, r), 0, ang, ang + 90, colour, thickness, cv2.LINE_AA)


def glass_panel(img, x0, y0, x1, y1, colour=(18, 18, 24), alpha=0.7, radius=14):
    """Translucent rounded panel (dashboard 'glass')."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    over = roi.copy()
    rounded_rect(over, (0, 0), (x1 - x0 - 1, y1 - y0 - 1), colour, radius)
    cv2.addWeighted(over, alpha, roi, 1 - alpha, 0, roi)


def add_glow(img, centre, radius, colour, thickness, sigma, strength=1.0):
    """Additive neon glow ring."""
    pad = int(radius + thickness + 3 * sigma)
    cx, cy = centre
    x0, y0, x1, y1 = cx - pad, cy - pad, cx + pad, cy + pad
    h, w = img.shape[:2]
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    layer = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
    cv2.circle(layer, (cx - x0, cy - y0), radius, colour, thickness, cv2.LINE_AA)
    layer = cv2.GaussianBlur(layer, (0, 0), sigma) * strength
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = np.clip(roi + layer, 0, 255).astype(np.uint8)


# =============================================================================
#  CAR SPRITE (rear view, supersampled, premultiplied alpha + light layers)
# =============================================================================
class CarSprite:
    W_M, H_M, GROUND_M = 2.9, 2.0, 0.2          # canvas size and ground margin (metres)
    SS = 3                                      # supersampling factor

    def __init__(self, ppm):
        self.ppm = ppm
        P = ppm * self.SS
        W, H = int(self.W_M * P), int(self.H_M * P)
        self.anchor = (int(self.W_M / 2 * ppm), int((self.H_M - self.GROUND_M) * ppm))

        def pt(x, y):
            return [int(round((x + self.W_M / 2) * P)), int(round((self.H_M - self.GROUND_M - y) * P))]

        def poly(img, pts, col):
            cv2.fillPoly(img, [np.array([pt(*p) for p in pts], np.int32)], col)

        def grad_poly(img, pts, top, bottom):
            mask = np.zeros((H, W), np.uint8)
            poly(mask, pts, 255)
            ys = np.where(mask.any(axis=1))[0]
            if len(ys) == 0:
                return
            y0, y1 = ys[0], ys[-1] + 1
            k = np.linspace(0, 1, y1 - y0)[:, None]
            col = (np.array(top, np.float32)[None, :] * (1 - k) + np.array(bottom, np.float32)[None, :] * k)
            band = np.repeat(col[:, None, :], W, axis=1)
            m = mask[y0:y1] > 0
            img[y0:y1, :, :3][m] = band[m].astype(np.uint8)
            img[y0:y1, :, 3][m] = 255

        base = np.zeros((H, W, 4), np.uint8)
        tail = np.zeros((H, W, 3), np.float32)
        haz = np.zeros((H, W, 3), np.float32)
        A = lambda c: (c[0], c[1], c[2], 255)

        # tyres
        for sx in (-1, 1):
            poly(base, [(sx * 0.62, 0.0), (sx * 0.9, 0.0), (sx * 0.9, 0.38), (sx * 0.62, 0.38)], A((20, 20, 22)))
            poly(base, [(sx * 0.66, 0.30), (sx * 0.86, 0.30), (sx * 0.86, 0.33), (sx * 0.66, 0.33)], A((48, 48, 52)))
        # lower diffuser + exhaust
        grad_poly(base, [(-0.92, 0.16), (0.92, 0.16), (0.96, 0.44), (-0.96, 0.44)], (46, 46, 52), (24, 24, 28))
        for fx in (-0.3, -0.1, 0.1, 0.3):
            poly(base, [(fx - 0.012, 0.17), (fx + 0.012, 0.17), (fx + 0.012, 0.32), (fx - 0.012, 0.32)], A((12, 12, 14)))
        for ex in (-0.55, 0.55):
            c = pt(ex, 0.25)
            cv2.ellipse(base, tuple(c), (int(0.1 * P), int(0.05 * P)), 0, 0, 360, A((200, 200, 205)), -1)
            cv2.ellipse(base, tuple(c), (int(0.072 * P), int(0.032 * P)), 0, 0, 360, A((15, 15, 18)), -1)
        # body (metallic midnight blue)
        body = [(-0.97, 0.40), (0.97, 0.40), (1.01, 0.62), (0.99, 0.86), (0.91, 0.98),
                (-0.91, 0.98), (-0.99, 0.86), (-1.01, 0.62)]
        grad_poly(base, body, (215, 140, 60), (70, 30, 8))
        cv2.line(base, tuple(pt(-0.93, 0.885)), tuple(pt(0.93, 0.885)), A((240, 200, 150)), max(1, int(0.012 * P)))
        cv2.line(base, tuple(pt(-0.94, 0.43)), tuple(pt(0.94, 0.43)), A((40, 18, 5)), max(1, int(0.01 * P)))
        # mirrors
        for sx in (-1, 1):
            grad_poly(base, [(sx * 0.86, 1.03), (sx * 1.08, 1.05), (sx * 1.10, 1.14), (sx * 0.88, 1.16)], (190, 120, 50), (90, 40, 12))
            poly(haz, [(sx * 0.90, 1.035), (sx * 1.06, 1.05), (sx * 1.065, 1.07), (sx * 0.90, 1.06)], (0, 170, 255))
        # cabin + rear glass with reflection
        grad_poly(base, [(-0.85, 0.98), (0.85, 0.98), (0.66, 1.43), (-0.66, 1.43)], (175, 105, 40), (95, 45, 12))
        grad_poly(base, [(-0.75, 1.01), (0.75, 1.01), (0.59, 1.38), (-0.59, 1.38)], (80, 62, 48), (30, 22, 18))
        poly(base, [(-0.46, 1.02), (-0.27, 1.02), (0.04, 1.37), (-0.15, 1.37)], A((96, 84, 76)))
        poly(base, [(-0.20, 1.02), (-0.14, 1.02), (0.17, 1.37), (0.11, 1.37)], A((84, 72, 64)))
        cv2.line(base, tuple(pt(-0.63, 1.44)), tuple(pt(0.63, 1.44)), A((235, 185, 130)), max(1, int(0.014 * P)))
        poly(base, [(0.05, 1.43), (0.2, 1.43), (0.11, 1.53)], A((30, 30, 36)))          # shark fin
        poly(base, [(-0.89, 0.965), (0.89, 0.965), (0.87, 1.0), (-0.87, 1.0)], A((26, 26, 30)))   # spoiler lip
        # third brake light
        poly(base, [(-0.17, 1.385), (0.17, 1.385), (0.17, 1.405), (-0.17, 1.405)], A((30, 20, 70)))
        poly(tail, [(-0.16, 1.388), (0.16, 1.388), (0.16, 1.402), (-0.16, 1.402)], (60, 60, 255))
        # tail clusters + full-width light bar (smoked housings)
        for sx in (-1, 1):
            cl = [(sx * 0.98, 0.70), (sx * 0.58, 0.72), (sx * 0.58, 0.85), (sx * 0.96, 0.86)]
            poly(base, cl, A((32, 22, 52)))
            poly(tail, [(sx * 0.80, 0.735), (sx * 0.60, 0.74), (sx * 0.60, 0.83), (sx * 0.80, 0.835)], (40, 40, 245))
            poly(tail, [(sx * 0.94, 0.80), (sx * 0.60, 0.805), (sx * 0.60, 0.82), (sx * 0.94, 0.82)], (90, 90, 255))
            poly(haz, [(sx * 0.97, 0.705), (sx * 0.81, 0.72), (sx * 0.81, 0.785), (sx * 0.955, 0.79)], (60, 200, 255))
        poly(base, [(-0.58, 0.765), (0.58, 0.765), (0.58, 0.795), (-0.58, 0.795)], A((32, 20, 56)))
        poly(tail, [(-0.57, 0.772), (0.57, 0.772), (0.57, 0.788), (-0.57, 0.788)], (50, 50, 235))
        # emblem + plate
        cv2.circle(base, tuple(pt(0, 0.70)), int(0.045 * P), A((215, 215, 220)), -1)
        poly(base, [(-0.31, 0.47), (0.31, 0.47), (0.31, 0.655), (-0.31, 0.655)], A((60, 25, 8)))
        poly(base, [(-0.27, 0.49), (0.27, 0.49), (0.27, 0.635), (-0.27, 0.635)], A((238, 238, 240)))
        poly(base, [(-0.27, 0.49), (-0.21, 0.49), (-0.21, 0.635), (-0.27, 0.635)], A((160, 60, 20)))   # plate band
        for i in range(5):                                                                           # plate glyphs
            gx = -0.16 + i * 0.085
            poly(base, [(gx, 0.525), (gx + 0.05, 0.525), (gx + 0.05, 0.60), (gx, 0.60)], A((45, 45, 45)))

        size = (int(self.W_M * ppm), int(self.H_M * ppm))
        small = cv2.resize(base, size, interpolation=cv2.INTER_AREA).astype(np.float32)
        self.alpha = small[:, :, 3] / 255.0
        self.rgb = small[:, :, :3]                      # premultiplied by the downsample
        self.tail = cv2.resize(tail, size, interpolation=cv2.INTER_AREA)
        self.haz = cv2.resize(haz, size, interpolation=cv2.INTER_AREA)
        shadow = np.zeros((size[1], size[0]), np.float32)
        cv2.ellipse(shadow, self.anchor, (int(1.15 * ppm), int(0.2 * ppm)), 0, 0, 360, 1.0, -1)
        self.shadow = cv2.GaussianBlur(shadow, (0, 0), 0.12 * ppm)
        self.glow_sigma = 0.09 * ppm

    def draw(self, dst, x, y, yaw_deg, brake, hazard_on):
        """Composite onto dst with the car's ground centre at (x, y)."""
        light = self.tail * brake + (self.haz if hazard_on else 0.0)
        rgb = np.clip(self.rgb + light * self.alpha[:, :, None], 0, 255)
        glow = (cv2.GaussianBlur(light, (0, 0), self.glow_sigma) * 2.2
                + cv2.GaussianBlur(light, (0, 0), self.glow_sigma * 3.5) * 1.6)
        alpha, shadow = self.alpha, self.shadow
        if abs(yaw_deg) > 0.05:
            M = cv2.getRotationMatrix2D(self.anchor, yaw_deg, 1.0)
            sz = (alpha.shape[1], alpha.shape[0])
            rgb = cv2.warpAffine(rgb, M, sz, flags=cv2.INTER_LINEAR)
            alpha = cv2.warpAffine(alpha, M, sz, flags=cv2.INTER_LINEAR)
            glow = cv2.warpAffine(glow, M, sz, flags=cv2.INTER_LINEAR)
        h, w = alpha.shape
        x0, y0 = x - self.anchor[0], y - self.anchor[1]
        H, W = dst.shape[:2]
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
        if xb <= xa or yb <= ya:
            return
        sx, sy = xa - x0, ya - y0
        sl = (slice(sy, sy + yb - ya), slice(sx, sx + xb - xa))
        roi = dst[ya:yb, xa:xb].astype(np.float32)
        roi *= (1 - 0.6 * shadow[sl])[:, :, None]
        a = alpha[sl][:, :, None]
        roi = rgb[sl] + roi * (1 - a) + glow[sl]
        dst[ya:yb, xa:xb] = np.clip(roi, 0, 255).astype(np.uint8)


# =============================================================================
#  2.5D ROAD SIMULATION
# =============================================================================
class RoadSim:
    """Chase camera 3 m above the road. Ground point (X, Z) ->
    screen x = cx + f*(X - camX)/Z ,  y = horizon + f*h/Z."""
    HORIZON = 195
    CAM_H = 3.0
    Z_NEAR, Z_FAR = 4.0, 260.0
    CAR_Z = 6.0
    ROAD_L, CENTER, EDGE, SHOULDER_R, RAIL_X = -5.4, -1.8, 1.8, 4.7, 5.5
    DASH_LEN, DASH_PERIOD = 3.0, 12.0
    KERB_LEN = 2.0
    POST_PERIOD = 4.0

    def __init__(self):
        self.f = (PANEL_H - self.HORIZON) * self.Z_NEAR / self.CAM_H
        self.cx = PANEL_W / 2
        self._make_static()
        self.car = CarSprite(self.f / self.CAR_Z)
        self.reset()

    def reset(self):
        self.speed = CRUISE_KMH / 3.6
        self.distance = 0.0
        self.car_x = 0.0
        self.lat_vel = 0.0
        self.emergency = False
        self.em_time = 0.0
        self.parked = False
        self.parked_time = 0.0

    def trigger_emergency(self):
        if not self.emergency:
            self.emergency = True
            self.em_time = 0.0

    @staticmethod
    def _smoothstep(u):
        u = min(max(u, 0.0), 1.0)
        return u * u * (3 - 2 * u)

    def update(self, dt):
        if self.emergency:
            self.em_time += dt
            self.speed = max(0.0, self.speed - BRAKE_DECEL * dt)
            u = (self.em_time - 0.5) / LANE_CHANGE_S
            new_x = SHOULDER_X * self._smoothstep(u)
            self.lat_vel = (new_x - self.car_x) / dt if dt > 0 else 0.0
            self.car_x = new_x
            was = self.parked
            self.parked = self.speed <= 0.01 and u >= 1.0
            if self.parked:
                self.parked_time = self.parked_time + dt if was else 0.0
        self.distance += self.speed * dt

    # ---------- static layers ----------
    def _make_static(self):
        H, W, hz = PANEL_H, PANEL_W, self.HORIZON
        bg = np.zeros((H, W, 3), np.float32)
        k = (np.arange(hz) / hz)[:, None]
        sky = np.array([150, 82, 28], np.float32) * (1 - k) + np.array([225, 205, 185], np.float32) * k
        bg[:hz] = sky[:, None, :]
        sun = np.zeros((H, W, 3), np.float32)
        cv2.circle(sun, (470, hz - 70), 22, (230, 250, 255), -1, cv2.LINE_AA)
        bg += cv2.GaussianBlur(sun, (0, 0), 28) * 1.3 + cv2.GaussianBlur(sun, (0, 0), 4) * .6
        far = np.array([[0, hz], [0, hz - 38], [70, hz - 52], [150, hz - 34], [240, hz - 60], [330, hz - 40],
                        [420, hz - 55], [520, hz - 36], [600, hz - 50], [W, hz - 42], [W, hz]], np.int32)
        cv2.fillPoly(bg, [far], (175, 165, 150), cv2.LINE_AA)
        near = np.array([[0, hz], [0, hz - 18], [110, hz - 30], [210, hz - 16], [300, hz - 26], [410, hz - 12],
                         [500, hz - 24], [W, hz - 14], [W, hz]], np.int32)
        cv2.fillPoly(bg, [near], (120, 135, 110), cv2.LINE_AA)
        kg = ((np.arange(H - hz)) / (H - hz))[:, None]
        grass = np.array([140, 170, 150], np.float32) * (1 - kg) + np.array([55, 115, 65], np.float32) * kg
        bg[hz:] = grass[:, None, :]
        self.background = np.clip(bg, 0, 255).astype(np.uint8)
        ka = np.zeros((H, 1), np.float32)
        ka[hz:, 0] = np.arange(H - hz) / (H - hz)
        asphalt = np.array([118, 116, 118], np.float32) * (1 - ka) + np.array([52, 52, 56], np.float32) * ka
        self.asphalt = np.repeat(asphalt[:, None, :], W, axis=1).astype(np.uint8)
        shoulder = np.array([140, 150, 158], np.float32) * (1 - ka) + np.array([88, 98, 108], np.float32) * ka
        self.shoulder = np.repeat(shoulder[:, None, :], W, axis=1).astype(np.uint8)
        fog = np.zeros((H, 1, 1), np.float32)
        n = 70
        fog[hz:hz + n, 0, 0] = (1 - np.arange(n) / n) ** 2 * 0.6
        self.fog = fog
        self.haze = np.array([215, 205, 195], np.float32)

    # ---------- projection helpers ----------
    def _proj(self, X, Z, cam_x, Y=0.0):
        return (int(round(self.cx + self.f * (X - cam_x) / Z)),
                int(round(self.HORIZON + self.f * (self.CAM_H - Y) / Z)))

    def _quad_pts(self, x0, x1, z0, z1, cam_x, Y=0.0):
        z0, z1 = max(z0, self.Z_NEAR), min(z1, self.Z_FAR)
        if z1 <= z0:
            return None
        return np.array([self._proj(x0, z0, cam_x, Y), self._proj(x1, z0, cam_x, Y),
                         self._proj(x1, z1, cam_x, Y), self._proj(x0, z1, cam_x, Y)], np.int32)

    def _quad(self, img, x0, x1, z0, z1, colour, cam_x):
        pts = self._quad_pts(x0, x1, z0, z1, cam_x)
        if pts is not None:
            cv2.fillPoly(img, [pts], colour, cv2.LINE_AA)

    # ---------- frame ----------
    def render(self, stage, now):
        img = self.background.copy()
        cam_x = self.car_x * 0.55
        s = self.distance
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.fillPoly(mask, [self._quad_pts(self.ROAD_L - 0.6, self.EDGE + 0.2, self.Z_NEAR, self.Z_FAR, cam_x)], 1, cv2.LINE_8)
        cv2.fillPoly(mask, [self._quad_pts(self.EDGE + 0.2, self.SHOULDER_R, self.Z_NEAR, self.Z_FAR, cam_x)], 2, cv2.LINE_8)
        img = np.where((mask == 1)[:, :, None], self.asphalt, img)
        img = np.where((mask == 2)[:, :, None], self.shoulder, img)

        # lane markings (perspective-correct width)
        self._quad(img, self.ROAD_L - 0.15, self.ROAD_L, self.Z_NEAR, self.Z_FAR, (235, 235, 235), cam_x)
        self._quad(img, self.EDGE, self.EDGE + 0.18, self.Z_NEAR, self.Z_FAR, (240, 240, 240), cam_x)
        z = self.Z_NEAR - (s % self.DASH_PERIOD)
        while z < self.Z_FAR:
            self._quad(img, self.CENTER - 0.08, self.CENTER + 0.08, z, z + self.DASH_LEN, (235, 235, 235), cam_x)
            z += self.DASH_PERIOD
        # red/white rumble kerb along the shoulder edge (moves -> sense of speed)
        z = self.Z_NEAR - (s % (2 * self.KERB_LEN))
        i = 0
        while z < 120:
            col = (40, 40, 210) if i % 2 == 0 else (235, 235, 235)
            self._quad(img, self.SHOULDER_R - 0.35, self.SHOULDER_R, z, z + self.KERB_LEN, col, cam_x)
            z += self.KERB_LEN
            i += 1
        # guardrail posts (far -> near) + rail band
        posts = []
        z = self.Z_NEAR - (s % self.POST_PERIOD) + self.POST_PERIOD
        while z < self.Z_FAR:
            posts.append(z)
            z += self.POST_PERIOD
        for z in reversed(posts):
            xb, yb = self._proj(self.RAIL_X, z, cam_x, 0.0)
            _, yt = self._proj(self.RAIL_X, z, cam_x, 0.8)
            wpx = max(1, int(self.f * 0.07 / z))
            cv2.rectangle(img, (xb - wpx, yt), (xb + wpx, yb), (95, 95, 100), -1)
        top = [self._proj(self.RAIL_X, zz, cam_x, 0.78) for zz in (self.Z_NEAR, self.Z_FAR)]
        bot = [self._proj(self.RAIL_X, zz, cam_x, 0.55) for zz in (self.Z_NEAR, self.Z_FAR)]
        cv2.fillPoly(img, [np.array([top[0], top[1], bot[1], bot[0]], np.int32)], (185, 185, 192), cv2.LINE_AA)
        cv2.line(img, top[0], top[1], (235, 235, 240), 2, cv2.LINE_AA)

        # atmospheric haze near the horizon
        hz, n = self.HORIZON, self.fog.shape[0]
        band = img[hz:hz + 70].astype(np.float32)
        a = self.fog[hz:hz + 70]
        img[hz:hz + 70] = (band * (1 - a) + self.haze * a).astype(np.uint8)

        # warning triangle once parked
        if self.parked and self.parked_time > 1.0:
            self._draw_triangle(img, cam_x)

        # car
        cx, base_y = self._proj(self.car_x, self.CAR_Z, cam_x)
        yaw = -max(-9.0, min(9.0, self.lat_vel * 6.0))
        braking = self.emergency and self.speed > 0.01
        brake = 1.0 if braking else (0.55 if self.parked else 0.3)
        hazard = stage == 3 and int(now / 0.4) % 2 == 0
        self.car.draw(img, cx, base_y, yaw, brake, hazard)

        self._draw_gauge(img, stage)
        self._draw_banner(img, stage, now)
        return img

    def _draw_triangle(self, img, cam_x):
        x, y = self._proj(self.car_x, self.CAR_Z - 1.6, cam_x)
        s = int(self.f * 0.55 / (self.CAR_Z - 1.6))
        pts = np.array([[x, y - s], [x - int(s * .58), y], [x + int(s * .58), y]], np.int32)
        cv2.fillPoly(img, [pts], (40, 40, 220), cv2.LINE_AA)
        inner = np.array([[x, y - int(s * .62)], [x - int(s * .3), y - int(s * .1)], [x + int(s * .3), y - int(s * .1)]], np.int32)
        cv2.fillPoly(img, [inner], (235, 235, 235), cv2.LINE_AA)

    def _draw_gauge(self, img, stage):
        cx, cy, r = 92, 92, 60
        glass_panel(img, cx - r - 18, 14, cx + r + 18, cy + r + 30, alpha=0.72, radius=20)
        kmh = self.speed * 3.6
        start, sweep = 135, 270
        cv2.ellipse(img, (cx, cy), (r, r), 0, start, start + sweep, (70, 70, 76), 7, cv2.LINE_AA)
        frac = min(kmh / GAUGE_MAX_KMH, 1.0)
        col = STAGE_COLOURS[stage] if stage else CYAN
        if frac > 0.003:
            cv2.ellipse(img, (cx, cy), (r, r), 0, start, start + sweep * frac, col, 7, cv2.LINE_AA)
            a = math.radians(start + sweep * frac)
            add_glow(img, (int(cx + r * math.cos(a)), int(cy + r * math.sin(a))), 3, col, 6, 5, 1.2)
        for v in range(0, int(GAUGE_MAX_KMH) + 1, 20):
            a = math.radians(start + sweep * v / GAUGE_MAX_KMH)
            p0 = (int(cx + (r - 13) * math.cos(a)), int(cy + (r - 13) * math.sin(a)))
            p1 = (int(cx + (r - 7) * math.cos(a)), int(cy + (r - 7) * math.sin(a)))
            cv2.line(img, p0, p1, (190, 190, 195), 1, cv2.LINE_AA)
        text_centered(img, f"{kmh:.0f}", cx, cy + 14, 1.35, WHITE, 2, FONT_B)
        text_centered(img, "km/h", cx, cy + 36, 0.45, GREY)
        mode = ("PARKED" if self.parked else "AUTO PULL-OVER") if self.emergency else "AUTOPILOT"
        text_centered(img, mode, cx, cy + r + 18, 0.45, RED if self.emergency else CYAN, 1, FONT)

    def _draw_banner(self, img, stage, now):
        msg = {1: "DROWSINESS DETECTED", 2: "WAKE UP!  WARNING 2"}.get(stage)
        if stage == 3:
            msg = "PARKED SAFELY - HAZARDS ON" if self.parked else "EMERGENCY AUTO PULL-OVER"
        if not msg:
            return
        col = STAGE_COLOURS[stage]
        scale = 0.5
        (tw, th), _ = cv2.getTextSize(msg, FONT_B, scale, 1)
        cx = 336
        x0, x1 = cx - tw // 2 - 16, cx + tw // 2 + 16
        glass_panel(img, x0, 22, x1, 58, alpha=0.78, radius=18)
        pulse = 0.5 + 0.5 * math.sin(now * 8)
        rounded_rect(img, (x0, 22), (x1, 58), tuple(int(c * (0.6 + 0.4 * pulse)) for c in col), 18, 2)
        text_centered(img, msg, cx, 46, scale, col, 1, FONT_B)


# =============================================================================
#  DRIVER AVATAR (circular live camera badge with glowing status ring)
# =============================================================================
class DriverAvatar:
    def __init__(self, radius=56, centre=(PANEL_W - 80, 82)):
        self.r = radius
        self.c = centre
        big = np.zeros((radius * 8, radius * 8), np.float32)
        cv2.circle(big, (radius * 4, radius * 4), radius * 4 - 2, 1.0, -1)
        self.mask = cv2.resize(big, (radius * 2, radius * 2), interpolation=cv2.INTER_AREA)[:, :, None]
        self.crop_c = None
        self.crop_s = None

    def draw(self, img, frame, face_box, stage, calibrating, now):
        h, w = frame.shape[:2]
        if face_box is not None:
            x0, y0, x1, y1 = face_box
            tc = np.array([(x0 + x1) / 2, (y0 + y1) / 2 - 0.05 * (y1 - y0)])
            ts = 1.55 * max(x1 - x0, y1 - y0)
        else:
            tc, ts = np.array([w / 2, h / 2]), min(w, h) * 0.8
        if self.crop_c is None:
            self.crop_c, self.crop_s = tc, ts
        self.crop_c = 0.8 * self.crop_c + 0.2 * tc                  # smooth -> no jitter
        self.crop_s = 0.8 * self.crop_s + 0.2 * ts
        s = int(min(self.crop_s, h, w))
        cx = int(np.clip(self.crop_c[0] - s / 2, 0, w - s))
        cy = int(np.clip(self.crop_c[1] - s / 2, 0, h - s))
        face = cv2.resize(frame[cy:cy + s, cx:cx + s], (2 * self.r, 2 * self.r), interpolation=cv2.INTER_AREA)
        if face_box is None:
            face = (face * 0.45).astype(np.uint8)

        if calibrating:
            col, label = CYAN, "CALIBRATING"
        elif face_box is None and stage < 3:
            col, label = GREY, "NO FACE"
        else:
            col, label = {0: (GREEN, "DRIVER AWAKE"), 1: (ORANGE, "DROWSY"),
                          2: (ORANGE, "DROWSY - WARNING"), 3: (RED, "EMERGENCY")}[stage]
        X, Y = self.c
        glass_panel(img, X - self.r - 14, Y - self.r - 14, X + self.r + 14, Y + self.r + 48, alpha=0.6, radius=22)
        pulse = 0.5 + 0.5 * math.sin(now * (9 if stage == 3 else 4))
        strength = 1.6 + (1.4 * pulse if stage >= 1 else 0.3 * pulse)
        add_glow(img, (X, Y), self.r + 3, col, 7, 8, strength)
        roi = img[Y - self.r:Y + self.r, X - self.r:X + self.r].astype(np.float32)
        img[Y - self.r:Y + self.r, X - self.r:X + self.r] = (face * self.mask + roi * (1 - self.mask)).astype(np.uint8)
        cv2.circle(img, (X, Y), self.r + 2, col, 3, cv2.LINE_AA)
        cv2.circle(img, (X, Y), self.r - 1, (20, 20, 20), 1, cv2.LINE_AA)
        dot = (X + int(self.r * 0.72), Y + int(self.r * 0.72))
        cv2.circle(img, dot, 8, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(img, dot, 6, col, -1, cv2.LINE_AA)
        text_centered(img, label, X, Y + self.r + 30, 0.42, col, 1, FONT)


# =============================================================================
#  EMERGENCY ACTIONS: 122 call + WhatsApp GPS alert
# =============================================================================
class EmergencyService:
    def __init__(self):
        self.call_live = False
        self.wa_real = False
        self.messages = []
        self.fired = False

    @staticmethod
    def phone_digits():
        return re.sub(r"\D", "", TEAMMATE_PHONE)

    def phone_ok(self):
        d = self.phone_digits()
        return len(d) >= 10 and d != PLACEHOLDER_PHONE

    def toggle_call(self):
        self.call_live = not self.call_live

    def toggle_wa(self):
        self.wa_real = not self.wa_real

    def call_text(self):
        if not self.call_live:
            return "122: SIMULATION"
        return "122: LIVE" + ("" if ALLOW_LIVE_CALL else " (LOCKED in code)")

    def wa_text(self):
        phone = "+" + self.phone_digits() + ("" if self.phone_ok() else " (placeholder!)")
        return f"WA ALERT: {'REAL' if self.wa_real else 'SIM'} -> {phone}"

    def alert_message(self):
        stamp = datetime.now().strftime("%H:%M")
        return (f"EMERGENCY ALERT ({stamp}): driver is unresponsive. The car auto-stopped on the "
                f"road shoulder with hazards on. Live location: {GPS_URL}")

    def whatsapp_url(self):
        return f"https://wa.me/{self.phone_digits()}?text={quote(self.alert_message())}"

    def reset(self):
        self.fired = False
        self.messages = []

    def _log(self, line):
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {line}"
        print(line)
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            pass

    def open_url(self, url, what):
        """Browser hand-off in a thread; never raises, never freezes the video."""
        def job():
            try:
                if not webbrowser.open(url, new=2):
                    self._log(f"{what}: no browser available")
            except Exception as e:
                self._log(f"{what} failed (offline?): {e}")
        threading.Thread(target=job, daemon=True).start()

    def _post(self, url, data, headers, what):
        def job():
            try:
                req = urllib.request.Request(url, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=10) as resp:
                    self._log(f"{what} sent (status {resp.status})")
            except Exception as e:
                self._log(f"{what} failed: {e}")
        threading.Thread(target=job, daemon=True).start()

    def _optional_services(self):
        if self.wa_real and self.phone_ok() and WHATSAPP_PHONE_NUMBER_ID and WHATSAPP_ACCESS_TOKEN:
            body = {"messaging_product": "whatsapp", "to": self.phone_digits(),
                    "type": "text", "text": {"body": self.alert_message()}}
            self._post(f"https://graph.facebook.com/v20.0/{WHATSAPP_PHONE_NUMBER_ID}/messages",
                       json.dumps(body).encode("utf-8"),
                       {"Authorization": f"Bearer {WHATSAPP_ACCESS_TOKEN}",
                        "Content-Type": "application/json"}, "WhatsApp API")
        if self.call_live and ALLOW_LIVE_CALL and TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN:
            auth = base64.b64encode(f"{TWILIO_ACCOUNT_SID}:{TWILIO_AUTH_TOKEN}".encode()).decode()
            data = urlencode({"To": TWILIO_TO_NUMBER, "From": TWILIO_FROM_NUMBER,
                              "Twiml": "<Response><Say>Emergency. The driver is unresponsive.</Say></Response>"})
            self._post(f"https://api.twilio.com/2010-04-01/Accounts/{TWILIO_ACCOUNT_SID}/Calls.json",
                       data.encode(), {"Authorization": f"Basic {auth}"}, "Twilio call")

    def fire(self, demo=False):
        if self.fired:
            return
        self.fired = True
        if demo:
            self.messages = ["[DEMO] Emergency call (simulated)", "[DEMO] WhatsApp alert (simulated)", GPS_URL]
            return
        self._optional_services()
        if self.call_live and ALLOW_LIVE_CALL:
            self.open_url(f"tel:{EMERGENCY_NUMBER}", "122 call")
            call = f"LIVE CALL to {EMERGENCY_NUMBER} started"
        else:
            call = f"[SIM] Calling {EMERGENCY_NUMBER} ... connected (simulated)"
        phone = "+" + self.phone_digits()
        if self.wa_real:
            if self.phone_ok():
                self.open_url(self.whatsapp_url(), "WhatsApp")
                wa = f"[REAL] WhatsApp -> {phone} (press SEND)"
            else:
                wa = "[REAL] blocked: set TEAMMATE_PHONE at top of main.py"
        else:
            wa = f"[SIM] WhatsApp GPS alert -> {phone}"
        self.messages = [call, wa, GPS_URL]
        self._log(call)
        self._log(wa + " | " + self.alert_message())


# =============================================================================
#  BOTTOM BAR + CLICKABLE BUTTONS
# =============================================================================
class UI:
    def __init__(self):
        self.click = None
        self.hover = (-1, -1)

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE:
            self.hover = (x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            self.click = (x, y)


class Button:
    def __init__(self, action, label_fn, variants, style_fn=None):
        self.action, self.label_fn, self.style_fn = action, label_fn, style_fn
        self.w = max(cv2.getTextSize(v, FONT, 0.48, 1)[0][0] for v in variants) + 14
        self.rect = (0, 0, 0, 0)

    def hit(self, p):
        x0, y0, x1, y1 = self.rect
        return x0 <= p[0] <= x1 and y0 <= p[1] <= y1


def build_buttons(monitor, emerg):
    tn = [n for n, _ in TIMER_PROFILES]
    btns = [
        Button("r", lambda: "RESET (R)", ["RESET (R)"]),
        Button("t", lambda: "QUICK TEST (T)", ["QUICK TEST (T)"],
               lambda: ("on", ORANGE) if monitor.quick else None),
        Button("f", lambda: f"TIMER: {monitor.timer_name}", [f"TIMER: {n}" for n in tn],
               lambda: ("on", (150, 110, 20)) if monitor.timer_idx == 0 else None),
        Button("m", lambda: "122: LIVE (M)" if emerg.call_live else "122: SIM (M)", ["122: LIVE (M)"],
               lambda: ("on", RED) if emerg.call_live else None),
        Button("w", lambda: "WA ALERT: REAL" if emerg.wa_real else "WA ALERT: SIM", ["WA ALERT: REAL"],
               lambda: ("on", WA_GREEN) if emerg.wa_real else None),
        Button("g", lambda: "GPS MAP (G)", ["GPS MAP (G)"]),
        Button("c", lambda: "CALIBRATE (C)", ["CALIBRATE (C)"]),
        Button("d", lambda: "DEMO (D)", ["DEMO (D)"]),
        Button("v", lambda: "VOICE (V)", ["VOICE (V)"]),
        Button("q", lambda: "QUIT (Q)", ["QUIT (Q)"], lambda: ("quit", (40, 40, 120))),
    ]
    x, y0, y1, gap = 8, PANEL_H + 92, PANEL_H + 128, 5
    for b in btns:
        b.rect = (x, y0, x + b.w, y1)
        x += b.w + gap
    return btns


def draw_status_bar(canvas, link, emerg, monitor, buttons, hover, fps):
    y0 = PANEL_H
    canvas[y0:, :] = (24, 24, 28)
    stage = monitor.stage
    col = STAGE_COLOURS[stage]
    cv2.rectangle(canvas, (0, y0), (PANEL_W * 2, y0 + 4), col, -1)
    text(canvas, STAGE_NAMES[stage], (16, y0 + 32), 0.72, col, 2, FONT_B, shadow=False)
    t1, t2, t3 = monitor.thresholds
    bx, bw, by = 16, 400, y0 + 44
    rounded_rect(canvas, (bx, by), (bx + bw, by + 12), (60, 60, 66), 6)
    frac = min(monitor.drowsy_time / t3, 1.0)
    if frac > 0.02:
        rounded_rect(canvas, (bx, by), (bx + int(bw * frac), by + 12), col, 6)
    for m in (t1, t2):
        x = bx + int(bw * m / t3)
        cv2.line(canvas, (x, by - 3), (x, by + 15), WHITE, 1)
    info = f"timer {monitor.drowsy_time:4.1f}s / {t3:.1f}s   [{monitor.timer_name}: {t1:g}s / {t2:g}s / {t3:g}s]"
    if monitor.quick:
        info += "   QUICK TEST..."
    text(canvas, info, (16, y0 + 78), 0.45, GREY, shadow=False)

    text(canvas, "ARDUINO: " + link.status, (450, y0 + 26), 0.48, GREEN if link.connected else YELLOW, shadow=False)
    text(canvas, f"last reply from Arduino: {link.last_rx or '-'}", (450, y0 + 50), 0.45, GREY, shadow=False)
    text(canvas, emerg.call_text(), (450, y0 + 74), 0.45, RED if emerg.call_live else CYAN, shadow=False)
    text(canvas, emerg.wa_text(), (700, y0 + 74), 0.45,
         WA_GREEN if emerg.wa_real else (GREY if emerg.phone_ok() else ORANGE), shadow=False)
    text(canvas, f"FPS {fps:4.1f}", (1190, y0 + 26), 0.45, GREY, shadow=False)

    for b in buttons:
        x0, yy0, x1, yy1 = b.rect
        style = b.style_fn() if b.style_fn else None
        hov = b.hit(hover)
        if style and style[0] == "on":
            fill, fg = style[1], (20, 20, 20) if style[1] in (WA_GREEN, ORANGE) else WHITE
        else:
            fill, fg = ((78, 78, 88) if hov else (52, 52, 60)), WHITE
        rounded_rect(canvas, (x0, yy0), (x1, yy1), fill, 9)
        if style and style[0] == "quit":
            rounded_rect(canvas, (x0, yy0), (x1, yy1), (90, 90, 200), 9, 1)
        if hov:
            rounded_rect(canvas, (x0, yy0), (x1, yy1), (230, 230, 230), 9, 1)
        text_centered(canvas, b.label_fn(), (x0 + x1) // 2, yy0 + 24, 0.48, fg)


def draw_emergency_panel(road, emerg):
    if not emerg.messages:
        return
    x0, y0 = 12, PANEL_H - 22 * len(emerg.messages) - 18
    glass_panel(road, x0, y0, x0 + 400, PANEL_H - 10, alpha=0.78, radius=12)
    for i, m in enumerate(emerg.messages):
        col = RED if i == 0 else (WA_GREEN if "WhatsApp" in m else (ORANGE if "blocked" in m else WHITE))
        text(road, m, (x0 + 12, y0 + 22 + 22 * i), 0.43, col, shadow=False)


def draw_chin_indicator(frame, chin, pitch_delta, dropped):
    """Minimal chin-tilt gauge: arc under the chin fills as the head tilts."""
    c = (int(chin[0]), int(chin[1]))
    r = 24
    ratio = 0.0 if pitch_delta is None else min(abs(pitch_delta) / HEAD_DROP_DEG, 1.0)
    col = RED if dropped else (ORANGE if ratio > 0.6 else GREEN)
    cv2.ellipse(frame, c, (r, r), 0, 20, 160, (110, 110, 110), 2, cv2.LINE_AA)
    half = 70 * ratio
    if half > 1:
        cv2.ellipse(frame, c, (r, r), 0, 90 - half, 90 + half, col, 3, cv2.LINE_AA)
    cv2.circle(frame, c, 4, col, -1, cv2.LINE_AA)
    cv2.circle(frame, c, 8, col, 1, cv2.LINE_AA)


def open_camera():
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    for idx in (CAMERA_INDEX, 1, 0):
        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, PANEL_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, PANEL_H)
            return cap
        cap.release()
    return None


# =============================================================================
#  MAIN LOOP
# =============================================================================
def main():
    cap = open_camera()
    if cap is None:
        sys.exit("[FATAL] No webcam found. Close Zoom/Teams/Camera app and try again.")

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)
    draw_utils = mp.solutions.drawing_utils
    mesh_style = draw_utils.DrawingSpec(color=(200, 200, 200), thickness=1, circle_radius=0)

    link = ArduinoLink()
    monitor = DrowsinessMonitor()
    road = RoadSim()
    emerg = EmergencyService()
    avatar = DriverAvatar()
    ui = UI()
    buttons = build_buttons(monitor, emerg)
    poller = WinKeyPoller(APP_TITLE)

    cv2.namedWindow(APP_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(APP_TITLE, PANEL_W * 2, PANEL_H + STATUS_H)
    cv2.setMouseCallback(APP_TITLE, ui.on_mouse)
    canvas = np.zeros((PANEL_H + STATUS_H, PANEL_W * 2, 3), np.uint8)
    ear_smooth, prev, fps = None, time.monotonic(), 0.0
    last_action = {}
    running = True
    voice = VoiceAssistant()
    cabin = CabinView()
    det = FatigueDetector()
    park_wait = 0.0                      # seconds since Stage 3 started
    demo_start = None
    demo_run = False

    def act(a):
        nonlocal running, park_wait, demo_start, demo_run
        if a == "q":
            running = False
        elif a == "r":
            monitor.reset()
            road.reset()
            emerg.reset()
            link.set_stage("0")
            det.reset()
            voice.reset()
            park_wait, demo_start, demo_run = 0.0, None, False
        elif a == "d":
            act("r")
            demo_start, demo_run = time.monotonic(), True
        elif a == "v":
            voice.enabled = not voice.enabled
        elif a == "t":
            monitor.start_quick_test()
        elif a == "f":
            monitor.toggle_timer()
        elif a == "m":
            emerg.toggle_call()
        elif a == "w":
            emerg.toggle_wa()
        elif a == "g":
            emerg.open_url(GPS_URL, "GPS map")
        elif a == "c":
            act("r")
            monitor.start_calibration()

    try:
        while running:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            frame = cv2.resize(frame, (PANEL_W, PANEL_H))
            clean = cv2.flip(frame, 1)                     # avatar uses the clean mirrored image
            now = time.monotonic()
            dt = min(now - prev, 0.1)
            prev = now
            fps = 0.9 * fps + 0.1 * (1.0 / max(dt, 1e-3))

            # ---------- 1) vision ----------
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            result = face_mesh.process(rgb)
            face_found = bool(result.multi_face_landmarks)
            ear = pitch_delta = None
            eyes_closed = head_dropped = False
            face_box = None
            mar, turned = 0.0, False

            if face_found:
                lms = result.multi_face_landmarks[0]
                pts = lms.landmark
                mesh = frame.copy()                         # faint mesh = "AI at work", eyes stay crisp
                draw_utils.draw_landmarks(mesh, lms, mp.solutions.face_mesh.FACEMESH_TESSELATION, None, mesh_style)
                cv2.addWeighted(mesh, 0.28, frame, 0.72, 0, frame)

                allp = to_pixels(pts, range(468), PANEL_W, PANEL_H)
                x0, y0 = allp.min(axis=0)
                x1, y1 = allp.max(axis=0)
                face_box = (PANEL_W - x1, y0, PANEL_W - x0, y1)  # mirrored for the avatar

                right = to_pixels(pts, RIGHT_EYE, PANEL_W, PANEL_H)
                left = to_pixels(pts, LEFT_EYE, PANEL_W, PANEL_H)
                raw = (eye_aspect_ratio(right) + eye_aspect_ratio(left)) / 2.0
                ear_smooth = raw if ear_smooth is None else EAR_SMOOTHING * raw + (1 - EAR_SMOOTHING) * ear_smooth
                ear = ear_smooth
                pitch = head_pitch(to_pixels(pts, POSE_IDS, PANEL_W, PANEL_H), PANEL_W, PANEL_H)

                m = to_pixels(pts, MOUTH, PANEL_W, PANEL_H)
                mar = np.linalg.norm(m[2] - m[3]) / (np.linalg.norm(m[0] - m[1]) + 1e-6)
                turned = abs(head_turn_ratio(pts) - 0.5) > HEAD_TURN_THRESHOLD

                if monitor.calibrating:
                    monitor.calibrate_step(ear, pitch, dt)
                else:
                    eyes_closed = ear < monitor.ear_threshold and not turned
                    if pitch is not None:
                        pitch_delta = pitch - monitor.base_pitch
                        head_dropped = abs(pitch_delta) > HEAD_DROP_DEG

                eye_col = RED if eyes_closed else GREEN
                for ids in (RIGHT_EYE_CONTOUR, LEFT_EYE_CONTOUR):
                    cv2.polylines(frame, [to_pixels(pts, ids, PANEL_W, PANEL_H).astype(np.int32)], True, eye_col, 1, cv2.LINE_AA)
                for p in to_pixels(pts, IRIS_CENTERS, PANEL_W, PANEL_H):
                    cv2.circle(frame, tuple(p.astype(int)), 2, WHITE, -1, cv2.LINE_AA)
                draw_chin_indicator(frame, to_pixels(pts, [CHIN], PANEL_W, PANEL_H)[0], pitch_delta, head_dropped)

            # ---------- 2) logic ----------
            prev_stage = monitor.stage
            stage = 0 if (monitor.calibrating and not monitor.quick and not monitor.latched) else \
                monitor.update(dt, face_found, eyes_closed, head_dropped)
            if monitor.calibrating:
                det.reset()
            else:
                det.update(dt, now, face_found, ear, monitor.ear_threshold, mar, turned)

            if demo_start is not None:              # scripted show of every feature
                t = now - demo_start
                det.yawning = t < 3.5
                det.pre_drowsy = 3.5 <= t < 7.0
                det.distracted = 7.0 <= t < 10.5
                if t >= 10.5:
                    demo_start = None
                    monitor.start_quick_test()

            # a yawn also sends Stage 1 to the Arduino
            link.set_stage(str(max(stage, 1 if det.yawning else 0)))
            if stage == 3:
                if prev_stage != 3:
                    road.trigger_emergency()
                park_wait += dt
                if park_wait >= EMERGENCY_AFTER_PARK_S:
                    emerg.fire(demo=demo_run)
            road.update(dt)
            vibrating = stage >= 2
            speak_alerts(voice, det, stage, emerg.fired)

            # ---------- 3) draw ----------
            frame = cv2.flip(frame, 1)
            glass_panel(frame, 10, 10, 250, 40, alpha=0.6, radius=10)
            text(frame, "MediaPipe Face Mesh - 478 pts", (20, 31), 0.45,
                 CYAN if face_found else GREY, shadow=False)
            if monitor.calibrating:
                glass_panel(frame, 10, 50, PANEL_W - 10, 90, alpha=0.75, radius=10)
                text(frame, f"CALIBRATING {monitor.cal_elapsed:3.1f}/{CALIBRATION_S}s - eyes OPEN, look ahead",
                     (22, 77), 0.55, YELLOW, 1, shadow=False)
            if face_found and ear is not None:
                glass_panel(frame, 10, PANEL_H - 70, 360, PANEL_H - 10, alpha=0.6, radius=10)
                text(frame, f"EAR {ear:.3f}   threshold {monitor.ear_threshold:.3f}", (22, PANEL_H - 46), 0.52,
                     RED if eyes_closed else GREEN, shadow=False)
                pd = "--" if pitch_delta is None else f"{pitch_delta:+.1f} deg"
                text(frame, f"HEAD TILT {pd}   limit +/-{HEAD_DROP_DEG:.0f}", (22, PANEL_H - 20), 0.52,
                     RED if head_dropped else GREEN, shadow=False)
            elif not face_found:
                glass_panel(frame, 10, PANEL_H - 46, 360, PANEL_H - 10, alpha=0.6, radius=10)
                text(frame, "FACE NOT VISIBLE - timer frozen", (22, PANEL_H - 22), 0.55, YELLOW, shadow=False)
            for i, (flag, label) in enumerate(((eyes_closed, "EYES CLOSED"), (head_dropped, "HEAD DROP"))):
                if flag:
                    glass_panel(frame, PANEL_W - 180, 10 + 42 * i, PANEL_W - 10, 46 + 42 * i, (20, 20, 90), 0.8, 10)
                    text_centered(frame, label, PANEL_W - 95, 35 + 42 * i, 0.6, WHITE, 1, FONT_B)

            road_img = road.render(stage, now)
            avatar.draw(road_img, clean, face_box, stage, monitor.calibrating, now)
            if stage == 3:
                draw_car_warning_waves(road_img, road, now)
                if not emerg.fired:
                    left_s = max(0.0, EMERGENCY_AFTER_PARK_S - park_wait)
                    draw_info_banner(road_img, f"Calling help in {left_s:.0f}s - press R if OK", 100, RED)
            if now < voice.caption_until:
                for i, line in enumerate(short_lines(voice.caption)):
                    draw_info_banner(road_img, line, 168 + 30 * i if stage == 3 else 66 + 30 * i, WHITE)
            if stage < 3:
                notes = [n for f, n in ((det.distracted, "LOOKING AWAY"), (det.yawning, "YAWNING"),
                                        (det.pre_drowsy, "TIRED - TAKE A BREAK")) if f]
                if notes:
                    draw_info_banner(road_img, " | ".join(notes), 140, YELLOW)
            draw_emergency_panel(road_img, emerg)

            # left panel: inside the car; small camera view in the corner
            inside = cabin.render(clean, face_box, road_img, stage, vibrating, now)
            cam_small = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA)
            if not vibrating:
                inside[PANEL_H - 130:PANEL_H - 10, 10:170] = cam_small
                cv2.rectangle(inside, (10, PANEL_H - 130), (169, PANEL_H - 11), (200, 200, 200), 1)
            if monitor.calibrating:
                glass_panel(inside, 150, 6, 490, 32, alpha=0.8, radius=10)
                text_centered(inside, f"CALIBRATING {monitor.cal_elapsed:3.1f}s - eyes OPEN", 320, 25, 0.5, YELLOW)
            elif not face_found:
                glass_panel(inside, 190, 6, 450, 32, alpha=0.8, radius=10)
                text_centered(inside, "FACE NOT VISIBLE", 320, 25, 0.5, YELLOW)

            canvas[:PANEL_H, :PANEL_W] = inside
            canvas[:PANEL_H, PANEL_W:] = road_img
            cv2.line(canvas, (PANEL_W, 0), (PANEL_W, PANEL_H), (20, 20, 20), 2)
            draw_status_bar(canvas, link, emerg, monitor, buttons, ui.hover, fps)
            if stage == 3 and int(now / 0.4) % 2 == 0:
                cv2.rectangle(canvas, (0, 0), (PANEL_W * 2 - 1, PANEL_H + STATUS_H - 1), RED, 6)
            cv2.imshow(APP_TITLE, canvas)

            # ---------- 4) input: keyboard (EN/AR) + mouse ----------
            a = decode_key(cv2.waitKeyEx(1))
            a2 = poller.poll()
            for cand in (a, a2):
                if cand and now - last_action.get(cand, -1.0) > 0.35:   # debounce double reports
                    last_action[cand] = now
                    act(cand)
            if ui.click:
                for b in buttons:
                    if b.hit(ui.click):
                        last_action[b.action] = now
                        act(b.action)
                        break
                ui.click = None
            if cv2.getWindowProperty(APP_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        link.close()
        cap.release()
        face_mesh.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()