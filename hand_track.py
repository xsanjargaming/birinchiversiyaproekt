"""
ASL hand-gesture -> spoken word.

Controls (keyboard, primary):
    s         start recording a word
    e         end recording and speak the word
    c         clear the current word buffer
    b         backspace (remove last letter)
    SPACE     insert a literal space in the word
    r         full reset (mode = IDLE, buffer cleared)
    + / -     raise / lower confidence threshold by 0.05
    ESC       quit

Gesture controls (fallback, unreliable on Kaggle ASL dataset):
    'space' sign  -> start
    'del' sign    -> stop+speak
"""

import queue
import subprocess
import sys
import threading
import traceback

import cv2
import mediapipe as mp
import numpy as np

# ---------------- Config ----------------
MODEL_PATH = "results/squelette_model_kaggle.h5"
CLASSES_PATH = "results/classes.npy"
LANDMARKER_PATH = "hand_landmarker.task"

STABILITY_FRAMES = 15
MIN_CONFIDENCE = 0.70
TOP_K = 3

START_GESTURE = "space"
STOP_GESTURE = "del"
SILENT_CLASSES = {"nothing"}
ENABLE_GESTURE_CONTROL = True   # toggle to False if the control gestures misfire

# ---------------- Boot: imports that can fail ----------------
try:
    import tensorflow as tf
except ImportError:
    print("ERROR: tensorflow is not installed.\n"
          "Cause: Python 3.13 has no TF wheels on Windows; or pip didn't run.\n"
          "Fix : python -m pip install tensorflow  (use Python 3.10-3.12)")
    sys.exit(1)

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None  # we don't actually need it; PowerShell SAPI is primary on Windows

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---------------- Boot: load model ----------------
try:
    model = tf.keras.models.load_model(MODEL_PATH)
except OSError as e:
    print(f"ERROR: Could not open model at '{MODEL_PATH}'.\n"
          f"Cause: file missing or corrupted ({e}).\n"
          f"Fix : re-download squelette_model_kaggle.h5 from the Kaggle notebook output.")
    sys.exit(1)
except Exception as e:
    print(f"ERROR: Failed to load Keras model.\n"
          f"Cause: TF/Keras version mismatch with the .h5 file ({type(e).__name__}: {e}).\n"
          f"Fix : pip install 'tensorflow==2.15.*' (matches Kaggle's TF version).")
    sys.exit(1)

try:
    class_names = np.load(CLASSES_PATH)
except FileNotFoundError:
    print(f"ERROR: classes file not found at '{CLASSES_PATH}'.\n"
          f"Fix : copy classes.npy from the Kaggle notebook output into results/.")
    sys.exit(1)

if model.output_shape[-1] != len(class_names):
    print(f"ERROR: model has {model.output_shape[-1]} outputs but {len(class_names)} class labels.\n"
          f"Cause: model and classes.npy are from different training runs.\n"
          f"Fix : re-download both files together from the same Kaggle run.")
    sys.exit(1)

# ---------------- Boot: hand landmarker ----------------
try:
    base_options = mp_python.BaseOptions(model_asset_path=LANDMARKER_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.8,
    )
    detector = vision.HandLandmarker.create_from_options(options)
except RuntimeError as e:
    print(f"ERROR: MediaPipe could not load '{LANDMARKER_PATH}'.\n"
          f"Cause: file missing in the working dir ({e}).\n"
          f"Fix : download hand_landmarker.task from "
          f"https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")
    sys.exit(1)

# ---------------- Boot: TTS via Windows PowerShell SAPI ----------------
# Why not pyttsx3: its SAPI5 driver silently no-ops in many Python/threading
# combinations on Windows. PowerShell's System.Speech is the same Windows
# engine but called fresh per utterance via subprocess, which sidesteps every
# threading/init issue. Cost: ~150ms spin-up per phrase, totally fine here.
_tts_queue: "queue.Queue[str | None]" = queue.Queue()
_tts_alive = True

def _powershell_speak(text: str) -> None:
    # Escape for XML (we send SSML) AND for PowerShell single-quoted strings.
    xml_safe = (
        text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
    )
    ps_safe = xml_safe.replace("'", "''")
    # Leading <break> gives the audio device ~400ms to open before real speech,
    # otherwise short words like "HI" or "HELLO" get their first phoneme clipped.
    # XML uses double quotes so the single-quoted PowerShell wrapper below
    # doesn't get terminated mid-attribute.
    ssml = (
        '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en-US">'
        '<break time="400ms"/>'
        f'{ps_safe}'
        '</speak>'
    )
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.Rate = 1; "
        f"$s.SpeakSsml('{ssml}'); "
        "$s.Dispose()"
    )
    creationflags = 0
    if sys.platform == "win32":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
        creationflags=creationflags,
        check=False,
        timeout=15,
    )

def _pyttsx3_speak(text: str) -> None:
    # Fallback (non-Windows or PowerShell unavailable). Spawns a fresh engine
    # per utterance because pyttsx3 hates re-use across calls.
    if pyttsx3 is None:
        raise RuntimeError("pyttsx3 not installed and PowerShell unavailable")
    engine = pyttsx3.init()
    engine.setProperty("rate", 160)
    engine.say(text)
    engine.runAndWait()
    try:
        engine.stop()
    except Exception:
        pass

def _tts_worker():
    global _tts_alive
    # Pick a backend by probing once.
    backend = None
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", "$null"],
                check=True, timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            backend = _powershell_speak
            print("TTS backend: Windows PowerShell SAPI")
        except Exception as e:
            print(f"PowerShell unavailable ({type(e).__name__}: {e}); trying pyttsx3.")
    if backend is None and pyttsx3 is not None:
        backend = _pyttsx3_speak
        print("TTS backend: pyttsx3")
    if backend is None:
        print("WARN: no TTS backend available; continuing silent.")
        _tts_alive = False
        return

    while True:
        text = _tts_queue.get()
        if text is None:
            break
        try:
            backend(text)
        except Exception as e:
            print(f"TTS error speaking '{text}': {type(e).__name__}: {e}")

threading.Thread(target=_tts_worker, daemon=True).start()

def speak_async(text: str) -> None:
    if not text or not _tts_alive:
        return
    if _tts_queue.qsize() > 4:
        print(f"TTS backlog full; dropping '{text}'")
        return
    _tts_queue.put(text)

# Boot self-test: you should HEAR this, not just see it printed.
speak_async("speech ready")

# ---------------- Boot: camera ----------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Could not open webcam (index 0).\n"
          "Cause: no camera, in use by another app, or Windows privacy settings block it.\n"
          "Fix : close Zoom/Teams, then Settings -> Privacy -> Camera -> allow desktop apps.")
    sys.exit(1)

# ---------------- Drawing constants ----------------
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

def landmarks_to_vector(hand) -> np.ndarray:
    vec = np.empty(63, dtype=np.float32)
    for i, lm in enumerate(hand):
        vec[3 * i]     = lm.x
        vec[3 * i + 1] = lm.y
        vec[3 * i + 2] = lm.z
    return vec

# ---------------- State ----------------
candidate_label = None
candidate_streak = 0
last_committed_label = None

mode = "IDLE"
word_buffer: list[str] = []
min_confidence = MIN_CONFIDENCE

# ---------------- Word-buffer ops ----------------
def start_recording(reason: str = "key") -> None:
    global mode, word_buffer
    mode = "RECORDING"
    word_buffer = []
    speak_async("start")
    print(f"[{reason}] START -> RECORDING")

def stop_and_speak(reason: str = "key") -> None:
    global mode, word_buffer
    word = "".join(word_buffer).strip()
    if mode == "RECORDING":
        if word:
            speak_async(word)
        else:
            speak_async("empty")
    mode = "IDLE"
    word_buffer = []
    print(f"[{reason}] STOP -> spoke '{word}'")

def clear_buffer():
    global word_buffer
    word_buffer = []
    print("[key] buffer cleared")

def backspace():
    if word_buffer:
        removed = word_buffer.pop()
        print(f"[key] backspace -> removed '{removed}'")

def insert_space():
    if mode == "RECORDING":
        word_buffer.append(" ")
        print("[key] inserted space")

def full_reset():
    global mode, word_buffer, candidate_label, candidate_streak, last_committed_label
    mode = "IDLE"
    word_buffer = []
    candidate_label = None
    candidate_streak = 0
    last_committed_label = None
    print("[key] full reset")

def commit_gesture(label: str) -> None:
    """A gesture committed via the stability gate."""
    global mode, word_buffer
    if ENABLE_GESTURE_CONTROL and label == START_GESTURE:
        start_recording(reason="gesture")
        return
    if ENABLE_GESTURE_CONTROL and label == STOP_GESTURE:
        stop_and_speak(reason="gesture")
        return
    if mode == "RECORDING" and label not in SILENT_CLASSES \
            and label not in {START_GESTURE, STOP_GESTURE}:
        word_buffer.append(label)
        print(f"[gesture] appended '{label}' -> '{''.join(word_buffer)}'")

# ---------------- Main loop ----------------
print("Ready. Press 's' to start, sign letters, 'e' to speak. ESC to quit.")
try:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("WARN: dropped frame from webcam; retrying...")
            continue

        try:
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )
            result = detector.detect(mp_image)

            predicted_label = None
            confidence = 0.0
            top_k_pairs: list[tuple[str, float]] = []

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]

                # Skeleton
                for s_i, e_i in HAND_CONNECTIONS:
                    sp = (int(hand[s_i].x * w), int(hand[s_i].y * h))
                    ep = (int(hand[e_i].x * w), int(hand[e_i].y * h))
                    cv2.line(frame, sp, ep, (255, 255, 255), 2)
                for i, lm in enumerate(hand):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    color = (0, 255, 0) if i == 8 else (0, 0, 255)
                    cv2.circle(frame, (cx, cy), 5, color, cv2.FILLED)

                # Predict
                try:
                    vec = landmarks_to_vector(hand).reshape(1, -1)
                    probs = model.predict(vec, verbose=0)[0]
                    idx = int(np.argmax(probs))
                    predicted_label = str(class_names[idx])
                    confidence = float(probs[idx])
                    top_idx = np.argsort(probs)[::-1][:TOP_K]
                    top_k_pairs = [(str(class_names[i]), float(probs[i])) for i in top_idx]
                except Exception as e:
                    print(f"Predict error: {type(e).__name__}: {e}")

            # Stability gate
            if predicted_label is not None and confidence >= min_confidence:
                if predicted_label == candidate_label:
                    candidate_streak += 1
                else:
                    candidate_label = predicted_label
                    candidate_streak = 1
                if candidate_streak == STABILITY_FRAMES and candidate_label != last_committed_label:
                    last_committed_label = candidate_label
                    commit_gesture(candidate_label)
            else:
                candidate_label = None
                candidate_streak = 0
                if predicted_label is None:
                    last_committed_label = None

            # ---- HUD ----
            mode_color = (0, 255, 255) if mode == "RECORDING" else (180, 180, 180)
            cv2.putText(frame, f"MODE: {mode}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, mode_color, 2)
            cv2.putText(frame, f"thr={min_confidence:.2f}", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

            if predicted_label is not None:
                cv2.putText(frame,
                            f"{predicted_label} ({confidence:.2f}) [{candidate_streak}/{STABILITY_FRAMES}]",
                            (20, 105),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            # Top-K so you can see what the model is confused between
            for i, (lbl, p) in enumerate(top_k_pairs):
                bar_w = int(p * 180)
                y = 135 + i * 28
                cv2.rectangle(frame, (20, y - 14), (20 + bar_w, y + 4), (0, 180, 0), -1)
                cv2.putText(frame, f"{lbl}: {p:.2f}", (210, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            cv2.putText(frame, f"WORD: {''.join(word_buffer)}", (20, h - 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 200, 0), 2)
            cv2.putText(frame,
                        "s=start  e=end  c=clear  b=back  SPACE=' '  r=reset  +/- thr  ESC=quit",
                        (20, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow("ASL -> Speech (Word Mode)", frame)

            # ---- Keyboard ----
            key = cv2.waitKey(1) & 0xFF
            if key == 27:                       # ESC
                break
            elif key == ord('s'):
                start_recording()
            elif key == ord('e'):
                stop_and_speak()
            elif key == ord('c'):
                clear_buffer()
            elif key == ord('b'):
                backspace()
            elif key == ord(' '):
                insert_space()
            elif key == ord('r'):
                full_reset()
            elif key == ord('+') or key == ord('='):
                min_confidence = min(0.99, min_confidence + 0.05)
            elif key == ord('-') or key == ord('_'):
                min_confidence = max(0.10, min_confidence - 0.05)

        except Exception as e:
            # A bad frame should never kill the session
            print(f"Frame error ({type(e).__name__}): {e}")
            traceback.print_exc()
            continue

except KeyboardInterrupt:
    print("Interrupted by user.")
finally:
    cap.release()
    cv2.destroyAllWindows()
    _tts_queue.put(None)  # let the TTS worker exit cleanly
    print("Bye.")
