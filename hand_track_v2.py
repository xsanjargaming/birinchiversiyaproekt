"""
hand_track_v2.py - speed-optimized ASL -> speech.

Differences vs hand_track.py:
  * Always-on recording. No start/stop gestures: pause your hand (~0.7s out of
    frame) and the buffered word is spoken automatically.
  * Rolling-vote stability gate (4-of-6 frames at high confidence) replaces the
    15-frame streak. Per-letter latency drops from ~500ms to ~150ms at 30fps.
  * Motion gate: skips classification while the hand is in transition between
    signs. Faster and removes a major source of misfires.
  * Direct model call (model(x, training=False)) instead of model.predict() -
    5-20x faster for this tiny MLP.
  * MediaPipe VIDEO running mode with detect_for_video() - uses inter-frame
    tracking, lower latency than IMAGE mode.
  * Persistent PowerShell SAPI process - no per-utterance subprocess startup,
    audio device stays warm, no first-phoneme clipping (so no SSML pause needed).

Keys:
  b      backspace last letter
  c      clear current word
  SPACE  speak current word immediately and clear
  + / -  raise / lower confidence threshold
  ESC    quit
"""

import subprocess
import sys
import threading
import time
import traceback
from collections import Counter, deque

import cv2
import mediapipe as mp
import numpy as np

# ---------------- Config ----------------
MODEL_PATH       = "results/squelette_model_kaggle.h5"
CLASSES_PATH     = "results/classes.npy"
LANDMARKER_PATH  = "hand_landmarker.task"

VOTE_WINDOW      = 6
VOTE_NEEDED      = 4
MIN_CONFIDENCE   = 0.65

MOTION_THRESHOLD = 0.04   # normalized-coord delta of wrist between frames
PAUSE_FINALIZE_S = 0.7    # seconds without a hand before speaking the word

SILENT_CLASSES   = {"nothing", "del", "space"}  # never appended to the buffer

# All HUD text + skeleton drawn in red so they stay readable over light/white
# backgrounds. BGR order in OpenCV.
COLOR_PRIMARY   = (0, 0, 255)      # bright red
COLOR_SECONDARY = (40, 40, 180)    # dim red, for less critical text
COLOR_INDEX_TIP = (0, 255, 0)      # green tip kept as a fixed reference point

# ---------------- Boot ----------------
try:
    import tensorflow as tf
except ImportError:
    print("ERROR: tensorflow not installed. Use Python 3.10-3.12 + pip install tensorflow.")
    sys.exit(1)

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    print(f"ERROR loading model: {type(e).__name__}: {e}")
    sys.exit(1)

# Warm up the model so the first real call isn't slow (graph build / autograph).
_warmup = np.zeros((1, 63), dtype=np.float32)
_ = model(_warmup, training=False)

try:
    class_names = np.load(CLASSES_PATH)
except FileNotFoundError:
    print(f"ERROR: missing {CLASSES_PATH}")
    sys.exit(1)

try:
    base_options = mp_python.BaseOptions(model_asset_path=LANDMARKER_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    detector = vision.HandLandmarker.create_from_options(options)
except RuntimeError as e:
    print(f"ERROR loading hand_landmarker.task: {e}")
    sys.exit(1)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: cannot open webcam.")
    sys.exit(1)
# Keep the camera buffer at 1 frame so we always read the latest image.
# Without this, OpenCV/DirectShow buffers ~5 frames and adds visible lag
# between the real hand and the displayed frame under load.
try:
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
except Exception:
    pass

# ---------------- Persistent PowerShell TTS ----------------
class PersistentTTS:
    """
    One long-lived PowerShell process owns a SpeechSynthesizer instance.
    Speak requests stream over stdin; engine and audio device stay warm,
    eliminating cold-start delay and first-phoneme clipping.
    """
    def __init__(self):
        self.proc = None
        self.alive = False
        self.lock = threading.Lock()
        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
            self.proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", "-"],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                creationflags=creationflags,
            )
            init = (
                "Add-Type -AssemblyName System.Speech\n"
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
                "$s.Rate = 2\n"                 # slightly faster default
                "$s.Speak(' ')\n"               # silent warm-up: opens audio device
            )
            self.proc.stdin.write(init)
            self.proc.stdin.flush()
            self.alive = True
            print("TTS: persistent PowerShell SAPI ready.")
        except Exception as e:
            print(f"TTS init failed ({type(e).__name__}: {e}); continuing silent.")

    def speak(self, text: str):
        if not self.alive or not text or self.proc is None or self.proc.stdin is None:
            return
        safe = text.replace("'", "''")
        try:
            with self.lock:
                self.proc.stdin.write(f"$s.Speak('{safe}')\n")
                self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            print(f"TTS pipe died ({e}); disabling.")
            self.alive = False

    def close(self):
        if self.proc and self.alive:
            try:
                self.proc.stdin.write("$s.Dispose(); exit\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()

tts = PersistentTTS()
tts.speak("ready")  # boot self-test

# ---------------- Helpers ----------------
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

def predict_label(vec: np.ndarray):
    """Direct __call__ - much faster than .predict() for a 63-input MLP."""
    probs = model(vec.reshape(1, -1), training=False).numpy()[0]
    idx = int(np.argmax(probs))
    return str(class_names[idx]), float(probs[idx]), probs

# ---------------- State ----------------
vote_window: deque = deque(maxlen=VOTE_WINDOW)
last_committed_label = None
prev_wrist = None
last_hand_time = time.time()
word_buffer: list[str] = []
min_confidence = MIN_CONFIDENCE
start_t = time.time()
last_ts_ms = -1   # enforces strictly increasing timestamps for detect_for_video

# Rolling FPS estimate for the on-screen indicator.
frame_times: deque = deque(maxlen=30)

# ---------------- Word ops ----------------
def finalize_word(reason: str):
    global word_buffer
    word = "".join(word_buffer).strip()
    if word:
        print(f"[{reason}] speak '{word}'")
        tts.speak(word)
    word_buffer = []

def append_letter(label: str):
    global last_committed_label
    word_buffer.append(label)
    last_committed_label = label
    print(f"+ {label}  -> {''.join(word_buffer)}")

# ---------------- Main loop ----------------
print("Running. Sign letters; pause to finalize. ESC to quit.")
try:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            continue
        t_now = time.time()
        frame_times.append(t_now)

        try:
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )
            ts_ms = int((t_now - start_t) * 1000)
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms
            result = detector.detect_for_video(mp_image, ts_ms)

            predicted_label = None
            confidence = 0.0
            motion = 0.0
            hand_present = bool(result.hand_landmarks)

            if hand_present:
                hand = result.hand_landmarks[0]
                last_hand_time = t_now

                # Draw skeleton (red so it shows on white backgrounds)
                for s_i, e_i in HAND_CONNECTIONS:
                    sp = (int(hand[s_i].x * w), int(hand[s_i].y * h))
                    ep = (int(hand[e_i].x * w), int(hand[e_i].y * h))
                    cv2.line(frame, sp, ep, COLOR_PRIMARY, 2)
                for i, lm in enumerate(hand):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    color = COLOR_INDEX_TIP if i == 8 else COLOR_PRIMARY
                    cv2.circle(frame, (cx, cy), 4, color, cv2.FILLED)

                # Motion gate (wrist delta in normalized coords).
                # On the first frame after the hand reappears, prev_wrist is
                # None -> we have no real motion estimate, so skip prediction
                # this frame to avoid committing an unsettled sign.
                wrist = (hand[0].x, hand[0].y)
                first_frame_after_gap = prev_wrist is None
                if not first_frame_after_gap:
                    motion = ((wrist[0] - prev_wrist[0]) ** 2 +
                              (wrist[1] - prev_wrist[1]) ** 2) ** 0.5
                prev_wrist = wrist

                if not first_frame_after_gap and motion < MOTION_THRESHOLD:
                    vec = landmarks_to_vector(hand)
                    label, conf, _ = predict_label(vec)
                    predicted_label = label
                    confidence = conf
                    if conf >= min_confidence:
                        vote_window.append(label)
                else:
                    # Hand is in motion - clear the vote so a stale streak
                    # can't fire as soon as the hand stops.
                    vote_window.clear()
            else:
                prev_wrist = None
                vote_window.clear()
                # Auto-finalize on pause.
                if word_buffer and (t_now - last_hand_time) >= PAUSE_FINALIZE_S:
                    finalize_word("pause")
                # Hand left frame -> next instance of any letter is fair game.
                last_committed_label = None

            # Vote: if VOTE_NEEDED of the last VOTE_WINDOW agree, commit.
            if len(vote_window) >= VOTE_NEEDED:
                most_common, count = Counter(vote_window).most_common(1)[0]
                if (count >= VOTE_NEEDED
                        and most_common != last_committed_label
                        and most_common not in SILENT_CLASSES):
                    append_letter(most_common)
                    vote_window.clear()  # prevent immediate re-fire

            # ---- HUD (all red so it stays readable on white backgrounds) ----
            fps = 0.0
            if len(frame_times) >= 2:
                fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0] + 1e-6)
            cv2.putText(frame, f"{fps:4.1f} fps  thr={min_confidence:.2f}",
                        (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_SECONDARY, 1)

            if predicted_label is not None:
                cv2.putText(frame, f"{predicted_label}  {confidence:.2f}",
                            (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_PRIMARY, 2)

            still = motion < MOTION_THRESHOLD
            cv2.putText(frame,
                        f"motion={motion:.3f} {'[still]' if still else '[moving]'}",
                        (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        COLOR_SECONDARY if still else COLOR_PRIMARY, 1)

            cv2.putText(frame, f"WORD: {''.join(word_buffer)}",
                        (20, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.95, COLOR_PRIMARY, 2)
            cv2.putText(frame, "b=back  c=clear  SPACE=speak  +/- thr  ESC=quit",
                        (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_SECONDARY, 1)

            cv2.imshow("ASL -> Speech v2", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            elif key == ord('b'):
                if word_buffer:
                    removed = word_buffer.pop()
                    print(f"backspace -> '{removed}'")
            elif key == ord('c'):
                word_buffer.clear()
                print("cleared")
            elif key == ord(' '):
                finalize_word("manual")
            elif key in (ord('+'), ord('=')):
                min_confidence = min(0.99, min_confidence + 0.05)
            elif key in (ord('-'), ord('_')):
                min_confidence = max(0.10, min_confidence - 0.05)

        except Exception as e:
            print(f"Frame error ({type(e).__name__}): {e}")
            traceback.print_exc()
            continue
finally:
    cap.release()
    cv2.destroyAllWindows()
    tts.close()
    print("Bye.")
