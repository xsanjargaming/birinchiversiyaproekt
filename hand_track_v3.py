"""
hand_track_v3.py - two-hand support + phrase signs (record-by-example).

What's new vs v2:
  * Tracks up to TWO hands. MediaPipe handedness ("Left"/"Right") is used to
    order the feature vector deterministically.
  * Two recognition paths:
      - one hand visible  -> existing Kaggle letter model (A-Z)
      - two hands visible -> phrase recognizer (k-nearest-neighbour against
                              your saved exemplars)
  * Record-by-example training. Press 't', type a phrase name in the terminal,
    hold the sign for ~1 second; the program stores a handful of normalized
    126-dim exemplars. Phrases persist in phrase_library.npz across runs.
  * Per-hand wrist-relative normalization for phrase features so position and
    distance from the camera no longer matter (the letter model still uses
    raw coords because that's how it was trained).

Limits to know:
  * Phrase recognition is STATIC (single-frame). It can't tell two phrases
    apart that share the same instantaneous handshape but differ in motion.
    Truly dynamic signs ("hello" wave, "thank you" forward motion) need a
    temporal model and a video-clip dataset. That's v4 territory.

Keys:
  t        record a new phrase (terminal prompt for name)
  T        delete a phrase (terminal prompt for name)
  l        list saved phrases in the terminal
  b        backspace last letter from the word buffer
  c        clear word buffer
  SPACE    speak word buffer immediately and clear
  + / -    raise / lower confidence threshold (letter mode)
  ESC      quit
"""

import os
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
MODEL_PATH         = "results/squelette_model_kaggle.h5"
CLASSES_PATH       = "results/classes.npy"
LANDMARKER_PATH    = "hand_landmarker.task"
PHRASE_DB_PATH     = "phrase_library.npz"

VOTE_WINDOW        = 6
VOTE_NEEDED        = 4
MIN_CONFIDENCE     = 0.65
MOTION_THRESHOLD   = 0.04
PAUSE_FINALIZE_S   = 0.7
SILENT_CLASSES     = {"nothing", "del"}
# "space" is intentionally NOT silent: it commits a literal ' ' into the
# word buffer (rendered as '_' in the HUD), and SAPI's natural prosody
# turns it into a brief pause when the word is spoken.
SPACE_CLASS        = "space"
SPACE_DISPLAY_CHAR = "_"

# Phrase recognition tuning
PHRASE_DISTANCE_MAX = 0.55     # normalized-coord Euclidean distance threshold
PHRASE_VOTE_NEEDED  = 4        # of last VOTE_WINDOW frames
PHRASE_RECORD_SECONDS = 1.2
PHRASE_EXEMPLARS    = 6        # how many samples to keep per phrase

COLOR_PRIMARY   = (0, 0, 255)
COLOR_SECONDARY = (40, 40, 180)
COLOR_INDEX_TIP = (0, 255, 0)

# ---------------- Boot ----------------
try:
    import tensorflow as tf
except ImportError:
    print("ERROR: tensorflow not installed.")
    sys.exit(1)

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

try:
    letter_model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    print(f"ERROR loading letter model: {type(e).__name__}: {e}")
    sys.exit(1)
_ = letter_model(np.zeros((1, 63), dtype=np.float32), training=False)  # warmup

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
        num_hands=2,                     # <-- v3: two hands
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
try:
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
except Exception:
    pass

# ---------------- Persistent PowerShell TTS ----------------
class PersistentTTS:
    def __init__(self):
        self.proc = None
        self.alive = False
        self.lock = threading.Lock()
        try:
            cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
            self.proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", "-"],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                text=True, encoding="utf-8", creationflags=cflags,
            )
            init = (
                "Add-Type -AssemblyName System.Speech\n"
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
                "$s.Rate = 2\n"
                "$s.Speak(' ')\n"
            )
            self.proc.stdin.write(init); self.proc.stdin.flush()
            self.alive = True
            print("TTS: persistent PowerShell SAPI ready.")
        except Exception as e:
            print(f"TTS init failed ({type(e).__name__}: {e}); silent mode.")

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
tts.speak("ready")

# ---------------- Phrase library ----------------
def load_phrase_db() -> dict:
    if not os.path.exists(PHRASE_DB_PATH):
        return {}
    try:
        with np.load(PHRASE_DB_PATH, allow_pickle=False) as f:
            return {k: f[k].astype(np.float32) for k in f.files}
    except Exception as e:
        print(f"WARN: phrase library at {PHRASE_DB_PATH} unreadable ({e}); starting empty.")
        return {}

def save_phrase_db(db: dict) -> None:
    try:
        np.savez(PHRASE_DB_PATH, **db)
    except Exception as e:
        print(f"ERROR saving phrase library: {e}")

phrase_db: dict = load_phrase_db()
print(f"Phrase library: {len(phrase_db)} phrase(s) loaded "
      f"{'(' + ', '.join(phrase_db.keys()) + ')' if phrase_db else ''}")

# ---------------- Feature extraction ----------------
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

def hand_to_raw_vec(hand) -> np.ndarray:
    """63-dim raw coords (used by the letter model - trained without normalization)."""
    vec = np.empty(63, dtype=np.float32)
    for i, lm in enumerate(hand):
        vec[3*i]     = lm.x
        vec[3*i + 1] = lm.y
        vec[3*i + 2] = lm.z
    return vec

def hand_to_normalized_vec(hand) -> np.ndarray:
    """63-dim, wrist-centred and scaled by max distance from wrist.
    Used for phrase features so position and camera distance don't matter."""
    pts = np.array([(lm.x, lm.y, lm.z) for lm in hand], dtype=np.float32)
    pts -= pts[0]                                     # wrist-relative
    scale = float(np.max(np.linalg.norm(pts, axis=1)))
    if scale > 1e-6:
        pts /= scale
    return pts.flatten()

def order_hands_by_handedness(hand_landmarks_list, handedness_list):
    """Return (left_hand_or_None, right_hand_or_None). MediaPipe's labels are
    from the camera's POV; they're stable across frames within a session,
    which is what we need for deterministic feature ordering."""
    left, right = None, None
    for hand, hd in zip(hand_landmarks_list, handedness_list):
        label = hd[0].category_name if hd else ""
        if label == "Left" and left is None:
            left = hand
        elif label == "Right" and right is None:
            right = hand
        else:
            # Fallback: fill whichever slot is empty
            if left is None:
                left = hand
            elif right is None:
                right = hand
    return left, right

def two_hand_phrase_vector(left, right) -> np.ndarray:
    """126-dim normalized feature for phrase KNN. Missing hands -> zeros."""
    v = np.zeros(126, dtype=np.float32)
    if left is not None:
        v[:63] = hand_to_normalized_vec(left)
    if right is not None:
        v[63:] = hand_to_normalized_vec(right)
    return v

# ---------------- Recognizers ----------------
def predict_letter(hand) -> tuple[str, float]:
    vec = hand_to_raw_vec(hand).reshape(1, -1)
    probs = letter_model(vec, training=False).numpy()[0]
    idx = int(np.argmax(probs))
    return str(class_names[idx]), float(probs[idx])

def predict_phrase(vec126: np.ndarray) -> tuple[str | None, float]:
    """Nearest exemplar across all phrases. Returns (name, distance) or (None, inf)."""
    if not phrase_db:
        return None, float("inf")
    best_name, best_dist = None, float("inf")
    for name, exemplars in phrase_db.items():
        # exemplars: shape (N, 126)
        diffs = exemplars - vec126
        dists = np.sqrt(np.einsum("ij,ij->i", diffs, diffs))
        d = float(dists.min())
        if d < best_dist:
            best_dist = d
            best_name = name
    return best_name, best_dist

# ---------------- Phrase recording flow ----------------
recording = False
recording_name: str | None = None
recording_until: float = 0.0
recording_samples: list[np.ndarray] = []

def start_recording():
    """Blocking terminal prompt, then arm capture for the next ~1.2s of frames."""
    global recording, recording_name, recording_until, recording_samples
    print("\n--- RECORD PHRASE ---")
    print("Hold the two-hand sign steady. Type a phrase name and press Enter.")
    try:
        name = input("Phrase name: ").strip()
    except EOFError:
        name = ""
    if not name:
        print("(cancelled)")
        return
    recording_name = name
    recording_samples = []
    recording_until = time.time() + PHRASE_RECORD_SECONDS
    recording = True
    print(f"Recording '{name}' for {PHRASE_RECORD_SECONDS:.1f}s... hold steady.")
    tts.speak(f"recording {name}")

def finish_recording():
    """Pick the most stable PHRASE_EXEMPLARS samples and store them."""
    global recording, recording_name, recording_samples
    if recording_name and recording_samples:
        samples = np.stack(recording_samples)
        # Keep up to PHRASE_EXEMPLARS evenly spaced samples for diversity.
        if len(samples) > PHRASE_EXEMPLARS:
            idx = np.linspace(0, len(samples) - 1, PHRASE_EXEMPLARS).astype(int)
            samples = samples[idx]
        phrase_db[recording_name] = samples.astype(np.float32)
        save_phrase_db(phrase_db)
        print(f"Saved '{recording_name}' with {len(samples)} exemplars.")
        tts.speak(f"saved {recording_name}")
    else:
        print(f"No two-hand frames captured; '{recording_name}' not saved.")
        tts.speak("recording failed")
    recording = False
    recording_name = None
    recording_samples = []

def delete_phrase():
    try:
        name = input("Delete phrase name: ").strip()
    except EOFError:
        return
    if name in phrase_db:
        del phrase_db[name]
        save_phrase_db(phrase_db)
        print(f"Deleted '{name}'.")
    else:
        print(f"No phrase named '{name}'.")

def list_phrases():
    if not phrase_db:
        print("(phrase library is empty)")
        return
    for name, ex in phrase_db.items():
        print(f"  {name}  ({len(ex)} exemplars)")

# ---------------- State ----------------
vote_window: deque = deque(maxlen=VOTE_WINDOW)
phrase_vote_window: deque = deque(maxlen=VOTE_WINDOW)
last_committed_label: str | None = None
last_committed_phrase: str | None = None

prev_wrists: list = [None, None]
last_hand_time = time.time()
word_buffer: list[str] = []
min_confidence = MIN_CONFIDENCE
start_t = time.time()
last_ts_ms = -1
frame_times: deque = deque(maxlen=30)

def finalize_word(reason: str):
    global word_buffer
    word = "".join(word_buffer).strip()
    if word:
        print(f"[{reason}] speak '{word}'")
        tts.speak(word)
    word_buffer = []

def display_word() -> str:
    """Render the buffer for human readers: literal spaces become underscores."""
    return "".join(word_buffer).replace(" ", SPACE_DISPLAY_CHAR)

def append_letter(label: str):
    global last_committed_label
    # The "space" gesture stores a real ' ' in the buffer so SAPI pronounces
    # it as a natural pause; only the on-screen rendering swaps it for '_'.
    char = " " if label == SPACE_CLASS else label
    word_buffer.append(char)
    last_committed_label = label
    print(f"+ {label}  -> {display_word()}")

def commit_phrase(name: str):
    global last_committed_phrase, word_buffer
    # If a partial word is in the buffer, finalize it first so the phrase
    # comes out as a separate utterance.
    if word_buffer:
        finalize_word("phrase-flush")
    last_committed_phrase = name
    print(f"[phrase] {name}")
    tts.speak(name)

# ---------------- Main loop ----------------
print("Running. Sign letters (1 hand) or phrases (2 hands). 't' to record. ESC to quit.")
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

            hands = result.hand_landmarks or []
            handed = result.handedness or []
            n_hands = len(hands)

            left_hand, right_hand = order_hands_by_handedness(hands, handed)

            # Draw all detected hands
            for hi, hand in enumerate(hands):
                for s_i, e_i in HAND_CONNECTIONS:
                    sp = (int(hand[s_i].x * w), int(hand[s_i].y * h))
                    ep = (int(hand[e_i].x * w), int(hand[e_i].y * h))
                    cv2.line(frame, sp, ep, COLOR_PRIMARY, 2)
                for i, lm in enumerate(hand):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    color = COLOR_INDEX_TIP if i == 8 else COLOR_PRIMARY
                    cv2.circle(frame, (cx, cy), 4, color, cv2.FILLED)

            # Motion gate: avg wrist motion across visible hands
            motion = 0.0
            unsettled = False
            if n_hands > 0:
                last_hand_time = t_now
                wrist_positions = [(hand[0].x, hand[0].y) for hand in hands]
                if all(prev_wrists[i] is not None for i in range(min(n_hands, 2))):
                    deltas = []
                    for i, w_now in enumerate(wrist_positions[:2]):
                        w_prev = prev_wrists[i]
                        if w_prev is not None:
                            deltas.append(((w_now[0]-w_prev[0])**2 + (w_now[1]-w_prev[1])**2)**0.5)
                    motion = max(deltas) if deltas else 0.0
                else:
                    unsettled = True
                # Refresh prev_wrists
                for i in range(2):
                    prev_wrists[i] = wrist_positions[i] if i < n_hands else None
            else:
                prev_wrists = [None, None]
                vote_window.clear()
                phrase_vote_window.clear()
                if word_buffer and (t_now - last_hand_time) >= PAUSE_FINALIZE_S:
                    finalize_word("pause")
                last_committed_label = None
                last_committed_phrase = None

            # ---- RECORDING MODE ----
            if recording:
                if n_hands == 2 and not unsettled and motion < MOTION_THRESHOLD:
                    recording_samples.append(two_hand_phrase_vector(left_hand, right_hand))
                if t_now >= recording_until:
                    finish_recording()

            # ---- INFERENCE ----
            predicted_label = None
            predicted_conf  = 0.0
            phrase_name = None
            phrase_dist = float("inf")

            if not recording and not unsettled and motion < MOTION_THRESHOLD and n_hands > 0:
                if n_hands == 2:
                    vec126 = two_hand_phrase_vector(left_hand, right_hand)
                    phrase_name, phrase_dist = predict_phrase(vec126)
                    if phrase_name is not None and phrase_dist <= PHRASE_DISTANCE_MAX:
                        phrase_vote_window.append(phrase_name)
                    else:
                        phrase_vote_window.clear()
                else:
                    # Single hand -> letter model
                    label, conf = predict_letter(hands[0])
                    predicted_label = label
                    predicted_conf = conf
                    if conf >= min_confidence:
                        vote_window.append(label)

            # Vote: letter
            if len(vote_window) >= VOTE_NEEDED:
                most_common, count = Counter(vote_window).most_common(1)[0]
                if (count >= VOTE_NEEDED
                        and most_common != last_committed_label
                        and most_common not in SILENT_CLASSES):
                    append_letter(most_common)
                    vote_window.clear()

            # Vote: phrase
            if len(phrase_vote_window) >= PHRASE_VOTE_NEEDED:
                pname, pcount = Counter(phrase_vote_window).most_common(1)[0]
                if pcount >= PHRASE_VOTE_NEEDED and pname != last_committed_phrase:
                    commit_phrase(pname)
                    phrase_vote_window.clear()

            # ---- HUD ----
            fps = (len(frame_times)-1) / (frame_times[-1]-frame_times[0] + 1e-6) if len(frame_times) >= 2 else 0.0
            cv2.putText(frame, f"{fps:4.1f} fps  thr={min_confidence:.2f}  hands={n_hands}",
                        (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_SECONDARY, 1)

            mode_label = "PHRASE" if n_hands == 2 else ("LETTER" if n_hands == 1 else "IDLE")
            cv2.putText(frame, f"MODE: {mode_label}", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_PRIMARY, 2)

            if predicted_label is not None:
                cv2.putText(frame, f"{predicted_label}  {predicted_conf:.2f}",
                            (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_PRIMARY, 2)
            if phrase_name is not None:
                cv2.putText(frame, f"phrase: {phrase_name}  d={phrase_dist:.2f}",
                            (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_PRIMARY, 2)

            still = motion < MOTION_THRESHOLD and not unsettled
            cv2.putText(frame,
                        f"motion={motion:.3f} {'[still]' if still else '[moving]'}",
                        (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        COLOR_SECONDARY if still else COLOR_PRIMARY, 1)

            if recording:
                t_left = max(0.0, recording_until - t_now)
                cv2.putText(frame, f"REC '{recording_name}' {t_left:.1f}s  samples={len(recording_samples)}",
                            (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_PRIMARY, 2)

            cv2.putText(frame, f"WORD: {display_word()}",
                        (20, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.95, COLOR_PRIMARY, 2)
            cv2.putText(frame,
                        "t=record  T=delete  l=list  b=back  c=clear  SPACE=speak  +/- thr  ESC=quit",
                        (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_SECONDARY, 1)

            cv2.imshow("ASL -> Speech v3", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            elif key == ord('t'):
                if not recording:
                    start_recording()
            elif key == ord('T'):
                delete_phrase()
            elif key == ord('l'):
                list_phrases()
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
