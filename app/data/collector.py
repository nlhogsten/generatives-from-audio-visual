import time
import csv
from datetime import datetime
from typing import Optional

import numpy as np
import cv2
import sounddevice as sd

from face_utils import init_face_mesh


HEADER = [
    "timestamp_iso",
    "rms",
    "zcr",
    "motion_energy",
    "brightness",
    "face_present",
]


def _audio_features(samples: np.ndarray) -> tuple[float, float]:
    """
    Compute simple audio features from mono float32 samples [-1, 1].
    Returns (rms, zcr).
    """
    if samples.ndim == 2:
        samples = samples[:, 0]
    # RMS
    rms = float(np.sqrt(np.mean(np.square(samples) + 1e-12)))
    # Zero crossing rate (per sample)
    signs = np.sign(samples)
    signs[signs == 0] = 1
    zc = np.mean(np.abs(np.diff(signs))) / 2.0
    return rms, float(zc)


def _video_features(frame_bgr: np.ndarray, prev_gray: Optional[np.ndarray], face_mesh) -> tuple[float, float, int, np.ndarray]:
    """
    Compute motion energy, brightness and face presence.
    Returns (motion_energy, brightness, face_present, gray_frame)
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray) / 255.0)

    motion_energy = 0.0
    if prev_gray is not None:
        diff = cv2.absdiff(gray, prev_gray)
        motion_energy = float(np.mean(diff) / 255.0)

    # Face presence using mediapipe face mesh
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    face_present = 1 if results.multi_face_landmarks else 0

    return motion_energy, brightness, face_present, gray


def collect_session(
    output_csv: str,
    duration_seconds: float = 30.0,
    interval_seconds: float = 1.0,
    camera_id: int = 0,
    sample_rate: int = 44100,
):
    """
    Collects audio+video features at a fixed interval and writes them to a CSV file.

    Columns written:
    - timestamp_iso
    - rms, zcr
    - motion_energy, brightness, face_present

    Note: This is a minimal collector designed for prototyping. It blocks for each
    audio window using sounddevice.rec and grabs one camera frame per interval.
    """
    face_mesh, _, _ = init_face_mesh()

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        raise RuntimeError("Failed to open camera for data collection")

    n_frames = int(sample_rate * interval_seconds)

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)

        start_time = time.time()
        prev_gray = None
        while (time.time() - start_time) < duration_seconds:
            # Record audio for the interval
            audio = sd.rec(frames=n_frames, samplerate=sample_rate, channels=1, dtype="float32")
            sd.wait()
            rms, zcr = _audio_features(audio)

            # Read a single video frame
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            motion, bright, face_present, prev_gray = _video_features(frame, prev_gray, face_mesh)

            ts = datetime.utcnow().isoformat()
            writer.writerow([ts, rms, zcr, motion, bright, face_present])
            f.flush()

    cap.release()
