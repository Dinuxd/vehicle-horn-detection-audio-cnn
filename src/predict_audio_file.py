import argparse
from pathlib import Path
from typing import Iterator

import librosa
import numpy as np
import tensorflow as tf


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "horn_cnn_best.keras"
DEFAULT_NORM_STATS_PATH = ROOT_DIR / "models" / "norm_stats.npz"

TARGET_SR = 44100
WINDOW_SEC = 1.0
STEP_SEC = 0.25
N_SAMPLES = int(TARGET_SR * WINDOW_SEC)
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 512
POWER = 2.0
SILENCE_RMS = 0.005


def audio_to_logmel(audio: np.ndarray) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=TARGET_SR,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=POWER,
    )
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)


def iter_windows(audio: np.ndarray) -> Iterator[tuple[float, np.ndarray]]:
    if len(audio) < N_SAMPLES:
        audio = np.pad(audio, (0, N_SAMPLES - len(audio)), mode="constant")

    step = int(STEP_SEC * TARGET_SR)
    for start in range(0, len(audio) - N_SAMPLES + 1, step):
        yield start / TARGET_SR, audio[start:start + N_SAMPLES]


def predict_file(
    audio_path: Path,
    model: tf.keras.Model,
    mean: float,
    std: float,
    threshold: float,
) -> list[tuple[float, float]]:
    audio, _ = librosa.load(audio_path, sr=TARGET_SR, mono=True)
    detections: list[tuple[float, float]] = []

    for timestamp, segment in iter_windows(audio):
        rms = float(np.sqrt(np.mean(segment**2)))
        if rms < SILENCE_RMS:
            prob = 0.0
        else:
            mel = audio_to_logmel(segment)
            mel_norm = (mel - mean) / (std + 1e-9)
            model_input = mel_norm[np.newaxis, ..., np.newaxis]
            prob = float(model.predict(model_input, verbose=0)[0][0])

        if prob >= threshold:
            detections.append((timestamp, prob))

    return detections


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run vehicle horn detection on an audio file.")
    parser.add_argument("audio_file", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--norm-stats", type=Path, default=DEFAULT_NORM_STATS_PATH)
    parser.add_argument("--threshold", type=float, default=0.70)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = np.load(args.norm_stats)
    model = tf.keras.models.load_model(args.model)

    detections = predict_file(
        audio_path=args.audio_file,
        model=model,
        mean=float(stats["mean"]),
        std=float(stats["std"]),
        threshold=args.threshold,
    )

    if not detections:
        print("Decision: no horn")
        return

    max_prob = max(prob for _, prob in detections)
    print(f"Decision: HORN DETECTED ({len(detections)} windows, max probability {max_prob:.3f})")
    for timestamp, prob in detections[:20]:
        print(f"{timestamp:7.2f}s  probability={prob:.3f}")


if __name__ == "__main__":
    main()
