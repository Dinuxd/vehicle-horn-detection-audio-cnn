import argparse
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import sounddevice as sd
import tensorflow as tf


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "horn_cnn_best.keras"
DEFAULT_NORM_STATS_PATH = ROOT_DIR / "models" / "norm_stats.npz"

TARGET_SR = 44100
DURATION = 1.0
N_SAMPLES = int(TARGET_SR * DURATION)
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 512
POWER = 2.0

RECORD_SECONDS = 20.0
STEP_SEC = 0.25
HORN_THRESHOLD = 0.70
EMA_ALPHA = 0.4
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
    logmel = librosa.power_to_db(mel, ref=np.max)
    return logmel.astype(np.float32)


def record_audio(duration_sec: float) -> np.ndarray:
    total_samples = int(TARGET_SR * duration_sec)
    print(f"Recording {duration_sec:.1f}s of audio...")
    audio = sd.rec(frames=total_samples, samplerate=TARGET_SR, channels=1, dtype="float32")
    sd.wait()
    print("Recording complete.")
    return audio.flatten()


def evaluate_clip(
    audio: np.ndarray,
    model: tf.keras.Model,
    mean: float,
    std: float,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    step = int(STEP_SEC * TARGET_SR)
    times: list[float] = []
    probs: list[float] = []
    smooth_probs: list[float] = []

    smooth = 0.0
    for start in range(0, len(audio) - N_SAMPLES + 1, step):
        segment = audio[start:start + N_SAMPLES]
        rms = float(np.sqrt(np.mean(segment**2)))

        if rms < SILENCE_RMS:
            prob = 0.0
        else:
            mel = audio_to_logmel(segment)
            mel_norm = (mel - mean) / (std + 1e-9)
            mel_norm = mel_norm[np.newaxis, ..., np.newaxis]
            prob = float(model.predict(mel_norm, verbose=0)[0][0])

        smooth = EMA_ALPHA * prob + (1.0 - EMA_ALPHA) * smooth
        times.append(start / TARGET_SR)
        probs.append(prob)
        smooth_probs.append(smooth)

    return np.array(times), np.array(probs), np.array(smooth_probs)


def plot_probs(times: np.ndarray, probs: np.ndarray, smooth_probs: np.ndarray, threshold: float) -> None:
    plt.figure(figsize=(10, 4))
    plt.plot(times, probs, label="probability", alpha=0.5)
    plt.plot(times, smooth_probs, label="smoothed probability", linewidth=2)
    plt.axhline(threshold, color="red", linestyle="--", label="threshold")
    plt.xlabel("Time (s)")
    plt.ylabel("Horn probability")
    plt.title("Vehicle horn probability over recorded clip")
    plt.legend()
    plt.tight_layout()
    plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record microphone audio and run horn detection.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--norm-stats", type=Path, default=DEFAULT_NORM_STATS_PATH)
    parser.add_argument("--record-seconds", type=float, default=RECORD_SECONDS)
    parser.add_argument("--threshold", type=float, default=HORN_THRESHOLD)
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = np.load(args.norm_stats)
    mean = float(stats["mean"])
    std = float(stats["std"])
    model = tf.keras.models.load_model(args.model)
    print("Loaded model and normalization stats.")

    audio = record_audio(args.record_seconds)
    times, probs, smooth_probs = evaluate_clip(audio, model, mean, std, args.threshold)

    max_prob = float(np.max(probs)) if len(probs) else 0.0
    max_smooth = float(np.max(smooth_probs)) if len(smooth_probs) else 0.0
    horn_detected = max_smooth >= args.threshold

    print(f"Windows evaluated: {len(probs)}")
    print(f"Max probability: {max_prob:.3f}")
    print(f"Max smoothed probability: {max_smooth:.3f}")
    print("Decision: HORN DETECTED" if horn_detected else "Decision: no horn")

    if not args.no_plot:
        plot_probs(times, probs, smooth_probs, args.threshold)


if __name__ == "__main__":
    main()
