import time
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd
import tflite_runtime.interpreter as tflite


ROOT_DIR = Path(__file__).resolve().parents[1]
TFLITE_PATH = ROOT_DIR / "models" / "horn_model.tflite"
NORM_PATH = ROOT_DIR / "models" / "norm_stats.npz"

TARGET_SR = 44100
WINDOW_SEC = 1.0
STEP_SEC = 0.25
BLOCK_SEC = 0.05
THRESHOLD = 0.70
SILENCE_RMS = 0.005

N_SAMPLES = int(TARGET_SR * WINDOW_SEC)
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 512


def hz_to_mel(freq: float) -> float:
    return 2595.0 * np.log10(1.0 + freq / 700.0)


def mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float = 0.0, fmax: Optional[float] = None) -> np.ndarray:
    if fmax is None:
        fmax = sr / 2

    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0, sr / 2, n_freqs)
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    bins = np.clip(bins, 0, n_freqs - 1)

    filterbank = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = bins[i], bins[i + 1], bins[i + 2]
        if center == left:
            center += 1
        if right == center:
            right += 1
        if right <= left:
            continue

        filterbank[i, left:center] = (fft_freqs[left:center] - hz[i]) / (hz[i + 1] - hz[i] + 1e-9)
        filterbank[i, center:right] = (hz[i + 2] - fft_freqs[center:right]) / (hz[i + 2] - hz[i + 1] + 1e-9)

    return filterbank


STFT_WINDOW = np.hanning(N_FFT).astype(np.float32)
MEL_FILTERBANK = mel_filterbank(TARGET_SR, N_FFT, N_MELS)


def logmel_1s(audio: np.ndarray) -> np.ndarray:
    pad = N_FFT // 2
    audio = np.pad(audio, (pad, pad), mode="reflect").astype(np.float32)
    n_frames = 1 + (len(audio) - N_FFT) // HOP_LENGTH

    power = np.empty((n_frames, N_FFT // 2 + 1), dtype=np.float32)
    for i in range(n_frames):
        start = i * HOP_LENGTH
        frame = audio[start:start + N_FFT] * STFT_WINDOW
        spec = np.fft.rfft(frame, n=N_FFT)
        power[i] = (spec.real**2 + spec.imag**2).astype(np.float32)

    mel = (MEL_FILTERBANK @ power.T).astype(np.float32)
    mel = np.maximum(mel, 1e-10)
    log_mel = 10.0 * np.log10(mel)
    log_mel -= 10.0 * np.log10(np.max(mel) + 1e-10)
    return log_mel


class HornDetector:
    def __init__(self, model_path: Path, norm_path: Path) -> None:
        stats = np.load(norm_path)
        self.mean = float(stats["mean"])
        self.std = float(stats["std"])

        self.interpreter = tflite.Interpreter(model_path=str(model_path), num_threads=2)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()[0]
        self.output_details = self.interpreter.get_output_details()[0]

        print(f"Loaded normalization stats: {norm_path}")
        print(f"Loaded TFLite model: {model_path}")
        print(f"Input shape: {self.input_details['shape']}")

    def preprocess(self, audio: np.ndarray) -> np.ndarray:
        if len(audio) < N_SAMPLES:
            audio = np.pad(audio, (0, N_SAMPLES - len(audio)))
        else:
            audio = audio[-N_SAMPLES:]

        log_mel = logmel_1s(audio)
        log_mel = (log_mel - self.mean) / (self.std + 1e-9)
        return log_mel[np.newaxis, ..., np.newaxis].astype(np.float32)

    def predict_prob(self, audio: np.ndarray) -> float:
        model_input = self.preprocess(audio)
        self.interpreter.set_tensor(self.input_details["index"], model_input)
        self.interpreter.invoke()
        return float(self.interpreter.get_tensor(self.output_details["index"])[0, 0])


ring = np.zeros(N_SAMPLES, dtype=np.float32)
write_pos = 0
filled = 0


def add_samples(samples: np.ndarray) -> None:
    global write_pos, filled
    samples = samples.astype(np.float32).flatten()
    sample_count = len(samples)

    if sample_count >= N_SAMPLES:
        ring[:] = samples[-N_SAMPLES:]
        write_pos = 0
        filled = N_SAMPLES
        return

    end = write_pos + sample_count
    if end <= N_SAMPLES:
        ring[write_pos:end] = samples
    else:
        part = N_SAMPLES - write_pos
        ring[write_pos:] = samples[:part]
        ring[:end - N_SAMPLES] = samples[part:]

    write_pos = (write_pos + sample_count) % N_SAMPLES
    filled = min(N_SAMPLES, filled + sample_count)


def get_last_window() -> Optional[np.ndarray]:
    if filled < N_SAMPLES:
        return None
    if write_pos == 0:
        return ring.copy()
    return np.concatenate([ring[write_pos:], ring[:write_pos]]).copy()


def callback(indata: np.ndarray, frames: int, time_info, status) -> None:
    if status:
        print(status)
    add_samples(indata[:, 0])


def main() -> None:
    detector = HornDetector(TFLITE_PATH, NORM_PATH)
    next_infer = time.time() + WINDOW_SEC
    blocksize = int(TARGET_SR * BLOCK_SEC)

    print("Running continuous horn detection. Press Ctrl+C to stop.")
    with sd.InputStream(
        samplerate=TARGET_SR,
        channels=1,
        dtype="float32",
        blocksize=blocksize,
        callback=callback,
    ):
        while True:
            now = time.time()
            if now >= next_infer:
                next_infer = now + STEP_SEC
                audio = get_last_window()
                if audio is None:
                    continue

                rms = float(np.sqrt(np.mean(audio * audio)))
                if rms < SILENCE_RMS:
                    print(f"silence rms={rms:.4f}")
                    continue

                prob = detector.predict_prob(audio)
                if prob >= THRESHOLD:
                    print(f"HORN DETECTED prob={prob:.2f} rms={rms:.4f}")
                else:
                    print(f"no horn prob={prob:.2f} rms={rms:.4f}")

            time.sleep(0.01)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
