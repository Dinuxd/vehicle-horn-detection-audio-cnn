import argparse
import random
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter, resample_poly


ROOT_DIR = Path(__file__).resolve().parents[1]
TARGET_TOTAL_FILES = 5500
TARGET_SECONDS = 1.0
RNG_SEED = 42

random.seed(RNG_SEED)
np.random.seed(RNG_SEED)


def to_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio
    return audio.mean(axis=1)


def fix_length(audio: np.ndarray, sr: int, seconds: float) -> np.ndarray:
    target_len = int(sr * seconds)
    if len(audio) == target_len:
        return audio
    if len(audio) > target_len:
        return audio[:target_len]
    return np.pad(audio, (0, target_len - len(audio)), mode="constant")


def safe_normalize(audio: np.ndarray, peak: float = 0.98) -> np.ndarray:
    max_abs = np.max(np.abs(audio)) + 1e-9
    if max_abs > peak:
        audio = audio * (peak / max_abs)
    return audio


def unique_path(out_dir: Path, base_name: str) -> Path:
    path = out_dir / base_name
    if not path.exists():
        return path

    stem = path.stem
    suffix = path.suffix
    index = 1
    while True:
        candidate = out_dir / f"{stem}_{index}{suffix}"
        if not candidate.exists():
            return candidate
        index += 1


def aug_gain(audio: np.ndarray, sr: int) -> tuple[np.ndarray, str]:
    db = random.uniform(-6, 6)
    gain = 10 ** (db / 20)
    return audio * gain, f"gain{db:+.1f}dB"


def aug_noise(audio: np.ndarray, sr: int) -> tuple[np.ndarray, str]:
    snr_db = random.uniform(10, 30)
    sig_rms = np.sqrt(np.mean(audio**2) + 1e-9)
    noise_rms = sig_rms / (10 ** (snr_db / 20))
    noise = np.random.normal(0, noise_rms, size=audio.shape)
    return audio + noise, f"noiseSNR{snr_db:.0f}"


def aug_shift(audio: np.ndarray, sr: int) -> tuple[np.ndarray, str]:
    max_shift = int(0.12 * sr)
    shift = random.randint(-max_shift, max_shift)
    if shift == 0:
        return audio, "shift0"

    if shift > 0:
        shifted = np.pad(audio, (shift, 0), mode="constant")[:len(audio)]
    else:
        shifted = np.pad(audio, (0, -shift), mode="constant")[-shift:]
        shifted = np.pad(shifted, (0, len(audio) - len(shifted)), mode="constant")

    return shifted, f"shift{shift}"


def butter_filter(audio: np.ndarray, sr: int, kind: str = "lowpass") -> tuple[np.ndarray, str]:
    nyq = sr / 2
    if kind == "lowpass":
        cutoff = random.uniform(2000, min(8000, nyq - 100))
        b, a = butter(4, cutoff / nyq, btype="low")
        return lfilter(b, a, audio), f"low{int(cutoff)}"

    if kind == "highpass":
        cutoff = random.uniform(80, 500)
        b, a = butter(4, cutoff / nyq, btype="high")
        return lfilter(b, a, audio), f"high{int(cutoff)}"

    low = random.uniform(200, 1500)
    high = random.uniform(2000, min(8000, nyq - 100))
    if high <= low + 100:
        high = low + 300
    b, a = butter(4, [low / nyq, high / nyq], btype="band")
    return lfilter(b, a, audio), f"band{int(low)}-{int(high)}"


def aug_clipping(audio: np.ndarray, sr: int) -> tuple[np.ndarray, str]:
    threshold = random.uniform(0.4, 0.9)
    clipped = np.clip(audio, -threshold, threshold)
    clipped = clipped / (threshold + 1e-9) * 0.9
    return clipped, f"clip{threshold:.2f}"


def aug_speed(audio: np.ndarray, sr: int) -> tuple[np.ndarray, str]:
    speed = random.uniform(0.85, 1.15)
    up = 1000
    down = int(up * speed)
    shifted = resample_poly(audio, up=up, down=down)
    shifted = fix_length(shifted, sr, TARGET_SECONDS)
    return shifted, f"speed{speed:.2f}"


def aug_reverb(audio: np.ndarray, sr: int) -> tuple[np.ndarray, str]:
    ir_len = int(sr * random.uniform(0.08, 0.25))
    t = np.linspace(0, 1, ir_len)
    impulse = np.exp(-random.uniform(3, 8) * t)

    for _ in range(random.randint(2, 6)):
        impulse[random.randint(0, ir_len - 1)] += random.uniform(0.2, 0.8)

    impulse = impulse / (np.sum(np.abs(impulse)) + 1e-9)
    reverb = np.convolve(audio, impulse, mode="full")[:len(audio)]
    mix = random.uniform(0.15, 0.5)
    return (1 - mix) * audio + mix * reverb, f"reverb{mix:.2f}"


AUGMENTATIONS = [aug_gain, aug_noise, aug_shift, aug_clipping, aug_speed, aug_reverb]
FILTER_AUGS = ["lowpass", "highpass", "bandpass"]


def apply_random_augmentations(audio: np.ndarray, sr: int) -> tuple[np.ndarray, str]:
    tags: list[str] = []
    augmented = audio.copy()

    for augmentation in random.sample(AUGMENTATIONS, random.randint(1, 3)):
        augmented, tag = augmentation(augmented, sr)
        tags.append(tag)

    if random.random() < 0.5:
        augmented, tag = butter_filter(augmented, sr, random.choice(FILTER_AUGS))
        tags.append(tag)

    augmented = safe_normalize(augmented)
    augmented = fix_length(augmented, sr, TARGET_SECONDS)
    return augmented.astype(np.float32), "_".join(tags)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Augment horn clips up to a target file count.")
    parser.add_argument("--input-dir", type=Path, default=ROOT_DIR / "data" / "horn")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "data" / "horn_augmented")
    parser.add_argument("--target-total", type=int, default=TARGET_TOTAL_FILES)
    parser.add_argument("--no-copy-originals", dest="copy_originals", action="store_false")
    parser.set_defaults(copy_originals=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input_dir.exists():
        raise FileNotFoundError(f"Input folder not found: {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    wavs = sorted(args.input_dir.glob("*.wav"))
    if not wavs:
        raise RuntimeError(f"No .wav files found in: {args.input_dir}")

    out_count = 0
    if args.copy_originals:
        for path in wavs:
            audio, sr = sf.read(path)
            audio = to_mono(np.asarray(audio))
            audio = fix_length(audio, int(sr), TARGET_SECONDS)
            audio = safe_normalize(audio).astype(np.float32)
            sf.write(unique_path(args.output_dir, path.name), audio, int(sr))
            out_count += 1
        print(f"Copied originals: {out_count}")

    if out_count >= args.target_total:
        print(f"Output already has {out_count} files.")
        return

    print(f"Creating {args.target_total - out_count} augmented files.")
    augment_index = 0
    while out_count < args.target_total:
        source_path = random.choice(wavs)
        audio, sr = sf.read(source_path)
        audio = to_mono(np.asarray(audio))
        audio = fix_length(audio, int(sr), TARGET_SECONDS)
        audio = safe_normalize(audio)

        augmented, tags = apply_random_augmentations(audio, int(sr))
        base_name = f"{source_path.stem}__aug_{augment_index:05d}__{tags}.wav"
        sf.write(unique_path(args.output_dir, base_name), augmented, int(sr))

        out_count += 1
        augment_index += 1
        if out_count % 200 == 0:
            print(f"Progress: {out_count}/{args.target_total}")

    print(f"Done. Total files in output: {out_count}")
    print(f"Output folder: {args.output_dir}")


if __name__ == "__main__":
    main()
