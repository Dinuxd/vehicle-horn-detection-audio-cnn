import argparse
import glob
import math
import os
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm


ROOT_DIR = Path(__file__).resolve().parents[1]
TARGET_SR = 44100
CHUNK_SEC = 1.0
CHUNK_SAMPLES = int(TARGET_SR * CHUNK_SEC)
AUDIO_EXTS = ("*.wav", "*.mp3", "*.flac", "*.ogg", "*.m4a")


def list_audio_files(folder: Path) -> list[str]:
    paths: list[str] = []
    for ext in AUDIO_EXTS:
        paths.extend(glob.glob(str(folder / "**" / ext), recursive=True))
    return paths


def process_file(path: str, out_root: Path) -> int:
    audio, _ = librosa.load(path, sr=TARGET_SR, mono=True)
    total_samples = len(audio)
    if total_samples == 0:
        return 0

    n_chunks = math.ceil(total_samples / CHUNK_SAMPLES)
    basename = Path(path).stem
    written = 0

    for idx in range(n_chunks):
        start = idx * CHUNK_SAMPLES
        chunk = audio[start:start + CHUNK_SAMPLES]
        if len(chunk) == 0:
            continue
        if len(chunk) < CHUNK_SAMPLES:
            chunk = np.pad(chunk, (0, CHUNK_SAMPLES - len(chunk)), mode="constant")

        out_path = out_root / f"{basename}_chunk{idx:04d}.wav"
        sf.write(out_path, chunk, TARGET_SR)
        written += 1

    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split audio files into 1 second WAV chunks.")
    parser.add_argument("--source-dir", type=Path, default=ROOT_DIR / "data" / "raw")
    parser.add_argument("--target-dir", type=Path, default=ROOT_DIR / "data" / "processed" / "1s")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.target_dir.mkdir(parents=True, exist_ok=True)

    files = list_audio_files(args.source_dir)
    print(f"Found {len(files)} files in {args.source_dir}")

    total_chunks = 0
    for file_path in tqdm(files, desc="Processing", unit="file"):
        total_chunks += process_file(file_path, args.target_dir)

    print(f"Done. Wrote {total_chunks} chunks to {args.target_dir}")


if __name__ == "__main__":
    main()
