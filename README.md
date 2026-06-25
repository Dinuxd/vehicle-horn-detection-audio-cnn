# Vehicle Horn Detection with Audio CNN

Deep learning audio classification project for detecting vehicle horn sounds from short microphone audio windows. The project includes the training pipeline, final Keras model, TFLite edge model, evaluation outputs, and Raspberry Pi live inference script.

This repository is prepared as a GitHub-ready version of the horn detection module from a vehicle black box / driver assistance system. The edge deployment target is a Raspberry Pi-style device using a microphone input and a lightweight TFLite model.

## What This Project Does

- Classifies 1 second audio windows as `horn` or `not-horn`.
- Converts audio into 128-bin log-mel spectrogram features at 44.1 kHz.
- Trains a compact CNN using TensorFlow/Keras.
- Exports the trained model to TensorFlow Lite for edge inference.
- Runs live detection from microphone audio using a 1 second sliding window.

## Repository Structure

```text
.
|-- scripts/
|   |-- train_horn_cnn.py
|   |-- chunk_to_1s.py
|   |-- augment_horn_to_5500.py
|   `-- convert_to_tflite.py
|-- src/
|   |-- predict_audio_file.py
|   `-- realtime_horn_detect.py
|-- raspberry_pi/
|   `-- live_detect_pi.py
|-- models/
|   |-- horn_cnn_best.keras
|   |-- horn_model.tflite
|   |-- norm_stats.npz
|   `-- evaluation/
|-- notebooks/
|   `-- horn_detection_prototype.ipynb
|-- DATASET.md
|-- MODEL_CARD.md
`-- requirements.txt
```

## Methodology

1. Audio clips are converted to mono and fixed to 1 second.
2. Each clip is resampled to 44.1 kHz.
3. A log-mel spectrogram is generated using 128 mel bands, `n_fft=1024`, and `hop_length=512`.
4. The dataset is split using stratified train/validation/test splits: 70 percent / 15 percent / 15 percent.
5. SpecAugment is applied only to the training split.
6. Global Z-score normalization statistics are computed from the training split and saved to `models/norm_stats.npz`.
7. A CNN is trained with convolution, batch normalization, max pooling, dropout, global average pooling, and sigmoid binary classification.
8. The best Keras checkpoint is exported to TFLite for edge deployment.

## Current Evaluation

Held-out internal test split:

| Metric | Value |
| --- | ---: |
| Accuracy | 0.9990 |
| Precision | 0.9976 |
| Recall | 0.9988 |
| F1-score | 0.9982 |
| ROC AUC | 0.9997 |

Confusion matrix:

```text
[[2317    2]
 [   1  824]]
```

These metrics are strong for the internal dataset, but they should not be described as production-ready proof. More real roadside testing across vehicles, microphones, weather, traffic noise, distance, and device placement is still needed.

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Run inference on an audio file:

```bash
python src/predict_audio_file.py path/to/audio.wav
```

Record microphone audio and run desktop inference:

```bash
python src/realtime_horn_detect.py --record-seconds 20
```

Train from your own local dataset:

```bash
python scripts/train_horn_cnn.py
```

By default, training expects:

```text
data/horn/
data/not_horn/
```

You can also point the script to another dataset location:

```bash
set HORN_POSITIVE_DIR=C:\path\to\horn
set HORN_NEGATIVE_DIR=C:\path\to\not_horn
python scripts/train_horn_cnn.py
```

## Raspberry Pi Inference

The `raspberry_pi/live_detect_pi.py` script uses:

- `models/horn_model.tflite`
- `models/norm_stats.npz`
- microphone input through `sounddevice`
- 1 second ring buffer
- inference every 0.25 seconds
- detection threshold of `0.70`

Run on the edge device:

```bash
python raspberry_pi/live_detect_pi.py
```

## Dataset

The raw audio dataset is not included in this repository because audio datasets can be large and may contain recording/privacy constraints. Part of the dataset was based on HornBase - A Car Horns Dataset from Mendeley Data (`DOI: 10.17632/y5stjsnp8s.2`). See `DATASET.md` for the dataset structure and source details used during training.

## Notes

- `models/horn_cnn_best.keras` is included for desktop inference and retraining reference.
- `models/horn_model.tflite` is included for Raspberry Pi / edge deployment.
- `models/evaluation/` includes saved evaluation outputs from the final training run.
- `notebooks/horn_detection_prototype.ipynb` is kept as an early experiment notebook; the script-based pipeline is the final workflow.
