# Model Card

## Model

- Task: binary vehicle horn audio classification
- Input: 1 second mono audio window
- Feature: 128-bin log-mel spectrogram
- Framework: TensorFlow/Keras
- Edge format: TensorFlow Lite
- Classes: `not-horn`, `horn`

## Intended Use

This model is intended as a vehicle horn detection module for an edge-device driver assistance / vehicle black box prototype. It can be used to test short microphone audio windows and flag likely horn events.

It is not yet validated as a production safety system.

## Architecture

The classifier is a compact CNN:

- four convolutional blocks
- batch normalization
- ReLU activations
- max pooling and dropout
- global average pooling
- dense layer
- sigmoid output for binary classification

## Training Setup

- Sample rate: 44.1 kHz
- Window length: 1 second
- Features: log-mel spectrograms
- Split: stratified 70/15/15 train/validation/test
- Training augmentation: SpecAugment on the training split
- Optimizer: Adam
- Loss: binary cross entropy
- Checkpointing: best validation loss
- Dataset source: local prepared dataset using HornBase as one external source, with additional prepared/augmented hard-negative audio

## Evaluation Summary

Held-out internal test split:

| Metric | Value |
| --- | ---: |
| Accuracy | 0.9990 |
| Precision | 0.9976 |
| Recall | 0.9988 |
| F1-score | 0.9982 |
| ROC AUC | 0.9997 |

Evaluation artifacts are saved under `models/evaluation/`.

## Limitations

- The test result is from the internal dataset split, not broad real-world deployment.
- Performance may change with different microphones, mounting locations, vehicle cabins, traffic noise, rain, wind, sirens, and distance from the horn source.
- The current threshold is `0.70`; deployment should tune it based on false-positive and false-negative cost.
- More roadside validation is needed before production use.
