import os
import glob
import random
from pathlib import Path
from typing import List, Tuple

import librosa
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from tensorflow.keras import callbacks, layers, models, regularizers

# Project paths. Raw audio is intentionally kept outside the repository.
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("HORN_DATA_ROOT", ROOT_DIR / "data"))
HORN_DIR = str(Path(os.getenv("HORN_POSITIVE_DIR", DATA_DIR / "horn")))
NOT_HORN_DIR = str(Path(os.getenv("HORN_NEGATIVE_DIR", DATA_DIR / "not_horn")))
MODEL_DIR = ROOT_DIR / "models"
BEST_MODEL_PATH = str(MODEL_DIR / "horn_cnn_best.keras")
FINAL_MODEL_PATH = str(MODEL_DIR / "horn_cnn_final.keras")
NORM_STATS_PATH = str(MODEL_DIR / "norm_stats.npz")
EVAL_DIR = str(MODEL_DIR / "evaluation")

# Audio / Feature config
TARGET_SR = 44100
DURATION = 1.0
N_SAMPLES = int(TARGET_SR * DURATION)
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 512
POWER = 2.0
SEED = 42

# Training config
BATCH_SIZE = 32
EPOCHS = 120
WEIGHT_DECAY = 1e-4
LEARNING_RATE = 1e-3
HORN_LABEL = 1
NOT_HORN_LABEL = 0

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
os.makedirs(os.path.dirname(BEST_MODEL_PATH), exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)

# Enable memory growth on GPUs if present
for gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except Exception:
        pass


def list_audio_files(folder: str) -> List[str]:
    exts = ("*.wav", "*.mp3", "*.flac", "*.ogg", "*.m4a")
    paths: List[str] = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(folder, "**", ext), recursive=True))
    return paths


def load_audio(path: str) -> np.ndarray:
    audio, _ = librosa.load(path, sr=TARGET_SR, mono=True)
    if len(audio) < N_SAMPLES:
        pad = N_SAMPLES - len(audio)
        audio = np.pad(audio, (0, pad))
    else:
        audio = audio[:N_SAMPLES]
    return audio.astype(np.float32)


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


def spec_augment(mel: np.ndarray) -> np.ndarray:
    aug = mel.copy()
    freq_max = max(1, N_MELS // 8)
    time_max = max(1, aug.shape[1] // 8)

    f = random.randint(0, freq_max)
    f0 = random.randint(0, N_MELS - f) if f > 0 else 0
    if f > 0:
        aug[f0:f0 + f, :] = aug.mean()

    t = random.randint(0, time_max)
    t0 = random.randint(0, aug.shape[1] - t) if t > 0 else 0
    if t > 0:
        aug[:, t0:t0 + t] = aug.mean()

    return aug


def prepare_dataset() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    horn_files = list_audio_files(HORN_DIR)
    not_horn_files = list_audio_files(NOT_HORN_DIR)

    file_paths = horn_files + not_horn_files
    labels = [HORN_LABEL] * len(horn_files) + [NOT_HORN_LABEL] * len(not_horn_files)

    if len(file_paths) == 0:
        raise RuntimeError("No audio files found. Check dataset paths.")

    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        file_paths,
        labels,
        test_size=0.30,
        stratify=labels,
        random_state=SEED,
    )

    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=0.50,
        stratify=temp_labels,
        random_state=SEED,
    )

    def paths_to_mels(paths: List[str]) -> List[np.ndarray]:
        return [audio_to_logmel(load_audio(p)) for p in paths]

    print(f"Loading train ({len(train_paths)}), val ({len(val_paths)}), test ({len(test_paths)})...")
    train_mels = paths_to_mels(train_paths)
    val_mels = paths_to_mels(val_paths)
    test_mels = paths_to_mels(test_paths)

    aug_mels = [spec_augment(m) for m in train_mels]
    train_mels_all = train_mels + aug_mels
    train_labels_all = train_labels + train_labels

    X_train = np.stack(train_mels_all).astype(np.float32)
    y_train = np.array(train_labels_all, dtype=np.float32)
    X_val = np.stack(val_mels).astype(np.float32)
    y_val = np.array(val_labels, dtype=np.float32)
    X_test = np.stack(test_mels).astype(np.float32)
    y_test = np.array(test_labels, dtype=np.float32)

    return X_train, y_train, X_val, y_val, X_test, y_test


def compute_norm_stats(X_train: np.ndarray) -> Tuple[float, float]:
    mean = float(np.mean(X_train))
    std = float(np.std(X_train))
    np.savez(NORM_STATS_PATH, mean=mean, std=std)
    print(f"Saved normalization stats to {NORM_STATS_PATH} (mean={mean:.6f}, std={std:.6f})")
    return mean, std


def normalize(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    return (x - mean) / (std + 1e-9)


def build_model(input_shape: Tuple[int, int, int]) -> tf.keras.Model:
    l2 = regularizers.l2(WEIGHT_DECAY)
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, (3, 3), padding="same", kernel_regularizer=l2)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Conv2D(64, (3, 3), padding="same", kernel_regularizer=l2)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Conv2D(128, (3, 3), padding="same", kernel_regularizer=l2)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Conv2D(128, (3, 3), padding="same", kernel_regularizer=l2)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall")],
    )
    return model


def save_training_history_plot(history: tf.keras.callbacks.History) -> None:
    metrics = [
        ("loss", "Loss"),
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for ax, (metric, title) in zip(axes, metrics):
        train_values = history.history.get(metric)
        val_values = history.history.get(f"val_{metric}")

        if train_values is not None:
            ax.plot(train_values, label=f"Train {title}")
        if val_values is not None:
            ax.plot(val_values, label=f"Validation {title}")

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.tight_layout()
    out_path = os.path.join(EVAL_DIR, "training_history.png")
    fig.savefig(out_path, dpi=160)
    print(f"Saved training history plot to {out_path}")


def save_confusion_matrix_plot(y_true: np.ndarray, preds: np.ndarray) -> None:
    cm = confusion_matrix(y_true, preds)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    labels = ["not-horn", "horn"]
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted label",
        ylabel="True label",
        title="Confusion Matrix",
    )

    threshold = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > threshold else "black"
            ax.text(j, i, cm[i, j], ha="center", va="center", color=color)

    fig.tight_layout()
    out_path = os.path.join(EVAL_DIR, "confusion_matrix.png")
    fig.savefig(out_path, dpi=160)
    print(f"Saved confusion matrix plot to {out_path}")


def save_probability_histogram(y_true: np.ndarray, probs: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    not_horn_probs = probs[y_true == NOT_HORN_LABEL]
    horn_probs = probs[y_true == HORN_LABEL]

    ax.hist(not_horn_probs, bins=30, alpha=0.7, label="True not-horn")
    ax.hist(horn_probs, bins=30, alpha=0.7, label="True horn")
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1, label="0.5 threshold")
    ax.set_title("Predicted Horn Probability Distribution")
    ax.set_xlabel("Predicted probability of horn")
    ax.set_ylabel("Number of samples")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    out_path = os.path.join(EVAL_DIR, "probability_distribution.png")
    fig.savefig(out_path, dpi=160)
    print(f"Saved probability distribution plot to {out_path}")


def save_roc_curve_plot(y_true: np.ndarray, probs: np.ndarray) -> None:
    if len(np.unique(y_true)) < 2:
        print("Skipped ROC curve: test set has only one class.")
        return

    fpr, tpr, _ = roc_curve(y_true, probs)
    auc_score = roc_auc_score(y_true, probs)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"ROC AUC = {auc_score:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set_title("ROC Curve")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")

    fig.tight_layout()
    out_path = os.path.join(EVAL_DIR, "roc_curve.png")
    fig.savefig(out_path, dpi=160)
    print(f"Saved ROC curve plot to {out_path}")


def save_text_report(y_true: np.ndarray, preds: np.ndarray, probs: np.ndarray) -> None:
    acc = accuracy_score(y_true, preds)
    prec = precision_score(y_true, preds, zero_division=0)
    rec = recall_score(y_true, preds, zero_division=0)
    f1 = f1_score(y_true, preds, zero_division=0)
    auc_score = roc_auc_score(y_true, probs) if len(np.unique(y_true)) > 1 else float("nan")

    report = classification_report(
        y_true,
        preds,
        target_names=["not-horn", "horn"],
        digits=4,
        zero_division=0,
    )

    print("\nFinal test metrics:")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC AUC  : {auc_score:.4f}")

    report_path = os.path.join(EVAL_DIR, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Final test metrics\n")
        f.write(f"Accuracy : {acc:.4f}\n")
        f.write(f"Precision: {prec:.4f}\n")
        f.write(f"Recall   : {rec:.4f}\n")
        f.write(f"F1-score : {f1:.4f}\n")
        f.write(f"ROC AUC  : {auc_score:.4f}\n\n")
        f.write("Classification report\n")
        f.write(report)
        f.write("\n\nConfusion matrix\n")
        f.write(str(confusion_matrix(y_true, preds)))
        f.write("\n")

    print(f"Saved classification report to {report_path}")


def save_evaluation_outputs(
    history: tf.keras.callbacks.History,
    y_test: np.ndarray,
    probs: np.ndarray,
    preds: np.ndarray,
) -> None:
    y_true = y_test.astype(int)

    save_training_history_plot(history)
    save_confusion_matrix_plot(y_true, preds)
    save_probability_histogram(y_true, probs)
    save_roc_curve_plot(y_true, probs)
    save_text_report(y_true, preds, probs)

    print(f"\nAll evaluation outputs saved in: {EVAL_DIR}")
    plt.show()


def main():
    X_train, y_train, X_val, y_val, X_test, y_test = prepare_dataset()

    mean, std = compute_norm_stats(X_train)
    X_train = normalize(X_train, mean, std)[..., np.newaxis]
    X_val = normalize(X_val, mean, std)[..., np.newaxis]
    X_test = normalize(X_test, mean, std)[..., np.newaxis]

    input_shape = X_train.shape[1:]
    model = build_model(input_shape)
    model.summary()

    cb = [
        callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6),
        callbacks.ModelCheckpoint(BEST_MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=1),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=cb,
        shuffle=True,
        verbose=2,
    )

    model.save(FINAL_MODEL_PATH)
    print(f"Saved final model to {FINAL_MODEL_PATH}")

    print("Evaluating on test set...")
    test_metrics = model.evaluate(X_test, y_test, verbose=0)
    for name, val in zip(model.metrics_names, test_metrics):
        print(f"{name}: {val:.4f}")

    probs = model.predict(X_test, batch_size=BATCH_SIZE).flatten()
    preds = (probs >= 0.5).astype(int)

    print("\nClassification report:")
    print(classification_report(y_test.astype(int), preds, target_names=["not-horn", "horn"], digits=4, zero_division=0))

    print("Confusion matrix:")
    print(confusion_matrix(y_test.astype(int), preds))

    print("First 10 predicted probabilities (prob, true_label):")
    for i in range(min(10, len(probs))):
        print(f"{probs[i]:.4f}, {int(y_test[i])}")

    save_evaluation_outputs(history, y_test, probs, preds)


if __name__ == "__main__":
    main()
