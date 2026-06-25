from pathlib import Path

import tensorflow as tf


ROOT_DIR = Path(__file__).resolve().parents[1]
KERAS_PATH = ROOT_DIR / "models" / "horn_cnn_best.keras"
TFLITE_OUT = ROOT_DIR / "models" / "horn_model.tflite"


def main() -> None:
    model = tf.keras.models.load_model(KERAS_PATH)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()

    TFLITE_OUT.parent.mkdir(parents=True, exist_ok=True)
    TFLITE_OUT.write_bytes(tflite_model)
    print(f"Saved TFLite model to {TFLITE_OUT}")


if __name__ == "__main__":
    main()
