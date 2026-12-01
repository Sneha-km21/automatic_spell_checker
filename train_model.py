"""Train the character-level BiLSTM encoder-decoder on generated typo pairs."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from src.model_utils import (
    DEFAULT_MAX_LENGTH,
    build_model,
    encode_source,
    encode_target,
    make_char_to_id,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"
MODEL_DIR = PROJECT_ROOT / "models"
SEED = 42


def encode_frame(frame, char_to_id, max_length):
    """Convert CSV typo pairs into padded encoder, decoder, and label arrays."""
    sources = []
    decoder_inputs = []
    targets = []
    for row in frame.itertuples(index=False):
        sources.append(encode_source(row.typo, char_to_id, max_length))
        decoder_input, target = encode_target(row.correct, char_to_id, max_length)
        decoder_inputs.append(decoder_input)
        targets.append(target)
    return (
        np.asarray(sources, dtype=np.int32),
        np.asarray(decoder_inputs, dtype=np.int32),
        np.asarray(targets, dtype=np.int32),
    )


def save_loss_plot(history, output_path):
    """Save training and validation loss curves for reporting."""
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(history.history["loss"], label="Training loss")
    axis.plot(history.history["val_loss"], label="Validation loss")
    axis.set(title="BiLSTM training history", xlabel="Epoch", ylabel="Loss")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def train(epochs=8, batch_size=256, max_length=DEFAULT_MAX_LENGTH):
    """Train and persist the model, vocabulary, and learning-curve image."""
    tf.keras.utils.set_random_seed(SEED)
    train_path = DATASET_DIR / "train.csv"
    validation_path = DATASET_DIR / "validation.csv"
    if not train_path.exists() or not validation_path.exists():
        raise FileNotFoundError(
            "Dataset files are missing. Run data_preparation.py before training."
        )

    training = pd.read_csv(train_path)
    validation = pd.read_csv(validation_path)
    if training.empty or validation.empty:
        raise ValueError("Training and validation datasets must not be empty.")

    char_to_id = make_char_to_id()
    x_train, decoder_train, y_train = encode_frame(
        training, char_to_id, max_length
    )
    x_validation, decoder_validation, y_validation = encode_frame(
        validation, char_to_id, max_length
    )
    train_weights = (y_train != 0).astype(np.float32)
    validation_weights = (y_validation != 0).astype(np.float32)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model = build_model(len(char_to_id) + 4, max_length)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True
        )
    ]
    history = model.fit(
        [x_train, decoder_train],
        y_train,
        sample_weight=train_weights,
        validation_data=(
            [x_validation, decoder_validation],
            y_validation,
            validation_weights,
        ),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    model.save(MODEL_DIR / "spell_corrector.keras")
    (MODEL_DIR / "vocabulary.json").write_text(
        json.dumps(
            {"char_to_id": char_to_id, "max_length": max_length},
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    save_loss_plot(history, MODEL_DIR / "training_history.png")
    print("Saved model and training history in {}".format(MODEL_DIR))
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 4:
        parser.error("epochs/batch-size must be positive and max-length at least 4")
    train(args.epochs, args.batch_size, args.max_length)


if __name__ == "__main__":
    main()
