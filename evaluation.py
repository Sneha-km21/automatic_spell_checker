"""Evaluate word correction metrics and save training/validation loss graphs."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from rapidfuzz.distance import Levenshtein

from spell_corrector import SpellCorrector

PROJECT_ROOT = Path(__file__).resolve().parent


def evaluate(test_path=None, corrector=None):
    """Report exact correction accuracy, PRF, and character error rate."""
    test_path = Path(test_path or PROJECT_ROOT / "dataset" / "test.csv")
    if not test_path.exists():
        raise FileNotFoundError(
            "Test data is missing. Run data_preparation.py before evaluation."
        )
    frame = pd.read_csv(test_path)
    if frame.empty:
        raise ValueError("The test dataset is empty.")

    corrector = corrector or SpellCorrector.from_project()
    predictions = []
    for typo in frame["typo"].astype(str):
        prediction, _ = corrector.correct_word(typo)
        predictions.append(prediction.lower())

    expected = frame["correct"].astype(str).str.lower().tolist()
    actual_typos = frame["typo"].astype(str).str.lower().tolist()
    exact_matches = [prediction == target for prediction, target in zip(predictions, expected)]
    corrected_successfully = sum(exact_matches)
    total = len(expected)
    true_positive = sum(
        prediction == target and typo != target
        for prediction, target, typo in zip(predictions, expected, actual_typos)
    )
    predicted_corrections = sum(
        prediction != typo for prediction, typo in zip(predictions, actual_typos)
    )
    actual_mistakes = sum(typo != target for typo, target in zip(actual_typos, expected))
    precision = true_positive / predicted_corrections if predicted_corrections else 0.0
    recall = true_positive / actual_mistakes if actual_mistakes else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    character_errors = sum(
        Levenshtein.distance(prediction, target)
        for prediction, target in zip(predictions, expected)
    )
    character_count = sum(len(target) for target in expected)
    cer = character_errors / character_count if character_count else 0.0

    metrics = {
        "word_level_correction_accuracy": corrected_successfully / total,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "character_error_rate": cer,
        "test_examples": total,
    }
    for metric, value in metrics.items():
        if metric != "test_examples":
            print("{}: {:.4f}".format(metric, value))
        else:
            print("{}: {}".format(metric, value))

    history_path = PROJECT_ROOT / "models" / "training_history.png"
    if history_path.exists():
        print("Training and validation loss graph: {}".format(history_path))
    else:
        print("No loss graph found; train the model to generate it.")
    return metrics


def plot_history(history_csv, output_path):
    """Plot loss columns from a CSV history exported by another Keras workflow."""
    frame = pd.read_csv(history_csv)
    if not {"loss", "val_loss"}.issubset(frame.columns):
        raise ValueError("History CSV must contain loss and val_loss columns.")
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(frame["loss"], label="Training loss")
    axis.plot(frame["val_loss"], label="Validation loss")
    axis.set(title="BiLSTM training history", xlabel="Epoch", ylabel="Loss")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-file", type=Path)
    args = parser.parse_args()
    evaluate(args.test_file)


if __name__ == "__main__":
    main()
