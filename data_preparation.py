"""Build a group-split dataset from NLTK's English words corpus."""

import argparse
import csv
import random
from pathlib import Path

import nltk
from nltk.corpus import words as nltk_words

from typo_generator import generate_typos

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"


def load_english_words():
    """Load and normalize the NLTK word list, with an actionable corpus error."""
    try:
        candidates = nltk_words.words()
    except LookupError as error:
        raise RuntimeError(
            "The NLTK 'words' corpus is missing. Run "
            "\"python -c \\\"import nltk; nltk.download('words')\\\"\" first."
        ) from error

    normalized = {
        word.lower()
        for word in candidates
        if word.isascii() and word.isalpha() and 2 <= len(word) < 32
    }
    return sorted(normalized)


def split_words(words, seed=SEED):
    """Split original words before typo generation to prevent word leakage."""
    shuffled = list(words)
    random.Random(seed).shuffle(shuffled)
    train_end = int(len(shuffled) * 0.8)
    validation_end = train_end + int(len(shuffled) * 0.1)
    return {
        "train": shuffled[:train_end],
        "validation": shuffled[train_end:validation_end],
        "test": shuffled[validation_end:],
    }


def create_samples(words, lexicon, seed=SEED):
    """Generate typo-target pairs and discard typos that are valid dictionary words."""
    rows = []
    for word in words:
        for typo, error_type in generate_typos(word, seed=seed + sum(map(ord, word))):
            if typo not in lexicon:
                rows.append(
                    {"typo": typo, "correct": word, "error_type": error_type}
                )
    return rows


def prepare_dataset(word_limit=30000):
    """Write train, validation, and test CSVs with disjoint original-word groups."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    all_words = load_english_words()

    lexicon = set(all_words)
    source_words = all_words
    if word_limit > 0 and word_limit < len(all_words):
        source_words = random.Random(SEED).sample(all_words, word_limit)

    split = split_words(source_words)
    for split_name, original_words in split.items():
        rows = create_samples(original_words, lexicon)
        output_path = DATASET_DIR / (split_name + ".csv")
        with output_path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(
                output_file, fieldnames=("typo", "correct", "error_type")
            )
            writer.writeheader()
            writer.writerows(rows)
        print(
            "Wrote {:,} {} examples from {:,} original words to {}".format(
                len(rows), split_name, len(original_words), output_path
            )
        )

    lexicon_path = DATASET_DIR / "english_words.txt"
    lexicon_path.write_text("\n".join(all_words) + "\n", encoding="utf-8")
    print("Saved {:,} dictionary words to {}".format(len(all_words), lexicon_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--word-limit",
        type=int,
        default=30000,
        help="Number of source words to use; use 0 for the complete NLTK list.",
    )
    args = parser.parse_args()
    if args.word_limit < 0:
        parser.error("--word-limit must be zero or a positive integer")
    prepare_dataset(word_limit=args.word_limit)


if __name__ == "__main__":
    main()
