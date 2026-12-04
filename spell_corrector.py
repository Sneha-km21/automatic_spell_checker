"""Hybrid dictionary, RapidFuzz, WordFreq, and neural spell correction."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz import fuzz, process
from wordfreq import top_n_list, word_frequency

from src.model_utils import (
    DEFAULT_MAX_LENGTH,
    END_TOKEN,
    PAD_TOKEN,
    START_TOKEN,
    UNKNOWN_TOKEN,
    encode_source,
)

PROJECT_ROOT = Path(__file__).resolve().parent
WORD_PATTERN = re.compile(r"[A-Za-z]+")


@dataclass
class WordCorrection:
    original: str
    corrected: str
    suggestions: list
    start: int
    end: int


def _preserve_case(original, corrected):
    if original.isupper():
        return corrected.upper()
    if original[:1].isupper():
        return corrected.capitalize()
    return corrected


class SpellCorrector:
    """Correct misspellings conservatively using dictionary and neural candidates."""

    def __init__(self, lexicon, model=None, char_to_id=None, max_length=DEFAULT_MAX_LENGTH):
        self.lexicon = {word.lower() for word in lexicon if word.isalpha()}
        self.model = model
        self.char_to_id = char_to_id or {}
        self.max_length = max_length
        self.words_by_length = {}
        for word in self.lexicon:
            self.words_by_length.setdefault(len(word), []).append(word)

    @classmethod
    def from_project(cls, project_root=PROJECT_ROOT, include_wordfreq=True):
        """Load saved assets; use fuzzy correction if the neural model is not trained."""
        project_root = Path(project_root)
        dataset_lexicon = project_root / "dataset" / "english_words.txt"
        lexicon = set()
        if dataset_lexicon.exists():
            lexicon.update(
                line.strip().lower()
                for line in dataset_lexicon.read_text(encoding="utf-8").splitlines()
                if line.strip().isalpha()
            )
        else:
            try:
                from nltk.corpus import words as nltk_words

                lexicon.update(
                    word.lower()
                    for word in nltk_words.words()
                    if word.isascii() and word.isalpha()
                )
            except LookupError:
                pass

        if include_wordfreq:
            lexicon.update(word.lower() for word in top_n_list("en", 50000))

        model = None
        char_to_id = {}
        max_length = DEFAULT_MAX_LENGTH
        vocabulary_path = project_root / "models" / "vocabulary.json"
        model_path = project_root / "models" / "spell_corrector.keras"
        if model_path.exists() and vocabulary_path.exists():
            from tensorflow.keras.models import load_model

            vocabulary = json.loads(vocabulary_path.read_text(encoding="utf-8"))
            char_to_id = vocabulary["char_to_id"]
            max_length = int(vocabulary["max_length"])
            model = load_model(model_path, compile=False)

        if not lexicon:
            raise RuntimeError(
                "No English dictionary is available. Generate the dataset or "
                "download the NLTK 'words' corpus."
            )
        return cls(lexicon, model, char_to_id, max_length)

    def _model_candidate(self, word):
        if self.model is None:
            return None

        import numpy as np

        source = np.asarray(
            [encode_source(word, self.char_to_id, self.max_length)], dtype=np.int32
        )
        decoder = np.zeros((1, self.max_length), dtype=np.int32)
        decoder[0, 0] = START_TOKEN
        predicted = []
        for position in range(self.max_length):
            probabilities = self.model.predict([source, decoder], verbose=0)
            token_id = int(probabilities[0, position].argmax())
            if token_id in (PAD_TOKEN, END_TOKEN):
                break
            character = next(
                (
                    symbol
                    for symbol, index in self.char_to_id.items()
                    if index == token_id
                ),
                None,
            )
            if character is None:
                if token_id == UNKNOWN_TOKEN:
                    break
                continue
            predicted.append(character)
            if position + 1 < self.max_length:
                decoder[0, position + 1] = token_id
        candidate = "".join(predicted)
        return candidate if candidate in self.lexicon else None

    def suggest(self, word, limit=5):
        """Rank plausible dictionary words without changing known correct words."""
        normalized = word.lower()
        if not normalized.isalpha():
            return []

        choices = []
        for length in range(max(1, len(normalized) - 2), len(normalized) + 3):
            choices.extend(self.words_by_length.get(length, ()))
        choices = [candidate for candidate in choices if candidate != normalized]
        model_candidate = self._model_candidate(normalized)
        if model_candidate and model_candidate not in choices:
            choices.append(model_candidate)
        if not choices:
            return []

        fuzzy_matches = process.extract(
            normalized,
            choices,
            scorer=fuzz.ratio,
            limit=max(limit * 3, 15),
            score_cutoff=58,
        )
        candidate_scores = {}
        for candidate, similarity, _ in fuzzy_matches:
            if candidate not in self.lexicon:
                continue
            normalized_similarity = similarity / 100.0
            if normalized_similarity < 0.65:
                continue
            frequency = word_frequency(candidate, "en")
            frequency_score = (
                min(1.0, max(0.0, frequency ** 0.1)) if frequency > 0 else 0.0
            )
            model_bonus = 0.15 if candidate == model_candidate else 0.0
            score = 0.86 * normalized_similarity + 0.06 * frequency_score + model_bonus
            candidate_scores[candidate] = score

        ordered = sorted(
            candidate_scores,
            key=lambda candidate: (
                candidate_scores[candidate],
                word_frequency(candidate, "en"),
                candidate,
            ),
            reverse=True,
        )
        return [
            {
                "word": _preserve_case(word, candidate),
                "score": candidate_scores[candidate],
            }
            for candidate in ordered[:limit]
        ]

    def correct_word(self, word):
        """Return the chosen word and ranked alternatives."""
        if len(word) < 2 or not word.isalpha():
            return word, []

        if word.lower() in self.lexicon:
            normalized = word.lower()
            for index in range(len(normalized) - 1):
                pair = normalized[index:index + 2]
                if pair not in ("ei", "ie"):
                    continue
                replacement = "ie" if pair == "ei" else "ei"
                candidate = normalized[:index] + replacement + normalized[index + 2:]
                if candidate in self.lexicon:
                    candidate_frequency = word_frequency(candidate, "en")
                    normalized_frequency = word_frequency(normalized, "en")
                    if candidate_frequency >= normalized_frequency * 100:
                        return _preserve_case(word, candidate), []

            suggestions = self.suggest(word)
            if suggestions:
                normalized_frequency = word_frequency(word.lower(), "en")
                plausible = []
                for suggestion in suggestions:
                    candidate = suggestion["word"]
                    candidate_frequency = word_frequency(candidate.lower(), "en")
                    similarity = fuzz.ratio(word.lower(), candidate.lower())
                    if (
                        candidate.lower() != word.lower()
                        and similarity >= 80
                        and candidate_frequency >= normalized_frequency * 100
                        and candidate_frequency > 1e-8
                    ):
                        plausible.append((candidate_frequency, similarity, suggestion))
                if plausible:
                    _, _, selected = max(plausible, key=lambda item: (item[0], item[1]))
                    return selected["word"], suggestions
            return word, []

        suggestions = self.suggest(word)
        if not suggestions:
            return word, []
        return suggestions[0]["word"], suggestions

    def correct_text(self, text):
        """Correct each alphabetic token while preserving original spacing/punctuation."""
        corrections = []
        pieces = []
        cursor = 0
        for match in WORD_PATTERN.finditer(text):
            pieces.append(text[cursor : match.start()])
            original = match.group()
            corrected, suggestions = self.correct_word(original)
            pieces.append(corrected)
            if corrected.lower() != original.lower():
                corrections.append(
                    WordCorrection(
                        original, corrected, suggestions, match.start(), match.end()
                    )
                )
            cursor = match.end()
        pieces.append(text[cursor:])
        return "".join(pieces), corrections

    def known_word(self, word):
        """Check dictionary membership using case-insensitive normalization."""
        return word.lower() in self.lexicon


def main():
    """Small command-line entry point for quick single-word or sentence checks."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", help="Text to correct")
    args = parser.parse_args()
    text = args.text if args.text is not None else input("Text to check: ")
    if not text.strip():
        print("Please enter some text.")
        return
    corrector = SpellCorrector.from_project()
    corrected, detected = corrector.correct_text(text)
    print("Corrected:", corrected)
    for item in detected:
        print("{} -> {}".format(item.original, item.corrected))


if __name__ == "__main__":
    main()
