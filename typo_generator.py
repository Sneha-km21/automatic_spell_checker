"""Generate reproducible synthetic spelling errors for English words."""

import random

ERROR_TYPES = ("deletion", "insertion", "replacement", "transposition")
ALPHABET = "abcdefghijklmnopqrstuvwxyz"


def _delete_character(word, rng):
    position = rng.randrange(len(word))
    return word[:position] + word[position + 1 :]


def _insert_character(word, rng):
    position = rng.randrange(len(word) + 1)
    character = rng.choice(ALPHABET)
    return word[:position] + character + word[position:]


def _replace_character(word, rng):
    position = rng.randrange(len(word))
    alternatives = ALPHABET.replace(word[position], "")
    return word[:position] + rng.choice(alternatives) + word[position + 1 :]


def _transpose_characters(word, rng):
    positions = [
        index for index in range(len(word) - 1)
        if word[index] != word[index + 1]
    ]
    if not positions:
        return word
    position = rng.choice(positions)
    return (
        word[:position]
        + word[position + 1]
        + word[position]
        + word[position + 2 :]
    )


_GENERATORS = {
    "deletion": _delete_character,
    "insertion": _insert_character,
    "replacement": _replace_character,
    "transposition": _transpose_characters,
}


def generate_typos(word, seed=None):
    """Return one typo per error type; words are normalized to lowercase."""
    word = word.lower()
    if len(word) < 2 or not word.isascii() or not word.isalpha():
        return []

    rng = random.Random(seed)
    generated = []
    for error_type in ERROR_TYPES:
        if error_type == "deletion" and len(word) < 3:
            continue
        typo = _GENERATORS[error_type](word, rng)
        if typo != word and typo not in {item[0] for item in generated}:
            generated.append((typo, error_type))
    return generated
