"""Character vocabulary, sequence encoding, and the Keras model definition."""

import string

PAD_TOKEN = 0
START_TOKEN = 1
END_TOKEN = 2
UNKNOWN_TOKEN = 3
DEFAULT_MAX_LENGTH = 32


def make_char_to_id():
    """Return a stable vocabulary covering ASCII English words."""
    return {
        character: index
        for index, character in enumerate(string.ascii_lowercase, start=4)
    }


def encode_source(word, char_to_id, max_length=DEFAULT_MAX_LENGTH):
    """Encode an input word and append an end marker."""
    values = [char_to_id.get(character, UNKNOWN_TOKEN) for character in word.lower()]
    values = values[: max_length - 1] + [END_TOKEN]
    return values + [PAD_TOKEN] * (max_length - len(values))


def encode_target(word, char_to_id, max_length=DEFAULT_MAX_LENGTH):
    """Create decoder input and expected output sequences for a target word."""
    characters = [char_to_id.get(character, UNKNOWN_TOKEN) for character in word.lower()]
    characters = characters[: max_length - 1]
    decoder_input = [START_TOKEN] + characters
    expected_output = characters + [END_TOKEN]
    decoder_input += [PAD_TOKEN] * (max_length - len(decoder_input))
    expected_output += [PAD_TOKEN] * (max_length - len(expected_output))
    return decoder_input, expected_output


def build_model(vocabulary_size, max_length=DEFAULT_MAX_LENGTH):
    """Build a compact character-level encoder-decoder BiLSTM for CPU training."""
    from tensorflow.keras import Model, layers

    source = layers.Input(shape=(max_length,), name="source")
    decoder = layers.Input(shape=(max_length,), name="decoder")

    source_embedding = layers.Embedding(
        vocabulary_size, 64, mask_zero=True, name="source_embedding"
    )(source)
    context = layers.Bidirectional(
        layers.LSTM(64), name="bidirectional_encoder"
    )(source_embedding)
    repeated_context = layers.RepeatVector(max_length)(context)

    decoder_embedding = layers.Embedding(
        vocabulary_size, 64, mask_zero=True, name="decoder_embedding"
    )(decoder)
    decoder_sequence = layers.Concatenate(name="decoder_context")(
        [decoder_embedding, repeated_context]
    )
    decoded = layers.LSTM(128, return_sequences=True, name="decoder_lstm")(
        decoder_sequence
    )
    output = layers.TimeDistributed(
        layers.Dense(vocabulary_size, activation="softmax"), name="character_output"
    )(decoded)

    model = Model([source, decoder], output, name="character_spell_corrector")
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["sparse_categorical_accuracy"],
    )
    return model
