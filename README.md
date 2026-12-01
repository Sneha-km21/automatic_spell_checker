# AI Automatic Spell Checker

A CPU-capable English spell checker combining a character-level BiLSTM
encoder-decoder with an English lexicon, RapidFuzz edit similarity, and
WordFreq frequency ranking. The Streamlit UI does not train a model when it
starts. If no trained model is present, dictionary/fuzzy correction remains
available.

## Project layout

```text
automatic_spell_checker/
├── app.py
├── data_preparation.py
├── evaluation.py
├── spell_corrector.py
├── train_model.py
├── typo_generator.py
├── requirements.txt
├── dataset/                 # generated CSV splits and lexicon
├── models/                  # trained model, vocabulary, and loss graph
├── src/
│   ├── __init__.py
│   └── model_utils.py
└── tests/
    └── test_spell_corrector.py
```

## Requirements and setup in VS Code

Use Python 3.10–3.12 for the broadest TensorFlow wheel compatibility, and
select that interpreter in VS Code (`Ctrl+Shift+P` → **Python: Select
Interpreter**). Open this project folder in VS Code, then use its integrated
terminal:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On systems where PowerShell blocks activation, use the venv interpreter
directly (`.\.venv\Scripts\python.exe`) or select it in VS Code.

## Generate the dataset

Download the NLTK word corpus once:

```powershell
python -c "import nltk; nltk.download('words')"
```

Create synthetic deletion, insertion, replacement, and adjacent-character
transposition errors, then split by original word (80% training, 10%
validation, 10% testing) before generating examples:

```powershell
python data_preparation.py
```

By default, 30,000 source words generate up to four examples per word. To use
the full NLTK list, run `python data_preparation.py --word-limit 0`. The
generated files are `dataset/train.csv`, `dataset/validation.csv`,
`dataset/test.csv`, and `dataset/english_words.txt`.

## Train the model

```powershell
python train_model.py
```

Training saves `models/spell_corrector.keras`, its character vocabulary in
`models/vocabulary.json`, and the training/validation loss plot in
`models/training_history.png`. For a quicker experiment, try
`python train_model.py --epochs 2 --batch-size 256`. The model is a
character-level encoder-decoder with a bidirectional LSTM encoder and runs on
CPU; larger datasets and more epochs take longer.

## Evaluate

```powershell
python evaluation.py
```

This evaluates exact word-level correction accuracy, precision, recall,
F1-score, and character error rate (CER) on the held-out test file. The
training script creates the loss graph. Focused examples and preservation
checks can also be run with:

```powershell
python -m unittest discover -s tests -v
```

## Run the Streamlit app

```powershell
streamlit run app.py
```

Enter text and choose **Check Spelling** or **Correct All**. The app highlights
suggestions, displays the original and corrected text, reports mistake and
correction counts, and lets you download the corrected text. Empty input is
handled with a prompt. Known dictionary words are left unchanged; unknown
words without a sufficiently close dictionary candidate are preserved.

## Hybrid correction behavior

Known words are preserved. For other tokens, the system combines a neural
candidate (when trained), RapidFuzz similarity candidates, dictionary
membership, and WordFreq frequency. The six required examples are regression
tests, not a hardcoded correction list. The train/validation/test files contain
disjoint original-word groups, avoiding leakage among synthetic variants of
the same source word.
