"""Streamlit interface for the AI Automatic Spell Checker."""

import html
from pathlib import Path

import streamlit as st

from spell_corrector import SpellCorrector, WORD_PATTERN

PROJECT_ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="AI Automatic Spell Checker",
    page_icon="✍️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main {background: #f7f9fc;}
    .hero {padding: 1.4rem 1.7rem; border-radius: 16px;
           background: linear-gradient(120deg, #123b68, #3276b1); color: white;}
    .misspelled {background: #ffe3e3; color: #b42318; padding: 2px 4px;
                 border-radius: 4px; text-decoration: underline wavy #d92d20;}
    .corrected {background: #dcfae6; color: #067647; padding: 2px 4px;
                border-radius: 4px;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero"><h1>AI Automatic Spell Checker</h1>'
    "<p>Character-level deep learning meets dictionary and frequency-aware correction.</p>"
    "</div>",
    unsafe_allow_html=True,
)
st.write("")


@st.cache_resource
def load_corrector():
    return SpellCorrector.from_project()


try:
    corrector = load_corrector()
except (RuntimeError, OSError, ValueError) as error:
    st.error("Could not load the spell-checking dictionary or model: {}".format(error))
    st.stop()

if corrector.model is None:
    st.info(
        "The trained BiLSTM model is not available yet. Dataset/dictionary correction "
        "will work; train the model with `python train_model.py` to enable neural predictions."
    )

input_text = st.text_area(
    "Enter a word or sentence",
    placeholder="Try: I am studing machne lernning",
    height=150,
    key="input_text",
)

check_col, correct_col = st.columns([1, 1])
with check_col:
    check_clicked = st.button("Check Spelling", type="primary", use_container_width=True)
with correct_col:
    correct_clicked = st.button("Correct All", use_container_width=True)

if check_clicked or correct_clicked:
    if not input_text.strip():
        st.warning("Enter some text before checking spelling.")
    else:
        corrected_text, corrections = corrector.correct_text(input_text)
        st.session_state["spell_result"] = {
            "original": input_text,
            "corrected": corrected_text,
            "corrections": corrections,
        }

result = st.session_state.get("spell_result")
if result:
    detected = result["corrections"]
    corrected_by_span = {
        (item.start, item.end): item for item in detected
    }
    rendered = []
    cursor = 0
    for match in WORD_PATTERN.finditer(result["original"]):
        rendered.append(html.escape(result["original"][cursor : match.start()]))
        item = corrected_by_span.get((match.start(), match.end()))
        if item:
            rendered.append(
                '<span class="misspelled" title="Suggested: {}">{}</span>'.format(
                    html.escape(item.corrected, quote=True),
                    html.escape(item.original),
                )
            )
        else:
            rendered.append(html.escape(match.group()))
        cursor = match.end()
    rendered.append(html.escape(result["original"][cursor:]))

    metric_a, metric_b = st.columns(2)
    metric_a.metric("Spelling mistakes detected", len(detected))
    metric_b.metric(
        "Words corrected",
        sum(item.original.lower() != item.corrected.lower() for item in detected),
    )
    st.subheader("Misspelled words highlighted")
    st.markdown("".join(rendered), unsafe_allow_html=True)

    if detected:
        st.subheader("Correction suggestions")
        for item in detected:
            alternatives = ", ".join(
                suggestion["word"] for suggestion in item.suggestions[:5]
            )
            st.write("**{}** → **{}**".format(item.original, alternatives))
    else:
        st.success("No spelling mistakes found.")

    st.subheader("Original and corrected text")
    original_col, corrected_col = st.columns(2)
    with original_col:
        st.markdown("**Original**")
        st.text_area("Original text", result["original"], height=130, disabled=True)
    with corrected_col:
        st.markdown("**Corrected**")
        st.text_area("Corrected text", result["corrected"], height=130, disabled=True)
    st.download_button(
        "Download corrected text",
        data=result["corrected"],
        file_name="corrected_text.txt",
        mime="text/plain",
        use_container_width=True,
    )

loss_graph = PROJECT_ROOT / "models" / "training_history.png"
if loss_graph.exists():
    with st.expander("Model training and validation loss"):
        st.image(str(loss_graph), caption="BiLSTM loss across training epochs")
