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
    :root {
        --navy: #17324d;
        --blue: #245b82;
        --ink: #1d2935;
        --muted: #667085;
        --line: #dce3ea;
        --surface: #ffffff;
        --canvas: #f4f6f8;
    }
    .stApp { background: var(--canvas); color: var(--ink); }
    [data-testid="stHeader"] { background: transparent; }
    .block-container {
        max-width: 1180px;
        padding-top: 2.2rem;
        padding-bottom: 3.5rem;
    }
    .site-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 1.4rem;
        padding: 0.55rem 0 1rem;
        border-bottom: 1px solid var(--line);
    }
    .brand {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        color: var(--navy);
        font-size: 0.92rem;
        font-weight: 700;
    }
    .brand-mark {
        display: grid;
        width: 34px;
        height: 34px;
        place-items: center;
        border: 1px solid #b9c9d6;
        border-radius: 7px;
        background: #eef3f7;
        color: var(--navy);
        font-family: Georgia, "Times New Roman", serif;
        font-size: 1.15rem;
    }
    .status {
        color: #3f5d72;
        font-size: 0.78rem;
        font-weight: 650;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }
    .hero {
        margin-bottom: 1.25rem;
        padding: 2rem 2.2rem;
        border: 1px solid #ced8e1;
        border-left: 4px solid var(--blue);
        border-radius: 8px;
        background: var(--surface);
        box-shadow: 0 2px 10px rgba(32, 55, 77, 0.04);
    }
    .hero h1 {
        margin: 0 0 0.55rem;
        color: var(--navy);
        font-family: Georgia, "Times New Roman", serif;
        font-size: clamp(2rem, 3vw, 2.75rem);
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .hero p {
        max-width: 700px;
        margin: 0;
        color: var(--muted);
        font-size: 1rem;
        line-height: 1.65;
    }
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] p {
        color: #344054 !important;
        opacity: 1 !important;
        font-weight: 600;
    }
    [data-testid="stTextArea"] textarea {
        border: 1px solid #bcc9d4;
        border-radius: 6px;
        background: #fff;
        color: var(--ink);
        font-size: 1rem;
        line-height: 1.55;
        box-shadow: none;
    }
    [data-testid="stTextArea"] textarea::placeholder {
        color: #667085 !important;
        opacity: 1 !important;
    }
    [data-testid="stTextArea"] textarea:focus {
        border-color: var(--blue);
        box-shadow: 0 0 0 2px rgba(36, 91, 130, 0.10);
    }
    .stButton > button,
    [data-testid="stDownloadButton"] > button {
        min-height: 44px;
        border: 1px solid #9dacb8;
        border-radius: 5px;
        background: #fff;
        color: var(--navy);
        font-weight: 700;
        box-shadow: none;
    }
    .stButton > button[kind="primary"] {
        border-color: var(--navy);
        background: var(--navy);
        color: #fff;
    }
    .stButton > button:hover,
    [data-testid="stDownloadButton"] > button:hover {
        border-color: var(--navy);
        background: #edf2f6;
        color: var(--navy);
    }
    [data-testid="stMetric"] {
        padding: 1.1rem 1.2rem;
        border: 1px solid var(--line);
        border-radius: 7px;
        background: var(--surface);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); font-size: 0.82rem; }
    [data-testid="stMetricValue"] {
        color: var(--navy);
        font-family: Georgia, "Times New Roman", serif;
    }
    .misspelled {
        padding: 2px 5px;
        border-bottom: 2px solid #b42318;
        border-radius: 3px 3px 0 0;
        background: #fff1f0;
        color: #8f1d14;
        font-weight: 650;
    }
    .corrected {
        padding: 2px 5px;
        border-radius: 3px;
        background: #edf7f1;
        color: #166534;
        font-weight: 650;
    }
    .review-panel,
    .text-panel {
        min-height: 120px;
        margin: 0.35rem 0 1rem;
        padding: 1.15rem 1.25rem;
        border: 1px solid var(--line);
        border-radius: 7px;
        background: #fff;
        color: var(--ink);
        font-size: 1rem;
        line-height: 1.75;
        overflow-wrap: anywhere;
        white-space: pre-wrap;
    }
    .text-panel.corrected-panel {
        border-left: 4px solid #2f7d5c;
    }
    .text-panel.original-panel {
        border-left: 4px solid #8f1d14;
    }
    .suggestion-list {
        display: grid;
        gap: 0.55rem;
        margin: 0.35rem 0 1rem;
    }
    .suggestion-row {
        display: grid;
        grid-template-columns: minmax(110px, 0.7fr) 28px minmax(220px, 1.8fr);
        align-items: center;
        gap: 0.7rem;
        padding: 0.75rem 0.9rem;
        border: 1px solid var(--line);
        border-radius: 7px;
        background: #fff;
    }
    .suggestion-original {
        color: #8f1d14;
        font-weight: 700;
    }
    .suggestion-arrow {
        color: #667085;
        text-align: center;
        font-weight: 700;
    }
    .suggestion-options {
        color: #26384a;
        line-height: 1.5;
    }
    [data-testid="stExpander"] {
        border: 1px solid var(--line);
        border-radius: 7px;
        background: var(--surface);
    }
    #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="site-header"><div class="brand">'
    '<span class="brand-mark">A</span><span>Writing Assistance</span></div>'
    '<span class="status">English Language Tool</span></div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="hero"><h1>AI Automatic Spell Checker</h1>'
    "<p>Review text with a precise hybrid correction system combining dictionary lookup, "
    "character-level deep learning, and contextual frequency ranking.</p>"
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
    st.markdown(
        '<div class="review-panel">{}</div>'.format("".join(rendered)),
        unsafe_allow_html=True,
    )

    if detected:
        st.subheader("Correction suggestions")
        suggestion_rows = []
        for item in detected:
            alternatives = ", ".join(
                suggestion["word"] for suggestion in item.suggestions[:5]
            )
            suggestion_rows.append(
                '<div class="suggestion-row">'
                '<span class="suggestion-original">{}</span>'
                '<span class="suggestion-arrow">→</span>'
                '<span class="suggestion-options">{}</span>'
                '</div>'.format(
                    html.escape(item.original),
                    html.escape(alternatives),
                )
            )
        st.markdown(
            '<div class="suggestion-list">{}</div>'.format(
                "".join(suggestion_rows)
            ),
            unsafe_allow_html=True,
        )
    else:
        st.success("No spelling mistakes found.")

    st.subheader("Original and corrected text")
    original_col, corrected_col = st.columns(2)
    with original_col:
        st.markdown("**Original**")
        st.markdown(
            '<div class="text-panel original-panel">{}</div>'.format(
                html.escape(result["original"])
            ),
            unsafe_allow_html=True,
        )
    with corrected_col:
        st.markdown("**Corrected**")
        st.markdown(
            '<div class="text-panel corrected-panel">{}</div>'.format(
                html.escape(result["corrected"])
            ),
            unsafe_allow_html=True,
        )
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
