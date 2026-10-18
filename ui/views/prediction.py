"""Fake News Prediction page: article input, model choice, result card and word-level explanation."""

import streamlit as st

from ui import charts
from ui import components as ui
from ui.data import (
    MAX_ARTICLE_CHARS,
    MODEL_NAMES,
    AnalysisError,
    comparison_table,
    display_name,
    models_ready,
    safe_analyze,
)
from ui.navigation import link

# Two short example articles written for this demo (not real news)
EXAMPLES = {
    "Example 1 · news-agency style": (
        "Senate committee approves new infrastructure funding plan",
        "WASHINGTON - A U.S. Senate committee on Wednesday approved a plan to increase "
        "funding for roads and bridges, a spokesman for the committee chairman said in a "
        "statement. The full Senate is expected to vote on the measure next month, "
        "officials told reporters.",
    ),
    "Example 2 · sensational blog style": (
        "BREAKING: You Won't Believe What This Politician Just Said (VIDEO)",
        "Watch this shocking video! The politician just made a complete fool of himself "
        "again and people on Twitter are going crazy. Read more below. "
        "Featured image via Getty Images.",
    ),
}

# Widget values are copied into "saved_*" keys so the inputs survive a page switch
FIELDS = {"w_title": ("saved_title", ""), "w_text": ("saved_text", ""), "w_model": ("saved_model", "SVM")}


def _restore_inputs():
    for widget_key, (saved_key, default) in FIELDS.items():
        if widget_key not in st.session_state:
            st.session_state[widget_key] = st.session_state.get(saved_key, default)


def _save_inputs():
    for widget_key, (saved_key, _) in FIELDS.items():
        st.session_state[saved_key] = st.session_state[widget_key]


def _load_example():
    choice = st.session_state.get("w_example")
    if choice in EXAMPLES:
        title, text = EXAMPLES[choice]
        st.session_state["w_title"], st.session_state["w_text"] = title, text
        _save_inputs()


def _clear():
    st.session_state["w_title"] = ""
    st.session_state["w_text"] = ""
    st.session_state["w_example"] = None
    st.session_state.pop("analysis", None)
    _save_inputs()


def _run_analysis(title, text, model_name):
    """Validate the input, run the model and store the result (or show a clear error)."""
    if not (title.strip() or text.strip()):
        st.warning("Please enter a headline and/or article text first.", icon=":material/edit_note:")
        return
    try:
        with st.spinner("Analyzing linguistic patterns…"):
            analysis = safe_analyze(title, text, model_name)
    except AnalysisError as error:
        st.session_state.pop("analysis", None)
        st.error(str(error), icon=":material/error:")
        return
    if analysis["result"]["known_words"] == 0:
        st.session_state.pop("analysis", None)
        st.warning("None of the words are in the model's vocabulary, so no reliable prediction "
                   "can be made.", icon=":material/warning:")
        return
    st.session_state["analysis"] = analysis
    st.toast(f"Analysis complete · {display_name(analysis['model'])}", icon=":material/check_circle:")


def render():
    ui.render_page_header(
        "Interactive analysis", "Analyze a News Article",
        "Enter the article text below and let the trained ML models analyze its linguistic patterns.",
    )
    if not models_ready():
        st.write("")
        ui.render_empty_state("Models not trained yet",
                              "Run <code>python src/train_all_models.py</code>, then reload this page.", "cpu")
        return

    _restore_inputs()
    table = comparison_table()
    accuracy = {} if table is None else dict(zip(table["Algorithm"], table["Accuracy"]))

    st.write("")
    left, right = st.columns([1.35, 1], gap="large")

    with left:
        with st.container(border=True):
            st.selectbox("Start from an example (optional)", list(EXAMPLES), index=None,
                         placeholder="Choose an example article…", key="w_example", on_change=_load_example)
            st.text_input("Headline", key="w_title", placeholder="e.g. Senate approves new budget plan",
                          max_chars=500,
                          on_change=_save_inputs)
            st.text_area("Article text", key="w_text", height=260, on_change=_save_inputs,
                         max_chars=MAX_ARTICLE_CHARS,
                         placeholder="Paste the full article text here…")
            words, chars = ui.word_and_char_count(st.session_state["w_title"], st.session_state["w_text"])
            st.caption(f"{words:,} words · {chars:,} characters  ·  counts update when you click outside "
                       "the box or press Ctrl+Enter")

            st.radio(
                "Model", MODEL_NAMES, key="w_model", horizontal=True, on_change=_save_inputs,
                format_func=display_name,
                captions=[f"{accuracy[n] * 100:.2f}% test accuracy" if n in accuracy else "" for n in MODEL_NAMES],
            )
            with ui.button_row():
                analyze = st.button("Analyze Article", type="primary", icon=":material/bolt:")
                st.button("Clear", icon=":material/close:", on_click=_clear)

        if analyze:
            _run_analysis(st.session_state["w_title"], st.session_state["w_text"], st.session_state["w_model"])

    analysis = st.session_state.get("analysis")
    with right:
        if analysis is None:
            ui.render_empty_state(
                "Your result will appear here",
                "Type or paste an article, choose a model and click <b>Analyze Article</b>.", "target",
            )
        else:
            ui.render_prediction_result(analysis)
            stale = (analysis["title"] != st.session_state["w_title"]
                     or analysis["text"] != st.session_state["w_text"])
            if stale:
                st.caption("The text has changed since this analysis. Click **Analyze Article** to update.")
            if analysis["result"]["known_words"] < 10:
                st.info(f"Only {analysis['result']['known_words']} words of this text are in the model's "
                        "vocabulary. Short texts give less reliable predictions.", icon=":material/info:")
            if analysis["model"] == "Naive Bayes":
                st.caption("Naive Bayes probabilities are often extreme (close to 0% or 100%) because it "
                           "assumes words are independent; treat them as rough.")

    if analysis is not None:
        ui.render_section_header("Why this prediction?",
                                 f"Most influential words for {display_name(analysis['model'])}",
                                 "lightbulb", "violet")
        chart_col, text_col = st.columns([1, 1.15], gap="large")
        with chart_col:
            fig = charts.contribution_chart(analysis["fake_words"], analysis["real_words"])
            if fig is None:
                st.info("No influential words found for this text.")
            else:
                charts.show(fig, key="pred_contrib")
        with text_col:
            ui.render_highlighted_text(analysis["result"]["content"],
                                       analysis["fake_words"], analysis["real_words"])
            with st.expander("Show the cleaned text the model received"):
                st.write(analysis["result"]["content"])
            link("explainability", label="Open the full explanation", icon=":material/psychology:")

    st.write("")
    ui.render_disclaimer()
    ui.render_footer()
