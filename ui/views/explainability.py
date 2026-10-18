"""Explainability page: explanation of the latest prediction + global word importance per model."""

import streamlit as st

from ui import charts
from ui import components as ui
from ui.data import MODEL_NAMES, AnalysisError, display_name, models_ready, read_result, safe_analyze
from ui.navigation import go_to

INTERPRETATION = """
<ul style="margin:0;padding-left:1.1rem">
<li><b>Real</b> articles in ISOT all come from Reuters. Logistic Regression and SVM learned Reuters'
house style, including word pairs: <i>said</i>, <i>said on</i>, <i>on tuesday</i>, <i>president donald</i>.</li>
<li><b>Fake</b> articles come from various websites. The models learned their style:
<i>via</i>, <i>video</i>, <i>read more</i>, <i>breaking</i>, <i>featured image</i>, <i>watch</i>.</li>
<li>Naive Bayes highlights terms that appear almost <b>only</b> in one class: photo credits
(<i>getty images</i>, <i>century wire</i>) on the fake side and world-news topics or Reuters
boilerplate on the real side.</li>
</ul>
"""


def _render_local_explanation():
    analysis = st.session_state.get("analysis")
    if analysis is None:
        ui.render_empty_state(
            "No prediction to explain yet",
            "Analyze an article first; its explanation will appear here automatically.", "lightbulb",
        )
        st.write("")
        _, mid, _ = st.columns([1.2, 1, 1.2])
        if mid.button("Analyze an Article", type="primary", icon=":material/search:", use_container_width=True):
            go_to("prediction")
        return

    # Re-explain the SAME article with another model (real backend call, nothing invented)
    choice = st.segmented_control("Explain with model", MODEL_NAMES, format_func=display_name,
                                  default=analysis["model"], key="explain_model")
    if choice and choice != analysis["model"] and models_ready():
        try:
            analysis = safe_analyze(analysis["title"], analysis["text"], choice)
            st.session_state["analysis"] = analysis
        except AnalysisError as error:
            st.error(str(error), icon=":material/error:")

    result = analysis["result"]
    if result["probability"] is not None:
        confidence = f"{max(result['probability'].values()) * 100:.1f}%"
        confidence_label = "Confidence"
    else:
        confidence = f"{result['score']:+.3f}"
        confidence_label = "Decision score (SVM)"
    is_fake = result["label"] == "Fake"
    ui.render_metric_cards([
        {"value": "FAKE" if is_fake else "REAL", "label": "Model prediction",
         "icon": "alert" if is_fake else "check", "tone": "danger" if is_fake else "real"},
        {"value": confidence, "label": confidence_label, "icon": "target", "tone": "cyan"},
        {"value": display_name(analysis["model"]), "label": "Selected model", "icon": "cpu", "tone": "violet"},
        {"value": f"{result['known_words']:,}", "label": "Known terms in the article", "icon": "grid",
         "tone": "primary", "hint": "words & word pairs in the vocabulary"},
    ])

    st.write("")
    chart_col, text_col = st.columns([1, 1.15], gap="large")
    with chart_col:
        fig = charts.contribution_chart(analysis["fake_words"], analysis["real_words"],
                                        title="Top 10 words per direction")
        if fig is None:
            st.info("No influential words found for this text.")
        else:
            charts.show(fig, key="exp_contrib")
    with text_col:
        ui.render_highlighted_text(result["content"], analysis["fake_words"], analysis["real_words"])
        ui.render_callout(
            "Each word's <b>contribution = its TF-IDF value in this article × the model's weight for that "
            "word</b>. All three models are linear, so the prediction is the sum of these contributions "
            "(plus a constant). For Naive Bayes the weight is log P(word | Real) − log P(word | Fake).",
            title="How is this calculated?", kind="info", icon_name="info",
        )


def _render_global_importance():
    words = read_result("top_words.csv")
    if words is None:
        ui.render_empty_state("No feature-importance results",
                              "Run <code>python src/explainability.py</code> to create them.", "chart")
        return
    model = st.segmented_control("Model", MODEL_NAMES, format_func=display_name, default="Logistic Regression",
                                 key="global_model") or "Logistic Regression"
    model_words = words[words["Algorithm"] == model]
    left, right = st.columns(2)
    with left:
        charts.show(charts.top_words_chart(model_words, "Fake"), key="top_fake")
    with right:
        charts.show(charts.top_words_chart(model_words, "Real"), key="top_real")

    ui.render_callout(INTERPRETATION, title="What do these words tell us?", kind="info", icon_name="lightbulb")
    st.write("")
    ui.render_callout(
        "A strong \"Fake\" word does <b>not</b> make an article fake. These weights show "
        "<i>correlations in the ISOT training data</i>, mostly writing style, topic and source "
        "formatting, not truthfulness. This is why the models perform much worse on other datasets.",
        title="Limitation", kind="warning", icon_name="alert",
    )
    with st.expander("Show the word table"):
        st.dataframe(model_words.drop(columns="Algorithm"), hide_index=True)


def render():
    ui.render_page_header(
        "Explainable AI", "Why did the model make this prediction?",
        "Inspect the words that drove the latest prediction, and the words each model relies on overall.",
    )
    ui.render_section_header("Latest prediction", "Explanation of the article you analyzed most recently",
                             "target", "cyan")
    _render_local_explanation()

    ui.render_section_header("Global feature importance", "Top 20 words per class, learned from the training data",
                             "chart", "violet")
    _render_global_importance()
    ui.render_footer()
