"""Overview page: hero, headline KPIs, ML pipeline and quick links."""

import streamlit as st

from ui import components as ui
from ui.data import best_model_row, comparison_table, dataset_summary, display_name
from ui.icons import icon
from ui.navigation import go_to, link

FEATURES = [
    ("comparison", "chart", "primary", "Model Comparison",
     "Accuracy, precision, recall, F1, confusion matrices and training time for all three models."),
    ("prediction", "search", "cyan", "Fake News Prediction",
     "Paste any article and get a model prediction with confidence in milliseconds."),
    ("explainability", "lightbulb", "violet", "Explainability",
     "See exactly which words pushed a prediction towards Fake or Real."),
    ("cross_dataset", "globe", "warning", "Cross-Dataset Evaluation",
     "Test how well ISOT-trained models generalise to PolitiFact and GossipCop news."),
]


def render():
    chips = "".join(
        f'<span class="fx-chip">{icon(ic)}{text}</span>'
        for ic, text in [("chart", "Model comparison"), ("lightbulb", "Explainable AI"),
                         ("globe", "Cross-dataset evaluation"), ("zap", "Real-time prediction")]
    )
    ui.render_html(
        '<div class="fx-hero fx-anim">'
        '<span class="fx-eyebrow"><span class="dot"></span>AI-powered news classification</span>'
        '<h1>Fake News Detection<br><span class="grad">Using Machine Learning</span></h1>'
        '<p>An explainable and comparative machine-learning system for identifying patterns '
        'associated with fake and real news.</p>'
        f'<div class="fx-chips">{chips}</div></div>'
    )

    st.write("")
    with ui.button_row():
        if st.button("Analyze an Article", type="primary", icon=":material/search:"):
            go_to("prediction")
        if st.button("Explore Model Performance", icon=":material/leaderboard:"):
            go_to("comparison")

    # ---- KPI cards (all values from results/ files) ----
    table = comparison_table()
    summary = dataset_summary()
    ui.render_section_header("At a glance", "Headline results from the held-out test set", "chart")
    if table is None or summary is None:
        ui.render_empty_state(
            "No results yet",
            "Run <code>python src/train_all_models.py</code> to train the models and create the results.",
            "chart",
        )
    else:
        best = best_model_row(table)
        ui.render_metric_cards([
            {"value": f"{int(summary['Articles used']):,}", "label": "Articles Analyzed", "icon": "database",
             "tone": "primary", "hint": "after cleaning"},
            {"value": str(len(table)), "label": "ML Models", "icon": "cpu", "tone": "cyan",
             "hint": "same split & features"},
            {"value": f"{best['Accuracy'] * 100:.2f}%", "label": "Best Test Accuracy", "icon": "target",
             "tone": "success", "hint": f"{int(summary['Testing articles']):,} test articles"},
            {"value": display_name(best["Algorithm"]), "label": "Best Performing Model", "icon": "trophy",
             "tone": "violet", "hint": f"F1 {best['F1 Score'] * 100:.2f}%"},
        ])

    # ---- Pipeline ----
    ui.render_section_header("How it works", "From raw news articles to an explained prediction", "layers", "cyan")
    ui.render_pipeline()

    # ---- Feature cards with links ----
    ui.render_section_header("Explore the dashboard", "Every part of the project in one place", "sparkles", "violet")
    columns = st.columns(4)
    for column, (key, ic, tone, title, desc) in zip(columns, FEATURES):
        with column:
            ui.render_html(
                f'<div class="fx-card hover fx-anim" style="min-height:178px">'
                f'<div class="fx-icon fx-tone-{tone}">{icon(ic)}</div>'
                f'<div style="font-weight:700;color:#F1F5F9;margin:14px 0 6px 0">{title}</div>'
                f'<div style="font-size:0.84rem;color:#94A3B8;line-height:1.5">{desc}</div></div>'
            )
            link(key, label=f"Open {title}", icon=":material/arrow_forward:")

    st.write("")
    ui.render_callout(
        "The models <b>do not check facts</b>. They predict whether an article's wording resembles "
        "the <i>Fake</i> or <i>Real</i> articles of the ISOT training data.",
        title="Important", kind="warning", icon_name="shield",
    )
    ui.render_footer()
