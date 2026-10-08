"""About Project page: documentation-style overview of the whole project."""

import streamlit as st

from ui import components as ui
from ui.data import dataset_summary, feature_description
from ui.icons import icon

ARCHITECTURE = [
    ("database", "Dataset", "ISOT CSVs"),
    ("filter", "Preprocessing", "clean + dedupe"),
    ("grid", "TF-IDF", "tuned by CV"),
    ("split", "Train/Test Split", "80 / 20 stratified"),
    ("cpu", "ML Models", "LR · NB · SVM"),
    ("chart", "Evaluation", "metrics + matrices"),
    ("target", "Prediction", "saved models"),
    ("lightbulb", "Explainability", "word weights"),
]


def _doc_card(icon_name, tone, title, body):
    return (f'<div class="fx-card fx-doc"><h4><span class="fx-icon fx-tone-{tone}" style="width:30px;height:30px">'
            f'{icon(icon_name, 16)}</span>{title}</h4>{body}</div>')


def render():
    ui.render_page_header(
        "Project documentation", "About the Project",
        "Fake News Detection Using Machine Learning: a comparative and explainable approach with "
        "cross-dataset evaluation.",
    )
    summary = dataset_summary()
    if summary:
        dataset_line = (f"After cleaning and removing duplicates, <b>{int(summary['Articles used']):,}</b> articles "
                        f"are used: {int(summary['Training articles']):,} for training and "
                        f"{int(summary['Testing articles']):,} for testing.")
    else:
        dataset_line = "Run the training script to see the cleaned dataset size."

    ui.render_section_header("System architecture", "End-to-end flow of data through the system", "layers")
    ui.render_flow(ARCHITECTURE)

    cards = [
        ("book", "primary", "Project Overview",
         "<p>A web application that compares three classic machine-learning models for classifying news "
         "articles as Fake or Real, explains their decisions word by word, and tests whether they generalise "
         "to other datasets.</p>"),
        ("alert", "warning", "Problem Statement",
         "<p>Fake news spreads faster than it can be fact-checked manually. Can machine learning flag articles "
         "whose language resembles known fake news, which algorithm works best, and why does it decide what "
         "it decides?</p>"),
        ("target", "cyan", "Objectives",
         "<ul><li>Leakage-free, reproducible text pipeline</li><li>Fair comparison of LR, NB and SVM</li>"
         "<li>Explainable predictions</li><li>Cross-dataset generalisation test</li>"
         "<li>Interactive web application</li></ul>"),
        ("database", "violet", "Dataset",
         "<p><b>ISOT Fake News Dataset</b> (University of Victoria): 23,481 fake and 21,417 real articles "
         f"(2016-2017, mostly US politics and world news). {dataset_line} Cross-dataset test: "
         "<b>FakeNewsNet</b> (PolitiFact, GossipCop) headlines.</p>"),
        ("cpu", "primary", "Machine Learning Models",
         "<ul><li><b>Logistic Regression</b>: weighted word scores → sigmoid → probability</li>"
         "<li><b>Multinomial Naive Bayes</b>: Bayes' theorem on word frequencies</li>"
         "<li><b>Linear SVM</b> (LinearSVC): maximum-margin linear boundary</li></ul>"),
        ("grid", "cyan", "Feature Engineering",
         "<p>Title + text are lowercased; URLs (incl. pic.twitter.com links), HTML, numbers and symbols "
         "are removed, as well as the \"(Reuters)\" source tag; exact and near-duplicate articles are "
         f"dropped. <b>TF-IDF</b> turns each article into {feature_description()} (sublinear term "
         "frequency), with settings chosen by cross-validation and fitted on the training text only. "
         "TruncatedSVD was tested and not kept (lower CV score).</p>"),
        ("chart", "violet", "Evaluation Methodology",
         "<p>Stratified 80/20 split with a fixed random seed. TF-IDF and model settings tuned with 5-fold "
         "cross-validation on the training set only; the test set is used once at the end. "
         "Metrics: accuracy, precision, recall, F1, confusion matrix, training and prediction time, plus an "
         "ablation study and a cross-dataset evaluation.</p>"),
        ("shield", "warning", "Limitations",
         "<ul><li>Predicts resemblance to training data; does not verify facts</li>"
         "<li>All ISOT real articles come from Reuters → style bias</li>"
         "<li>Large accuracy drop on other datasets</li><li>2016-17 English news; bag-of-words ignores context</li>"
         "</ul>"),
        ("rocket", "success", "Future Scope",
         "<ul><li>Train on several datasets combined</li><li>Select models for generalisation</li>"
         "<li>Transformer models (e.g. BERT)</li><li>LIME / SHAP explanations</li>"
         "<li>Source credibility & social-context features</li></ul>"),
    ]
    ui.render_section_header("Documentation", "Everything you need to understand the project", "book", "cyan")
    ui.render_html(f'<div class="fx-grid three">{"".join(_doc_card(*c) for c in cards)}</div>')

    st.write("")
    ui.render_callout(
        "The system identifies linguistic patterns associated with fake/real articles in its training data. "
        "It is not a fact-checking engine.",
        title="Important limitation", kind="warning", icon_name="shield",
    )
    ui.render_section_header("Technology stack", "", "code", "violet")
    chips = "".join(f'<span class="fx-chip">{icon("code")}{t}</span>' for t in
                    ["Python", "pandas", "NumPy", "scikit-learn", "Plotly", "matplotlib", "seaborn",
                     "joblib", "Streamlit"])
    ui.render_html(f'<div class="fx-chips" style="margin-top:0">{chips}</div>')
    ui.render_footer()
