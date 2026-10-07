"""
data.py - the only place where the UI talks to the backend.

* Result tables are read from results/ (written by the training/evaluation scripts).
* Models and the TF-IDF vectorizer are loaded once from models/ and cached.
* Predictions and explanations call the existing functions in src/model_utils.py
  unchanged, so the web app gives exactly the same answers as the scripts.
"""

import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_utils import MAX_FEATURES, RESULTS_DIR  # noqa: E402
from model_utils import (  # noqa: E402
    MODEL_FILES,
    explain_article,
    load_models,
    load_vectorizer,
    models_are_saved,
    predict_article,
)

MODEL_NAMES = list(MODEL_FILES)          # backend names: "Logistic Regression", "Naive Bayes", "SVM"
DISPLAY_NAMES = {"SVM": "Linear SVM"}    # nicer labels for the UI only


def display_name(name):
    return DISPLAY_NAMES.get(name, name)


# ---------------------------------------------------------------------------
# Result files (cached; the cache refreshes automatically when a file changes)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _read_csv(path, modified_time):
    return pd.read_csv(path)


def read_result(file_name):
    """Return results/<file_name> as a DataFrame, or None if it does not exist yet."""
    path = RESULTS_DIR / file_name
    if not path.exists():
        return None
    return _read_csv(str(path), path.stat().st_mtime)


def comparison_table():
    return read_result("model_comparison.csv")


def best_model_row(table):
    """Best model = highest F1-score (same rule as train_all_models.py)."""
    return table.sort_values("F1 Score", ascending=False).iloc[0]


def dataset_summary():
    summary = read_result("dataset_summary.csv")
    return None if summary is None else summary.iloc[0].to_dict()


def confusion_matrix_for(name):
    """2x2 list [[TN, FP], [FN, TP]] (rows actual Fake/Real) from results/confusion_matrices.csv."""
    matrices = read_result("confusion_matrices.csv")
    if matrices is None:
        return None
    rows = matrices[matrices["Algorithm"] == name]
    if len(rows) != 4:
        return None
    lookup = {(r["Actual"], r["Predicted"]): int(r["Count"]) for r in rows.to_dict("records")}
    return [[lookup[("Fake", "Fake")], lookup[("Fake", "Real")]],
            [lookup[("Real", "Fake")], lookup[("Real", "Real")]]]


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def models_ready():
    return models_are_saved()


@st.cache_resource(show_spinner="Loading trained models…")
def get_models():
    """Load the TF-IDF vectorizer and the three trained models once per server."""
    return load_vectorizer(), load_models()


def analyze_article(title, text, model_name):
    """Run the existing backend prediction + explanation for one article.

    Returns a dict that the UI stores in st.session_state["analysis"].
    """
    vectorizer, models = get_models()
    model = models[model_name]

    start = time.perf_counter()
    result = predict_article(title, text, model, vectorizer)
    fake_words, real_words = explain_article(model, vectorizer, result["content"], n=10)
    elapsed_ms = (time.perf_counter() - start) * 1000

    return {
        "title": title,
        "text": text,
        "model": model_name,
        "result": result,
        "fake_words": fake_words,
        "real_words": real_words,
        "elapsed_ms": elapsed_ms,
    }


__all__ = [
    "MAX_FEATURES", "MODEL_NAMES", "display_name", "read_result", "comparison_table",
    "best_model_row", "dataset_summary", "confusion_matrix_for", "models_ready",
    "get_models", "analyze_article",
]
