"""
data.py - the only place where the UI talks to the backend.

* Result tables are read from results/ (written by the training/evaluation scripts).
* The three trained pipelines (cleaning + TF-IDF + model) are loaded once from models/ and cached.
* Predictions and explanations call the existing functions in src/model_utils.py
  unchanged, so the web app gives exactly the same answers as the scripts.
"""

import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_utils import MODELS_DIR, RESULTS_DIR  # noqa: E402
from model_utils import (  # noqa: E402
    MODEL_FILES,
    explain_article,
    load_models,
    models_are_saved,
    predict_article,
)

logger = logging.getLogger("fake_news_app")

MAX_ARTICLE_CHARS = 50_000   # longest input accepted from the web form (protects the shared server)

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


def best_params():
    """Tuned settings chosen by cross-validation (results/best_params.json), or None."""
    path = RESULTS_DIR / "best_params.json"
    return json.loads(path.read_text()) if path.exists() else None


def best_model_row(table):
    """Best model = the one chosen by cross-validated F1 on the training set (tune_models.py).

    Falls back to the highest test F1 when no tuning results exist.
    """
    chosen = (best_params() or {}).get("best_model")
    if chosen in set(table["Algorithm"]):
        return table[table["Algorithm"] == chosen].iloc[0]
    return table.sort_values("F1 Score", ascending=False).iloc[0]


def feature_description():
    """Short text describing the TF-IDF features of the best model, e.g. '200,000 word & word-pair features'."""
    params = best_params()
    if not params:
        return "50,000 word features"
    tfidf = params["models"][params["best_model"]]["tfidf"]
    kind = "word & word-pair" if tuple(tfidf.get("ngram_range", (1, 1))) == (1, 2) else "word"
    size = tfidf.get("max_features")
    return f"{size:,} {kind} features" if size else f"all {kind} features"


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
def _load_models_cached(modified_times):
    return load_models()


def get_models():
    """Load the three trained pipelines once; reload automatically after re-training."""
    modified_times = tuple((MODELS_DIR / f).stat().st_mtime for f in MODEL_FILES.values())
    return _load_models_cached(modified_times)


class AnalysisError(Exception):
    """Raised when a prediction cannot be made; the message is safe to show to users."""


def safe_analyze(title, text, model_name):
    """analyze_article() with errors turned into an AnalysisError (details go to the server log)."""
    try:
        return analyze_article(title, text, model_name)
    except Exception as exc:  # noqa: BLE001 - any failure must reach the user as a clear message
        logger.exception("Prediction failed for model %s", model_name)
        raise AnalysisError(
            "The model could not analyse this article. If this keeps happening, the saved models may "
            "be missing or incompatible: run python src/train_all_models.py and restart the app."
        ) from exc


def analyze_article(title, text, model_name):
    """Run the existing backend prediction + explanation for one article.

    Returns a dict that the UI stores in st.session_state["analysis"].
    """
    models = get_models()
    model = models[model_name]

    start = time.perf_counter()
    result = predict_article(title, text, model)
    fake_words, real_words = explain_article(model, result["content"], n=10)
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
    "best_params", "feature_description", "MODEL_NAMES", "display_name", "read_result", "comparison_table",
    "best_model_row", "dataset_summary", "confusion_matrix_for", "models_ready",
    "get_models", "analyze_article", "safe_analyze", "AnalysisError", "MAX_ARTICLE_CHARS",
]
