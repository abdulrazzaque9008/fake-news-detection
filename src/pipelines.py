"""
pipelines.py
------------
Builds the complete, saveable model pipelines:

    raw title + text
      -> TextPreprocessor      (cleaning: same function as for training data)
      -> TfidfVectorizer       (tuned settings, fitted on training text only)
      -> [TruncatedSVD + Normalizer]   (only if cross-validation showed it helps)
      -> classifier            (Logistic Regression / Naive Bayes / Linear SVM, tuned)

Because the cleaning and TF-IDF are INSIDE the pipeline:
  * cross-validation re-fits TF-IDF on each training fold (no leakage), and
  * the saved .pkl file needs no separate vectorizer: pipeline.predict(raw_articles) just works.

The tuned settings live in results/best_params.json (written by tune_models.py).
"""

import json

from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, Normalizer

import logistic_regression
import naive_bayes
import svm
from data_utils import (
    BASELINE_TFIDF_PARAMS,
    RANDOM_STATE,
    REMOVE_PHOTO_CREDITS,
    RESULTS_DIR,
    TextPreprocessor,
    create_vectorizer,
    prepare_dataset,
    split_frame,
)

MODEL_MODULES = {
    "Logistic Regression": logistic_regression,
    "Naive Bayes": naive_bayes,
    "SVM": svm,
}
BEST_PARAMS_FILE = RESULTS_DIR / "best_params.json"


# ---------------------------------------------------------------------------
# Settings ("specs"): which TF-IDF, SVD and classifier parameters a pipeline uses
# ---------------------------------------------------------------------------
def baseline_spec(name):
    """The original, untuned configuration (the "before" in before/after comparisons)."""
    return {"tfidf": dict(BASELINE_TFIDF_PARAMS),
            "clf": dict(MODEL_MODULES[name].BASELINE_PARAMS),
            "svd_components": None}


def _tfidf_from_json(params):
    params = dict(params)
    if "ngram_range" in params:
        params["ngram_range"] = tuple(params["ngram_range"])   # JSON stores tuples as lists
    return params


def load_best_params():
    """Return the tuned settings from results/best_params.json, or None if tuning was never run."""
    if not BEST_PARAMS_FILE.exists():
        return None
    return json.loads(BEST_PARAMS_FILE.read_text())


def tuned_spec(name):
    """Tuned settings for one model, or the baseline if tune_models.py has not been run."""
    best = load_best_params()
    if best is None or name not in best.get("models", {}):
        return baseline_spec(name), False
    entry = best["models"][name]
    return {"tfidf": _tfidf_from_json(entry["tfidf"]), "clf": entry["clf"],
            "svd_components": entry.get("svd_components")}, True


# ---------------------------------------------------------------------------
# Building pipelines
# ---------------------------------------------------------------------------
def reduction_steps(name, n_components):
    """TruncatedSVD (+ the steps each classifier needs after it).

    * Normalizer: SVD components of long and short articles have very different sizes;
      scaling each article's vector to length 1 is the standard LSA practice.
    * MinMaxScaler (Naive Bayes only): SVD outputs negative values, which
      MultinomialNB cannot accept, so components are rescaled to the range 0..1.
    """
    steps = [("svd", TruncatedSVD(n_components=n_components, random_state=RANDOM_STATE)),
             ("normalize", Normalizer())]
    if name == "Naive Bayes":
        steps.append(("scale", MinMaxScaler(clip=True)))
    return steps


def build_pipeline(name, spec):
    steps = [("preprocess", TextPreprocessor(remove_photo_credits=REMOVE_PHOTO_CREDITS)),
             ("tfidf", create_vectorizer(**spec["tfidf"]))]
    if spec.get("svd_components"):
        steps += reduction_steps(name, spec["svd_components"])
    steps.append(("clf", MODEL_MODULES[name].build_model(**spec["clf"])))
    return Pipeline(steps)


def describe(spec):
    """Short human-readable summary of a spec, for printing."""
    t = spec["tfidf"]
    parts = [f"ngrams={t.get('ngram_range', (1, 1))}", f"max_features={t.get('max_features')}",
             f"stop_words={t.get('stop_words')}", f"sublinear_tf={t.get('sublinear_tf', False)}",
             f"min_df={t.get('min_df', 1)}"]
    if spec.get("svd_components"):
        parts.append(f"TruncatedSVD={spec['svd_components']}")
    parts.append(", ".join(f"{k}={v}" for k, v in spec["clf"].items()))
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# Train + evaluate one model (used by logistic_regression.py, naive_bayes.py, svm.py)
# ---------------------------------------------------------------------------
def train_single_model(name):
    from model_utils import train_and_evaluate

    data = prepare_dataset()
    train, test = split_frame(data)
    spec, tuned = tuned_spec(name)
    print(f"\n{name} ({'tuned' if tuned else 'baseline - run tune_models.py to tune'})")
    print("Settings:", describe(spec))
    train_and_evaluate(name, build_pipeline(name, spec),
                       train[["title", "text"]], test[["title", "text"]], train["label"], test["label"])
