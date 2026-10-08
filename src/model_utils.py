"""
model_utils.py
--------------
Helper functions shared by the model scripts, the evaluation script,
the explainability script and the Streamlit app:

    * train_and_evaluate()   - train one model, time it, compute all metrics
    * plot_confusion_matrix() - save a confusion-matrix picture
    * save / load models      - joblib persistence of the complete pipelines
    * word_weights()          - which words push a model towards Fake or Real
    * predict_article()       - predict a brand-new article typed by the user

Since the upgrade, every saved model is a full sklearn Pipeline
(preprocessing -> TF-IDF -> [TruncatedSVD] -> classifier, see pipelines.py),
so there is no separate vectorizer file any more.
"""

import time

import joblib
import matplotlib

matplotlib.use("Agg")  # draw plots to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import pandas as pd

from data_utils import LABEL_NAMES, MODELS_DIR

# File name of every saved model (inside the models/ folder)
MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "SVM": "svm.pkl",
}

# Chart colours: Fake = red, Real = blue, one fixed colour per model
FAKE_COLOR = "#e34948"
REAL_COLOR = "#2a78d6"
MODEL_COLORS = {
    "Logistic Regression": "#2a78d6",
    "Naive Bayes": "#eb6834",
    "SVM": "#1baf7a",
}


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------
def train_and_evaluate(name, model, X_train, X_test, y_train, y_test, verbose=True):
    """Train `model`, predict the test set and return a dictionary of results."""
    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start

    start = time.perf_counter()
    y_pred = model.predict(X_test)
    prediction_time = time.perf_counter() - start

    # pos_label=1 means the metrics are reported for the "Real" class (label 1),
    # the same as the default used in the original logistic_regression.py
    results = {
        "Algorithm": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
        "Training Time (s)": training_time,
        "Prediction Time (s)": prediction_time,
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report": classification_report(
            y_test, y_pred, target_names=["Fake", "Real"], digits=4
        ),
    }

    if verbose:
        print_results(results)
    return results


def print_results(results):
    print(f"\n{results['Algorithm']} Results")
    print("-" * 40)
    print(f"Accuracy : {results['Accuracy'] * 100:.2f} %")
    print(f"Precision: {results['Precision'] * 100:.2f} %")
    print(f"Recall   : {results['Recall'] * 100:.2f} %")
    print(f"F1-Score : {results['F1 Score'] * 100:.2f} %")
    print(f"Training time  : {results['Training Time (s)']:.3f} s")
    print(f"Prediction time: {results['Prediction Time (s)']:.3f} s")
    print("\nConfusion Matrix (rows = actual, columns = predicted; order Fake, Real):")
    print(results["confusion_matrix"])
    print("\nClassification Report:")
    print(results["report"])


def plot_confusion_matrix(cm, title, file_path):
    """Save a labelled confusion matrix heatmap as a PNG file."""
    fig, ax = plt.subplots(figsize=(5, 4.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        linewidths=2,
        linecolor="white",
        xticklabels=["Fake", "Real"],
        yticklabels=["Fake", "Real"],
        annot_kws={"size": 14},
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(file_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Saving and loading (joblib)
# ---------------------------------------------------------------------------
def save_model(name, pipeline):
    """Save a complete pipeline (preprocessing + TF-IDF + [SVD] + classifier) as one file."""
    tfidf = pipeline.named_steps["tfidf"]
    # stop_words_ only lists the words that were thrown away; it is not needed
    # for transforming text and would make the file much bigger.
    if hasattr(tfidf, "stop_words_"):
        tfidf.stop_words_ = None
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODELS_DIR / MODEL_FILES[name], compress=3)


OLD_VECTORIZER_FILE = MODELS_DIR / "tfidf_vectorizer.pkl"   # only exists in the old format


def remove_old_format_files():
    """Delete the separate vectorizer file of the old format (pipelines include TF-IDF now)."""
    if OLD_VECTORIZER_FILE.exists():
        OLD_VECTORIZER_FILE.unlink()


def models_are_saved():
    """True when all three pipelines exist in the new format.

    The old format saved bare classifiers plus a separate tfidf_vectorizer.pkl;
    train_all_models.py deletes that file when it saves the new pipelines.
    """
    return (all((MODELS_DIR / f).exists() for f in MODEL_FILES.values())
            and not OLD_VECTORIZER_FILE.exists())


def load_models():
    """Return a dict {model name: trained pipeline} loaded from the models/ folder."""
    models = {name: joblib.load(MODELS_DIR / file) for name, file in MODEL_FILES.items()}
    for name, model in models.items():
        if not hasattr(model, "named_steps"):
            raise RuntimeError(f"models/{MODEL_FILES[name]} is in the old format. "
                               "Run: python src/train_all_models.py")
    return models


def as_frame(title, text):
    """One article as the DataFrame the pipelines expect."""
    return pd.DataFrame({"title": [title], "text": [text]})


# ---------------------------------------------------------------------------
# Explainability helpers
# ---------------------------------------------------------------------------
def word_weights(pipeline):
    """One number per vocabulary word: positive pushes towards Real, negative towards Fake.

    * Logistic Regression and Linear SVM learn one weight per feature (coef_).
    * Naive Bayes learns P(word | class); we use log P(word | Real) - log P(word | Fake),
      which has the same meaning (it is exactly how Naive Bayes adds up the evidence).
    * With TruncatedSVD the classifier weighs SVD components, not words. Every component
      is a weighted mix of words (svd.components_), so the word weights are obtained by
      projecting back: word_weights = components_.T @ component_weights.
    """
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "coef_"):
        weights = np.asarray(clf.coef_).ravel()
    elif hasattr(clf, "feature_log_prob_"):
        weights = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    else:
        raise ValueError("This model type does not expose weights.")

    if "svd" in pipeline.named_steps:
        if "scale" in pipeline.named_steps:      # MinMaxScaler: z = s * scale_ + min_
            weights = weights * pipeline.named_steps["scale"].scale_
        weights = pipeline.named_steps["svd"].components_.T @ weights
    return weights


def top_words(pipeline, n=20):
    """Return (fake_words, real_words): lists of (word, weight), strongest first."""
    weights = word_weights(pipeline)
    words = pipeline.named_steps["tfidf"].get_feature_names_out()
    order = np.argsort(weights)
    fake_words = [(words[i], weights[i]) for i in order[:n]]
    real_words = [(words[i], weights[i]) for i in order[::-1][:n]]
    return fake_words, real_words


def explain_article(pipeline, content, n=10):
    """Which words (or word pairs) in THIS article pushed the prediction towards Fake / Real.

    Contribution of a word = (its TF-IDF value in the article) x (model weight).
    For the linear models this decomposition is exact: the prediction score is the sum of
    the contributions plus a constant. (With TruncatedSVD + Normalizer every contribution is
    additionally divided by the length of the article's SVD vector, which keeps it exact.)
    Returns (fake_words, real_words): lists of (word, contribution).
    """
    tfidf = pipeline.named_steps["tfidf"]
    vector = tfidf.transform([content])
    weights = word_weights(pipeline)
    words = tfidf.get_feature_names_out()

    indices = vector.indices
    contributions = vector.data * weights[indices]
    if "svd" in pipeline.named_steps and vector.nnz:
        norm = np.linalg.norm(pipeline.named_steps["svd"].transform(vector))
        if norm > 0:
            contributions = contributions / norm
    order = np.argsort(contributions)

    fake_words = [(words[indices[i]], contributions[i]) for i in order if contributions[i] < 0][:n]
    real_words = [
        (words[indices[i]], contributions[i]) for i in order[::-1] if contributions[i] > 0
    ][:n]
    return fake_words, real_words


# ---------------------------------------------------------------------------
# Predicting a new article
# ---------------------------------------------------------------------------
def predict_article(title, text, pipeline):
    """Predict one new article. The pipeline applies the SAME cleaning + TF-IDF as in training.

    Returns a dict with:
        label       - "Fake" or "Real"
        content     - the cleaned text that was given to the model
        known_words - how many of its words / word pairs exist in the TF-IDF vocabulary
        probability - {"Fake": p, "Real": p} for models that give probabilities
                      (Logistic Regression, Naive Bayes); None for SVM
        score       - SVM decision score (distance from the boundary); None otherwise
    """
    article = as_frame(title, text)
    content = pipeline.named_steps["preprocess"].transform(article)[0]
    label = int(pipeline.predict(article)[0])

    result = {
        "label": LABEL_NAMES[label],
        "content": content,
        "known_words": int(pipeline.named_steps["tfidf"].transform([content]).nnz),
        "probability": None,
        "score": None,
    }
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba(article)[0]
        result["probability"] = {"Fake": float(proba[0]), "Real": float(proba[1])}
    elif hasattr(pipeline, "decision_function"):
        result["score"] = float(pipeline.decision_function(article)[0])
    return result
