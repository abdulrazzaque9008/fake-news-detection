"""
model_utils.py
--------------
Helper functions shared by the model scripts, the evaluation script,
the explainability script and the Streamlit app:

    * train_and_evaluate()   - train one model, time it, compute all metrics
    * plot_confusion_matrix() - save a confusion-matrix picture
    * save / load models      - joblib persistence
    * word_weights()          - which words push a model towards Fake or Real
    * predict_article()       - predict a brand-new article typed by the user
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

from data_utils import LABEL_NAMES, MODELS_DIR, build_content

# File name of every saved model (inside the models/ folder)
MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "SVM": "svm.pkl",
}
VECTORIZER_FILE = "tfidf_vectorizer.pkl"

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
def save_vectorizer(vectorizer):
    # stop_words_ only lists the words that were thrown away; it is not needed
    # for transforming text and would make the file much bigger.
    if hasattr(vectorizer, "stop_words_"):
        vectorizer.stop_words_ = None
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(vectorizer, MODELS_DIR / VECTORIZER_FILE)


def save_model(name, model):
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODELS_DIR / MODEL_FILES[name])


def models_are_saved():
    files = [VECTORIZER_FILE] + list(MODEL_FILES.values())
    return all((MODELS_DIR / f).exists() for f in files)


def load_vectorizer():
    return joblib.load(MODELS_DIR / VECTORIZER_FILE)


def load_models():
    """Return a dict {model name: trained model} loaded from the models/ folder."""
    return {name: joblib.load(MODELS_DIR / file) for name, file in MODEL_FILES.items()}


# ---------------------------------------------------------------------------
# Explainability helpers
# ---------------------------------------------------------------------------
def word_weights(model):
    """One number per vocabulary word: positive pushes towards Real, negative towards Fake.

    * Logistic Regression and Linear SVM learn one weight per word (coef_).
    * Naive Bayes learns P(word | class); we use
      log P(word | Real) - log P(word | Fake), which has the same meaning.
    """
    if hasattr(model, "coef_"):
        return np.asarray(model.coef_).ravel()
    if hasattr(model, "feature_log_prob_"):
        return model.feature_log_prob_[1] - model.feature_log_prob_[0]
    raise ValueError("This model type does not expose word weights.")


def top_words(model, vectorizer, n=20):
    """Return (fake_words, real_words): lists of (word, weight), strongest first."""
    weights = word_weights(model)
    words = vectorizer.get_feature_names_out()
    order = np.argsort(weights)
    fake_words = [(words[i], weights[i]) for i in order[:n]]
    real_words = [(words[i], weights[i]) for i in order[::-1][:n]]
    return fake_words, real_words


def explain_article(model, vectorizer, content, n=10):
    """Which words in THIS article pushed the prediction towards Fake / Real.

    Contribution of a word = (its TF-IDF value in the article) x (model weight).
    Returns (fake_words, real_words): lists of (word, contribution).
    """
    vector = vectorizer.transform([content])
    weights = word_weights(model)
    words = vectorizer.get_feature_names_out()

    indices = vector.indices
    contributions = vector.data * weights[indices]
    order = np.argsort(contributions)

    fake_words = [(words[indices[i]], contributions[i]) for i in order if contributions[i] < 0][:n]
    real_words = [
        (words[indices[i]], contributions[i]) for i in order[::-1] if contributions[i] > 0
    ][:n]
    return fake_words, real_words


# ---------------------------------------------------------------------------
# Predicting a new article
# ---------------------------------------------------------------------------
def predict_article(title, text, model, vectorizer):
    """Predict one new article with the SAME cleaning + TF-IDF used in training.

    Returns a dict with:
        label       - "Fake" or "Real"
        content     - the cleaned text that was given to the model
        known_words - how many of its words exist in the TF-IDF vocabulary
        probability - {"Fake": p, "Real": p} for models that give probabilities
                      (Logistic Regression, Naive Bayes); None for SVM
        score       - SVM decision score (distance from the boundary); None otherwise
    """
    content = build_content(title, text)
    vector = vectorizer.transform([content])
    label = int(model.predict(vector)[0])

    result = {
        "label": LABEL_NAMES[label],
        "content": content,
        "known_words": int(vector.nnz),
        "probability": None,
        "score": None,
    }
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vector)[0]
        result["probability"] = {"Fake": float(proba[0]), "Real": float(proba[1])}
    elif hasattr(model, "decision_function"):
        result["score"] = float(model.decision_function(vector)[0])
    return result
