"""
STEP 9 - Support Vector Machine (Linear SVM)

Run from the project folder:
    python src/svm.py

We use LinearSVC instead of SVC(kernel="rbf"):
  * Text data with 50,000 TF-IDF features is already (almost) linearly
    separable, so a non-linear kernel rarely helps.
  * Kernel SVC compares every training article with every other one,
    so with ~31,000 articles it takes a very long time and a lot of memory.
    LinearSVC (based on the LIBLINEAR library) trains in seconds on sparse data.
"""

from sklearn.svm import LinearSVC

from data_utils import RANDOM_STATE, get_features
from model_utils import train_and_evaluate


def build_model():
    # C=1.0 is the default trade-off between a wide margin and few training errors
    return LinearSVC(C=1.0, random_state=RANDOM_STATE)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, vectorizer, _ = get_features()
    print("\nTraining Linear SVM...")
    train_and_evaluate("SVM", build_model(), X_train, X_test, y_train, y_test)
