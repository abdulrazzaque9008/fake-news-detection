"""
STEP 9 - Support Vector Machine (Linear SVM)

Run from the project folder:
    python src/svm.py

We use LinearSVC instead of SVC(kernel="rbf"):
  * Text data with tens of thousands of TF-IDF features is already (almost)
    linearly separable, so a non-linear kernel rarely helps.
  * Kernel SVC compares every training article with every other one,
    so with ~31,000 articles it takes a very long time and a lot of memory.
    LinearSVC (based on the LIBLINEAR library) trains in seconds on sparse data.
"""

from sklearn.svm import LinearSVC

from data_utils import RANDOM_STATE

# Original (untuned) setting, used as the "before" baseline
BASELINE_PARAMS = {"C": 1.0}

# C = trade-off between a wide margin (small C) and few training errors (large C).
# Tried with 5-fold cross-validation.
PARAM_GRID = {"C": [0.1, 0.3, 1.0, 3.0]}


def build_model(**params):
    return LinearSVC(random_state=RANDOM_STATE, **(params or BASELINE_PARAMS))


if __name__ == "__main__":
    from pipelines import train_single_model
    train_single_model("SVM")
