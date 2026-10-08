"""
STEP 8 - Multinomial Naive Bayes

Run from the project folder:
    python src/naive_bayes.py

Multinomial Naive Bayes is the classic Naive Bayes variant for text: it models
how often each word appears in each class. It is designed for word counts but
also works well with TF-IDF values, which are "weighted counts".
It needs NON-NEGATIVE features, which matters for TruncatedSVD (see tune_models.py).
"""

from sklearn.naive_bayes import MultinomialNB

# Original (untuned) setting, used as the "before" baseline
BASELINE_PARAMS = {"alpha": 1.0}

# alpha = smoothing. alpha=1 is Laplace smoothing; smaller values trust the
# observed word frequencies more. Tried with 5-fold cross-validation.
PARAM_GRID = {"alpha": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]}


def build_model(**params):
    return MultinomialNB(**(params or BASELINE_PARAMS))


if __name__ == "__main__":
    from pipelines import train_single_model
    train_single_model("Naive Bayes")
