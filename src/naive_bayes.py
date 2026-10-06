"""
STEP 8 - Multinomial Naive Bayes

Run from the project folder:
    python src/naive_bayes.py

Multinomial Naive Bayes is the classic Naive Bayes variant for text: it models
how often each word appears in each class. It is designed for word counts but
also works well with TF-IDF values, which are "weighted counts".
"""

from sklearn.naive_bayes import MultinomialNB

from data_utils import get_features
from model_utils import train_and_evaluate


def build_model():
    # alpha=1.0 is Laplace smoothing: a word never seen in one class
    # does not get probability 0 (which would cancel out all other evidence)
    return MultinomialNB(alpha=1.0)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, vectorizer, _ = get_features()
    print("\nTraining Naive Bayes...")
    train_and_evaluate("Naive Bayes", build_model(), X_train, X_test, y_train, y_test)
