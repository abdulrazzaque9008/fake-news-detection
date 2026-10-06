"""
STEP 6/7 - Logistic Regression

Run from the project folder:
    python src/logistic_regression.py

Trains and evaluates ONE model. To train all three models, save them
and produce the comparison, use src/train_all_models.py instead.
"""

from sklearn.linear_model import LogisticRegression

from data_utils import RANDOM_STATE, get_features
from model_utils import train_and_evaluate


def build_model():
    # max_iter=1000 gives the solver enough steps to converge on 50,000 features
    return LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, vectorizer, _ = get_features()
    print("\nTraining Logistic Regression...")
    train_and_evaluate("Logistic Regression", build_model(), X_train, X_test, y_train, y_test)
