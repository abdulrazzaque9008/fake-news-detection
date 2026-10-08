"""
STEP 6/7 - Logistic Regression

Run from the project folder:
    python src/logistic_regression.py

Trains and evaluates ONE model with the tuned settings from results/best_params.json
(created by src/tune_models.py). To train all three models, save them and produce the
comparison, use src/train_all_models.py instead.
"""

from sklearn.linear_model import LogisticRegression

from data_utils import RANDOM_STATE

# Original (untuned) setting, used as the "before" baseline
BASELINE_PARAMS = {"C": 1.0}

# Values tried by tune_models.py with 5-fold cross-validation.
# C = inverse regularisation strength: small C = simpler model, large C = fits the training data closer.
PARAM_GRID = {"C": [1.0, 10.0, 100.0]}


def build_model(**params):
    # max_iter=2000 gives the solver enough steps to converge on large TF-IDF vocabularies
    return LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, **(params or BASELINE_PARAMS))


if __name__ == "__main__":
    from pipelines import train_single_model
    train_single_model("Logistic Regression")
