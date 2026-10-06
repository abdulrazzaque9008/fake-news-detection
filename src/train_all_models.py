"""
MAIN TRAINING SCRIPT - trains all three models on exactly the same data.

    python src/train_all_models.py

What it does:
  1. Prepares the dataset once (load, label, clean, remove duplicates)
  2. Splits it once into 80% training / 20% testing
  3. Fits TF-IDF once, on the training text only
  4. Trains Logistic Regression, Naive Bayes and Linear SVM on the same features
  5. Evaluates each model on the same test set
  6. Saves the models + TF-IDF vectorizer to models/ (used by the Streamlit app)
  7. Saves the comparison table and charts to results/
"""

import pandas as pd

import logistic_regression
import naive_bayes
import svm
from data_utils import RESULTS_DIR, get_features
from evaluate_models import print_table, save_results
from model_utils import save_model, save_vectorizer, train_and_evaluate

MODELS = {
    "Logistic Regression": logistic_regression.build_model,
    "Naive Bayes": naive_bayes.build_model,
    "SVM": svm.build_model,
}


def main():
    print("Preparing data...")
    X_train, X_test, y_train, y_test, vectorizer, _ = get_features()

    all_results = []
    for name, build_model in MODELS.items():
        print(f"\nTraining {name}...")
        model = build_model()
        results = train_and_evaluate(name, model, X_train, X_test, y_train, y_test)
        all_results.append(results)
        save_model(name, model)

    save_vectorizer(vectorizer)
    table = save_results(all_results)
    pd.DataFrame([{
        "Articles used": X_train.shape[0] + X_test.shape[0],
        "Training articles": X_train.shape[0],
        "Testing articles": X_test.shape[0],
        "TF-IDF features": X_train.shape[1],
    }]).to_csv(RESULTS_DIR / "dataset_summary.csv", index=False)

    print("\n" + "=" * 70)
    print("MODEL COMPARISON (same data, same split, same TF-IDF)")
    print("=" * 70)
    print_table(table)

    best = table.sort_values("F1 Score", ascending=False).iloc[0]
    print(f"\nBest model by F1-score: {best['Algorithm']} ({best['F1 Score'] * 100:.2f} %)")
    print("Models saved to models/, results saved to results/")


if __name__ == "__main__":
    main()
