"""
Dimensionality reduction report - TF-IDF only vs TF-IDF + TruncatedSVD on the TEST set.

    python src/dimensionality_reduction.py     (run tune_models.py first; ~15 minutes)

tune_models.py already DECIDED, with cross-validation on the training set, whether
TruncatedSVD helps each model. This script only REPORTS how both variants do on the
untouched test set, so the CV decision can be checked. Nothing here changes the chosen
models.

Output: results/svd_test_results.csv
"""

import json

import pandas as pd

from data_utils import RESULTS_DIR, prepare_dataset, split_frame
from model_utils import train_and_evaluate
from pipelines import MODEL_MODULES, build_pipeline, tuned_spec

METRICS = ["Accuracy", "Precision", "Recall", "F1 Score", "Training Time (s)"]


def main():
    comparison = pd.read_csv(RESULTS_DIR / "svd_comparison.csv")
    data = prepare_dataset()
    train, test = split_frame(data)
    X_train, X_test = train[["title", "text"]], test[["title", "text"]]

    rows = []
    for name in MODEL_MODULES:
        spec, _ = tuned_spec(name)
        svd_rows = comparison[(comparison["Algorithm"] == name)
                              & (comparison["Variant"] == "Tuned TF-IDF + TruncatedSVD")]
        best_svd = svd_rows.sort_values("CV F1", ascending=False).iloc[0]
        no_svd = comparison[(comparison["Algorithm"] == name)
                            & (comparison["Variant"] == "Tuned TF-IDF (no reduction)")].iloc[0]

        variants = [
            ("TF-IDF only", {**spec, "svd_components": None, "clf": json.loads(no_svd["Settings"])},
             no_svd["CV F1"]),
            (f"TF-IDF + TruncatedSVD ({int(best_svd['Components'])})",
             {**spec, "svd_components": int(best_svd["Components"]), "clf": json.loads(best_svd["Settings"])},
             best_svd["CV F1"]),
        ]
        for variant, variant_spec, cv_f1 in variants:
            print(f"\n{name}: {variant}")
            pipeline = build_pipeline(name, variant_spec)
            result = train_and_evaluate(name, pipeline, X_train, X_test, train["label"], test["label"],
                                        verbose=False)
            features = (variant_spec["svd_components"]
                        or len(pipeline.named_steps["tfidf"].vocabulary_))
            rows.append({"Algorithm": name, "Variant": variant, "Features": features, "CV F1": cv_f1,
                         **{m: result[m] for m in METRICS}})
            print(f"  features {features:,}  test accuracy {result['Accuracy'] * 100:.2f} %  "
                  f"F1 {result['F1 Score'] * 100:.2f} %  training {result['Training Time (s)']:.1f} s")

    pd.DataFrame(rows).round(5).to_csv(RESULTS_DIR / "svd_test_results.csv", index=False)
    print("\nSaved results/svd_test_results.csv")


if __name__ == "__main__":
    main()
