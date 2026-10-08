"""
MAIN TRAINING SCRIPT - trains the final (tuned) pipelines for all three models.

    python src/tune_models.py         (optional: re-tune; results/best_params.json is included)
    python src/train_all_models.py

What it does:
  1. Prepares the dataset once (load, label, clean, remove duplicates and near-duplicates)
  2. Splits it once into 80% training / 20% testing (same split for every model)
  3. For every model builds a complete pipeline:
         preprocessing -> TF-IDF -> [TruncatedSVD] -> classifier
     with the settings chosen by cross-validation (results/best_params.json).
     TF-IDF is fitted inside the pipeline on the training text only.
  4. Also trains the ORIGINAL (baseline) settings on the same split -> before/after table
  5. Evaluates everything ONCE on the untouched test set
  6. Saves the tuned pipelines to models/ (used by the Streamlit app and predict_news.py)
  7. Saves the comparison tables and charts to results/
"""

import time

import pandas as pd
from sklearn.base import clone

from data_utils import RESULTS_DIR, prepare_dataset, split_frame
from evaluate_models import print_table, save_results
from model_utils import remove_old_format_files, save_model, train_and_evaluate
from pipelines import MODEL_MODULES, baseline_spec, build_pipeline, describe, load_best_params, tuned_spec

METRICS = ["Accuracy", "Precision", "Recall", "F1 Score"]


def classifier_fit_time(pipeline, X_train, y_train):
    """Time to fit ONLY the classifier on the already-computed features.

    "Training Time (s)" covers the whole pipeline (text cleaning + TF-IDF + model), which is
    dominated by the text processing; this isolates the cost of the learning algorithm itself.
    """
    features = pipeline[:-1].transform(X_train)
    start = time.perf_counter()
    clone(pipeline.named_steps["clf"]).fit(features, y_train)
    return time.perf_counter() - start


def main():
    print("Preparing data...")
    data = prepare_dataset()
    train, test = split_frame(data)
    X_train, X_test = train[["title", "text"]], test[["title", "text"]]
    y_train, y_test = train["label"], test["label"]
    print(f"Training articles: {len(train)}   Testing articles: {len(test)}")

    best_params = load_best_params()
    if best_params is None:
        print("\nWARNING: results/best_params.json not found - using the baseline settings.\n"
              "Run  python src/tune_models.py  first to tune the models.")

    tuned_results, rows, fitted = [], [], {}
    for name in MODEL_MODULES:
        # ---- before: original settings, same data and split ----
        print(f"\n### {name}: baseline (original settings)")
        base_pipeline = build_pipeline(name, baseline_spec(name))
        base = train_and_evaluate(name, base_pipeline, X_train, X_test, y_train, y_test, verbose=False)
        base["Model Fit Time (s)"] = classifier_fit_time(base_pipeline, X_train, y_train)
        print(f"Accuracy {base['Accuracy'] * 100:.2f} %   F1 {base['F1 Score'] * 100:.2f} %")

        # ---- after: tuned settings ----
        spec, tuned = tuned_spec(name)
        print(f"### {name}: {'tuned' if tuned else 'baseline'} settings: {describe(spec)}")
        pipeline = build_pipeline(name, spec)
        result = train_and_evaluate(name, pipeline, X_train, X_test, y_train, y_test)
        result["Model Fit Time (s)"] = classifier_fit_time(pipeline, X_train, y_train)
        print(f"Classifier fit time (features already computed): {result['Model Fit Time (s)']:.2f} s")
        tuned_results.append(result)
        fitted[name] = pipeline
        save_model(name, pipeline)

        cv = (best_params or {}).get("models", {}).get(name, {})
        for stage, r, cv_f1 in [("Before (baseline)", base, cv.get("baseline_cv_f1_mean")),
                                ("After (tuned)", result, cv.get("cv_f1_mean"))]:
            rows.append({"Algorithm": name, "Stage": stage, **{m: r[m] for m in METRICS},
                         "CV F1 (training set)": cv_f1, "Model Fit Time (s)": r["Model Fit Time (s)"],
                         "Training Time (s)": r["Training Time (s)"],
                         "Settings": describe(baseline_spec(name) if stage.startswith("Before") else spec)})

    remove_old_format_files()
    table = save_results(tuned_results)
    before_after = pd.DataFrame(rows)
    before_after.round(4).to_csv(RESULTS_DIR / "before_after.csv", index=False)

    best_name = (best_params or {}).get("best_model") or table.sort_values("F1 Score").iloc[-1]["Algorithm"]
    pd.DataFrame([{
        "Articles used": len(data),
        "Training articles": len(train),
        "Testing articles": len(test),
        "Near-duplicates removed": data.attrs.get("counts", {}).get("near_duplicates"),
        "TF-IDF features": len(fitted[best_name].named_steps["tfidf"].vocabulary_),
        "Best model": best_name,
    }]).to_csv(RESULTS_DIR / "dataset_summary.csv", index=False)

    print("\n" + "=" * 78)
    print("BEFORE vs AFTER (same data, same split; test set used only for this final evaluation)")
    print("=" * 78)
    shown = before_after.copy()
    for m in METRICS:
        shown[m] = (shown[m] * 100).round(2)
    print(shown[["Algorithm", "Stage"] + METRICS].to_string(index=False))

    print("\nTUNED MODELS")
    print_table(table)
    print(f"\nBest model (chosen by cross-validated F1 on the training set): {best_name}")
    print("Pipelines saved to models/, results saved to results/")


if __name__ == "__main__":
    main()
