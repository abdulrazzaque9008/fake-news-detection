"""
Ablation study - how much does each pipeline fix change the results?

    python src/pipeline_ablation.py

Starting from the ORIGINAL Step-7 pipeline, the fixes are added one at a time:

  1. Original      : raw title + text, TF-IDF fitted on ALL data before the split
  2. + Fit on train: split first, TF-IDF fitted on training text only (no leakage)
  3. + Cleaning    : clean_text() applied (lowercase, remove URLs/HTML/symbols)
  4. + Deduplicate : duplicate and empty articles removed
  5. + No Reuters  : "(Reuters)" dateline/word removed (and the improved URL removal)
  6. + Near-dups   : near-duplicate articles (cosine >= 0.9) removed (= final data)
  7. + Tuned       : tuned TF-IDF + hyperparameters from results/best_params.json

All three models are trained in every setting. The output is saved to
results/pipeline_ablation.csv.
"""

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

import logistic_regression
import naive_bayes
import svm
from data_utils import (
    RANDOM_STATE,
    REUTERS_WORD,
    RESULTS_DIR,
    TEST_SIZE,
    build_content,
    clean_text,
    create_vectorizer,
    load_raw_dataset,
    prepare_dataset,
    split_frame,
)
from pipelines import build_pipeline, tuned_spec

MODELS = {
    "Logistic Regression": logistic_regression.build_model,
    "Naive Bayes": naive_bayes.build_model,
    "SVM": svm.build_model,
}


def split(texts, labels):
    return train_test_split(
        texts, labels, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=labels
    )


def run_setting(setting, texts, labels, fit_before_split=False):
    rows = []
    if fit_before_split:
        # The ORIGINAL approach: the vectorizer sees the test articles too
        vectorizer = create_vectorizer()
        X = vectorizer.fit_transform(texts)
        X_train, X_test, y_train, y_test = split(X, labels)
    else:
        text_train, text_test, y_train, y_test = split(texts, labels)
        vectorizer = create_vectorizer()
        X_train = vectorizer.fit_transform(text_train)
        X_test = vectorizer.transform(text_test)

    for name, build_model in MODELS.items():
        model = build_model().fit(X_train, y_train)
        y_pred = model.predict(X_test)
        rows.append({
            "Setting": setting,
            "Algorithm": name,
            "Articles": len(labels),
            "Test articles": X_test.shape[0],
            "Accuracy": accuracy_score(y_test, y_pred),
            "F1 Score": f1_score(y_test, y_pred),
        })
        print(f"  {setting:<16} {name:<20} accuracy = {rows[-1]['Accuracy'] * 100:.2f} %")
    return rows


def run_tuned_setting(setting, data):
    """Setting 7: the complete tuned pipelines (raw title + text in) on the final data."""
    train, test = split_frame(data)
    rows = []
    for name in MODELS:
        model = build_pipeline(name, tuned_spec(name)[0]).fit(train[["title", "text"]], train["label"])
        y_pred = model.predict(test[["title", "text"]])
        rows.append({"Setting": setting, "Algorithm": name, "Articles": len(data),
                     "Test articles": len(test), "Accuracy": accuracy_score(test["label"], y_pred),
                     "F1 Score": f1_score(test["label"], y_pred)})
        print(f"  {setting:<16} {name:<20} accuracy = {rows[-1]['Accuracy'] * 100:.2f} %")
    return rows


def main():
    raw = load_raw_dataset()
    raw_content = raw["title"] + " " + raw["text"]
    cleaned = raw_content.apply(clean_text)

    # Settings 3-4 keep "reuters" but are otherwise cleaned
    deduped = pd.DataFrame({"content": cleaned, "label": raw["label"]})
    deduped = deduped[deduped["content"].str.len() > 0].drop_duplicates("content")
    deduped = deduped[~deduped.duplicated("content", keep=False)]

    # Setting 5: final cleaning (no Reuters, improved URL removal), exact duplicates removed
    no_reuters = pd.DataFrame({"content": [build_content(t, x) for t, x in zip(raw["title"], raw["text"])],
                               "label": raw["label"]})
    no_reuters = no_reuters[no_reuters["content"].str.len() > 0].drop_duplicates("content")
    no_reuters = no_reuters[~no_reuters.duplicated("content", keep=False)]

    final = prepare_dataset(verbose=False)

    rows = []
    rows += run_setting("1. Original", raw_content, raw["label"], fit_before_split=True)
    rows += run_setting("2. +Fit on train", raw_content, raw["label"])
    rows += run_setting("3. +Cleaning", cleaned, raw["label"])
    rows += run_setting("4. +Deduplicate", deduped["content"], deduped["label"])
    rows += run_setting("5. +No Reuters", no_reuters["content"], no_reuters["label"])
    rows += run_setting("6. +Near-dups", final["content"], final["label"])
    rows += run_tuned_setting("7. +Tuned", final)

    table = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.round(4).to_csv(RESULTS_DIR / "pipeline_ablation.csv", index=False)

    pivot = table.pivot(index="Setting", columns="Algorithm", values="Accuracy") * 100
    print("\nAccuracy (%) by pipeline setting:")
    print(pivot.round(2).to_string())
    print("\nSaved to results/pipeline_ablation.csv")


if __name__ == "__main__":
    main()
