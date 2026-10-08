"""
Preprocessing comparison - which text-cleaning variant works best? (cross-validation only)

    python src/preprocessing_comparison.py      (about 5 minutes)

Variants (all remove the Reuters tag, exact duplicates and empty articles):
  V0  original cleaning (URLs removed only when they start with http/www)
  V1  improved URL removal: also "pic.twitter.com/..." and bare domains like "site.com/page"
      (these used to break into junk tokens such as "pic", "twitter", "com", "fpae")
  V2  V1 + photo-credit boilerplate removed ("Featured image via Getty Images", "Photo by ...")

Each variant is scored with 5-fold stratified cross-validation on its 80% training split,
using the baseline TF-IDF and the baseline Logistic Regression / Linear SVM.
The test set is never used. Output: results/preprocessing_cv.csv

(Near-duplicate removal is not applied here because it takes ~3 minutes per variant;
the comparison between the variants is what matters.)
"""

import re

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline

import logistic_regression
import svm
from data_utils import (
    PHOTO_CREDIT_PATTERN,
    RANDOM_STATE,
    RESULTS_DIR,
    REUTERS_WORD,
    TEST_SIZE,
    build_content,
    create_vectorizer,
    load_raw_dataset,
    remove_source_tags,
)

OLD_URL_PATTERN = re.compile(r"http\S+|www\S+|https\S+")


def original_cleaning(title, text):
    """The cleaning used before the upgrade (V0), reproduced for comparison."""
    s = f"{title} {remove_source_tags(text)}".lower()
    s = OLD_URL_PATTERN.sub("", s)
    s = re.sub(r"<.*?>", "", s)
    s = re.sub(r"[^a-zA-Z\s]", " ", s)
    s = REUTERS_WORD.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


VARIANTS = {
    "V0 original cleaning": original_cleaning,
    "V1 + improved URL removal": lambda t, x: build_content(t, x, remove_photo_credits=False),
    "V2 + photo-credit removal": lambda t, x: build_content(t, x, remove_photo_credits=True),
}


def main():
    raw = load_raw_dataset()
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for variant, clean in VARIANTS.items():
        data = pd.DataFrame({"content": [clean(t, x) for t, x in zip(raw["title"], raw["text"])],
                             "label": raw["label"]})
        data = data[data["content"].str.len() > 0].drop_duplicates("content")
        data = data[~data.duplicated("content", keep=False)]
        x_train, _, y_train, _ = train_test_split(data["content"], data["label"], test_size=TEST_SIZE,
                                                  random_state=RANDOM_STATE, stratify=data["label"])
        junk = data["content"].str.contains(r"\bpic twitter com\b").sum()
        for name, module in [("Logistic Regression", logistic_regression), ("SVM", svm)]:
            scores = cross_val_score(make_pipeline(create_vectorizer(), module.build_model()),
                                     x_train, y_train, cv=cv, scoring="f1", n_jobs=2)
            rows.append({"Variant": variant, "Algorithm": name, "CV F1 mean": scores.mean(),
                         "CV F1 std": scores.std(), "Articles with 'pic twitter com' junk": junk})
            print(f"{variant:<28} {name:<20} CV F1 {scores.mean() * 100:.2f} ± {scores.std() * 100:.2f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows).round(5).to_csv(RESULTS_DIR / "preprocessing_cv.csv", index=False)
    print("\nSaved results/preprocessing_cv.csv")


if __name__ == "__main__":
    main()
