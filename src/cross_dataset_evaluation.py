"""
STEP 12 - Cross-dataset evaluation

    python src/cross_dataset_evaluation.py      (run train_all_models.py first)

Question: a model trained on ISOT scores ~98% on the ISOT test set.
Does it still work on news from a DIFFERENT source?

Second dataset: FakeNewsNet (Shu et al., 2020) - news headlines fact-checked by
  * PolitiFact  (political news)
  * GossipCop   (celebrity / entertainment news)
FakeNewsNet's public CSV files contain only the HEADLINE (no article body),
so the script is downloaded automatically into dataset/FakeNewsNet/ on first run.

Because the test data only has headlines, two experiments are run:
  A. The saved models (trained on ISOT title + text) applied to the headlines.
  B. "Title-only" models trained on ISOT headlines only (same train/test split),
     tested on ISOT test headlines (in-domain) and on FakeNewsNet headlines.
     This separates "headlines are short" from "the data comes from elsewhere".

Outputs: results/cross_dataset_results.csv and results/cross_dataset_accuracy.png
"""

import urllib.request

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import logistic_regression
import naive_bayes
import svm
from data_utils import (
    PROJECT_ROOT,
    RESULTS_DIR,
    build_content,
    create_vectorizer,
    prepare_dataset,
    split_data,
)
from model_utils import MODEL_COLORS, load_models, load_vectorizer, models_are_saved

FAKENEWSNET_DIR = PROJECT_ROOT / "dataset" / "FakeNewsNet"
FAKENEWSNET_URL = "https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/master/dataset/{}.csv"
SUBSETS = ["politifact", "gossipcop"]

BUILDERS = {
    "Logistic Regression": logistic_regression.build_model,
    "Naive Bayes": naive_bayes.build_model,
    "SVM": svm.build_model,
}


def download_fakenewsnet():
    FAKENEWSNET_DIR.mkdir(parents=True, exist_ok=True)
    for subset in SUBSETS:
        for kind in ("fake", "real"):
            file_path = FAKENEWSNET_DIR / f"{subset}_{kind}.csv"
            if not file_path.exists():
                print(f"Downloading {file_path.name} ...")
                urllib.request.urlretrieve(FAKENEWSNET_URL.format(f"{subset}_{kind}"), file_path)


def load_fakenewsnet(subset):
    """Load one FakeNewsNet subset as cleaned headlines with labels (0 fake, 1 real)."""
    fake = pd.read_csv(FAKENEWSNET_DIR / f"{subset}_fake.csv", usecols=["title"])
    real = pd.read_csv(FAKENEWSNET_DIR / f"{subset}_real.csv", usecols=["title"])
    fake["label"] = 0
    real["label"] = 1
    data = pd.concat([fake, real], ignore_index=True)

    # Same cleaning as ISOT; there is no article body, only the title
    data["content"] = [build_content(title, "") for title in data["title"]]
    data = data[data["content"].str.len() > 0].drop_duplicates("content")
    data = data[~data.duplicated("content", keep=False)].reset_index(drop=True)
    return data


def score(model, X, y_true, experiment, test_set, name):
    y_pred = model.predict(X)
    # Confusion-matrix counts (Fake = 0 is "negative", Real = 1 is "positive")
    (tn, fp), (fn, tp) = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "Experiment": experiment,
        "Test set": test_set,
        "Algorithm": name,
        "Articles": len(y_true),
        "Fake share": round(float((y_true == 0).mean()), 3),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, zero_division=0),
        # Macro F1 = average of Fake-F1 and Real-F1: fairer when classes are unbalanced
        "Macro F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def plot_accuracy(table, file_path):
    data = table[table["Experiment"].str.startswith("B")]
    test_sets = list(dict.fromkeys(data["Test set"]))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    width = 0.26
    for i, name in enumerate(BUILDERS):
        values = [
            data[(data["Test set"] == t) & (data["Algorithm"] == name)]["Accuracy"].iloc[0] * 100
            for t in test_sets
        ]
        positions = [x + (i - 1) * width for x in range(len(test_sets))]
        bars = ax.bar(positions, values, width=width - 0.03, color=MODEL_COLORS[name], label=name)
        ax.bar_label(bars, labels=[f"{v:.0f}" for v in values], padding=2, fontsize=9)
    ax.set_xticks(range(len(test_sets)))
    ax.set_xticklabels(test_sets)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Headline-only models trained on ISOT: same-dataset vs. other datasets")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    ax.grid(axis="y", color="#e6e5e0")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(file_path, dpi=150)
    plt.close(fig)


def main():
    if not models_are_saved():
        raise SystemExit("No saved models found. Run:  python src/train_all_models.py")

    download_fakenewsnet()
    external = {f"FakeNewsNet-{s.capitalize()}": load_fakenewsnet(s) for s in SUBSETS}
    for test_set, data in external.items():
        print(f"{test_set}: {len(data)} headlines ({(data['label'] == 0).sum()} fake, "
              f"{(data['label'] == 1).sum()} real)")

    rows = []

    # A. Saved full-article models on external headlines
    vectorizer = load_vectorizer()
    for name, model in load_models().items():
        for test_set, data in external.items():
            X = vectorizer.transform(data["content"])
            rows.append(score(model, X, data["label"], "A. Full-article model", test_set, name))

    # B. Headline-only models trained on the SAME ISOT training articles
    isot = prepare_dataset(verbose=False)
    text_train, text_test, y_train, y_test = split_data(isot)
    isot_titles = [build_content(t, "") for t in isot["title"]]
    isot["title_content"] = isot_titles
    title_train = isot.loc[text_train.index, "title_content"]
    title_test = isot.loc[text_test.index, "title_content"]

    title_vectorizer = create_vectorizer()
    X_train = title_vectorizer.fit_transform(title_train)
    test_sets = {"ISOT test (same dataset)": (title_test, y_test)}
    test_sets.update({k: (d["content"], d["label"]) for k, d in external.items()})

    for name, build_model in BUILDERS.items():
        model = build_model().fit(X_train, y_train)
        for test_set, (texts, labels) in test_sets.items():
            X = title_vectorizer.transform(texts)
            rows.append(score(model, X, labels, "B. Headline-only model", test_set, name))

    table = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.round(4).to_csv(RESULTS_DIR / "cross_dataset_results.csv", index=False)
    plot_accuracy(table, RESULTS_DIR / "cross_dataset_accuracy.png")

    shown = table.copy()
    for col in ["Accuracy", "Precision", "Recall", "F1 Score", "Macro F1"]:
        shown[col] = (shown[col] * 100).round(2)
    print("\n" + shown.to_string(index=False))
    print("\nSaved results/cross_dataset_results.csv and results/cross_dataset_accuracy.png")


if __name__ == "__main__":
    main()
