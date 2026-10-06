"""
STEP 11 - Explainability: which words push each model towards Fake or Real?

    python src/explainability.py      (run train_all_models.py first)

All three models are LINEAR over TF-IDF features: each vocabulary word has one
weight. A large positive weight pushes a prediction towards "Real", a large
negative weight pushes it towards "Fake". Sorting the weights shows which words
the model relies on most.

IMPORTANT LIMITATION: a word with a strong "Fake" weight does NOT make an
article fake. It only means that, in the ISOT training data, the word appeared
more often in the articles labelled Fake. Many of these words describe the
writing style or the website the article came from, not the truth of the story.

Outputs (in results/):
    top_words.csv                           - top 20 words per class for every model
    top_words_logistic_regression.png       - chart
    top_words_naive_bayes.png               - chart
    top_words_svm.png                       - chart
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data_utils import RESULTS_DIR
from model_utils import (
    FAKE_COLOR,
    REAL_COLOR,
    load_models,
    load_vectorizer,
    models_are_saved,
    top_words,
)

TOP_N = 20


def plot_top_words(name, fake_words, real_words, file_path):
    fig, (ax_fake, ax_real) = plt.subplots(1, 2, figsize=(11, 6.5))

    for ax, words, color, title in [
        (ax_fake, fake_words, FAKE_COLOR, "Words pushing towards FAKE"),
        (ax_real, real_words, REAL_COLOR, "Words pushing towards REAL"),
    ]:
        labels = [w for w, _ in words]
        values = [abs(v) for _, v in words]
        ax.barh(labels, values, color=color, height=0.65)
        ax.invert_yaxis()  # strongest word on top
        ax.set_title(title)
        ax.set_xlabel("Strength (absolute weight)")
        ax.grid(axis="x", color="#e6e5e0")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    fig.suptitle(f"{name}: top {TOP_N} words per class", fontsize=13)
    fig.tight_layout()
    fig.savefig(file_path, dpi=150)
    plt.close(fig)


def main():
    if not models_are_saved():
        raise SystemExit("No saved models found. Run:  python src/train_all_models.py")

    vectorizer = load_vectorizer()
    RESULTS_DIR.mkdir(exist_ok=True)
    rows = []

    for name, model in load_models().items():
        fake_words, real_words = top_words(model, vectorizer, TOP_N)

        print(f"\n{name}")
        print("  Top FAKE words:", ", ".join(w for w, _ in fake_words))
        print("  Top REAL words:", ", ".join(w for w, _ in real_words))

        for rank, ((fw, fv), (rw, rv)) in enumerate(zip(fake_words, real_words), start=1):
            rows.append({"Algorithm": name, "Rank": rank,
                         "Fake word": fw, "Fake weight": round(fv, 4),
                         "Real word": rw, "Real weight": round(rv, 4)})

        file_name = "top_words_" + name.lower().replace(" ", "_") + ".png"
        plot_top_words(name, fake_words, real_words, RESULTS_DIR / file_name)

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "top_words.csv", index=False)
    print("\nSaved top_words.csv and top_words_*.png to results/")


if __name__ == "__main__":
    main()
