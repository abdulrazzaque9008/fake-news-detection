"""
Predict a custom news article from the command line (uses the SAVED models).

Interactive:
    python src/predict_news.py

With arguments:
    python src/predict_news.py --title "Some headline" --text "Article body..." --model SVM
"""

import argparse

from model_utils import (
    MODEL_FILES,
    explain_article,
    load_models,
    load_vectorizer,
    models_are_saved,
    predict_article,
)


def show_prediction(name, result, model, vectorizer):
    print(f"\n[{name}] Model prediction: {result['label'].upper()}")
    if result["probability"] is not None:
        print(f"    Probability Fake: {result['probability']['Fake'] * 100:.1f} %   "
              f"Real: {result['probability']['Real'] * 100:.1f} %")
    if result["score"] is not None:
        print(f"    Decision score: {result['score']:+.3f}  "
              "(negative = Fake side, positive = Real side; not a probability)")
    fake_words, real_words = explain_article(model, vectorizer, result["content"], n=5)
    print("    Words pushing to Fake:", ", ".join(w for w, _ in fake_words) or "-")
    print("    Words pushing to Real:", ", ".join(w for w, _ in real_words) or "-")


def main():
    parser = argparse.ArgumentParser(description="Fake news prediction for one article")
    parser.add_argument("--title", default=None, help="headline of the article")
    parser.add_argument("--text", default=None, help="body text of the article")
    parser.add_argument("--model", default="all", choices=["all"] + list(MODEL_FILES),
                        help="which model to use (default: all three)")
    args = parser.parse_args()

    if not models_are_saved():
        raise SystemExit("No saved models found. Run:  python src/train_all_models.py")

    title = args.title if args.title is not None else input("Title: ")
    text = args.text if args.text is not None else input("Article text: ")

    vectorizer = load_vectorizer()
    models = load_models()
    selected = models if args.model == "all" else {args.model: models[args.model]}

    for name, model in selected.items():
        result = predict_article(title, text, model, vectorizer)
        if result["known_words"] == 0:
            print("\nNone of the words are in the model's vocabulary - cannot predict reliably.")
            return
        show_prediction(name, result, model, vectorizer)

    print("\nNote: this is a pattern-based prediction learned from the ISOT dataset,"
          " not a fact-check.")


if __name__ == "__main__":
    main()
