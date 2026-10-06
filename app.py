"""
Streamlit web application for the Fake News Detection project.

Run from the project folder (after training the models):
    python src/train_all_models.py
    streamlit run app.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Make the modules inside src/ importable
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from model_utils import (  # noqa: E402
    MODEL_FILES,
    explain_article,
    load_models,
    load_vectorizer,
    models_are_saved,
    predict_article,
)

RESULTS_DIR = PROJECT_ROOT / "results"

st.set_page_config(page_title="Fake News Detection", page_icon="📰", layout="wide")

# Two short example articles written for this demo (not real news)
EXAMPLES = {
    "(empty)": ("", ""),
    "Example 1 - news-agency style": (
        "Senate committee approves new infrastructure funding plan",
        "WASHINGTON - A U.S. Senate committee on Wednesday approved a plan to increase "
        "funding for roads and bridges, a spokesman for the committee chairman said in a "
        "statement. The full Senate is expected to vote on the measure next month, "
        "officials told reporters.",
    ),
    "Example 2 - sensational blog style": (
        "BREAKING: You Won't Believe What This Politician Just Said (VIDEO)",
        "Watch this shocking video! The politician just made a complete fool of himself "
        "again and people on Twitter are going crazy. Read more below. "
        "Featured image via Getty Images.",
    ),
}


@st.cache_resource
def get_models():
    """Load the TF-IDF vectorizer and the three models once, then reuse them."""
    return load_vectorizer(), load_models()


def show_image(file_name, caption=None):
    path = RESULTS_DIR / file_name
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        st.info(f"{file_name} not found. Run the training/explainability scripts first.")


def read_csv(file_name):
    path = RESULTS_DIR / file_name
    return pd.read_csv(path) if path.exists() else None


def percent_table(table, columns):
    shown = table.copy()
    for col in columns:
        shown[col] = (shown[col] * 100).round(2)
    return shown


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_home():
    st.title("📰 Fake News Detection Using Machine Learning")
    st.subheader("A Comparative and Explainable Approach with Cross-Dataset Evaluation")
    st.write(
        "This project trains three classic machine-learning models - **Logistic "
        "Regression**, **Naive Bayes** and a **Linear Support Vector Machine** - to "
        "classify news articles as *Fake* or *Real*, using TF-IDF word features "
        "from the ISOT Fake News dataset."
    )

    table = read_csv("model_comparison.csv")
    summary = read_csv("dataset_summary.csv")
    if table is not None and summary is not None:
        best = table.sort_values("F1 Score", ascending=False).iloc[0]
        cols = st.columns(4)
        cols[0].metric("Articles used", f"{int(summary['Articles used'].iloc[0]):,}")
        cols[1].metric("Models compared", "3")
        cols[2].metric("Best model (F1)", best["Algorithm"])
        cols[3].metric("Best test accuracy", f"{best['Accuracy'] * 100:.2f} %")

    st.markdown(
        """
**Pipeline**

`ISOT dataset → labels (Fake = 0, Real = 1) → combine → clean text → remove duplicates
→ 80/20 train/test split → TF-IDF (fitted on training text only) → train 3 models
→ evaluate → compare → explain → save → this web app`

**Use the menu on the left to:**
- see the **model comparison** (accuracy, precision, recall, F1, confusion matrices, training time)
- **predict** your own article with any of the three models
- explore **explainability** (which words drive the decisions)
- view the **cross-dataset evaluation** (how well the models work on other news)
        """
    )
    st.warning(
        "The models do **not** check facts. They predict whether an article's wording "
        "resembles the *Fake* or *Real* articles of the ISOT training data."
    )


def page_comparison():
    st.title("📊 Model Comparison")
    st.write("All models use the same cleaned data, the same 80/20 split and the same "
             "TF-IDF features, so the comparison is fair.")

    table = read_csv("model_comparison.csv")
    if table is None:
        st.info("Run `python src/train_all_models.py` to create the results.")
        return

    st.dataframe(
        percent_table(table, ["Accuracy", "Precision", "Recall", "F1 Score"]),
        hide_index=True,
    )
    st.caption("Accuracy/Precision/Recall/F1 in %. Precision, Recall and F1 are for the "
               "'Real' class. Times are in seconds and depend on the computer.")
    show_image("model_comparison.png")

    st.subheader("Confusion matrices")
    cols = st.columns(3)
    for col, name in zip(cols, MODEL_FILES):
        with col:
            show_image(f"confusion_matrix_{name.lower().replace(' ', '_')}.png")
    st.caption("Rows = actual class, columns = predicted class. The diagonal holds the "
               "correct predictions.")

    ablation = read_csv("pipeline_ablation.csv")
    if ablation is not None:
        st.subheader("Effect of each pipeline fix (ablation study)")
        pivot = ablation.pivot(index="Setting", columns="Algorithm", values="Accuracy") * 100
        st.dataframe(pivot.round(2))
        st.caption("Accuracy (%) when each fix is added one at a time. The biggest drop "
                   "comes from removing the '(Reuters)' tag, which was a shortcut.")


def page_prediction():
    st.title("🔍 Fake News Prediction")

    if not models_are_saved():
        st.error("Saved models not found. Run `python src/train_all_models.py` first.")
        return
    vectorizer, models = get_models()

    def load_example():
        title, text = EXAMPLES[st.session_state["example"]]
        st.session_state["title"] = title
        st.session_state["text"] = text

    st.selectbox("Load an example (optional)", list(EXAMPLES), key="example",
                 on_change=load_example)
    title = st.text_input("News title", key="title")
    text = st.text_area("News article text", height=220, key="text")
    model_name = st.selectbox("Model", list(MODEL_FILES))

    if not st.button("Predict News", type="primary"):
        return
    if not (title.strip() or text.strip()):
        st.warning("Please enter a title and/or article text.")
        return

    model = models[model_name]
    result = predict_article(title, text, model, vectorizer)

    if result["known_words"] == 0:
        st.warning("None of the words are in the model's vocabulary, so no reliable "
                   "prediction can be made.")
        return

    if result["label"] == "Fake":
        st.error(f"### Model prediction: FAKE\n({model_name})")
    else:
        st.success(f"### Model prediction: REAL\n({model_name})")

    if result["probability"] is not None:
        p = result["probability"]
        confidence = max(p.values())
        st.write(f"**Model probability:** Fake {p['Fake'] * 100:.1f} %  |  "
                 f"Real {p['Real'] * 100:.1f} %")
        st.progress(confidence, text=f"Confidence in this prediction: {confidence * 100:.1f} %")
        if model_name == "Naive Bayes":
            st.caption("Naive Bayes probabilities are often extreme (close to 0 % or 100 %) "
                       "because it assumes words are independent; treat them as rough.")
    else:
        st.write(f"**Decision score:** {result['score']:+.3f}")
        st.caption("LinearSVC does not output probabilities. The score is the distance "
                   "from the decision boundary: negative = Fake side, positive = Real "
                   "side, larger magnitude = more decisive.")

    if result["known_words"] < 10:
        st.info(f"Only {result['known_words']} words of this text are in the model's "
                "vocabulary. Short texts give less reliable predictions.")

    st.subheader("Why? Words in this article that influenced the prediction")
    fake_words, real_words = explain_article(model, vectorizer, result["content"], n=10)
    left, right = st.columns(2)
    with left:
        st.markdown("**Pushing towards FAKE**")
        st.dataframe(pd.DataFrame(fake_words, columns=["Word", "Contribution"]).round(4),
                     hide_index=True)
    with right:
        st.markdown("**Pushing towards REAL**")
        st.dataframe(pd.DataFrame(real_words, columns=["Word", "Contribution"]).round(4),
                     hide_index=True)
    st.caption("Contribution = the word's TF-IDF value in this article × the model's "
               "weight for that word. It shows what the model reacted to, not proof "
               "that the article is true or false.")

    with st.expander("Show the cleaned text the model actually received"):
        st.write(result["content"])

    st.info("This is a machine-learning prediction based on patterns in the ISOT "
            "dataset. It is not a fact-check; always verify news with trusted sources.")


def page_explainability():
    st.title("🧠 Explainability")
    st.write(
        "All three models are *linear*: every word in the vocabulary gets one weight. "
        "Positive weights push a prediction towards **Real**, negative weights towards "
        "**Fake**. Sorting the weights shows which words each model relies on most."
    )
    model_name = st.radio("Model", list(MODEL_FILES), horizontal=True)
    show_image(f"top_words_{model_name.lower().replace(' ', '_')}.png")

    st.subheader("What do these words tell us?")
    st.markdown(
        """
- **Real** articles in ISOT all come from Reuters. The model learned Reuters' house
  style: *said*, *told*, *spokesman*, *statement*, weekdays (*tuesday*, *wednesday*).
- **Fake** articles come from various websites. The model learned their style:
  *video*, *watch*, *breaking*, *featured image*, *getty*, *pic*, *read*.
- Naive Bayes' list is different: it highlights words that are almost **only** in one
  class, often world-news topics (*myanmar*, *catalonia*) that appear only in the
  Reuters articles.

**Limitation:** a strong "Fake" word does **not** make an article fake. These weights
show *correlations in this dataset*: mostly writing style, topic and source formatting,
not truthfulness. This is exactly why the models perform much worse on other datasets
(see *Cross-Dataset Evaluation*).
        """
    )
    words = read_csv("top_words.csv")
    if words is not None:
        with st.expander("Show the word table"):
            st.dataframe(words[words["Algorithm"] == model_name], hide_index=True)


def page_cross_dataset():
    st.title("🌍 Cross-Dataset Evaluation")
    table = read_csv("cross_dataset_results.csv")
    if table is None:
        st.info("Run `python src/cross_dataset_evaluation.py` to create these results.")
        return

    st.write(
        "The models were trained on ISOT only and then tested on **FakeNewsNet** "
        "(PolitiFact = political news, GossipCop = celebrity news). FakeNewsNet's public "
        "files contain headlines only, so we also trained *headline-only* models on ISOT "
        "for a like-for-like comparison."
    )
    show_image("cross_dataset_accuracy.png")
    st.dataframe(
        percent_table(table, ["Accuracy", "Precision", "Recall", "F1 Score", "Macro F1"]),
        hide_index=True,
    )
    st.markdown(
        """
**Key finding:** accuracy falls from about 94% (ISOT headlines) to about 62-67% on
PolitiFact, and on GossipCop it is worse than simply guessing "Real" for every
headline (76% of GossipCop headlines are real). The models learned the *style of the
ISOT sources* rather than a general notion of "fake". High accuracy on one dataset does
not guarantee real-world performance.
        """
    )


def page_about():
    st.title("ℹ️ About the Project")
    st.markdown(
        """
**Title:** Fake News Detection Using Machine Learning: A Comparative and Explainable
Approach with Cross-Dataset Evaluation

**Dataset:** ISOT Fake News Dataset (University of Victoria): 23,481 fake and 21,417
real articles (2016-2017, mostly US politics and world news). After cleaning and removing
duplicates, 38,826 articles are used.

**Method:** text cleaning → TF-IDF (50,000 words, English stop words removed, fitted on
training data only) → Logistic Regression, Multinomial Naive Bayes, Linear SVM →
evaluation on a held-out 20% test set.

**Technologies:** Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib,
Streamlit.

**Limitations**
- Predictions are based on word patterns, not on checking facts.
- ISOT's real articles all come from one source (Reuters), so the models partly learn
  "Reuters style vs. other styles".
- Performance drops strongly on other datasets (see Cross-Dataset Evaluation).
- The data is from 2016-2017; news topics and vocabulary change over time.
        """
    )


PAGES = {
    "Home": page_home,
    "Model Comparison": page_comparison,
    "Fake News Prediction": page_prediction,
    "Explainability": page_explainability,
    "Cross-Dataset Evaluation": page_cross_dataset,
    "About Project": page_about,
}

choice = st.sidebar.radio("Navigation", list(PAGES))
st.sidebar.markdown("---")
st.sidebar.caption("B.Tech IT - Machine Learning Project")
PAGES[choice]()
