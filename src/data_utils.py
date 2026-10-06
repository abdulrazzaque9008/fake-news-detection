"""
data_utils.py
-------------
Shared data pipeline used by EVERY training, evaluation and prediction script.

Keeping this logic in one place guarantees that all three models
(Logistic Regression, Naive Bayes, SVM) see exactly the same data,
the same cleaning, the same train/test split and the same TF-IDF settings,
so the comparison between them is fair.

Pipeline:
    load CSVs -> add labels -> combine -> build "content" (title + text)
    -> clean text -> remove empty rows and duplicates
    -> split raw text into train/test
    -> fit TF-IDF on the TRAINING text only -> transform train and test
"""

import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Paths (relative to the project folder, so the project works on any computer)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset" / "ISOT"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

# ---------------------------------------------------------------------------
# Settings shared by all experiments
# ---------------------------------------------------------------------------
RANDOM_STATE = 42          # makes shuffling/splitting repeatable
TEST_SIZE = 0.20           # 80% training, 20% testing
MAX_FEATURES = 50000       # keep the 50,000 most frequent words
LABEL_NAMES = {0: "Fake", 1: "Real"}


# ---------------------------------------------------------------------------
# 1. Loading and labelling
# ---------------------------------------------------------------------------
def load_raw_dataset():
    """Read Fake.csv and True.csv, add a label column and stack them together.

    Label 0 = Fake, label 1 = Real.
    """
    fake = pd.read_csv(DATASET_DIR / "Fake.csv")
    true = pd.read_csv(DATASET_DIR / "True.csv")

    fake["label"] = 0
    true["label"] = 1

    return pd.concat([fake, true], ignore_index=True)


# ---------------------------------------------------------------------------
# 2. Text preprocessing
# ---------------------------------------------------------------------------
# Almost every Real article in ISOT starts with a dateline such as
# "WASHINGTON (Reuters) - ". Fake articles never do. If we leave it in,
# the model can learn "contains 'reuters' => Real" instead of learning
# anything about the writing itself. So we remove it.
REUTERS_DATELINE = re.compile(r"^.{0,120}?\(reuters\)\s*-?\s*", flags=re.IGNORECASE)
REUTERS_WORD = re.compile(r"\breuters\b", flags=re.IGNORECASE)


def remove_source_tags(text):
    """Remove the "CITY (Reuters) -" dateline at the start of an article body."""
    return REUTERS_DATELINE.sub("", text)


def clean_text(text):
    """Basic text cleaning (same steps as the original preprocess_data.py)."""
    # Convert text to lowercase ("Trump" and "trump" become the same word)
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove special characters and numbers (keep only letters and spaces)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def build_content(title, text):
    """Turn one article (title + body) into the cleaned string the model sees.

    This function is used for training AND for predicting new articles,
    so a custom article is processed exactly like the training articles.
    """
    title = "" if pd.isna(title) else str(title)
    text = "" if pd.isna(text) else str(text)
    content = clean_text(title + " " + remove_source_tags(text))
    # Also drop the word "reuters" anywhere else, for Fake and Real alike
    content = REUTERS_WORD.sub("", content)
    return re.sub(r"\s+", " ", content).strip()


def prepare_dataset(verbose=True):
    """Load, label, combine, clean and de-duplicate the ISOT dataset.

    Returns a DataFrame with the columns: title, text, subject, date,
    label, content (the cleaned text used by the models).
    """
    data = load_raw_dataset()
    original_count = len(data)

    data["content"] = [
        build_content(title, text) for title, text in zip(data["title"], data["text"])
    ]

    # Remove rows that became empty after cleaning
    data = data[data["content"].str.len() > 0]
    after_empty = len(data)

    # Remove duplicate articles. ISOT contains thousands of copies; if one copy
    # lands in training and another in testing, the test score is inflated.
    data = data.drop_duplicates(subset="content", keep="first")

    # If the same text appears with BOTH labels it is contradictory, drop it.
    conflicting = data.duplicated(subset="content", keep=False)
    data = data[~conflicting].reset_index(drop=True)

    if verbose:
        print(f"Articles loaded              : {original_count}")
        print(f"Removed (empty after cleaning): {original_count - after_empty}")
        print(f"Removed (duplicates)          : {after_empty - len(data)}")
        print(f"Articles used                 : {len(data)}")
        counts = data["label"].value_counts().sort_index()
        print(f"  Fake (0): {counts[0]}   Real (1): {counts[1]}")

    return data


# ---------------------------------------------------------------------------
# 3. Train/test split + TF-IDF (in the correct, leakage-free order)
# ---------------------------------------------------------------------------
def split_data(data):
    """Split the CLEANED TEXT (not TF-IDF vectors) into training and testing sets.

    stratify keeps the Fake/Real ratio the same in both sets.
    """
    return train_test_split(
        data["content"],
        data["label"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=data["label"],
    )


def create_vectorizer():
    """The TF-IDF settings used for every model."""
    return TfidfVectorizer(stop_words="english", max_features=MAX_FEATURES)


def get_features(verbose=True):
    """Run the full pipeline and return everything a model script needs.

    Returns: X_train, X_test, y_train, y_test, vectorizer, text_test
    """
    data = prepare_dataset(verbose=verbose)
    text_train, text_test, y_train, y_test = split_data(data)

    vectorizer = create_vectorizer()
    # fit_transform: learn the vocabulary + IDF weights from TRAINING text only
    X_train = vectorizer.fit_transform(text_train)
    # transform: reuse what was learned; the test set is never used for fitting
    X_test = vectorizer.transform(text_test)

    if verbose:
        print(f"Training articles: {X_train.shape[0]}   Testing articles: {X_test.shape[0]}")
        print(f"TF-IDF features  : {X_train.shape[1]}")

    return X_train, X_test, y_train, y_test, vectorizer, text_test
