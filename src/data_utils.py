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

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Paths (relative to the project folder, so the project works on any computer)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset" / "ISOT"
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"   # cache of the prepared dataset
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

# ---------------------------------------------------------------------------
# Settings shared by all experiments
# ---------------------------------------------------------------------------
RANDOM_STATE = 42          # makes shuffling/splitting repeatable
TEST_SIZE = 0.20           # 80% training, 20% testing
MAX_FEATURES = 50000       # baseline TF-IDF vocabulary size (tuned settings: results/best_params.json)
LABEL_NAMES = {0: "Fake", 1: "Real"}

NEAR_DUPLICATE_THRESHOLD = 0.9   # cosine similarity above which two articles count as copies
REMOVE_PHOTO_CREDITS = False     # see preprocessing_comparison.py: optional, off by default
PREP_VERSION = "v2-url-fix-near-dup-0.9"   # change this to invalidate the dataset cache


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


# URLs, including ones without http/www such as "pic.twitter.com/4FPAe2KypA" or
# "breitbart.com/news". The old pattern missed these, so they turned into junk
# tokens ("pic", "twitter", "com", "fpae") that the model then learned.
URL_PATTERN = re.compile(
    r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+"
    r"|\b[\w.-]+\.(?:com|org|net|gov|edu|co|uk|ly|me|tv|info|news)(?:/\S*)?",
    flags=re.IGNORECASE,
)

# Photo-credit boilerplate of the fake-news websites ("Featured image via Getty Images").
# Like the Reuters tag it describes the page, not the story. Removing it is optional
# (REMOVE_PHOTO_CREDITS) because cross-validation showed it is a small shortcut signal.
PHOTO_CREDIT_PATTERN = re.compile(
    r"featured image[^.\n]*|image via[^.\n]*|photo by[^.\n]*|getty images|image credit[^.\n]*",
    flags=re.IGNORECASE,
)


def clean_text(text):
    """Basic text cleaning (same steps as the original preprocess_data.py, improved URL removal)."""
    # Convert text to lowercase ("Trump" and "trump" become the same word)
    text = text.lower()

    # Remove URLs (also bare domains and pic.twitter.com links)
    text = URL_PATTERN.sub(" ", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove special characters and numbers (keep only letters and spaces)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def build_content(title, text, remove_photo_credits=None):
    """Turn one article (title + body) into the cleaned string the model sees.

    This function is used for training AND for predicting new articles,
    so a custom article is processed exactly like the training articles.
    """
    if remove_photo_credits is None:
        remove_photo_credits = REMOVE_PHOTO_CREDITS
    title = "" if pd.isna(title) else str(title)
    text = "" if pd.isna(text) else str(text)
    combined = title + " " + remove_source_tags(text)
    if remove_photo_credits:
        combined = PHOTO_CREDIT_PATTERN.sub(" ", combined)
    content = clean_text(combined)
    # Also drop the word "reuters" anywhere else, for Fake and Real alike
    content = REUTERS_WORD.sub("", content)
    return re.sub(r"\s+", " ", content).strip()


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """First step of every saved model pipeline: raw article -> cleaned text.

    Input: a DataFrame with "title" and "text" columns, or a list of strings
    (treated as article text without a title). Output: list of cleaned strings.
    It learns nothing from data (fit does nothing), so it cannot leak information.
    """

    def __init__(self, remove_photo_credits=False):
        self.remove_photo_credits = remove_photo_credits

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            pairs = zip(X["title"], X["text"])
        else:
            pairs = (("", text) for text in X)
        return [build_content(title, text, self.remove_photo_credits) for title, text in pairs]


def find_near_duplicates(contents, threshold=NEAR_DUPLICATE_THRESHOLD, chunk_size=2000):
    """Return a boolean array: True for every article that is a near-copy of an EARLIER article.

    Two articles are near-copies when the cosine similarity of their TF-IDF vectors is
    >= threshold (e.g. the same story re-published with a few words changed). This uses
    only the text, never the labels, so it is safe to run before the train/test split.
    """
    vectors = TfidfVectorizer(stop_words="english", max_features=MAX_FEATURES,
                              dtype=np.float32).fit_transform(contents)
    is_copy = np.zeros(vectors.shape[0], dtype=bool)
    for start in range(0, vectors.shape[0], chunk_size):
        similarity = (vectors[start:start + chunk_size] @ vectors.T).toarray()
        for row in range(similarity.shape[0]):
            similarity[row, start + row:] = 0      # compare only with earlier articles
        is_copy[start:start + chunk_size] = similarity.max(axis=1) >= threshold
    return is_copy


def _cache_key():
    sources = [DATASET_DIR / "Fake.csv", DATASET_DIR / "True.csv"]
    return {"version": PREP_VERSION, "photo_credits": REMOVE_PHOTO_CREDITS,
            "threshold": NEAR_DUPLICATE_THRESHOLD,
            "sources": [round(p.stat().st_mtime) for p in sources]}


def prepare_dataset(verbose=True, use_cache=True):
    """Load, label, combine, clean and de-duplicate the ISOT dataset.

    Steps: build cleaned content -> drop empty -> drop exact duplicates ->
    drop contradictory copies -> drop near-duplicates (cosine >= 0.9).
    The result is cached in dataset/processed/ because the near-duplicate
    search takes a few minutes.

    Returns a DataFrame with the columns: title, text, subject, date,
    label, content (the cleaned text used by the models).
    """
    cache_file, key_file = PROCESSED_DIR / "isot_prepared.pkl", PROCESSED_DIR / "cache_key.json"
    if use_cache and cache_file.exists() and key_file.exists():
        if json.loads(key_file.read_text()) == _cache_key():
            data = pd.read_pickle(cache_file)
            if verbose:
                _print_summary(data, data.attrs.get("counts", {}))
            return data

    data = load_raw_dataset()
    counts = {"loaded": len(data)}

    data["content"] = [
        build_content(title, text) for title, text in zip(data["title"], data["text"])
    ]

    # Remove rows that became empty after cleaning
    data = data[data["content"].str.len() > 0]
    counts["empty"] = counts["loaded"] - len(data)

    # Remove duplicate articles. ISOT contains thousands of copies; if one copy
    # lands in training and another in testing, the test score is inflated.
    before = len(data)
    data = data.drop_duplicates(subset="content", keep="first")

    # If the same text appears with BOTH labels it is contradictory, drop it.
    conflicting = data.duplicated(subset="content", keep=False)
    data = data[~conflicting].reset_index(drop=True)
    counts["duplicates"] = before - len(data)

    # Remove near-duplicates: same story with small edits (leakage between train and test)
    if verbose:
        print("Searching for near-duplicate articles (takes a few minutes, result is cached)...")
    is_copy = find_near_duplicates(data["content"])
    data = data[~is_copy].reset_index(drop=True)
    counts["near_duplicates"] = int(is_copy.sum())
    counts["used"] = len(data)
    data.attrs["counts"] = counts

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    data.to_pickle(cache_file)
    key_file.write_text(json.dumps(_cache_key()))
    if verbose:
        _print_summary(data, counts)
    return data


def _print_summary(data, counts):
    if counts:
        print(f"Articles loaded               : {counts['loaded']}")
        print(f"Removed (empty after cleaning): {counts['empty']}")
        print(f"Removed (duplicates)          : {counts['duplicates']}")
        print(f"Removed (near-duplicates)     : {counts['near_duplicates']}")
    print(f"Articles used                 : {len(data)}")
    label_counts = data["label"].value_counts().sort_index()
    print(f"  Fake (0): {label_counts[0]}   Real (1): {label_counts[1]}")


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


def split_frame(data):
    """Same 80/20 split as split_data(), but returns the full rows (title, text, content, label).

    The saved model pipelines start from the raw title + text, so they are trained on these rows.
    """
    return train_test_split(
        data, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=data["label"]
    )


BASELINE_TFIDF_PARAMS = {"stop_words": "english", "max_features": MAX_FEATURES}


def create_vectorizer(**params):
    """TF-IDF vectorizer. Without arguments: the original (baseline) settings."""
    return TfidfVectorizer(**(params or BASELINE_TFIDF_PARAMS))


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
