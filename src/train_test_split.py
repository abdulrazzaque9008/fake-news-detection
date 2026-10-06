"""
STEP 5 - Train/test split (demonstration)

    python src/train_test_split.py

Correct order (no data leakage):
  1. Split the CLEANED TEXT into 80% training and 20% testing
  2. Fit TF-IDF on the training text only
  3. Transform the testing text with the already-fitted vectorizer

The original version of this step fitted TF-IDF on ALL articles before
splitting, so the IDF values had already "seen" the test articles.
"""

from data_utils import create_vectorizer, prepare_dataset, split_data

data = prepare_dataset()

# 1. Split the raw (cleaned) text, stratified so both parts keep the Fake/Real ratio
text_train, text_test, y_train, y_test = split_data(data)

# 2 + 3. Fit on training text only, then transform the test text
tfidf = create_vectorizer()
X_train = tfidf.fit_transform(text_train)
X_test = tfidf.transform(text_test)

print("\nTotal samples   :", len(data))
print("Training samples:", X_train.shape[0])
print("Testing samples :", X_test.shape[0])

print("\nLabel share in training set:", y_train.value_counts(normalize=True).round(3).to_dict())
print("Label share in testing set :", y_test.value_counts(normalize=True).round(3).to_dict())
