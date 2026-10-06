"""
STEP 4 - TF-IDF feature extraction (demonstration)

    python src/tf_idf_features.py

TF-IDF turns each article into a long list of numbers (one per vocabulary word).
The vectorizer is fitted on the TRAINING articles only (see train_test_split.py
for why) and then used to transform the test articles.
"""

from data_utils import create_vectorizer, prepare_dataset, split_data

data = prepare_dataset()
text_train, text_test, y_train, y_test = split_data(data)

tfidf = create_vectorizer()
X_train = tfidf.fit_transform(text_train)   # learn vocabulary + IDF, then convert
X_test = tfidf.transform(text_test)          # only convert (nothing is learned)

print("\nTF-IDF training matrix shape:", X_train.shape, "(articles x words)")
print("TF-IDF testing matrix shape :", X_test.shape)

feature_names = tfidf.get_feature_names_out()
print("\nFirst 10 feature names (alphabetical):")
print(feature_names[:10])

# The matrix is SPARSE: it only stores the non-zero values
total_cells = X_train.shape[0] * X_train.shape[1]
print(f"\nNon-zero values: {X_train.nnz} out of {total_cells} cells "
      f"({X_train.nnz / total_cells * 100:.2f} %)")
print("Matrix type:", type(X_train))

# The highest-scoring words of the first training article
first_article = X_train[0]
top = first_article.data.argsort()[::-1][:10]
print("\nTop 10 TF-IDF words of the first training article:")
for i in top:
    print(f"  {feature_names[first_article.indices[i]]:<15} {first_article.data[i]:.3f}")
