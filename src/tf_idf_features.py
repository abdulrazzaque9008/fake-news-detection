import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Load the datasets
fake = pd.read_csv("dataset/ISOT/Fake.csv")
true = pd.read_csv("dataset/ISOT/True.csv")

# Add labels
fake["label"] = 0
true["label"] = 1

# Combine datasets
data = pd.concat([fake, true], ignore_index=True)

# Combine title and text
data["content"] = data["title"] + " " + data["text"]

# Shuffle the dataset
data = data.sample(frac=1, random_state=42).reset_index(drop=True)


# Create TF-IDF vectorizer
tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=50000
)

# Convert text into numerical features
X = tfidf.fit_transform(data["content"])

# Target labels
y = data["label"]


# Display information
print("TF-IDF Feature Matrix Shape:", X.shape)
print("Number of Labels:", len(y))

print("\nFirst 10 Feature Names:")
print(tfidf.get_feature_names_out()[:10])

print("\nFeature Matrix Type:")
print(type(X))