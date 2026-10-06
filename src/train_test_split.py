import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# Load datasets
fake = pd.read_csv("dataset/ISOT/Fake.csv")
true = pd.read_csv("dataset/ISOT/True.csv")

# Add labels
fake["label"] = 0
true["label"] = 1

# Combine datasets
data = pd.concat([fake, true], ignore_index=True)

# Combine title and text
data["content"] = data["title"] + " " + data["text"]

# Shuffle dataset
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# TF-IDF
tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=50000
)

X = tfidf.fit_transform(data["content"])
y = data["label"]

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Display results
print("Total samples:", X.shape[0])
print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

print("\nTraining labels:", y_train.shape)
print("Testing labels:", y_test.shape)