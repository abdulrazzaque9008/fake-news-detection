import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# Load datasets
fake = pd.read_csv("dataset/ISOT/Fake.csv")
true = pd.read_csv("dataset/ISOT/True.csv")


# Add labels
fake["label"] = 0
true["label"] = 1


# Combine datasets
data = pd.concat([fake, true], ignore_index=True)


# Combine title and article text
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


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# Create model
model = LogisticRegression(max_iter=1000)


# Train model
print("Training Logistic Regression...")
model.fit(X_train, y_train)


# Predictions
y_pred = model.predict(X_test)


# Evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)


# Display results
print("\nLogistic Regression Results")
print("---------------------------")

print("Accuracy :", accuracy)
print("Accuracy :", accuracy * 100, "%")

print("Precision:", precision)
print("Recall   :", recall)
print("F1-Score :", f1)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Fake", "Real"]
))