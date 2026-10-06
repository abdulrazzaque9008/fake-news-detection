import pandas as pd
import re

# Load the datasets
fake = pd.read_csv("dataset/ISOT/Fake.csv")
true = pd.read_csv("dataset/ISOT/True.csv")

# Add labels
fake["label"] = 0
true["label"] = 1

# Combine both datasets
data = pd.concat([fake, true], ignore_index=True)

# Combine title and article text
data["content"] = data["title"] + " " + data["text"]


# Function to clean text
def clean_text(text):
    # Convert text to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove special characters and numbers
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Apply cleaning
data["content"] = data["content"].apply(clean_text)

# Shuffle the dataset
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# Display results
print("Dataset Shape:", data.shape)

print("\nFirst Cleaned Article:")
print(data["content"].iloc[0])

print("\nLabel of First Article:")
print(data["label"].iloc[0])