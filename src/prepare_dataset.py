import pandas as pd

# Load datasets
fake = pd.read_csv("dataset/ISOT/Fake.csv")
true = pd.read_csv("dataset/ISOT/True.csv")

# Add labels
fake["label"] = 0
true["label"] = 1

# Combine both datasets
data = pd.concat([fake, true], ignore_index=True)

# Shuffle the dataset
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# Display information
print("Combined Dataset Shape:", data.shape)

print("\nLabel Distribution:")
print(data["label"].value_counts())

print("\nFirst 5 Rows:")
print(data.head())

print("\nMissing Values:")
print(data.isnull().sum())