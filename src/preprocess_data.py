"""
STEP 3 - Text preprocessing (demonstration)

    python src/preprocess_data.py

The cleaning functions now live in data_utils.py so that training, evaluation
and the web app all use exactly the same preprocessing. This script shows what
the cleaning does to a real article.
"""

from data_utils import build_content, load_raw_dataset, prepare_dataset

raw = load_raw_dataset()

# Show one Real article before and after cleaning
example = raw[raw["label"] == 1].iloc[0]
print("BEFORE cleaning (title + first 300 characters of text):")
print(example["title"], "|", example["text"][:300])

print("\nAFTER cleaning (first 300 characters):")
print(build_content(example["title"], example["text"])[:300])

# Run the full preparation: cleaning + removing empty and duplicate articles
print("\nPreparing the full dataset...")
data = prepare_dataset()

print("\nFirst cleaned article:")
print(data["content"].iloc[0][:300])
print("Label of first article:", data["label"].iloc[0], "(0 = Fake, 1 = Real)")
