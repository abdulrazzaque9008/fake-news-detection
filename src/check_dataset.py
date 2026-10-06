import pandas as pd

fake = pd.read_csv("dataset/ISOT/Fake.csv")
true = pd.read_csv("dataset/ISOT/True.csv")

print("Fake News Dataset Shape:", fake.shape)
print("True News Dataset Shape:", true.shape)

print("\nFake News Columns:")
print(fake.columns.tolist())

print("\nTrue News Columns:")
print(true.columns.tolist())

print("\nFirst Fake News Article:")
print(fake.head(1))

print("\nFirst Real News Article:")
print(true.head(1))