from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# The folder where this script is saved (your project folder)
BASE_DIR = Path(__file__).resolve().parent

# Load the original dataset
df = pd.read_csv(BASE_DIR / "data" / "creditcard.csv")

# Remove duplicates, as in your notebook
df = df.drop_duplicates().copy()

# Recreate the same train-test split
X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Put the test inputs and their actual labels together
test_data = X_test.copy()
test_data["Class"] = y_test

# Pick 5 legitimate and 5 fraudulent transactions at random
legitimate = test_data[test_data["Class"] == 0].sample(n=5, random_state=42)
fraud = test_data[test_data["Class"] == 1].sample(n=5, random_state=42)

# Shuffle them so the order doesn't give away the answer
samples = pd.concat([legitimate, fraud]).sample(frac=1, random_state=42)

# Save the samples to a small file
output_path = BASE_DIR / "data" / "sample_transactions.csv"
samples.to_csv(output_path, index=False)

print("Test set rows:", len(X_test))
print("Fraud cases in test set:", y_test.sum())
print("Sample file shape:", samples.shape)
print("Saved to:", output_path)