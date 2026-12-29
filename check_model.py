from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "models" / "fraud_detection_model.pkl")
samples = pd.read_csv(BASE_DIR / "data" / "sample_transactions.csv")

print("Model type:", type(model).__name__)
print("Number of features:", model.n_features_in_)
print("Classes:", model.classes_)

# Pick only the 30 training columns, so Class is left out
features = samples[model.feature_names_in_]
probabilities = model.predict_proba(features)[:, 1]

results = pd.DataFrame({
    "Transaction": range(1, len(samples) + 1),
    "Actual": samples["Class"],
    "Fraud %": (probabilities * 100).round(2),
    "Predicted": (probabilities >= 0.5).astype(int),
})
print(results.to_string(index=False))