import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_absolute_error
from scipy.stats import spearmanr
import pickle
import os

# Raw, uncapped features. tempo_bpm and beats_analyzed are left out on purpose:
# they describe the song and the clip length, not the dancing.
FEATURES = ["bounce_std", "freeze_ratio", "beat_alignment"]
TARGET = "human_score"

df = pd.read_csv("data/labels.csv")
df = df.dropna(subset=[TARGET]).reset_index(drop=True)
print(f"Training on {len(df)} labeled samples")
print(df[FEATURES + [TARGET]].describe().round(3))

print("\nCorrelation with human score:")
print(df[FEATURES].corrwith(df[TARGET]).round(2).to_string())

X = df[FEATURES].values
y = df[TARGET].values


def make_model():
    # Scaler inside the pipeline, so each CV fold scales on its own training rows.
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


preds = np.zeros(len(y))
baseline = np.zeros(len(y))
for train_idx, test_idx in LeaveOneOut().split(X):
    model = make_model().fit(X[train_idx], y[train_idx])
    preds[test_idx] = model.predict(X[test_idx])
    baseline[test_idx] = y[train_idx].mean()

mae = mean_absolute_error(y, preds)
base_mae = mean_absolute_error(y, baseline)
rho = spearmanr(y, preds).correlation
print(f"\nLeave-one-out MAE:      {mae:.2f} points")
print(f"Mean-guess baseline MAE: {base_mae:.2f} points")
print(f"Spearman rank corr:      {rho:.2f}")
if mae >= base_mae:
    print("WARNING: model does not beat always guessing the mean.")

for name, actual, pred in zip(df["filename"], y, preds):
    print(f"  {name[:40]:<40} actual: {actual:.1f}  predicted: {pred:.1f}")

pipeline = make_model().fit(X, y)

print("\nCoefficients (standardized):")
for feat, coef in zip(FEATURES, pipeline[-1].coef_):
    print(f"  {feat:<20} {coef:.3f}")

os.makedirs("models", exist_ok=True)
with open("models/score_regressor.pkl", "wb") as f:
    pickle.dump({
        "pipeline": pipeline,
        "features": FEATURES,
        "cv_mae": mae,
        "baseline_mae": base_mae,
        "n_samples": len(y),
    }, f)

print("\nModel saved to models/score_regressor.pkl")
