import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_absolute_error
import pickle
import os

df = pd.read_csv("data/labels.csv")
print(f"Training on {len(df)} samples")
print(df[["bounce_score", "lock_score", "tempo_bpm", "overall_score"]].describe())

FEATURES = ["bounce_score", "lock_score", "bounce_std", "tempo_bpm", "beats_analyzed"]
TARGET = "human_score"

X = df[FEATURES].values
y = df[TARGET].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

loo = LeaveOneOut()
preds = []
actuals = []

for train_idx, test_idx in loo.split(X_scaled):
    X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    preds.append(model.predict(X_test)[0])
    actuals.append(y_test[0])

mae = mean_absolute_error(actuals, preds)
print(f"\nLeave-one-out MAE: {mae:.2f} points")

for i, (actual, pred) in enumerate(zip(actuals, preds)):
    print(f"  {df['filename'].iloc[i][:40]:<40} actual: {actual:.1f}  predicted: {pred:.1f}")

model = Ridge(alpha=1.0)
model.fit(X_scaled, y)

print("\nFeature importances:")
for feat, coef in zip(FEATURES, model.coef_):
    print(f"  {feat:<20} {coef:.3f}")

os.makedirs("models", exist_ok=True)
with open("models/score_regressor.pkl", "wb") as f:
    pickle.dump({"model": model, "scaler": scaler, "features": FEATURES}, f)

print("\nModel saved to models/score_regressor.pkl")