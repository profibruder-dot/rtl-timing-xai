"""Phase I: Random Forest slack prediction (paper Section 3.1).

Run:  python code/phase1_train_eval.py
Writes results/phase1_metrics.json
"""
import json
import os
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from phase1_data import FEATURES, TARGET, generate_synthetic_rtl_data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def error_percentage(mae, y):
    """The paper's 'error %': MAE divided by the full range of the target.

    NOTE: this is not MAPE.  It is computed with the range of ALL slack values
    (train + test), exactly as in the paper's code.
    """
    return mae / (y.max() - y.min()) * 100.0


def train_and_evaluate(n_samples=2000, seed=42):
    """80/20 split, 100-tree forest, seed 42 -- the paper's settings."""
    df = generate_synthetic_rtl_data(n_samples, seed)
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    mae = mean_absolute_error(y_te, pred)
    metrics = {
        "n_train": len(X_tr), "n_test": len(X_te),
        "mae_ns": float(mae),
        "rmse_ns": float(np.sqrt(mean_squared_error(y_te, pred))),
        "r2": float(r2_score(y_te, pred)),
        "target_range_ns": float(y.max() - y.min()),
        "error_pct_mae_over_range": float(error_percentage(mae, y)),
    }
    return model, (X_tr, X_te, y_tr, y_te), pred, metrics


if __name__ == "__main__":
    _, _, _, m = train_and_evaluate()
    for k, v in m.items():
        print(f"{k}: {v}")
    print("paper reports: error 2.50 %, R2 0.9772, MAE 0.4992 ns")
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "phase1_metrics.json"), "w") as f:
        json.dump(m, f, indent=2)
