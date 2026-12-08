"""Phase I: SHAP (global) and LIME (local, Instance 5) -- paper Sections 3.2-3.3.

Run:  python code/phase1_xai.py
Writes results/phase1_xai.json
"""
import json
import os
import numpy as np
import shap
import lime.lime_tabular

from phase1_data import FEATURES
from phase1_train_eval import train_and_evaluate, ROOT

INSTANCE = 5  # the paper explains the 6th test row, X_test.iloc[5]


def shap_importance(model, X_test):
    """Mean |SHAP value| per feature (global importance) + raw SHAP matrix."""
    sv = shap.TreeExplainer(model).shap_values(X_test)
    imp = np.abs(sv).mean(axis=0)
    return dict(zip(FEATURES, imp.tolist())), sv


def lime_explain(model, X_train, X_test, idx=INSTANCE, seed=0):
    """LIME explanation of one test row.  The paper did NOT fix LIME's seed,
    so we run several seeds to see how much the numbers move."""
    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=np.array(X_train), feature_names=list(X_train.columns),
        mode="regression", random_state=seed)
    # .values: LIME 0.2 breaks on pandas>=3 Series, so pass a plain array
    exp = explainer.explain_instance(X_test.iloc[idx].values, model.predict)
    return exp


if __name__ == "__main__":
    model, (X_tr, X_te, y_tr, y_te), _, _ = train_and_evaluate()
    imp, _ = shap_importance(model, X_te)
    print("Mean |SHAP| (ns), largest first:")
    for k, v in sorted(imp.items(), key=lambda kv: -kv[1]):
        print(f"  {k:16s} {v:.4f}")

    row = X_te.iloc[INSTANCE]
    pred = float(model.predict(row.values.reshape(1, -1))[0])
    print(f"\nInstance {INSTANCE}: features = {row.to_dict()}")
    print(f"actual slack {y_te.iloc[INSTANCE]:.4f} ns, predicted {pred:.4f} ns "
          f"(paper: predicted ~5.71 ns)")

    runs = []
    for seed in range(5):
        exp = lime_explain(model, X_tr, X_te, seed=seed)
        runs.append(exp.as_list())
        print(f"\nLIME seed {seed}:")
        for rule, w in runs[-1]:
            print(f"  {rule:35s} {w:+.3f} ns")
    out = {"shap_mean_abs": imp, "instance": INSTANCE,
           "instance_features": row.to_dict(), "predicted_slack_ns": pred,
           "actual_slack_ns": float(y_te.iloc[INSTANCE]), "lime_runs": runs}
    with open(os.path.join(ROOT, "results", "phase1_xai.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
