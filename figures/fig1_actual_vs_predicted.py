"""Fig. 1 analogue: actual vs predicted timing slack (Random Forest, test set)."""
import matplotlib.pyplot as plt
from _common import save
from phase1_train_eval import train_and_evaluate

_, (_, _, _, y_te), pred, m = train_and_evaluate()
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(y_te, pred, s=12, alpha=0.6)
lim = [min(y_te.min(), pred.min()), max(y_te.max(), pred.max())]
ax.plot(lim, lim, "r--", label="ideal (predicted = actual)")
ax.set_xlabel("Actual timing slack (ns)")
ax.set_ylabel("Predicted timing slack (ns)")
ax.set_title(f"Synthetic data, test set: R$^2$={m['r2']:.4f}, MAE={m['mae_ns']:.3f} ns")
ax.legend()
save(fig, "fig1_actual_vs_predicted")
