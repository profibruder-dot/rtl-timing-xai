"""Fig. 2 analogue: global SHAP feature importance (beeswarm)."""
import matplotlib.pyplot as plt
import shap
from _common import save
from phase1_train_eval import train_and_evaluate
from phase1_xai import shap_importance

model, (_, X_te, _, _), _, _ = train_and_evaluate()
_, sv = shap_importance(model, X_te)
shap.summary_plot(sv, X_te, show=False)
fig = plt.gcf()
fig.set_size_inches(7, 4)
plt.gca().set_xlabel("SHAP value = effect on predicted slack (ns)")
plt.title("Global feature importance (synthetic data)")
save(fig, "fig2_shap_global")
