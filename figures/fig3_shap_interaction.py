"""Fig. 3 analogue: SHAP dependence of max logic depth, coloured by fan-out."""
import matplotlib.pyplot as plt
import shap
from _common import save
from phase1_train_eval import train_and_evaluate
from phase1_xai import shap_importance

model, (_, X_te, _, _), _, _ = train_and_evaluate()
_, sv = shap_importance(model, X_te)
fig, ax = plt.subplots(figsize=(6.5, 4.5))
shap.dependence_plot("max_logic_depth", sv, X_te, interaction_index="avg_fanout",
                     ax=ax, show=False)
ax.set_xlabel("Max logic depth (gate levels)")
ax.set_ylabel("SHAP value for depth (ns of slack)")
ax.set_title("Deeper logic lowers slack; colour = average fan-out")
save(fig, "fig3_shap_interaction")
