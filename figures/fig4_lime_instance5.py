"""Fig. 4 analogue: LIME explanation of Instance 5 (seed 0)."""
import matplotlib.pyplot as plt
from _common import save
from phase1_train_eval import train_and_evaluate
from phase1_xai import lime_explain

model, (X_tr, X_te, _, _), _, _ = train_and_evaluate()
items = lime_explain(model, X_tr, X_te, seed=0).as_list()
labels, vals = zip(*items[::-1])
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.barh(labels, vals, color=["tab:green" if v > 0 else "tab:red" for v in vals])
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("Contribution to predicted slack (ns)")
ax.set_title("LIME, test instance 5 (green = more slack, red = less)")
save(fig, "fig4_lime_instance5")
