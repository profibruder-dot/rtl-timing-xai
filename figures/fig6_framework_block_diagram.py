"""Block diagram of the paper's two-phase idea, with implementation status."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from _common import save


def box(ax, x, y, w, h, text, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                fc="#f5f5f5" if dashed else "#dbe9f7",
                                ec="gray" if dashed else "navy",
                                ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color="k"))


fig, ax = plt.subplots(figsize=(10, 5)); ax.set_axis_off(); ax.set_xlim(0, 10); ax.set_ylim(0, 5)
ax.text(0.1, 4.7, "Phase I (implemented here)", weight="bold")
box(ax, 0.1, 3.5, 1.9, 0.9, "Synthetic RTL\nfeatures (5)")
box(ax, 2.6, 3.5, 1.9, 0.9, "Random Forest\n-> slack (ns)")
box(ax, 5.1, 3.5, 1.9, 0.9, "SHAP (global)\nLIME (local)")
box(ax, 7.6, 3.5, 2.2, 0.9, "Designer-readable\nexplanations")
for a, b in [(2.0, 2.6), (4.5, 5.1), (7.0, 7.6)]:
    arrow(ax, a, 3.95, b, 3.95)
ax.text(0.1, 2.9, "Phase II (reconstruction here)", weight="bold")
box(ax, 0.1, 1.7, 1.9, 0.9, "Synthetic circuit\nDAGs (28nm / 7nm)")
box(ax, 2.6, 1.7, 1.9, 0.9, "Graph attention\nnetwork (GAT)")
box(ax, 5.1, 1.7, 1.9, 0.9, "Pre-train 28nm,\nfine-tune 7nm")
box(ax, 7.6, 1.7, 2.2, 0.9, "Critical-path\ndelay (ns)")
for a, b in [(2.0, 2.6), (4.5, 5.1), (7.0, 7.6)]:
    arrow(ax, a, 2.15, b, 2.15)
ax.text(0.1, 1.1, "Described in the paper, NOT implemented here (no code in the paper):", style="italic")
box(ax, 0.1, 0.1, 2.9, 0.8, "Graph Laplacian\nrepresentation", dashed=True)
box(ax, 3.4, 0.1, 3.0, 0.8, "Thermal dissipation as\na diffusive process", dashed=True)
box(ax, 6.8, 0.1, 3.0, 0.8, "Variance-preserving\nquantization", dashed=True)
save(fig, "fig6_framework_block_diagram")
