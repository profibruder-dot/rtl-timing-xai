"""Shared helpers for the figure scripts (run them from anywhere)."""
import os
import sys
import matplotlib
matplotlib.use("Agg")           # no display needed
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})


def save(fig, name):
    """Save the figure as both PNG and SVG next to the scripts."""
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=200)
    plt.close(fig)
    print("saved", name)
