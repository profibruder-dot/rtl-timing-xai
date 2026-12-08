"""Phase II summary: MAE of each method, mean +- std over 5 repeats.

This is OUR figure from results/phase2_results.json.  It is not the paper's
12-panel Fig. 5, which cannot be regenerated from the paper's appendix.
"""
import json
import os
import matplotlib.pyplot as plt
from _common import ROOT, save

s = json.load(open(os.path.join(ROOT, "results", "phase2_results.json")))["summary"]
names = {"B1_RF_28nm_to_7nm": "B1 RF\n(28nm->7nm)", "B2_GNN_zero_shot": "B2 GNN\nzero-shot",
         "B3_GNN_transfer": "B3 GNN\ntransfer", "B4_RF_7nm_small": "B4 RF\n(small 7nm)",
         "B5_GNN_7nm_small": "B5 GNN\n(small 7nm)", "B6_RF_7nm_large": "B6 RF\n(large 7nm)"}
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.bar(range(6), [s[k]["mean"] for k in names], yerr=[s[k]["std"] for k in names],
       capsize=4, color=["gray", "gray", "tab:blue", "tab:orange", "tab:orange", "tab:orange"])
ax.set_xticks(range(6)); ax.set_xticklabels(names.values(), fontsize=9)
ax.set_ylabel("MAE on 7nm test circuits (ns)")
ax.set_title("Phase II, our reconstruction (mean $\\pm$ std, 5 repeats)")
save(fig, "fig5_phase2_results")
