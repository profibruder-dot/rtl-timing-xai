"""Distribution plots: Phase I slack by clock frequency; Phase II delay by node."""
import matplotlib.pyplot as plt
from _common import save
from phase1_data import generate_synthetic_rtl_data, TARGET
from phase2_simulator import generate_circuit

df = generate_synthetic_rtl_data()
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
for f, g in df.groupby("clock_freq_mhz"):
    a.hist(g[TARGET], bins=30, alpha=0.5, label=f"{f} MHz")
a.set_xlabel("Timing slack (ns)"); a.set_ylabel("Number of samples")
a.set_title("Phase I: slack by clock frequency"); a.legend()
for tech in ("28nm", "7nm"):
    ys = [generate_circuit(50, tech, seed=s)["y"] for s in range(300)]
    b.hist(ys, bins=25, alpha=0.6, label=f"{tech} (mean {sum(ys)/len(ys):.2f} ns)")
b.set_xlabel("Critical-path delay (ns)"); b.set_ylabel("Number of circuits")
b.set_title("Phase II: the 28nm->7nm shift"); b.legend()
save(fig, "fig8_distributions")
