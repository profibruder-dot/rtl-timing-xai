"""A small simulated 7nm circuit graph; node colour = per-node delay."""
import matplotlib.pyplot as plt
import networkx as nx
from _common import save
from phase2_simulator import generate_circuit

c = generate_circuit(num_nodes=20, tech_node="7nm", seed=3)
G = nx.DiGraph(); G.add_nodes_from(range(20)); G.add_edges_from(map(tuple, c["edges"]))
# Layered layout: x = longest-path depth from the inputs, y spread within a layer.
depth = {v: 0 for v in G}
for v in range(20):
    for u in G.predecessors(v):
        depth[v] = max(depth[v], depth[u] + 1)
layers = {}
for v, d in depth.items():
    layers.setdefault(d, []).append(v)
pos = {v: (d, -k) for d, vs in layers.items() for k, v in enumerate(vs)}
fig, ax = plt.subplots(figsize=(9, 5))
nodes = nx.draw_networkx_nodes(G, pos, node_color=c["delays"], cmap="viridis", node_size=380, ax=ax)
nx.draw_networkx_edges(G, pos, arrowsize=10, alpha=0.5, ax=ax)
nx.draw_networkx_labels(G, pos, font_size=8, font_color="white", ax=ax)
fig.colorbar(nodes, ax=ax, label="Per-node delay (ns)")
ax.set_axis_off()
ax.set_title(f"Simulated circuit (7nm, 20 nodes): critical path = {c['y']:.3f} ns\n"
             "columns = logic levels (left to right), nodes = gates")
save(fig, "fig7_circuit_graph")
