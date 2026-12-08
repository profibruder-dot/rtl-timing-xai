"""Phase II: synthetic circuit-graph simulator (paper Appendix B).

Each circuit is a random DAG.  The 'ground truth' critical-path delay is
computed by a simple STA pass over per-node delays that include made-up
thermal, congestion and process-variation terms.  These terms are the
paper's hand-written formulas, NOT measured physics.
"""
import networkx as nx
import numpy as np

# Per-technology constants copied from the paper's code (illustrative only).
TECH = {
    "28nm": dict(base_delay_factor=1.0, thermal_coeff=0.01, congestion_coeff=0.02),
    "7nm":  dict(base_delay_factor=0.3, thermal_coeff=0.05, congestion_coeff=0.08),
}
INTRINSIC_NS = [0.05, 0.06, 0.02, 0.1]  # gate types: AND, OR, NOT, FF


def sta_critical_path(num_nodes, edges, delays):
    """Longest arrival time in a DAG (the 'critical path').

    arrival(v) = max over predecessors p of arrival(p), plus delay(v).
    Nodes are numbered so that every edge goes from a lower to a higher id,
    so processing ids in increasing order is a valid topological order.
    """
    preds = {v: [] for v in range(num_nodes)}
    for u, v in edges:
        preds[v].append(u)
    arrival = {}
    for v in range(num_nodes):
        best = max((arrival[p] for p in preds[v]), default=0.0)
        arrival[v] = best + delays[v]
    return max(arrival.values())


def generate_circuit(num_nodes=50, tech_node="7nm", seed=0):
    """Return a dict: node features, edges, critical path, flat features."""
    if tech_node not in TECH:
        raise ValueError(f"tech_node must be one of {list(TECH)}")
    p = TECH[tech_node]
    rng = np.random.RandomState(seed)

    # Random directed graph, keep only edges u < v so it is acyclic.
    g0 = nx.gnp_random_graph(num_nodes, 0.15, directed=True, seed=seed)
    G = nx.DiGraph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from((u, v) for u, v in g0.edges() if u < v)

    feats, delays = [], []
    for i in range(num_nodes):
        gate_type = rng.randint(0, 4)
        cap = rng.uniform(0.1, 1.0)                 # capacitance (a.u.)
        activity = rng.beta(2, 5)                    # switching activity
        # Congestion proxy: fraction of nodes within 2 hops (out-edges).
        density = len(nx.ego_graph(G, i, radius=2)) / num_nodes

        intrinsic = INTRINSIC_NS[gate_type] * p["base_delay_factor"]
        load = cap * 0.01
        thermal = activity * p["thermal_coeff"] * 0.2
        congestion = density * p["congestion_coeff"]
        variation = np.sin(i / 10.0) * 0.01          # 'process variation'
        delays.append(max(0.001, intrinsic + load + thermal + congestion + variation))

        onehot = [0, 0, 0, 0]
        onehot[gate_type] = 1
        feats.append(onehot + [cap, activity, density])

    feats = np.array(feats, dtype=np.float32)
    edges = np.array(list(G.edges()), dtype=np.int64).reshape(-1, 2)
    crit = sta_critical_path(num_nodes, edges, delays)
    # Graph-level features for the Random Forest baseline (as in the paper).
    flat = [num_nodes, feats[:, 4].mean(), feats[:, 5].mean(), feats[:, 6].mean()]
    return {"x": feats, "edges": edges, "y": float(crit), "flat": flat,
            "delays": np.array(delays)}
