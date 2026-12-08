"""Sanity tests for Phase II (simulator, STA and GNN plumbing)."""
import numpy as np
import pytest
import torch

from phase2_gnn import AdvancedGNN, fit, mae, predict, to_pyg
from phase2_simulator import generate_circuit, sta_critical_path


def test_sta_chain():
    # 0 -> 1 -> 2 with delays 1, 2, 3  => critical path 1+2+3 = 6
    assert sta_critical_path(3, [(0, 1), (1, 2)], [1.0, 2.0, 3.0]) == pytest.approx(6.0)


def test_sta_diamond_takes_slower_branch():
    # 0->1->3 (1+5+1 = 7) versus 0->2->3 (1+2+1 = 4)  => 7
    edges = [(0, 1), (0, 2), (1, 3), (2, 3)]
    assert sta_critical_path(4, edges, [1.0, 5.0, 2.0, 1.0]) == pytest.approx(7.0)


def test_sta_no_edges_is_max_delay():
    assert sta_critical_path(3, [], [0.5, 2.5, 1.0]) == pytest.approx(2.5)


def test_circuit_structure_and_consistency():
    c = generate_circuit(50, "7nm", seed=1)
    assert c["x"].shape == (50, 7)
    assert (c["edges"][:, 0] < c["edges"][:, 1]).all()          # acyclic by construction
    assert np.allclose(c["x"][:, :4].sum(axis=1), 1)             # one-hot gate type
    assert c["y"] == pytest.approx(sta_critical_path(50, c["edges"], c["delays"]))
    assert (c["delays"] >= 0.001).all()


def test_circuit_is_seeded():
    a, b = generate_circuit(30, "28nm", seed=7), generate_circuit(30, "28nm", seed=7)
    assert a["y"] == b["y"] and np.array_equal(a["edges"], b["edges"])


def test_unknown_tech_node_rejected():
    with pytest.raises(ValueError):
        generate_circuit(10, "3nm")


def test_7nm_faster_than_28nm_on_average():
    m28 = np.mean([generate_circuit(50, "28nm", seed=s)["y"] for s in range(20)])
    m7 = np.mean([generate_circuit(50, "7nm", seed=s)["y"] for s in range(20)])
    assert m7 < m28


def test_mae_known_value():
    assert mae([1, 2], [2, 4]) == pytest.approx(1.5)


def test_gnn_output_shape_and_training_reduces_loss():
    graphs = [to_pyg(generate_circuit(20, "7nm", seed=s)) for s in range(16)]
    torch.manual_seed(0)
    model = AdvancedGNN()
    assert predict(model, graphs).shape == (16,)
    before = mae(predict(model, graphs), [g.y.item() for g in graphs])
    fit(model, graphs, epochs=40, lr=1e-3)
    after = mae(predict(model, graphs), [g.y.item() for g in graphs])
    assert after < before
