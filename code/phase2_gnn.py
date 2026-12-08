"""Phase II: GNN model and helpers (paper Appendix B, class AdvancedGNN)."""
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, global_mean_pool


class AdvancedGNN(torch.nn.Module):
    """3 graph-attention layers (64, 64, 32) -> mean pool -> MLP (16 -> 1).

    Note: the paper's text cites GCN [9], but its code uses GATConv, so we
    follow the code.
    """

    def __init__(self, input_dim=7):
        super().__init__()
        self.conv1 = GATConv(input_dim, 64)
        self.conv2 = GATConv(64, 64)
        self.conv3 = GATConv(64, 32)
        self.lin1 = torch.nn.Linear(32, 16)
        self.lin2 = torch.nn.Linear(16, 1)

    def forward(self, data):
        x, ei, batch = data.x, data.edge_index, data.batch
        x = F.elu(self.conv1(x, ei))
        x = F.elu(self.conv2(x, ei))
        x = F.elu(self.conv3(x, ei))
        x = global_mean_pool(x, batch)
        return self.lin2(F.relu(self.lin1(x)))


def to_pyg(circuit):
    """Convert a simulator dict into a PyTorch-Geometric Data object."""
    ei = torch.tensor(circuit["edges"].T, dtype=torch.long).contiguous()
    return Data(x=torch.tensor(circuit["x"]), edge_index=ei,
                y=torch.tensor([circuit["y"]], dtype=torch.float))


def fit(model, graphs, epochs, lr, batch_size=32, seed=0):
    """Plain MSE training with Adam.  Returns the last-epoch mean loss."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=True)
    model.train()
    for _ in range(epochs):
        total = 0.0
        for batch in loader:
            opt.zero_grad()
            loss = F.mse_loss(model(batch).squeeze(-1), batch.y)
            loss.backward()
            opt.step()
            total += loss.item() * batch.num_graphs
    return total / len(graphs)


@torch.no_grad()
def predict(model, graphs, batch_size=64):
    """Predicted critical-path delay (ns) for each graph."""
    model.eval()
    out = [model(b).squeeze(-1) for b in DataLoader(graphs, batch_size=batch_size)]
    return torch.cat(out).numpy()


def mae(pred, true):
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(true))))
