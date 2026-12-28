import random
import torch
import torch.nn as nn

random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed(42)


def mlp(input_dim, hidden_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
    )


class GNN(nn.Module):
    def __init__(self, node_dim=5, hidden_dim=32, message_dim=16):
        super().__init__()
        self.message_dim = message_dim

        edge_input_dim = 2 * node_dim
        self.edge_mlp = mlp(edge_input_dim, hidden_dim, message_dim)

        self.node_mlp = mlp(node_dim + message_dim, hidden_dim, node_dim - 1)
        
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x, edge_index):
        src, dst = edge_index
        msgs = self.edge_mlp(torch.cat([x[src], x[dst]], dim=-1))
        agg = torch.zeros(x.size(0), msgs.size(-1), device=x.device).index_add_(0, dst, msgs)
        return torch.cat([self.node_mlp(torch.cat([x, agg], dim=-1)), x[:, 4:5]], dim=-1)

def build_fully_connected_edges(num_nodes):
    # Shape: [num_nodes, num_nodes]
    grid = torch.arange(num_nodes)
    src = grid.repeat_interleave(num_nodes)
    dst = grid.repeat(num_nodes)

    # Remove self-loops (where src == dst)
    mask = src != dst
    edge_index = torch.stack([src[mask], dst[mask]], dim=0)  # [2, N * (N - 1)]
    return edge_index


# --- Setup ---
N = 10
node_features = torch.rand(N, 5)  # [mass, x, y, vx, vy]

edge_index = build_fully_connected_edges(N)

model = GNN(node_dim=5, hidden_dim=32, message_dim=16)

# --- Rollout Loop ---
steps = 10
for step in range(steps):
    node_features = model(node_features, edge_index)
    print(f"Step {step + 1} | shape: {node_features.shape}\n{node_features[1]}\n")
