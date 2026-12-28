import random
import torch
import torch.nn as nn

from NBodySimulator import Body, Trajectory

seed = 42

rng = random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)


def mlp(input_dim, hidden_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
    )

class GNN(nn.Module):
    def __init__(self, hidden_dim=32, message_dim=16):
        super().__init__()
        self.message_dim = message_dim

        # r_ij = p_j - p_i
        # v_ij = v_j - v_i
        # h_ij = f_e([r_ij, ||r_ij||, v_ij, m_i, m_j])
        # [delta_p_j, delta_v_j] = f_v([v_j, m_j, sum(h_ij)])

        # i = sender, j = receiver

        # Edge MLP input: (r_ij [2], ||r_ij|| [1], v_ij [2], m_i [1], m_j [1]) = 7
        # Edge MLP output: (h_ij [message_dim])
        edge_input_dim = 7
        self.edge_mlp = mlp(edge_input_dim, hidden_dim, message_dim)
        
        # Node MLP input: (v_j [2], m_j [1], sum(h_ij) [message_dim]) = 3 + message_dim
        # Node MLP output: (delta_p_j [2], delta_v_j [2]) = 4
        self.node_mlp = mlp(3 + message_dim, hidden_dim, 4)
        
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, X, edge_index):
        src, dst = edge_index  # src = i (sender), dst = j (receiver)

        # 1. Edge Update: h_ij = f_e([r_ij, ||r_ij||, v_ij, m_i, m_j])

        r_ij = X[dst, 0:2] - X[src, 0:2]                                  # [num_edges, 2]
        r_norm = torch.sqrt(torch.sum(r_ij ** 2, dim=-1, keepdim=True) + 1e-8)  # [num_edges, 1]
        v_ij = X[dst, 2:4] - X[src, 2:4]                                  # [num_edges, 2]
        m_i = X[src, 4:5]                                                 # [num_edges, 1]
        m_j = X[dst, 4:5]                                                 # [num_edges, 1]

        edge_input = torch.cat([r_ij, r_norm, v_ij, m_i, m_j], dim=-1)    # [num_edges, 7]
        msgs = self.edge_mlp(edge_input)

        # 2. Aggregate incoming messages at destination node j
        agg = torch.zeros(X.size(0), self.message_dim, device=X.device).index_add_(0, dst, msgs)

        # 3. Node Update: [delta_p_j, delta_v_j] = f_v([v_j, m_j, agg])
        node_input = torch.cat([X[:, 2:5], agg], dim=-1)                  # [num_nodes, 3 + message_dim]
        delta = self.node_mlp(node_input)                                 # [num_nodes, 4]

        # Add delta to [x, y, vx, vy] and keep mass unchanged
        return torch.cat([X[:, 0:4] + delta, X[:, 4:5]], dim=-1)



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
node_features = torch.rand(N, 5)  # [x, y, vx, vy, mass]

edge_index = build_fully_connected_edges(N)

model = GNN(hidden_dim=32, message_dim=16)

# --- Rollout Loop ---
steps = 10
for step in range(steps):
    node_features = model(node_features, edge_index)
    print(f"Step {step + 1} | shape: {node_features.shape}\n{node_features[1]}\n")
    
