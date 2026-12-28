import json
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from dataclasses import dataclass

sys.path.append(str(Path(__file__).parent.parent))  # scr/, the pickles need NBodySimulator from there

from train import Trainer, split_systems

#### --------------- SETTINGS ---------- #########
sim_set_name = "first_test"  # name of the pkl file made by generateTrajectories.py
model_name = "first_test"  # name of the saved model, use a new name to keep the previous one
seed = 42  # for the split, the initial weights and the shuffling

#model settings
hidden_dim = 32  # width of the hidden layers in both MLPs
message_dim = 16  # size of the message h_ij

#training settings
train_fraction = 0.8  # fraction of the systems
val_fraction = 0.1  # the rest is the test set
batch_size = 64  # pairs per update
learning_rate = 1e-3
epochs = 10
live_plot = True  # show the loss during training. False: only save the plot, e.g. for several runs in a row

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
    
def build_fully_connected_edges(num_nodes):
    # Shape: [num_nodes, num_nodes]
    grid = torch.arange(num_nodes)
    src = grid.repeat_interleave(num_nodes)
    dst = grid.repeat(num_nodes)

    # Remove self-loops (where src == dst)
    mask = src != dst
    edge_index = torch.stack([src[mask], dst[mask]], dim=0)  # [2, N * (N - 1)]
    return edge_index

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

class PairDataset(Dataset):
    """
    
    Take trajectory generated file, prepare for training
    """
    
    def __init__(self, trajectories):
        
        self.pairs = []
        dt = trajectories[0].times[1] - trajectories[0].times[0] #check dt of data
        for t in trajectories:
            #check if dt is not adaptive
            if not np.allclose(np.diff(t.times), dt):
                raise ValueError("trajectories need one fixed time step, run generateTrajectories.py again")
            
            #build efficient torch tensors
            mass = torch.tensor([[b.mass] for b in t.bodies], dtype=torch.float32)  # [N, 1]
            state = torch.tensor(np.concatenate([t.positions, t.velocities], axis=2), dtype=torch.float32)  # [T, N, 2] + [T, N, 2] -> [T, N, 4]
            # T - 1 pairs of (input [N, 5] = x, y, vx, vy, mass at step k, target [N, 4] = x, y, vx, vy at step k + 1)
            self.pairs += [(torch.cat([a, mass], 1), b) for a, b in zip(state[:-1], state[1:])]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        return self.pairs[i]

def collate(batch):  # systems have 2-4 bodies: merge them into one big graph with separate parts
    edges, offset = [], 0
    for x, _ in batch:
        edges.append(build_fully_connected_edges(len(x)) + offset)
        offset += len(x)
    return torch.cat([x for x, _ in batch]), torch.cat([y for _, y in batch]), torch.cat(edges, dim=1)


# --- Training: only when this file is run, not when GNN is imported somewhere else ---
if __name__ == "__main__":
    path = Path(__file__).parents[2] / "data" / "trajectory_local" / f"{sim_set_name}.pkl"
    parts = split_systems(pd.read_pickle(path), seed, train_fraction, val_fraction)
    train, val, test = [PairDataset(part["trajectory"].tolist()) for part in parts]
    print(f"Pairs: {len(train)} train, {len(val)} validation, {len(test)} test")

    trainer = Trainer(GNN(hidden_dim, message_dim), train, val, test, collate, batch_size, learning_rate)

    # best weights (.pt), settings (.json) and loss plot (.png), overwritten by the next run with the same model_name
    output = Path(__file__).parents[2] / "neural_network_output" / f"{model_name}.pt"
    output.parent.mkdir(exist_ok=True)

    # everything test.py needs to rebuild the model and find the systems it has not seen
    times = parts[0]["trajectory"].iloc[0].times
    output.with_name(f"{model_name}_settings.json").write_text(json.dumps({
        "sim_set_name": sim_set_name,
        "dt": times[1] - times[0],
        "seed": seed,
        "hidden_dim": hidden_dim,
        "message_dim": message_dim,
        "train_fraction": train_fraction,
        "val_fraction": val_fraction,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "test_systems": parts[2]["system"].unique().tolist()
    }, indent=4))

    trainer.fit(epochs, output, live_plot)
    print(f"Test loss {trainer.test():.4f}")
    print(f"Saved the weights, settings and loss plot in {output.parent}")
    plt.show()  # keep the live plot open until it is closed
