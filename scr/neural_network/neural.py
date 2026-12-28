import torch.nn as nn
import torch

def mlp(input_dim, hidden_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim)
    )

class GNN(nn.Module):
    def __init__(self, node_dim=5, hidden_dim=32, message_dim=16):
        super().__init__()
        
        edge_input_dim = 2 * node_dim
        
        self.edge_mlp = mlp(edge_input_dim, hidden_dim, message_dim)

        self.node_mlp = mlp(node_dim + message_dim, hidden_dim, node_dim)

    def forward(self, node_features, edge_index):
        # node_features: [num_nodes, node_dim]
        # edge_index: [2, num_edges] (source and target indices)

        source_nodes = edge_index[0]
        target_nodes = edge_index[1]

        source_features = node_features[source_nodes]
        target_features = node_features[target_nodes]

        edge_input = torch.cat([source_features, target_features], dim=-1)
        messages = self.edge_mlp(edge_input)

        aggregated_messages = torch.zeros_like(node_features)
        aggregated_messages.index_add_(0, target_nodes, messages)

        updated_node_input = torch.cat([node_features, aggregated_messages], dim=-1)
        updated_node_features = self.node_mlp(updated_node_input)

        return updated_node_features

model = GNN(node_dim=5, hidden_dim=32, message_dim=16)
    
