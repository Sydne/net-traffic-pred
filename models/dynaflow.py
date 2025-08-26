from graph import *
import torch.nn as nn
from torch_geometric.nn import GATConv


class TimePositionalEncoding(nn.Module):
    """Time Positional Encoding"""

    def __init__(self, window_size, hidden_dim):
        super().__init__()
        self.pe = nn.Embedding(window_size, hidden_dim)

    def forward(self, x):
        # x: (batch, nodes, window_size, hidden_dim)
        positions = torch.arange(x.size(2), device=x.device).long()  # (window_size)
        pos_emb = self.pe(positions)  # (window_size, hidden_dim)
        return x + pos_emb.unsqueeze(0).unsqueeze(0)  # Broadcast to all nodes and batches


class SpatioTemporalBlock(nn.Module):
    """Spatio-Temporal Block"""

    def __init__(self, hidden_dim, num_heads):
        super().__init__()
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.gat = GATConv(hidden_dim, hidden_dim, heads=num_heads)
        self.gat_fc = nn.Linear(hidden_dim * num_heads, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, x, edge_index, h_prev=None):
        batch_size, num_nodes, window_size, _ = x.shape
        x_flat = x.view(batch_size * num_nodes, window_size, -1)
        lstm_out, (h_next, c_next) = self.lstm(x_flat, h_prev)
        temporal_feat = lstm_out[:, -1, :]
        temporal_feat = self.norm1(temporal_feat).view(batch_size, num_nodes, -1)

        # Vectorized construction of edge indices
        offsets = torch.arange(batch_size, device=x.device) * num_nodes
        src, dst = edge_index
        batch_edge_index = torch.stack([
            (src.unsqueeze(1) + offsets).view(-1),
            (dst.unsqueeze(1) + offsets).view(-1)
        ], dim=0).to(device=x.device, dtype=torch.long)  # (2, batch_size*num_edges)

        gat_out = self.gat(temporal_feat.view(-1, temporal_feat.size(-1)), edge_index=batch_edge_index)  # (batch*nodes, hidden*heads)
        gat_out = self.gat_fc(gat_out).view(batch_size, num_nodes, -1)  # Fuse multi-head outputs → (batch*nodes, hidden)
        gat_out = self.norm2(gat_out)

        output = gat_out + x[:, :, -1, :]  # Residual
        output = self.act(output)
        return output.unsqueeze(2), (h_next, c_next)


class DynaFlowModel(nn.Module):
    """DynaFlow model"""

    def __init__(self, input_dim, hidden_dim, window_size, horizon, num_blocks=3, num_heads=4, k_neighbors=5,
                 allow_self_loops=True):
        super().__init__()

        self.dyn_graph = DynamicGraphGeneratorWithPearsonAgg(window_size, hidden_dim, k_neighbors, allow_self_loops)
        self.pos_encoder = TimePositionalEncoding(window_size, hidden_dim)  # Positional encoding
        self.embed = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList([SpatioTemporalBlock(hidden_dim, num_heads) for _ in range(num_blocks)])
        self.fc = nn.Linear(hidden_dim, horizon)

    def forward(self, x_time_series):
        batch_size, num_nodes, window_size, _ = x_time_series.shape

        # Generate graph structure dynamically
        dynamic_edge_index = self.dyn_graph(x_time_series)

        x = self.embed(x_time_series)  # (batch_size, num_nodes, window_size, hidden_dim)
        x = self.pos_encoder(x)  # (batch_size, num_nodes, window_size, hidden_dim)

        hidden_state = None
        for block in self.blocks:
            x, hidden_state = block(x, dynamic_edge_index, hidden_state)

        return self.fc(x[:, :, -1, :])
