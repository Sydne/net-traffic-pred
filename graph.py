import torch
import torch.nn as nn


class DynamicGraphGeneratorWithPearsonAgg(nn.Module):
    """Dynamic graph generator with Pearson correlation:
    1. Aggregate node features across all samples in the batch
    2. Compute Pearson correlation coefficients based on aggregated global features
    """

    def __init__(self, window_size, hidden_dim=64, k_neighbors=5, allow_self_loops=True):
        super().__init__()
        self.k = k_neighbors
        self.allow_self_loops = allow_self_loops
        self.proj = nn.Linear(window_size, hidden_dim)

    def forward(self, x):
        """
        Args:
            x: (batch_size, num_nodes, win_size, 1)
        Returns:
            edge_index: (2, num_edges)
        """
        batch_size, num_nodes, _, _ = x.shape

        # Step 1: Feature projection
        x_proj = self.proj(x.squeeze(-1))  # (batch_size, num_nodes, hidden_dim)

        # Step 2: Aggregate batch features -> (num_nodes, total_features)
        # Merge batch and hidden_dim dimensions as global features
        x_aggregated = x_proj.permute(1, 0, 2)          # (num_nodes, batch_size, hidden_dim)
        x_aggregated = x_aggregated.reshape(num_nodes, -1)  # (num_nodes, batch_size * hidden_dim)

        # Step 3: Compute global Pearson correlation
        x_centered = x_aggregated - x_aggregated.mean(dim=1, keepdim=True)
        cov_matrix = torch.mm(x_centered, x_centered.T)  # (num_nodes, num_nodes)
        std_dev = x_centered.std(dim=1, unbiased=False)  # (num_nodes,)
        std_matrix = torch.outer(std_dev, std_dev)       # (num_nodes, num_nodes)
        eps = 1e-8
        pearson_sim = cov_matrix / (std_matrix + eps)    # (num_nodes, num_nodes)

        # Step 4: Select Top-K neighbors
        topk = torch.topk(pearson_sim, self.k, dim=1)    # (num_nodes, k)
        rows = torch.arange(num_nodes, device=x.device).repeat_interleave(self.k)
        cols = topk.indices.view(-1)

        # Step 5: Filter self-loop edges
        if self.allow_self_loops:
            edge_index = torch.stack([rows, cols], dim=0)
        else:
            mask = rows != cols
            edge_index = torch.stack([rows[mask], cols[mask]], dim=0)

        return edge_index
