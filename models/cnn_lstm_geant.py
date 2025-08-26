import torch.nn as nn


class CNNLSTMGeantModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, horizon, num_layers=2):
        """
        CNN-LSTM for traffic flow prediction (1D CNN over nodes)

        Args:
            input_dim (int): Input feature dimension (e.g., traffic flow value, usually 1)
            hidden_dim (int): LSTM hidden layer dimension
            horizon (int): Number of future time steps to predict
            num_layers (int): Number of LSTM layers (default: 2)
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.horizon = horizon
        self.num_layers = num_layers
        self.input_dim = input_dim

        # 1D CNN: extract features along temporal dimension for each node
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=input_dim, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU()
        )

        # LSTM for temporal modeling
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )

        # Fully connected prediction head
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, horizon * input_dim)
        )

    def forward(self, x):
        """
        Args:
            x : Input tensor (batch_size, num_nodes, window_size, input_dim)

        Returns:
            pred : Output tensor (batch_size, num_nodes, horizon)
        """
        batch_size, num_nodes, window_size, input_dim = x.shape

        # (B, N, W, input_dim) -> (B*N, input_dim, W)
        x = x.reshape(batch_size * num_nodes, window_size, input_dim).permute(0, 2, 1)

        # 1D CNN over time dimension
        conv_out = self.conv(x)  # [B*N, 64, W]

        # (B*N, 64, W) -> (B*N, W, 64)
        conv_out = conv_out.permute(0, 2, 1)

        # LSTM
        lstm_out, _ = self.lstm(conv_out)  # [B*N, W, hidden_dim]
        last_hidden = lstm_out[:, -1, :]   # [B*N, hidden_dim]

        # Fully connected -> prediction
        pred = self.fc(last_hidden)  # [B*N, horizon * input_dim]
        pred = pred.view(batch_size, num_nodes, self.horizon)  # [B, N, H]

        return pred
